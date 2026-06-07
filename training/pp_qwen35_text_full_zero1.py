#!/usr/bin/env python3
"""Qwen3.5 text-only full-parameter SFT with DeepSpeed Pipeline Parallel + ZeRO-1.

Trains only the text language model (Qwen3_5TextModel + lm_head).
Visual and MTP components from the base checkpoint are ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import deepspeed
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)


# ---------------------------------------------------------------------------
# Dataset / Collator / Iterator (reused from Qwen2 trainer)
# ---------------------------------------------------------------------------


class TextDataset(Dataset):
    def __init__(self, path: Path, tokenizer: Any, max_length: int, overlength_strategy: str) -> None:
        self.rows: list[Any] = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlength_strategy = overlength_strategy
        self.total_rows = 0
        self.dropped_overlength = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                messages = row.get("messages")
                candidate: Any
                if isinstance(messages, list) and messages:
                    candidate = messages
                elif isinstance(row.get("text"), str) and row["text"].strip():
                    candidate = row["text"]
                else:
                    continue
                self.total_rows += 1
                if overlength_strategy == "drop" and self._token_length(candidate) > max_length:
                    self.dropped_overlength += 1
                    continue
                self.rows.append(candidate)

    def __len__(self) -> int:
        return len(self.rows)

    def _token_length(self, row: Any) -> int:
        if isinstance(row, str):
            return len(self.tokenizer(row, add_special_tokens=False)["input_ids"])
        text = self.tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=False)
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _clip(self, input_ids: list[int], labels: list[int]) -> tuple[list[int], list[int]]:
        if len(input_ids) <= self.max_length:
            return input_ids, labels
        if self.overlength_strategy == "error":
            raise ValueError(
                f"Sample has {len(input_ids)} tokens, exceeding max_length={self.max_length}. "
                "Increase --max-length or use --overlength-strategy drop/truncate_left/truncate_right explicitly."
            )
        if self.overlength_strategy == "truncate_left":
            return input_ids[-self.max_length :], labels[-self.max_length :]
        if self.overlength_strategy == "truncate_right":
            return input_ids[: self.max_length], labels[: self.max_length]
        raise ValueError(f"Unsupported overlength strategy after dataset filtering: {self.overlength_strategy}")

    def _encode_text_only(self, text: str) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(text, truncation=False, padding=False, return_tensors=None)
        input_ids = encoded["input_ids"]
        labels = list(input_ids)
        input_ids, labels = self._clip(input_ids, labels)
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def _encode_messages(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        input_ids: list[int] = []
        labels: list[int] = []
        for index, message in enumerate(messages):
            prefix = self.tokenizer.apply_chat_template(messages[:index], tokenize=False, add_generation_prompt=False) if index else ""
            upto = self.tokenizer.apply_chat_template(messages[: index + 1], tokenize=False, add_generation_prompt=False)
            piece = upto[len(prefix) :]
            piece_ids = self.tokenizer(piece, add_special_tokens=False)["input_ids"]
            input_ids.extend(piece_ids)
            if message.get("role") == "assistant":
                labels.extend(piece_ids)
            else:
                labels.extend([-100] * len(piece_ids))
        input_ids, labels = self._clip(input_ids, labels)
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        if isinstance(row, str):
            return self._encode_text_only(row)
        try:
            return self._encode_messages(row)
        except Exception:
            # Fallback: if chat template fails (e.g. missing user role), encode as simple role-prefixed text.
            text = "\n".join(f"{message.get('role', 'unknown')}: {message.get('content', '')}" for message in row)
            return self._encode_text_only(text)


@dataclass
class DataCollator:
    tokenizer: Any
    max_length: int | None = None

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        pad_kwargs: dict[str, Any] = {"padding": True, "return_tensors": "pt"}
        if self.max_length is not None:
            pad_kwargs = {"padding": "max_length", "max_length": self.max_length, "return_tensors": "pt"}
        batch = self.tokenizer.pad(
            {
                "input_ids": [feature["input_ids"] for feature in features],
                "attention_mask": [feature["attention_mask"] for feature in features],
            },
            **pad_kwargs,
        )
        max_length = batch["input_ids"].shape[1]
        padding_side = getattr(self.tokenizer, "padding_side", "right")
        label_rows = []
        for feature in features:
            label = feature["labels"]
            pad_length = max_length - label.shape[0]
            if pad_length < 0:
                raise ValueError(
                    f"tokenizer.pad produced length {max_length}, shorter than label length {label.shape[0]}"
                )
            if pad_length > 0:
                pad = torch.full((pad_length,), -100, dtype=torch.long)
                if padding_side == "left":
                    label = torch.cat([pad, label])
                else:
                    label = torch.cat([label, pad])
            label_rows.append(label)
        labels = torch.stack(label_rows)
        return (batch["input_ids"], batch["attention_mask"]), labels


class RepeatingIterator:
    def __init__(self, loader: Any) -> None:
        self.loader = loader
        self.iterator = iter(loader)

    def __iter__(self) -> "RepeatingIterator":
        return self

    def __next__(self) -> Any:
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


# ---------------------------------------------------------------------------
# Qwen3.5 Text Pipeline Stages
# ---------------------------------------------------------------------------


class Qwen35TextInputStage(nn.Module):
    """Input stage: embedding + compact PP payload."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids, attention_mask = inputs
        hidden_states = self.embed_tokens(input_ids)
        seq_len = hidden_states.shape[1]
        device = hidden_states.device
        text_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(hidden_states.shape[0], -1)
        return hidden_states, attention_mask, text_position_ids


class Qwen35TextPipelineDecoderLayer(nn.Module):
    """One decoder layer stage wrapping an upstream Qwen3_5DecoderLayer."""

    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.layer = Qwen3_5DecoderLayer(config, layer_idx=layer_idx)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states, attention_mask, text_position_ids = inputs

        # Upstream uses separate text position IDs plus 3-axis M-RoPE IDs.
        position_ids = text_position_ids.unsqueeze(0).expand(3, -1, -1)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Select mask based on layer type (mirrors upstream Qwen3_5TextModel).
        if self.layer_type == "linear_attention":
            layer_mask = None if attention_mask is not None and torch.all(attention_mask == 1) else attention_mask
        else:
            layer_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=text_position_ids,
            )

        hidden_states = self.layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=layer_mask,
            position_ids=text_position_ids,
            past_key_values=None,
            use_cache=False,
        )

        return hidden_states, attention_mask, text_position_ids


class Qwen35TextOutputStage(nn.Module):
    """Output stage: final RMSNorm + LM head."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        hidden_states = inputs[0]
        hidden_states = self.norm(hidden_states)
        return self.lm_head(hidden_states)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


# ---------------------------------------------------------------------------
# Weight Loading
# ---------------------------------------------------------------------------


def load_tensors(model_dir: Path, tensor_names: list[str], device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    with index_path.open("r", encoding="utf-8") as handle:
        weight_map = json.load(handle)["weight_map"]

    by_file: dict[str, list[str]] = {}
    missing = []
    for name in tensor_names:
        filename = weight_map.get(name)
        if filename is None:
            missing.append(name)
            continue
        by_file.setdefault(filename, []).append(name)
    if missing:
        raise KeyError(f"Missing tensors in safetensors index: {missing[:10]}")

    tensors: dict[str, torch.Tensor] = {}
    for filename, names in by_file.items():
        with safe_open(model_dir / filename, framework="pt", device="cpu") as handle:
            for name in names:
                tensor = handle.get_tensor(name)
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype=dtype)
                tensors[name] = tensor.to(device=device)
    return tensors


def copy_module_weights(module: nn.Module, tensors: dict[str, torch.Tensor], mapping: dict[str, str]) -> None:
    state = module.state_dict()
    new_state = {}
    for module_name, tensor in state.items():
        ckpt_name = mapping.get(module_name)
        if ckpt_name is None:
            new_state[module_name] = tensor
        else:
            new_state[module_name] = tensors[ckpt_name]
    module.load_state_dict(new_state, strict=True)


def load_local_pipeline_weights(pipe_model: Any, model_dir: Path, dtype: torch.dtype) -> None:
    """Load HF safetensors into local PP stages using Qwen3.5 text key namespace."""
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
    requests: list[tuple[nn.Module, dict[str, str]]] = []
    for global_idx, module in zip(range(pipe_model._local_start, pipe_model._local_stop), pipe_model.forward_funcs):
        if isinstance(module, Qwen35TextInputStage):
            requests.append((module, {"embed_tokens.weight": "model.language_model.embed_tokens.weight"}))
        elif isinstance(module, Qwen35TextPipelineDecoderLayer):
            prefix = f"model.language_model.layers.{module.layer_idx}."
            mapping = {name: prefix + name.removeprefix("layer.") for name in module.state_dict()}
            requests.append((module, mapping))
        elif isinstance(module, Qwen35TextOutputStage):
            requests.append((module, {"norm.weight": "model.language_model.norm.weight", "lm_head.weight": "lm_head.weight"}))
        else:
            raise TypeError(f"Unsupported pipeline module at layer index {global_idx}: {type(module).__name__}")

    tensor_names = sorted({ckpt_name for _, mapping in requests for ckpt_name in mapping.values()})
    if tensor_names:
        tensors = load_tensors(model_dir, tensor_names, device=device, dtype=dtype)
        for module, mapping in requests:
            copy_module_weights(module, tensors, mapping)


# ---------------------------------------------------------------------------
# CLI and Main
# ---------------------------------------------------------------------------


def freeze_endpoint_vocab_tensors(pipe_model: Any) -> int:
    frozen = 0
    seen: set[int] = set()
    for module in pipe_model.modules():
        for child_name in ("embed_tokens", "lm_head"):
            child = getattr(module, child_name, None)
            if isinstance(child, nn.Module):
                for parameter in child.parameters(recurse=True):
                    if id(parameter) in seen:
                        continue
                    seen.add(id(parameter))
                    if parameter.requires_grad:
                        frozen += parameter.numel()
                    parameter.requires_grad_(False)
    return frozen


def print_trainable_diagnostics(pipe_model: Any, local_rank: int, frozen_params: int = 0) -> None:
    total = 0
    trainable = 0
    largest: list[tuple[int, str]] = []
    for name, parameter in pipe_model.named_parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
            largest.append((count, name))
    largest.sort(reverse=True)
    largest_text = ", ".join(f"{name}={count:,}" for count, name in largest[:5])
    print(
        f"rank {local_rank} params: total={total:,} trainable={trainable:,} "
        f"frozen={total - trainable:,} newly_frozen={frozen_params:,}",
        flush=True,
    )
    if largest_text:
        print(f"rank {local_rank} largest trainable: {largest_text}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3.5 text-only full-parameter SFT with DeepSpeed PP + ZeRO-1.")
    parser.add_argument("--model", default="checkpoints/Qwen3.5-9B-Base")
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--deepspeed-config", required=True, type=Path)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--overlength-strategy", choices=["error", "drop", "truncate_left", "truncate_right"], default="drop")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument(
        "--optimizer",
        choices=["sgd", "torch_adamw", "fused_adam"],
        default=os.environ.get("OPTIMIZER", "torch_adamw"),
        help="Optimizer backend. sgd is the low-memory smoke option; Adam variants are for real training/toolchains with enough optimizer-state headroom.",
    )
    parser.add_argument("--freeze-embed-lm-head", action="store_true", help="Freeze endpoint vocab tensors for low-memory optimizer smokes.")
    parser.add_argument("--disable-gradient-clipping", action="store_true", help="Disable DeepSpeed gradient clipping at runtime.")
    parser.add_argument("--diagnose-trainable-params", action="store_true", help="Print rank-local trainable parameter diagnostics.")
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-final", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-tag")
    parser.add_argument("--num-stages", type=int, default=8)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    deepspeed.init_distributed()
    torch.manual_seed(args.seed)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dtype = torch.bfloat16 if args.bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load config and extract text config
    full_config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    text_config = getattr(full_config, "text_config", full_config)
    text_config.use_cache = False
    text_config._attn_implementation = "sdpa"

    num_layers = text_config.num_hidden_layers
    from collections import Counter
    layer_counts = Counter(text_config.layer_types)

    if local_rank == 0:
        print(f"\n{'='*60}")
        print(f"Qwen3.5 text-only PP+ZeRO1 trainer")
        print(f"{'='*60}")
        print(f"text config: layers={num_layers} hidden={text_config.hidden_size} vocab={text_config.vocab_size}")
        print(f"layer_types: {dict(layer_counts)}")
        print(f"pipeline topology: input=0 decoder=1..{num_layers} output={num_layers + 1}")
        print(f"source checkpoint: {args.model}")
        print(f"source key namespace: model.language_model.*")
        print(f"dtype: {dtype}")
        print(f"{'='*60}\n")

    # Build pipeline layer specs
    from deepspeed.pipe import LayerSpec, PipelineModule

    layers = [LayerSpec(Qwen35TextInputStage, text_config)]
    for layer_idx in range(num_layers):
        layers.append(LayerSpec(Qwen35TextPipelineDecoderLayer, text_config, layer_idx))
    layers.append(LayerSpec(Qwen35TextOutputStage, text_config))

    pipe_model = PipelineModule(
        layers=layers,
        num_stages=args.num_stages,
        loss_fn=causal_lm_loss,
        partition_method="parameters",
        activation_checkpoint_interval=0,
        dynamic_shape=True,
    )
    pipe_model.to(dtype=dtype)

    # Load initial HF weights into local pipeline stages
    if local_rank == 0:
        print("Loading HF safetensors into local pipeline stages...")
    load_local_pipeline_weights(pipe_model, Path(args.model), dtype)
    if local_rank == 0:
        print("Weight loading complete.")

    frozen_params = 0
    if args.freeze_embed_lm_head:
        frozen_params = freeze_endpoint_vocab_tensors(pipe_model)
    if args.freeze_embed_lm_head or args.diagnose_trainable_params:
        print_trainable_diagnostics(pipe_model, local_rank=local_rank, frozen_params=frozen_params)

    # Dataset
    train_dataset = TextDataset(args.train_file, tokenizer, args.max_length, args.overlength_strategy)
    if local_rank == 0:
        print(
            f"Dataset: {len(train_dataset)} samples "
            f"(dropped {train_dataset.dropped_overlength} overlength from {train_dataset.total_rows} total)"
        )

    # DeepSpeed engine
    parameters = [parameter for parameter in pipe_model.parameters() if parameter.requires_grad]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=args.learning_rate, momentum=0.0, weight_decay=0.0)
    elif args.optimizer == "torch_adamw":
        optimizer = torch.optim.AdamW(
            parameters,
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
            foreach=False,
            fused=False,
        )
    elif args.optimizer == "fused_adam":
        from deepspeed.ops.adam import FusedAdam

        optimizer = FusedAdam(parameters, lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    if local_rank == 0:
        print(f"optimizer: {args.optimizer}", flush=True)
    ds_config: str | dict[str, Any] = str(args.deepspeed_config)
    if args.optimizer == "sgd" or args.disable_gradient_clipping:
        ds_config = json.loads(args.deepspeed_config.read_text())
    if isinstance(ds_config, dict) and args.optimizer == "sgd":
        ds_config.pop("optimizer", None)
        ds_config["zero_allow_untested_optimizer"] = True
        if local_rank == 0:
            print("SGD smoke mode: enabling DeepSpeed zero_allow_untested_optimizer and using client optimizer", flush=True)
    if isinstance(ds_config, dict) and args.disable_gradient_clipping:
        ds_config["gradient_clipping"] = 0.0
        if local_rank == 0:
            print("DeepSpeed gradient clipping disabled at runtime", flush=True)

    engine, _, training_loader, _ = deepspeed.initialize(
        model=pipe_model,
        optimizer=optimizer,
        training_data=train_dataset,
        collate_fn=DataCollator(tokenizer=tokenizer, max_length=args.max_length),
        config=ds_config,
    )
    iterator: Iterator[Any] = RepeatingIterator(training_loader)

    # Resume
    if args.resume_from:
        tag = args.resume_tag
        load_dir = str(args.resume_from)
        _, client_state = engine.load_checkpoint(load_dir, tag=tag, load_module_strict=True, load_optimizer_states=True, load_lr_scheduler_states=True)
        if local_rank == 0:
            print(f"Resumed from {load_dir} tag={tag} client_state_keys={list((client_state or {}).keys())}")

    # Training loop
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if local_rank == 0:
        print(f"Starting training: max_steps={args.max_steps}")

    start_time = time.time()
    for step in range(1, args.max_steps + 1):
        loss = engine.train_batch(iterator)
        if local_rank == 0 and step % max(1, args.max_steps // 20) == 0:
            elapsed = time.time() - start_time
            print(f"step {step}/{args.max_steps} loss={float(loss):.4f} elapsed={elapsed:.1f}s", flush=True)

        if args.save_steps and step % args.save_steps == 0:
            tag = f"step{engine.global_steps}"
            engine.save_checkpoint(str(args.output_dir), tag=tag, client_state={"script_step": step})
            if local_rank == 0:
                print(f"saved checkpoint: {args.output_dir} tag={tag}", flush=True)

    if args.save_final:
        tag = f"step{engine.global_steps}_final"
        engine.save_checkpoint(str(args.output_dir), tag=tag, client_state={"script_step": args.max_steps, "final": True})
        if local_rank == 0:
            print(f"saved final checkpoint: {args.output_dir} tag={tag}", flush=True)

    if local_rank == 0:
        total_time = time.time() - start_time
        print(f"\nTraining complete: {args.max_steps} steps in {total_time:.1f}s ({total_time / args.max_steps:.2f}s/step)")


if __name__ == "__main__":
    main()
