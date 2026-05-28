#!/usr/bin/env python3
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
from deepspeed.ops.adam import FusedAdam
from safetensors import safe_open
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    create_causal_mask,
)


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
        return self._encode_messages(row)


@dataclass
class DataCollator:
    tokenizer: Any

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        batch = self.tokenizer.pad(
            {
                "input_ids": [feature["input_ids"] for feature in features],
                "attention_mask": [feature["attention_mask"] for feature in features],
            },
            padding=True,
            return_tensors="pt",
        )
        max_length = batch["input_ids"].shape[1]
        label_rows = []
        for feature in features:
            label = feature["labels"]
            pad_length = max_length - label.shape[0]
            if pad_length > 0:
                label = torch.cat([label, torch.full((pad_length,), -100, dtype=torch.long)])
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


class Qwen2InputStage(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids, attention_mask = inputs
        hidden_states = self.embed_tokens(input_ids)
        cache_position = torch.arange(0, hidden_states.shape[1], device=hidden_states.device)
        position_ids = cache_position.unsqueeze(0)
        return hidden_states, attention_mask, position_ids


class Qwen2PipelineDecoderLayer(nn.Module):
    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer = Qwen2DecoderLayer(config, layer_idx=layer_idx)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states, attention_mask, position_ids = inputs
        cache_position = position_ids[0]
        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=hidden_states,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        return hidden_states, attention_mask, position_ids


class Qwen2OutputStage(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        hidden_states = inputs[0]
        hidden_states = self.norm(hidden_states)
        return self.lm_head(hidden_states)


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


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
        raise KeyError(f"Missing tensors in safetensors index: {missing[:5]}")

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
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
    requests: list[tuple[nn.Module, dict[str, str]]] = []
    for global_idx, module in zip(range(pipe_model._local_start, pipe_model._local_stop), pipe_model.forward_funcs):
        if isinstance(module, Qwen2InputStage):
            requests.append((module, {"embed_tokens.weight": "model.embed_tokens.weight"}))
        elif isinstance(module, Qwen2PipelineDecoderLayer):
            prefix = f"model.layers.{module.layer_idx}."
            mapping = {name: prefix + name.removeprefix("layer.") for name in module.state_dict()}
            requests.append((module, mapping))
        elif isinstance(module, Qwen2OutputStage):
            requests.append((module, {"norm.weight": "model.norm.weight", "lm_head.weight": "lm_head.weight"}))
        else:
            raise TypeError(f"Unsupported pipeline module at layer index {global_idx}: {type(module).__name__}")

    tensor_names = sorted({ckpt_name for _, mapping in requests for ckpt_name in mapping.values()})
    if tensor_names:
        tensors = load_tensors(model_dir, tensor_names, device=device, dtype=dtype)
        for module, mapping in requests:
            copy_module_weights(module, tensors, mapping)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen2 full-parameter SFT speed probe with DeepSpeed PP + ZeRO-1.")
    parser.add_argument("--model", default="checkpoints/Qwen2.5-Coder-7B")
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--deepspeed-config", required=True, type=Path)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--overlength-strategy", choices=["error", "drop", "truncate_left", "truncate_right"], default="drop")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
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

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, attn_implementation="sdpa")
    config.use_cache = False
    config._attn_implementation = "sdpa"

    from deepspeed.pipe import LayerSpec, PipelineModule

    layers: list[Any] = [LayerSpec(Qwen2InputStage, config)]
    layers.extend(LayerSpec(Qwen2PipelineDecoderLayer, config, layer_idx) for layer_idx in range(config.num_hidden_layers))
    layers.append(LayerSpec(Qwen2OutputStage, config))

    pipe_model = PipelineModule(
        layers=layers,
        num_stages=args.num_stages,
        loss_fn=causal_lm_loss,
        partition_method="parameters",
        activation_checkpoint_interval=0,
        dynamic_shape=True,
    )
    pipe_model.to(dtype=dtype)
    load_local_pipeline_weights(pipe_model, Path(args.model), dtype=dtype)

    parameters = [parameter for parameter in pipe_model.parameters() if parameter.requires_grad]
    optimizer = FusedAdam(parameters, lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    train_dataset = TextDataset(args.train_file, tokenizer, args.max_length, args.overlength_strategy)
    engine, _, training_loader, _ = deepspeed.initialize(
        model=pipe_model,
        optimizer=optimizer,
        training_data=train_dataset,
        collate_fn=DataCollator(tokenizer),
        config=str(args.deepspeed_config),
    )
    iterator: Iterator[Any] = RepeatingIterator(training_loader)

    if args.resume_from is not None:
        load_path, client_state = engine.load_checkpoint(
            str(args.resume_from),
            tag=args.resume_tag,
            load_module_strict=True,
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
        )
        if load_path is None:
            raise RuntimeError(f"Failed to load checkpoint from {args.resume_from}")
        if engine.global_rank == 0:
            resume_summary = {
                key: client_state[key]
                for key in ("script_step", "global_samples", "ds_version")
                if isinstance(client_state, dict) and key in client_state
            }
            print(f"resumed checkpoint: path={load_path} client_state={resume_summary}")

    if engine.global_rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        trainable = sum(parameter.numel() for parameter in pipe_model.parameters() if parameter.requires_grad)
        print(
            f"train rows: kept={len(train_dataset)} total={train_dataset.total_rows} "
            f"dropped_overlength={train_dataset.dropped_overlength} max_length={args.max_length} "
            f"overlength_strategy={args.overlength_strategy}"
        )
        print(f"local trainable params rank0: {trainable:,}")
        print(f"pipeline stages: {args.num_stages}, max_steps: {args.max_steps}, dtype: {dtype}")

    torch.distributed.barrier()
    start = time.perf_counter()
    for step in range(1, args.max_steps + 1):
        step_start = time.perf_counter()
        loss = engine.train_batch(iterator)
        elapsed = time.perf_counter() - step_start
        if engine.global_rank == 0:
            print(f"step={step} loss={float(loss):.4f} step_time={elapsed:.2f}s", flush=True)
        if args.save_steps > 0 and step % args.save_steps == 0:
            tag = f"step{engine.global_steps}"
            engine.save_checkpoint(str(args.output_dir), tag=tag, client_state={"script_step": step})
            if engine.global_rank == 0:
                print(f"saved checkpoint: {args.output_dir} tag={tag}", flush=True)
    if args.save_final:
        tag = f"step{engine.global_steps}_final"
        engine.save_checkpoint(str(args.output_dir), tag=tag, client_state={"script_step": args.max_steps, "final": True})
        if engine.global_rank == 0:
            print(f"saved final checkpoint: {args.output_dir} tag={tag}", flush=True)
    torch.cuda.synchronize()
    total = time.perf_counter() - start
    if engine.global_rank == 0:
        print(f"train_runtime: {total:.1f}s")
        print(f"train_steps_per_second: {args.max_steps / total:.4f}")
        print(f"step time: ~{total / args.max_steps:.1f}s")


if __name__ == "__main__":
    main()
