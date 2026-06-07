#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from training.long_context_qwen35 import (
    inspect_qwen35_long_context_environment,
    log_cuda_memory,
    patch_model_forward_for_context_parallel_inputs,
    patch_qwen35_full_attention_for_context_parallel,
    patch_qwen35_linear_attention_for_streaming,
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
        try:
            text = self.tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=False)
        except Exception:
            text = self._messages_to_fallback_text(row)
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
        if self.overlength_strategy == "drop":
            # Drop filtering happens before rows are stored. If a later fallback rendering
            # differs in length, keep the already-selected row usable by truncating it.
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

    @staticmethod
    def _messages_to_fallback_text(messages: list[dict[str, str]]) -> str:
        return "\n".join(f"{message.get('role', 'unknown')}: {message.get('content', '')}" for message in messages)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        if isinstance(row, str):
            return self._encode_text_only(row)
        try:
            return self._encode_messages(row)
        except Exception:
            # Some Qwen3.5 chat-template paths reject malformed or assistant-only prefixes.
            # Fall back to a simple role-prefixed text smoke sample instead of failing the run.
            return self._encode_text_only(self._messages_to_fallback_text(row))


@dataclass
class DataCollator:
    tokenizer: Any
    pad_to_multiple_of: int | None = None

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            {
                "input_ids": [feature["input_ids"] for feature in features],
                "attention_mask": [feature["attention_mask"] for feature in features],
            },
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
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
        batch["labels"] = torch.stack(label_rows)
        return batch


def _get_causal_lm_parts(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Return the base transformer and LM head from a causal-LM model, including simple wrappers."""
    for candidate in (model, getattr(model, "module", None)):
        if candidate is None:
            continue
        if hasattr(candidate, "model") and hasattr(candidate, "lm_head"):
            return candidate.model, candidate.lm_head
    raise AttributeError("Expected a causal LM with .model and .lm_head for chunked loss")


def _last_hidden_state(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)) and outputs:
        return outputs[0]
    raise TypeError(f"Could not extract last_hidden_state from {type(outputs).__name__}")


def chunked_causal_lm_loss(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int,
    checkpoint_chunks: bool = False,
) -> torch.Tensor:
    if chunk_tokens <= 0:
        raise ValueError(f"loss chunk size must be positive, got {chunk_tokens}")
    if hidden_states.shape[1] < 2:
        return hidden_states.sum() * 0.0

    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_count = shift_labels.ne(-100).sum()
    if valid_count.item() == 0:
        return hidden_states.sum() * 0.0

    def chunk_loss(chunk_hidden: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
        logits = lm_head(chunk_hidden).float()
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            chunk_labels.reshape(-1).to(logits.device),
            ignore_index=-100,
            reduction="sum",
        )

    loss_sum = hidden_states.new_zeros(())
    for start in range(0, shift_hidden.shape[1], chunk_tokens):
        end = min(start + chunk_tokens, shift_hidden.shape[1])
        chunk_hidden = shift_hidden[:, start:end, :]
        chunk_labels = shift_labels[:, start:end]
        if checkpoint_chunks and torch.is_grad_enabled():
            loss_sum = loss_sum + checkpoint(
                chunk_loss,
                chunk_hidden,
                chunk_labels,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            loss_sum = loss_sum + chunk_loss(chunk_hidden, chunk_labels)
    return loss_sum / valid_count.to(loss_sum.device).clamp_min(1)


def patch_chunked_loss_forward(model: torch.nn.Module, chunk_tokens: int, checkpoint_chunks: bool = False) -> None:
    """Patch a causal LM instance so its labels path uses chunked LM-head CE.

    The patch is applied before FSDP wrapping, so Trainer still calls the model's top-level
    forward and FSDP2 forward hooks can unshard parameters normally. Only the labels path is
    changed; calls without labels delegate to the original forward.
    """
    # Validate the expected shape up front, but resolve modules again inside the
    # patched forward. That keeps the closure robust if FSDP/Accelerate mutates
    # child module attributes during wrapping.
    _get_causal_lm_parts(model)
    original_forward = model.forward

    def chunked_forward(
        self: torch.nn.Module,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if labels is None:
            return original_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                **kwargs,
            )
        kwargs.pop("num_items_in_batch", None)
        base_model, lm_head = _get_causal_lm_parts(self)
        outputs = base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=False if use_cache is None else use_cache,
            **kwargs,
        )
        hidden_states = _last_hidden_state(outputs)
        loss = chunked_causal_lm_loss(lm_head, hidden_states, labels, chunk_tokens, checkpoint_chunks)
        return {"loss": loss}

    model.forward = MethodType(chunked_forward, model)
    # Ensure Trainer does not try to pass num_items_in_batch into the patched forward.
    setattr(model, "accepts_loss_kwargs", False)


RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV = "CANDLE_RUN_SFT_FULL_QWEN35_SP_SMOKE"
REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV = "CANDLE_REQUIRE_SFT_FULL_QWEN35_SP_SMOKE"
RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV = "CANDLE_RUN_SFT_FULL_QWEN35_SP_BATCH_STEP"
REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV = "CANDLE_REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP"
QWEN35_SP_HYBRID_MODE = "qwen35_sp_hybrid"
QWEN35_SP_SMOKE_DEFAULT_SEED = 123456
QWEN35_SP_SMOKE_DEFAULT_LEARNING_RATE = 1e-2
QWEN35_SP_BATCH_STEP_DEFAULT_SEED = 123456
QWEN35_SP_BATCH_STEP_DEFAULT_LEARNING_RATE = 1e-2
QWEN35_SP_BATCH_STEP_DEFAULT_PAD_MULTIPLE = 128
QWEN35_SP_BATCH_STEP_DEFAULT_LOSS_CHUNK_TOKENS = 128
QWEN35_SP_BATCH_STEP_DEFAULT_CAUSAL_EXECUTOR = "auto"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Full-parameter causal LM SFT trainer.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--eval-file", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--overlength-strategy",
        choices=["error", "drop", "truncate_left", "truncate_right"],
        default="error",
    )
    parser.add_argument("--fsdp", default=None)
    parser.add_argument("--fsdp-config", default=None)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-final-save", action="store_true")
    parser.add_argument("--report-to", default="none", help="Trainer reporting backend, or 'none' to disable reporting.")
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--loss-impl", choices=["hf", "chunked"], default="hf", help="Loss implementation to use for causal LM training.")
    parser.add_argument("--loss-chunk-tokens", type=int, default=128, help="Sequence-token chunk size for --loss-impl chunked.")
    parser.add_argument("--loss-checkpoint-chunks", action="store_true", help="Checkpoint each chunked-loss LM-head/CE block and recompute it in backward.")
    parser.add_argument("--attn-implementation", default="sdpa", help="Attention implementation passed to from_pretrained.")
    parser.add_argument("--inspect-model", action="store_true", help="Print Qwen3.5 long-context model/environment information.")
    parser.add_argument("--print-layer-types", action="store_true", help="Print per-layer Qwen3.5 layer type and attention module.")
    parser.add_argument("--print-kernel-env", action="store_true", help="Print availability of long-context kernel dependencies.")
    parser.add_argument("--profile-memory", action="store_true", help="Print coarse per-rank CUDA memory milestones.")
    parser.add_argument("--profile-steps", type=int, default=0, help="Reserved for short profiler runs; currently informational.")
    parser.add_argument(
        "--long-context-mode",
        choices=["none", "full_attn_cp", "linear_stream", "hybrid_cp_stream", QWEN35_SP_HYBRID_MODE],
        default="none",
        help="Default-off long-context training mode. qwen35_sp_hybrid is a gated tiny sequence-parallel smoke seam only in this slice.",
    )
    parser.add_argument("--context-parallel-size", type=int, default=1, help="Context-parallel group size for --long-context-mode full_attn_cp/hybrid_cp_stream.")
    parser.add_argument("--context-parallel-backend", choices=["local_ulysses"], default="local_ulysses", help="Context-parallel backend for full-attention layers.")
    parser.add_argument("--context-parallel-debug", action="store_true", help="Print context-parallel debug information.")
    parser.add_argument("--context-parallel-validate-numerics", action="store_true", help="Run extra CP numeric validation when implemented.")
    parser.add_argument("--linear-attention-stream-segment-tokens", type=int, default=8192, help="Segment length for streaming Qwen3.5 linear_attention/FLA delta-rule. Must be a multiple of 64.")
    parser.add_argument("--linear-attention-stream-debug", action="store_true", help="Print one streaming linear-attention shape line per patched layer.")
    parser.add_argument("--qwen35-sp-size", type=int, default=2, help="Qwen3.5 sequence-parallel size for qwen35_sp_hybrid. Smoke/NCCL remain two-rank; Gloo real-batch step can use the stack causal executor for N-rank correctness.")
    parser.add_argument("--qwen35-sp-backend", choices=["gloo", "nccl"], default="gloo", help="Backend for qwen35_sp_hybrid smoke or real-batch step.")
    parser.add_argument("--qwen35-sp-smoke", action="store_true", help="Run the gated tiny Qwen3.5 sequence-parallel optimizer-step smoke and exit before model/dataset loading.")
    parser.add_argument("--qwen35-sp-smoke-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--qwen35-sp-smoke-seed", type=int, default=QWEN35_SP_SMOKE_DEFAULT_SEED)
    parser.add_argument("--qwen35-sp-smoke-learning-rate", type=float, default=QWEN35_SP_SMOKE_DEFAULT_LEARNING_RATE)
    parser.add_argument("--qwen35-sp-smoke-tmp-dir", type=Path, default=None)
    parser.add_argument("--qwen35-sp-sft-batch-step", action="store_true", help="Run a gated real SFT-batch two-rank Qwen3.5 sequence-parallel optimizer step and exit before Trainer construction.")
    parser.add_argument("--qwen35-sp-sft-batch-step-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--qwen35-sp-sft-batch-step-tmp-dir", type=Path, default=None)
    parser.add_argument("--qwen35-sp-sft-batch-size", type=int, default=1)
    parser.add_argument("--qwen35-sp-pad-to-multiple-of", type=int, default=QWEN35_SP_BATCH_STEP_DEFAULT_PAD_MULTIPLE)
    parser.add_argument("--qwen35-sp-loss-chunk-tokens", type=int, default=QWEN35_SP_BATCH_STEP_DEFAULT_LOSS_CHUNK_TOKENS)
    parser.add_argument("--qwen35-sp-causal-executor", choices=["auto", "per_layer", "stack"], default=QWEN35_SP_BATCH_STEP_DEFAULT_CAUSAL_EXECUTOR)
    parser.add_argument("--qwen35-sp-sft-batch-step-seed", type=int, default=QWEN35_SP_BATCH_STEP_DEFAULT_SEED)
    parser.add_argument("--qwen35-sp-sft-batch-step-learning-rate", type=float, default=QWEN35_SP_BATCH_STEP_DEFAULT_LEARNING_RATE)
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def fail(message: str) -> None:
        if parser is not None:
            parser.error(message)
        raise ValueError(message)

    if args.loss_impl == "chunked" and args.loss_chunk_tokens <= 0:
        fail(f"--loss-chunk-tokens must be positive, got {args.loss_chunk_tokens}")
    if args.long_context_mode in {"linear_stream", "hybrid_cp_stream"}:
        if args.linear_attention_stream_segment_tokens <= 0:
            fail("--linear-attention-stream-segment-tokens must be positive")
        if args.linear_attention_stream_segment_tokens % 64 != 0:
            fail("--linear-attention-stream-segment-tokens must be a multiple of 64")
    if args.context_parallel_size < 1:
        fail("--context-parallel-size must be positive")
    if args.context_parallel_size != 1 and args.long_context_mode not in {"full_attn_cp", "hybrid_cp_stream"}:
        fail("--context-parallel-size requires --long-context-mode full_attn_cp or hybrid_cp_stream")
    if args.qwen35_sp_smoke_timeout_seconds <= 0:
        fail("--qwen35-sp-smoke-timeout-seconds must be positive")
    if args.qwen35_sp_smoke_learning_rate <= 0:
        fail("--qwen35-sp-smoke-learning-rate must be positive")
    if args.qwen35_sp_sft_batch_step_timeout_seconds <= 0:
        fail("--qwen35-sp-sft-batch-step-timeout-seconds must be positive")
    if args.qwen35_sp_sft_batch_step_learning_rate <= 0:
        fail("--qwen35-sp-sft-batch-step-learning-rate must be positive")
    if args.qwen35_sp_sft_batch_size <= 0:
        fail("--qwen35-sp-sft-batch-size must be positive")
    if args.qwen35_sp_pad_to_multiple_of <= 0:
        fail("--qwen35-sp-pad-to-multiple-of must be positive")
    if args.qwen35_sp_loss_chunk_tokens <= 0:
        fail("--qwen35-sp-loss-chunk-tokens must be positive")

    if args.long_context_mode == QWEN35_SP_HYBRID_MODE:
        selected_sp_submodes = int(bool(args.qwen35_sp_smoke)) + int(bool(args.qwen35_sp_sft_batch_step))
        if selected_sp_submodes != 1:
            fail(
                "--long-context-mode qwen35_sp_hybrid requires exactly one of "
                "--qwen35-sp-smoke or --qwen35-sp-sft-batch-step"
            )
        if args.qwen35_sp_size != 2 and (args.qwen35_sp_smoke or args.qwen35_sp_backend == "nccl"):
            fail(f"--qwen35-sp-size supports exactly 2 for qwen35_sp_hybrid smoke/NCCL paths, got {args.qwen35_sp_size}")
        if args.context_parallel_size != 1:
            fail("--long-context-mode qwen35_sp_hybrid cannot be combined with --context-parallel-size other than 1")
        if args.fsdp is not None:
            fail("--long-context-mode qwen35_sp_hybrid does not support --fsdp in this slice")
        if args.fsdp_config is not None:
            fail("--long-context-mode qwen35_sp_hybrid does not support --fsdp-config in this slice")
        if args.deepspeed is not None:
            fail("--long-context-mode qwen35_sp_hybrid does not support --deepspeed in this slice")
        if args.qwen35_sp_sft_batch_step:
            if args.qwen35_sp_backend == "nccl" and args.qwen35_sp_size != 2:
                fail("--qwen35-sp-backend nccl remains limited to --qwen35-sp-size 2 for this real-batch step")
            if args.qwen35_sp_backend == "nccl" and args.qwen35_sp_causal_executor == "stack":
                fail("--qwen35-sp-causal-executor stack is a tag-aware Gloo correctness path and is not NCCL-ready")
            if args.qwen35_sp_size != 2 and args.qwen35_sp_causal_executor == "per_layer":
                fail("--qwen35-sp-causal-executor per_layer is limited to --qwen35-sp-size 2; use auto or stack for N-rank Gloo correctness")
            if args.qwen35_sp_size != 2 and args.qwen35_sp_backend != "gloo":
                fail("N-rank real-batch Qwen3.5 SP SFT step is currently a Gloo correctness path only")
            if args.qwen35_sp_sft_batch_size != 1:
                fail("--qwen35-sp-sft-batch-size supports exactly 1 for this first real-batch step")
            required_pad_multiple = args.qwen35_sp_size * 64
            if args.qwen35_sp_pad_to_multiple_of % required_pad_multiple != 0:
                fail(
                    f"--qwen35-sp-pad-to-multiple-of must be a multiple of {required_pad_multiple} "
                    f"for {args.qwen35_sp_size} 64-aligned sequence shards"
                )
    else:
        if args.qwen35_sp_smoke:
            fail("--qwen35-sp-smoke requires --long-context-mode qwen35_sp_hybrid")
        if args.qwen35_sp_sft_batch_step:
            fail("--qwen35-sp-sft-batch-step requires --long-context-mode qwen35_sp_hybrid")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def run_qwen35_sp_smoke(
    *,
    backend: str,
    tmp_dir: Path | None,
    timeout_seconds: float,
    seed: int,
    learning_rate: float,
) -> dict[str, Any]:
    if backend == "gloo":
        from training import qwen35_sp_optimizer_step_smoke as smoke

        return smoke.run_smoke(
            tmp_dir=tmp_dir,
            timeout_seconds=timeout_seconds,
            seed=seed,
            learning_rate=learning_rate,
        )
    if backend == "nccl":
        from training import qwen35_nccl_optimizer_step_smoke as smoke

        return smoke.run_smoke(
            tmp_dir=tmp_dir,
            timeout_seconds=timeout_seconds,
            seed=seed,
            learning_rate=learning_rate,
        )
    raise ValueError(f"unsupported Qwen3.5 SP smoke backend: {backend}")


def maybe_run_qwen35_sp_smoke(args: argparse.Namespace) -> bool:
    if args.long_context_mode != QWEN35_SP_HYBRID_MODE or not args.qwen35_sp_smoke:
        return False

    run_requested = os.environ.get(RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV) == "1"
    require_requested = os.environ.get(REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV) == "1"
    if not run_requested and not require_requested:
        raise RuntimeError(
            f"set {RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV}=1 to run the gated Qwen3.5 SP SFT smoke "
            f"or {REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV}=1 to require it"
        )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and local_rank != 0:
        return True

    summary = run_qwen35_sp_smoke(
        backend=args.qwen35_sp_backend,
        tmp_dir=args.qwen35_sp_smoke_tmp_dir,
        timeout_seconds=args.qwen35_sp_smoke_timeout_seconds,
        seed=args.qwen35_sp_smoke_seed,
        learning_rate=args.qwen35_sp_smoke_learning_rate,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return True


def run_qwen35_sp_sft_batch_step(args: argparse.Namespace) -> dict[str, Any]:
    from training.qwen35_sp_sft_batch_step import Qwen35SpSftBatchStepConfig, run_qwen35_sp_sft_batch_step

    config = Qwen35SpSftBatchStepConfig(
        model=args.model,
        train_file=args.train_file,
        output_dir=args.output_dir,
        max_length=args.max_length,
        overlength_strategy=args.overlength_strategy,
        backend=args.qwen35_sp_backend,
        timeout_seconds=args.qwen35_sp_sft_batch_step_timeout_seconds,
        seed=args.qwen35_sp_sft_batch_step_seed,
        learning_rate=args.qwen35_sp_sft_batch_step_learning_rate,
        batch_size=args.qwen35_sp_sft_batch_size,
        pad_to_multiple_of=args.qwen35_sp_pad_to_multiple_of,
        sequence_parallel_size=args.qwen35_sp_size,
        loss_chunk_tokens=args.qwen35_sp_loss_chunk_tokens,
        bf16=args.bf16,
        attn_implementation=args.attn_implementation,
        causal_executor=args.qwen35_sp_causal_executor,
        tmp_dir=args.qwen35_sp_sft_batch_step_tmp_dir,
    )
    return run_qwen35_sp_sft_batch_step(config)


def maybe_run_qwen35_sp_sft_batch_step(args: argparse.Namespace) -> bool:
    if args.long_context_mode != QWEN35_SP_HYBRID_MODE or not args.qwen35_sp_sft_batch_step:
        return False

    run_requested = os.environ.get(RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV) == "1"
    require_requested = os.environ.get(REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV) == "1"
    if not run_requested and not require_requested:
        raise RuntimeError(
            f"set {RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV}=1 to run the gated Qwen3.5 SP real SFT-batch step "
            f"or {REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV}=1 to require it"
        )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and local_rank != 0:
        return True

    summary = run_qwen35_sp_sft_batch_step(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return True


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if maybe_run_qwen35_sp_smoke(args):
        return 0
    if maybe_run_qwen35_sp_sft_batch_step(args):
        return 0

    fsdp_activation_checkpointing = False
    if args.fsdp_config is not None:
        with open(args.fsdp_config, "r", encoding="utf-8") as handle:
            fsdp_activation_checkpointing = bool(json.load(handle).get("activation_checkpointing", False))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    model.config.use_cache = False
    if args.bf16:
        model = model.to(torch.bfloat16)
    if args.profile_memory:
        log_cuda_memory("after model load")
    if args.loss_impl == "chunked":
        patch_chunked_loss_forward(model, args.loss_chunk_tokens, args.loss_checkpoint_chunks)

    context_parallel_state = None
    if args.long_context_mode in {"linear_stream", "hybrid_cp_stream"}:
        patch_qwen35_linear_attention_for_streaming(
            model,
            segment_tokens=args.linear_attention_stream_segment_tokens,
            debug=args.linear_attention_stream_debug,
        )

    if args.long_context_mode in {"full_attn_cp", "hybrid_cp_stream"}:
        context_parallel_state = patch_qwen35_full_attention_for_context_parallel(
            model,
            cp_size=args.context_parallel_size,
            backend=args.context_parallel_backend,
            debug=args.context_parallel_debug,
            validate_numerics=args.context_parallel_validate_numerics,
        )
        patch_model_forward_for_context_parallel_inputs(model, context_parallel_state)
    if args.profile_memory:
        log_cuda_memory("after loss/long-context patching")

    use_training_gradient_checkpointing = not fsdp_activation_checkpointing
    if use_training_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.inspect_model or args.print_layer_types or args.print_kernel_env:
        inspect_qwen35_long_context_environment(
            model,
            print_layer_types=args.print_layer_types,
            print_kernel_env=args.print_kernel_env,
            fsdp_activation_checkpointing=fsdp_activation_checkpointing,
            training_gradient_checkpointing=use_training_gradient_checkpointing,
        )

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {100 * trainable / total:.4f}")

    train_dataset = TextDataset(args.train_file, tokenizer, args.max_length, args.overlength_strategy)
    eval_dataset = None if args.no_eval or args.eval_file is None else TextDataset(args.eval_file, tokenizer, args.max_length, args.overlength_strategy)
    print(
        f"train rows: kept={len(train_dataset)} total={train_dataset.total_rows} "
        f"dropped_overlength={train_dataset.dropped_overlength} max_length={args.max_length} "
        f"overlength_strategy={args.overlength_strategy}"
    )
    if eval_dataset is not None:
        print(
            f"eval rows: kept={len(eval_dataset)} total={eval_dataset.total_rows} "
            f"dropped_overlength={eval_dataset.dropped_overlength} max_length={args.max_length} "
            f"overlength_strategy={args.overlength_strategy}"
        )
    if args.profile_memory:
        log_cuda_memory("after dataset creation")

    report_to = [] if args.report_to.lower() in {"none", "no", "false", "0"} else [args.report_to]

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_strategy="no" if eval_dataset is None else "steps",
        eval_steps=args.eval_steps,
        save_strategy="no" if args.no_save else "steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=args.bf16,
        fp16=not args.bf16,
        gradient_checkpointing=use_training_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_training_gradient_checkpointing else None,
        ddp_find_unused_parameters=False,
        report_to=report_to,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        fsdp=args.fsdp,
        fsdp_config=args.fsdp_config,
        deepspeed=args.deepspeed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(tokenizer),
    )
    if args.profile_memory:
        log_cuda_memory("after trainer creation")
    if args.max_steps == 0:
        if args.profile_memory:
            log_cuda_memory("before max_steps=0 exit")
        return 0
    trainer.train()
    if args.profile_memory:
        log_cuda_memory("after trainer.train")
    if not args.no_final_save:
        trainer.save_model(str(args.output_dir / "final"))
        tokenizer.save_pretrained(str(args.output_dir / "final"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
