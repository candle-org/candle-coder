from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from training import long_context_qwen35 as long_context
from training import qwen35_nccl_smoke_utils as smoke_utils
from training.qwen35_sequence_parallel import (
    Qwen35BackwardHandoff,
    Qwen35LayerPlanEntry,
    ensure_qwen35_linear_shard_alignment,
    full_position_embeddings_for_local_qwen35_run,
    pack_qwen35_linear_boundary_state,
    qwen35_causal_attention_mask,
    qwen35_linear_boundary_numel,
    qwen35_position_embeddings,
    run_qwen35_decoder_layer_segment,
    run_qwen35_full_decoder_layer_local_output,
    run_qwen35_layer_plan_staged_backward,
    unpack_qwen35_linear_boundary_state,
)
from training.sequence_parallel_primitives import collective_recurrent_state_handoff, sequence_shard_for_rank

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]


WORLD_SIZE = 2
BATCH = 2
SEQ_LEN = 128
SHARD_LEN = SEQ_LEN // WORLD_SIZE
HIDDEN = 32
VOCAB_SIZE = 64
LINEAR0_LAYER_IDX = 0
FULL_LAYER_IDX = 1
LINEAR1_LAYER_IDX = 2
DEFAULT_SEED = 123456
DEFAULT_RTOL = 1e-4
DEFAULT_ATOL = 1e-5
DEFAULT_OUTPUT_RTOL = 1e-4
DEFAULT_OUTPUT_ATOL = 1e-3
DEFAULT_HIDDEN_GRAD_RTOL = 2e-4
DEFAULT_HIDDEN_GRAD_ATOL = 1e-4
DEFAULT_BOUNDARY_RTOL = 1e-4
DEFAULT_BOUNDARY_ATOL = 1e-5
DEFAULT_BOUNDARY_GRAD_RTOL = 2e-4
DEFAULT_BOUNDARY_GRAD_ATOL = 1e-4
DEFAULT_PARAM_GRAD_RTOL = 2e-4
DEFAULT_PARAM_GRAD_ATOL = 1e-4
DEFAULT_LOSS_RTOL = 1e-5
DEFAULT_LOSS_ATOL = 1e-5
HANDOFF0_ID = 0
HANDOFF1_ID = 1


def import_qwen35_modules() -> tuple[Any, Any]:
    """Import installed Hugging Face Qwen3.5 modeling/configuration modules."""

    return smoke_utils.import_qwen35_modules(
        "Transformers Qwen3.5 modules are required for this NCCL L-F-L smoke runner"
    )


def check_runtime_requirements() -> None:
    """Validate this smoke runner's intentionally narrow CUDA/NCCL target."""

    import_qwen35_modules()
    if differentiable_all_gather is None or long_context.differentiable_all_gather is None:
        raise RuntimeError("torch.distributed.nn.functional.all_gather is required for differentiable K/V gather")
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_nccl_available():
        raise RuntimeError("NCCL backend is unavailable")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() < WORLD_SIZE:
        raise RuntimeError(f"at least {WORLD_SIZE} CUDA devices are required, got {torch.cuda.device_count()}")
    if SEQ_LEN % WORLD_SIZE != 0:
        raise RuntimeError(f"SEQ_LEN={SEQ_LEN} must be evenly divisible by WORLD_SIZE={WORLD_SIZE}")
    if SHARD_LEN % 64 != 0:
        raise RuntimeError(f"linear-attention local shard length must be 64-aligned, got {SHARD_LEN}")


def seed_module(module: torch.nn.Module, *, seed: int = DEFAULT_SEED) -> None:
    """Deterministically seed tiny smoke modules from a CPU generator."""

    smoke_utils.seed_module(module, seed=seed)


def build_tiny_qwen35_lfl_text_model(*, device: torch.device) -> torch.nn.Module:
    """Build a tiny linear-attention -> full-attention -> linear-attention Qwen3.5 text model."""

    qwen35, qwen35_config = import_qwen35_modules()
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = qwen35.Qwen3_5TextModel(config).to(device=device, dtype=torch.float32)
    if not hasattr(model.layers[LINEAR0_LAYER_IDX], "linear_attn"):
        raise RuntimeError("NCCL L-F-L smoke expected layer 0 to be linear_attention")
    if not hasattr(model.layers[FULL_LAYER_IDX], "self_attn"):
        raise RuntimeError("NCCL L-F-L smoke expected layer 1 to be full_attention")
    if not hasattr(model.layers[LINEAR1_LAYER_IDX], "linear_attn"):
        raise RuntimeError("NCCL L-F-L smoke expected layer 2 to be linear_attention")
    model.eval()
    return model

def _assert_cuda_linear_attention_backend(layer: torch.nn.Module, qwen35: Any) -> None:
    """Fail fast unless the layer is using the CUDA/FLA Qwen3.5 linear-attention path."""

    smoke_utils.assert_cuda_linear_attention_backend(layer, qwen35)


def _assert_full_attention_local_output_backend() -> None:
    smoke_utils.assert_full_attention_local_output_backend(
        differentiable_all_gather=differentiable_all_gather,
        missing_wrapper_message="Qwen35LocalOutputContextParallelAttention is required for the L-F-L NCCL smoke",
    )


def _hidden_states(*, device: torch.device, requires_grad: bool) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(240604)
    hidden = (torch.rand((BATCH, SEQ_LEN, HIDDEN), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.to(device=device).detach().requires_grad_(requires_grad)


def _position_embeddings(model: torch.nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return qwen35_position_embeddings(model, hidden_states)


def _full_position_embeddings_for_local_run(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return full_position_embeddings_for_local_qwen35_run(
        model,
        batch_size=BATCH,
        seq_len=SEQ_LEN,
        hidden_size=HIDDEN,
        dtype=dtype,
        device=device,
    )


def _attention_mask(*, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return qwen35_causal_attention_mask(seq_len=SEQ_LEN, dtype=dtype, device=device)


def _first_output(result: Any) -> torch.Tensor:
    return smoke_utils.first_output(result)


def _loss_for_output(output: torch.Tensor, *, rank: int | None = None) -> torch.Tensor:
    full_weights = torch.linspace(
        -0.5,
        0.5,
        BATCH * SEQ_LEN * HIDDEN,
        dtype=output.dtype,
        device=output.device,
    ).reshape(BATCH, SEQ_LEN, HIDDEN)
    if rank is None:
        weights = full_weights
    else:
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, int(rank))
        weights = full_weights[:, shard.start : shard.end, :]
    return (output * weights).sum() / (BATCH * SEQ_LEN * HIDDEN)


def _grad_parameter_names(model: torch.nn.Module) -> set[str]:
    return {name for name, _ in model.named_parameters() if not name.startswith("embed_tokens.")}


def _require_param_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    expected = _grad_parameter_names(model)
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name not in expected:
            continue
        if param.grad is None:
            raise RuntimeError(f"expected gradient for Qwen3.5 L-F-L smoke parameter {name}, but it was None")
        grads[name] = param.grad.detach().cpu()
    if set(grads) != expected:
        raise RuntimeError(f"L-F-L smoke parameter grad key mismatch: got {sorted(grads)}, expected {sorted(expected)}")
    return grads


def _captured_grad(tensor: torch.Tensor, holder: dict[str, torch.Tensor], *, label: str) -> torch.Tensor:
    return smoke_utils.captured_grad(tensor, holder, label=label)


def reference_result(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run the single-process CUDA reference for the linear-attention -> full-attention -> linear-attention stack."""

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    try:
        qwen35, _ = import_qwen35_modules()
        _assert_full_attention_local_output_backend()
        model = build_tiny_qwen35_lfl_text_model(device=device)
        seed_module(model, seed=seed)
        _assert_cuda_linear_attention_backend(model.layers[LINEAR0_LAYER_IDX], qwen35)
        _assert_cuda_linear_attention_backend(model.layers[LINEAR1_LAYER_IDX], qwen35)
        model.zero_grad(set_to_none=True)

        hidden = _hidden_states(device=device, requires_grad=True)
        position_embeddings = _position_embeddings(model, hidden)
        attention_mask = _attention_mask(dtype=hidden.dtype, device=device)
        hidden_after_linear0 = _first_output(
            model.layers[LINEAR0_LAYER_IDX](
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=None,
                past_key_values=None,
            )
        )
        hidden_after_full = _first_output(
            model.layers[FULL_LAYER_IDX](
                hidden_after_linear0,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=None,
            )
        )
        hidden_after_linear1 = _first_output(
            model.layers[LINEAR1_LAYER_IDX](
                hidden_after_full,
                position_embeddings=position_embeddings,
                attention_mask=None,
                past_key_values=None,
            )
        )
        output = model.norm(hidden_after_linear1)
        if tuple(output.shape) != (BATCH, SEQ_LEN, HIDDEN):
            raise RuntimeError(f"reference L-F-L stack returned shape {tuple(output.shape)}")
        loss = _loss_for_output(output)
        loss.backward()
        if hidden.grad is None:
            raise RuntimeError("reference hidden gradient was not produced")

        torch.cuda.synchronize(device)
        result = {
            "output": output.detach().cpu(),
            "loss": loss.detach().cpu(),
            "hidden_after_linear0": hidden_after_linear0.detach().cpu(),
            "hidden_after_full": hidden_after_full.detach().cpu(),
            "hidden_grad": hidden.grad.detach().cpu(),
            "param_grads": _require_param_grads(model),
        }
        result.update(_segmented_reference_result(seed=seed, device=device))
        del model, hidden, hidden_after_linear0, hidden_after_full, hidden_after_linear1, output, loss
        torch.cuda.empty_cache()
        return result
    except Exception as exc:
        raise RuntimeError(
            "Qwen3.5 L-F-L CUDA reference failed; this smoke requires installed CUDA-capable "
            "Qwen3.5/FLA linear-attention kernels, differentiable full-attention K/V gather, and 64-token shards"
        ) from exc

def _segmented_reference_result(*, seed: int, device: torch.device) -> dict[str, Any]:
    """Run a differentiable two-boundary L-F-L segmented CUDA reference."""

    qwen35, _ = import_qwen35_modules()
    model = build_tiny_qwen35_lfl_text_model(device=device)
    seed_module(model, seed=seed)
    _assert_cuda_linear_attention_backend(model.layers[LINEAR0_LAYER_IDX], qwen35)
    _assert_cuda_linear_attention_backend(model.layers[LINEAR1_LAYER_IDX], qwen35)
    model.zero_grad(set_to_none=True)

    hidden = _hidden_states(device=device, requires_grad=True)
    position_embeddings = _position_embeddings(model, hidden)
    attention_mask = _attention_mask(dtype=hidden.dtype, device=device)
    local_hidden0 = hidden[:, :SHARD_LEN, :]
    local_hidden1 = hidden[:, SHARD_LEN:, :]
    ensure_qwen35_linear_shard_alignment(local_hidden0)
    ensure_qwen35_linear_shard_alignment(local_hidden1)

    hidden_after_linear0_0, next_conv_context0, next_recurrent_state0 = run_qwen35_decoder_layer_segment(
        model.layers[LINEAR0_LAYER_IDX],
        local_hidden0,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=None,
        recurrent_state=None,
        need_final_state=True,
    )
    if next_conv_context0 is None or next_recurrent_state0 is None:
        raise RuntimeError("segmented L-F-L reference first linear0 shard did not return a boundary state")
    packed_boundary0 = pack_qwen35_linear_boundary_state(next_conv_context0, next_recurrent_state0)
    packed_boundary0.retain_grad()
    boundary0_grad_holder: dict[str, torch.Tensor] = {}

    def capture_boundary0_grad(grad: torch.Tensor) -> torch.Tensor:
        boundary0_grad_holder["grad"] = grad.detach()
        return grad

    packed_boundary0.register_hook(capture_boundary0_grad)
    conv_context0, recurrent_state0 = unpack_qwen35_linear_boundary_state(
        model.layers[LINEAR0_LAYER_IDX].linear_attn,
        packed_boundary0,
        batch_size=BATCH,
    )
    hidden_after_linear0_1, _, _ = run_qwen35_decoder_layer_segment(
        model.layers[LINEAR0_LAYER_IDX],
        local_hidden1,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=conv_context0,
        recurrent_state=recurrent_state0,
        need_final_state=False,
    )
    hidden_after_linear0 = torch.cat([hidden_after_linear0_0, hidden_after_linear0_1], dim=1)

    hidden_after_full = _first_output(
        model.layers[FULL_LAYER_IDX](
            hidden_after_linear0,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=None,
        )
    )
    local_full0 = hidden_after_full[:, :SHARD_LEN, :]
    local_full1 = hidden_after_full[:, SHARD_LEN:, :]
    ensure_qwen35_linear_shard_alignment(local_full0)
    ensure_qwen35_linear_shard_alignment(local_full1)

    output0, next_conv_context1, next_recurrent_state1 = run_qwen35_decoder_layer_segment(
        model.layers[LINEAR1_LAYER_IDX],
        local_full0,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=None,
        recurrent_state=None,
        need_final_state=True,
    )
    if next_conv_context1 is None or next_recurrent_state1 is None:
        raise RuntimeError("segmented L-F-L reference first linear1 shard did not return a boundary state")
    packed_boundary1 = pack_qwen35_linear_boundary_state(next_conv_context1, next_recurrent_state1)
    packed_boundary1.retain_grad()
    boundary1_grad_holder: dict[str, torch.Tensor] = {}

    def capture_boundary1_grad(grad: torch.Tensor) -> torch.Tensor:
        boundary1_grad_holder["grad"] = grad.detach()
        return grad

    packed_boundary1.register_hook(capture_boundary1_grad)
    conv_context1, recurrent_state1 = unpack_qwen35_linear_boundary_state(
        model.layers[LINEAR1_LAYER_IDX].linear_attn,
        packed_boundary1,
        batch_size=BATCH,
    )
    output1, _, _ = run_qwen35_decoder_layer_segment(
        model.layers[LINEAR1_LAYER_IDX],
        local_full1,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=conv_context1,
        recurrent_state=recurrent_state1,
        need_final_state=False,
    )
    output0 = model.norm(output0)
    output1 = model.norm(output1)
    segmented_output = torch.cat([output0, output1], dim=1)
    torch.cuda.synchronize(device)

    segmented_loss0 = _loss_for_output(output0, rank=0)
    segmented_loss1 = _loss_for_output(output1, rank=1)
    segmented_loss = segmented_loss0 + segmented_loss1
    segmented_loss.backward()
    torch.cuda.synchronize(device)
    if hidden.grad is None:
        raise RuntimeError("segmented L-F-L reference hidden gradient was not produced")
    packed_boundary0_grad = _captured_grad(packed_boundary0, boundary0_grad_holder, label="segmented L-F-L packed boundary0")
    packed_boundary1_grad = _captured_grad(packed_boundary1, boundary1_grad_holder, label="segmented L-F-L packed boundary1")
    result = {
        "segmented_output": segmented_output.detach().cpu(),
        "segmented_outputs": [output0.detach().cpu(), output1.detach().cpu()],
        "segmented_losses": [segmented_loss0.detach().cpu(), segmented_loss1.detach().cpu()],
        "segmented_loss": segmented_loss.detach().cpu(),
        "segmented_hidden_after_linear0": hidden_after_linear0.detach().cpu(),
        "segmented_hidden_after_full": hidden_after_full.detach().cpu(),
        "segmented_hidden_grad": hidden.grad.detach().cpu(),
        "segmented_param_grads": _require_param_grads(model),
        "segmented_packed_boundary0": packed_boundary0.detach().cpu(),
        "segmented_packed_boundary0_grad": packed_boundary0_grad.cpu(),
        "segmented_packed_boundary1": packed_boundary1.detach().cpu(),
        "segmented_packed_boundary1_grad": packed_boundary1_grad.cpu(),
    }
    del (
        model,
        hidden,
        local_hidden0,
        local_hidden1,
        hidden_after_linear0_0,
        hidden_after_linear0_1,
        hidden_after_linear0,
        hidden_after_full,
        local_full0,
        local_full1,
        output0,
        output1,
        segmented_output,
        segmented_loss0,
        segmented_loss1,
        segmented_loss,
    )
    torch.cuda.empty_cache()
    return result

def _worker_diagnostic_path(result_prefix: str, rank: int) -> Path:
    return smoke_utils.worker_diagnostic_path(result_prefix, rank)


def _write_worker_diagnostic(
    *,
    result_prefix: str,
    rank: int,
    stage: str,
    exc: BaseException,
    device: torch.device,
) -> None:
    smoke_utils.write_worker_diagnostic(
        result_prefix=result_prefix,
        rank=rank,
        stage=stage,
        exc=exc,
        device=device,
        extra={"handoff_ids": [HANDOFF0_ID, HANDOFF1_ID]},
    )


def _worker_diagnostics_suffix(result_prefix: str) -> str:
    return smoke_utils.worker_diagnostics_suffix(result_prefix, world_size=WORLD_SIZE)


def lfl_sequence_parallel_worker(
    rank: int,
    init_method: str,
    result_prefix: str,
    seed: int,
    process_group_timeout_seconds: float,
) -> None:
    """Worker for the two-rank CUDA/NCCL Qwen3.5 linear -> full -> linear smoke."""

    torch.set_num_threads(1)
    rank = int(rank)
    device = torch.device("cuda", rank)
    stage = "start"
    try:
        stage = "set_device"
        torch.cuda.set_device(device)
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

        stage = "init_process_group"
        dist.init_process_group(
            "nccl",
            init_method=init_method,
            rank=rank,
            world_size=WORLD_SIZE,
            timeout=dt.timedelta(seconds=float(process_group_timeout_seconds)),
        )

        stage = "build_model"
        qwen35, _ = import_qwen35_modules()
        _assert_full_attention_local_output_backend()
        model = build_tiny_qwen35_lfl_text_model(device=device)
        seed_module(model, seed=seed)
        _assert_cuda_linear_attention_backend(model.layers[LINEAR0_LAYER_IDX], qwen35)
        _assert_cuda_linear_attention_backend(model.layers[LINEAR1_LAYER_IDX], qwen35)
        model.zero_grad(set_to_none=True)
        downstream_params = tuple(model.layers[LINEAR1_LAYER_IDX].parameters()) + tuple(model.norm.parameters())
        middle_params = tuple(model.layers[FULL_LAYER_IDX].parameters())
        upstream_params = tuple(model.layers[LINEAR0_LAYER_IDX].parameters())

        stage = "build_inputs"
        hidden = _hidden_states(device=device, requires_grad=False)
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        local_hidden = hidden[:, shard.start : shard.end, :].detach().clone().requires_grad_(True)
        ensure_qwen35_linear_shard_alignment(local_hidden)
        position_embeddings = _full_position_embeddings_for_local_run(
            model,
            dtype=local_hidden.dtype,
            device=device,
        )
        attention_mask = _attention_mask(dtype=local_hidden.dtype, device=device)

        trigger0: torch.Tensor | None = None
        placeholder0: torch.Tensor | None = None
        trigger1: torch.Tensor | None = None
        placeholder1: torch.Tensor | None = None
        boundary0_grad_holder: dict[str, torch.Tensor] = {}
        boundary1_grad_holder: dict[str, torch.Tensor] = {}

        if rank == 0:
            stage = "rank0_linear0_forward"
            hidden_after_linear0, next_conv_context0, next_recurrent_state0 = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR0_LAYER_IDX],
                local_hidden,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            if next_conv_context0 is None or next_recurrent_state0 is None:
                raise RuntimeError("rank 0 linear0 segment did not return final boundary state")
            packed_boundary0 = pack_qwen35_linear_boundary_state(next_conv_context0, next_recurrent_state0)
            packed_boundary0.retain_grad()

            def capture_boundary0_grad(grad: torch.Tensor) -> torch.Tensor:
                boundary0_grad_holder["grad"] = grad.detach()
                return grad

            packed_boundary0.register_hook(capture_boundary0_grad)
            trigger0 = collective_recurrent_state_handoff(
                packed_boundary0,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF0_ID,
            )
        else:
            stage = "rank1_linear0_forward"
            placeholder0 = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LINEAR0_LAYER_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                device=device,
                requires_grad=True,
            )
            received_packed_boundary0 = collective_recurrent_state_handoff(
                placeholder0,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF0_ID,
            )
            conv_context0, recurrent_state0 = unpack_qwen35_linear_boundary_state(
                model.layers[LINEAR0_LAYER_IDX].linear_attn,
                received_packed_boundary0,
                batch_size=BATCH,
            )
            hidden_after_linear0, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR0_LAYER_IDX],
                local_hidden,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=conv_context0,
                recurrent_state=recurrent_state0,
                need_final_state=False,
            )
        ensure_qwen35_linear_shard_alignment(hidden_after_linear0)
        torch.cuda.synchronize(device)

        stage = "full_attention_forward"
        hidden_after_full = run_qwen35_full_decoder_layer_local_output(
            model.layers[FULL_LAYER_IDX],
            hidden_after_linear0,
            rank=rank,
            world_size=WORLD_SIZE,
            qwen35=qwen35,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            group=dist.group.WORLD,
        )
        if tuple(hidden_after_full.shape) != (BATCH, SHARD_LEN, HIDDEN):
            raise RuntimeError(f"rank {rank} full-attention local output returned shape {tuple(hidden_after_full.shape)}")
        ensure_qwen35_linear_shard_alignment(hidden_after_full)
        torch.cuda.synchronize(device)

        if rank == 0:
            stage = "rank0_linear1_forward"
            hidden_after_linear1, next_conv_context1, next_recurrent_state1 = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR1_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            if next_conv_context1 is None or next_recurrent_state1 is None:
                raise RuntimeError("rank 0 linear1 segment did not return final boundary state")
            packed_boundary1 = pack_qwen35_linear_boundary_state(next_conv_context1, next_recurrent_state1)
            packed_boundary1.retain_grad()

            def capture_boundary1_grad(grad: torch.Tensor) -> torch.Tensor:
                boundary1_grad_holder["grad"] = grad.detach()
                return grad

            packed_boundary1.register_hook(capture_boundary1_grad)
            trigger1 = collective_recurrent_state_handoff(
                packed_boundary1,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF1_ID,
            )
            output = model.norm(hidden_after_linear1)
            loss = _loss_for_output(output, rank=rank)
        else:
            stage = "rank1_linear1_forward"
            placeholder1 = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LINEAR1_LAYER_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                device=device,
                requires_grad=True,
            )
            received_packed_boundary1 = collective_recurrent_state_handoff(
                placeholder1,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF1_ID,
            )
            conv_context1, recurrent_state1 = unpack_qwen35_linear_boundary_state(
                model.layers[LINEAR1_LAYER_IDX].linear_attn,
                received_packed_boundary1,
                batch_size=BATCH,
            )
            hidden_after_linear1, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR1_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=conv_context1,
                recurrent_state=recurrent_state1,
                need_final_state=False,
            )
            output = model.norm(hidden_after_linear1)
            loss = _loss_for_output(output, rank=rank)
        torch.cuda.synchronize(device)

        stage = "staged_backward"
        local_hidden_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name="linear0-prefix-handoff",
                    layer_idx=LINEAR0_LAYER_IDX,
                    kind="linear_attention",
                    input=local_hidden,
                    output=hidden_after_linear0,
                    params=upstream_params,
                    handoff=Qwen35BackwardHandoff(trigger=trigger0, placeholder=placeholder0),
                ),
                Qwen35LayerPlanEntry(
                    name="full-attention-middle",
                    layer_idx=FULL_LAYER_IDX,
                    kind="full_attention",
                    input=hidden_after_linear0,
                    output=hidden_after_full,
                    params=middle_params,
                ),
                Qwen35LayerPlanEntry(
                    name="linear1-loss-handoff",
                    layer_idx=LINEAR1_LAYER_IDX,
                    kind="linear_attention",
                    input=hidden_after_full,
                    output=None,
                    params=downstream_params,
                    handoff=Qwen35BackwardHandoff(trigger=trigger1, placeholder=placeholder1),
                ),
            ],
            loss=loss,
        )
        torch.cuda.synchronize(device)
        if local_hidden_grad is None:
            raise RuntimeError(f"rank {rank} local hidden gradient was not produced by staged backward")

        if rank == 0:
            packed_boundary0_grad = _captured_grad(packed_boundary0, boundary0_grad_holder, label="rank 0 packed boundary0")
            packed_boundary1_grad = _captured_grad(packed_boundary1, boundary1_grad_holder, label="rank 0 packed boundary1")
            if packed_boundary0_grad.abs().max().item() == 0.0:
                raise RuntimeError("rank 0 packed boundary0 gradient was zero")
            if packed_boundary1_grad.abs().max().item() == 0.0:
                raise RuntimeError("rank 0 packed boundary1 gradient was zero")
            result = {
                "rank": rank,
                "output": output.detach().cpu(),
                "loss": loss.detach().cpu(),
                "hidden_after_linear0": hidden_after_linear0.detach().cpu(),
                "hidden_after_full": hidden_after_full.detach().cpu(),
                "hidden_grad": local_hidden_grad.detach().cpu(),
                "packed_boundary0": packed_boundary0.detach().cpu(),
                "packed_boundary0_grad": packed_boundary0_grad.cpu(),
                "packed_boundary1": packed_boundary1.detach().cpu(),
                "packed_boundary1_grad": packed_boundary1_grad.cpu(),
                "param_grads": _require_param_grads(model),
            }
        else:
            placeholder0_grad = placeholder0.grad.detach().cpu() if placeholder0.grad is not None else torch.zeros_like(placeholder0.detach()).cpu()
            placeholder1_grad = placeholder1.grad.detach().cpu() if placeholder1.grad is not None else torch.zeros_like(placeholder1.detach()).cpu()
            result = {
                "rank": rank,
                "output": output.detach().cpu(),
                "loss": loss.detach().cpu(),
                "hidden_after_linear0": hidden_after_linear0.detach().cpu(),
                "hidden_after_full": hidden_after_full.detach().cpu(),
                "hidden_grad": local_hidden_grad.detach().cpu(),
                "received_packed_boundary0": received_packed_boundary0.detach().cpu(),
                "received_packed_boundary1": received_packed_boundary1.detach().cpu(),
                "placeholder0_grad": placeholder0_grad,
                "placeholder1_grad": placeholder1_grad,
                "param_grads": _require_param_grads(model),
            }

        stage = "barrier"
        dist.barrier(device_ids=[rank])
        stage = "save"
        torch.save(result, f"{result_prefix}.rank{rank}.pt")
    except BaseException as exc:
        _write_worker_diagnostic(result_prefix=result_prefix, rank=rank, stage=stage, exc=exc, device=device)
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass

def run_distributed_case(
    *,
    tmp_dir: Path,
    timeout_seconds: float,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Launch the two-rank NCCL worker pair and collect CPU-detached results."""

    run_id = f"{os.getpid()}_{time.time_ns()}"
    rendezvous_path = tmp_dir / f"rdzv_qwen35_nccl_lfl_sequence_parallel_smoke_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(tmp_dir / f"qwen35_nccl_lfl_sequence_parallel_smoke_{run_id}")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=lfl_sequence_parallel_worker,
            args=(rank, init_method, result_prefix, int(seed), max(1.0, float(timeout_seconds) * 0.75)),
        )
        for rank in range(WORLD_SIZE)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + float(timeout_seconds)
    try:
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        alive = [process for process in processes if process.is_alive()]
        if alive:
            for process in alive:
                process.terminate()
            for process in alive:
                process.join(5)
            for process in alive:
                if process.is_alive():
                    process.kill()
                    process.join(5)
            raise RuntimeError(
                f"Qwen3.5 NCCL L-F-L sequence-parallel smoke timed out after {timeout_seconds}s"
                f"{_worker_diagnostics_suffix(result_prefix)}"
            )
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(
                f"Qwen3.5 NCCL L-F-L sequence-parallel smoke failed with worker exit codes {bad}"
                f"{_worker_diagnostics_suffix(result_prefix)}"
            )
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
        if rendezvous_path.exists():
            try:
                rendezvous_path.unlink()
            except OSError:
                pass

    results: list[dict[str, Any]] = []
    for rank in range(WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            raise RuntimeError(f"missing Qwen3.5 NCCL L-F-L sequence-parallel worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def _tensor_diff_summary(actual: torch.Tensor, expected: torch.Tensor, *, rtol: float, atol: float) -> str:
    return smoke_utils.tensor_diff_summary(actual, expected, rtol=rtol, atol=atol)


def _assert_close_with_summary(
    label: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> None:
    smoke_utils.assert_close_with_summary(label, actual, expected, rtol=rtol, atol=atol)


def compare_results(
    reference: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    output_rtol: float = DEFAULT_OUTPUT_RTOL,
    output_atol: float = DEFAULT_OUTPUT_ATOL,
    hidden_grad_rtol: float = DEFAULT_HIDDEN_GRAD_RTOL,
    hidden_grad_atol: float = DEFAULT_HIDDEN_GRAD_ATOL,
    boundary_rtol: float = DEFAULT_BOUNDARY_RTOL,
    boundary_atol: float = DEFAULT_BOUNDARY_ATOL,
    boundary_grad_rtol: float = DEFAULT_BOUNDARY_GRAD_RTOL,
    boundary_grad_atol: float = DEFAULT_BOUNDARY_GRAD_ATOL,
    param_grad_rtol: float = DEFAULT_PARAM_GRAD_RTOL,
    param_grad_atol: float = DEFAULT_PARAM_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    """Compare L-F-L NCCL workers against both segmented and canonical full CUDA references."""

    if len(results) != WORLD_SIZE:
        raise RuntimeError(f"expected {WORLD_SIZE} rank results, got {len(results)}")
    required_reference_keys = (
        "output",
        "hidden_after_linear0",
        "hidden_after_full",
        "hidden_grad",
        "loss",
        "param_grads",
        "segmented_output",
        "segmented_outputs",
        "segmented_losses",
        "segmented_loss",
        "segmented_hidden_after_linear0",
        "segmented_hidden_after_full",
        "segmented_hidden_grad",
        "segmented_param_grads",
        "segmented_packed_boundary0",
        "segmented_packed_boundary0_grad",
        "segmented_packed_boundary1",
        "segmented_packed_boundary1_grad",
    )
    for key in required_reference_keys:
        if key not in reference:
            raise RuntimeError(f"reference must contain {key}")

    segmented_outputs = reference["segmented_outputs"]
    if not isinstance(segmented_outputs, list) or len(segmented_outputs) != WORLD_SIZE:
        raise RuntimeError("reference must contain one segmented output per rank")
    segmented_losses = reference["segmented_losses"]
    if not isinstance(segmented_losses, list) or len(segmented_losses) != WORLD_SIZE:
        raise RuntimeError("reference must contain one segmented loss per rank")
    segmented_param_grads = reference["segmented_param_grads"]
    full_param_grads = reference["param_grads"]
    if set(segmented_param_grads) != set(full_param_grads):
        raise RuntimeError("segmented/full reference param grad key mismatch")

    _assert_close_with_summary(
        "segmented_outputs-vs-segmented_output reference",
        torch.cat(segmented_outputs, dim=1),
        reference["segmented_output"],
        rtol=output_rtol,
        atol=output_atol,
    )
    _assert_close_with_summary(
        "segmented-vs-full reference output",
        reference["segmented_output"],
        reference["output"],
        rtol=output_rtol,
        atol=output_atol,
    )
    _assert_close_with_summary(
        "segmented-vs-full reference hidden_after_linear0",
        reference["segmented_hidden_after_linear0"],
        reference["hidden_after_linear0"],
        rtol=output_rtol,
        atol=output_atol,
    )
    _assert_close_with_summary(
        "segmented-vs-full reference hidden_after_full",
        reference["segmented_hidden_after_full"],
        reference["hidden_after_full"],
        rtol=output_rtol,
        atol=output_atol,
    )
    _assert_close_with_summary(
        "segmented-vs-full reference hidden_grad",
        reference["segmented_hidden_grad"],
        reference["hidden_grad"],
        rtol=hidden_grad_rtol,
        atol=hidden_grad_atol,
    )
    segmented_loss_sum = segmented_losses[0].clone()
    for loss in segmented_losses[1:]:
        segmented_loss_sum = segmented_loss_sum + loss
    _assert_close_with_summary(
        "segmented_losses-vs-segmented_loss reference",
        segmented_loss_sum,
        reference["segmented_loss"],
        rtol=loss_rtol,
        atol=loss_atol,
    )
    _assert_close_with_summary(
        "segmented-vs-full reference loss",
        reference["segmented_loss"],
        reference["loss"],
        rtol=loss_rtol,
        atol=loss_atol,
    )
    for name, segmented_grad in segmented_param_grads.items():
        _assert_close_with_summary(
            f"segmented-vs-full reference parameter gradient for {name}",
            segmented_grad,
            full_param_grads[name],
            rtol=param_grad_rtol,
            atol=param_grad_atol,
        )

    for rank, result in enumerate(results):
        if result["rank"] != rank:
            raise RuntimeError(f"result order mismatch at index {rank}: got rank {result['rank']}")
        for key in ("hidden_after_linear0", "hidden_after_full"):
            if key not in result:
                raise RuntimeError(f"rank {rank} result must contain {key}")
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        _assert_close_with_summary(
            f"rank {rank} hidden_after_linear0 against segmented L-F-L reference",
            result["hidden_after_linear0"],
            reference["segmented_hidden_after_linear0"][:, shard.start : shard.end, :],
            rtol=output_rtol,
            atol=output_atol,
        )
        _assert_close_with_summary(
            f"rank {rank} hidden_after_linear0 against full L-F-L reference",
            result["hidden_after_linear0"],
            reference["hidden_after_linear0"][:, shard.start : shard.end, :],
            rtol=output_rtol,
            atol=output_atol,
        )
        _assert_close_with_summary(
            f"rank {rank} hidden_after_full against segmented L-F-L reference",
            result["hidden_after_full"],
            reference["segmented_hidden_after_full"][:, shard.start : shard.end, :],
            rtol=rtol,
            atol=atol,
        )
        _assert_close_with_summary(
            f"rank {rank} hidden_after_full against full L-F-L reference",
            result["hidden_after_full"],
            reference["hidden_after_full"][:, shard.start : shard.end, :],
            rtol=rtol,
            atol=atol,
        )

    _assert_close_with_summary(
        "rank 1 received packed boundary0",
        results[1]["received_packed_boundary0"],
        results[0]["packed_boundary0"],
        rtol=0.0,
        atol=0.0,
    )
    _assert_close_with_summary(
        "rank 1 received packed boundary1",
        results[1]["received_packed_boundary1"],
        results[0]["packed_boundary1"],
        rtol=0.0,
        atol=0.0,
    )
    packed_boundary_rtol = max(float(boundary_rtol), float(output_rtol))
    packed_boundary_atol = max(float(boundary_atol), float(output_atol))
    _assert_close_with_summary(
        "rank 0 packed boundary0 against segmented L-F-L reference",
        results[0]["packed_boundary0"],
        reference["segmented_packed_boundary0"],
        rtol=packed_boundary_rtol,
        atol=packed_boundary_atol,
    )
    _assert_close_with_summary(
        "rank 0 packed boundary1 against segmented L-F-L reference",
        results[0]["packed_boundary1"],
        reference["segmented_packed_boundary1"],
        rtol=packed_boundary_rtol,
        atol=packed_boundary_atol,
    )
    _assert_close_with_summary(
        "rank 0 packed boundary0 gradient against segmented L-F-L reference",
        results[0]["packed_boundary0_grad"],
        reference["segmented_packed_boundary0_grad"],
        rtol=boundary_grad_rtol,
        atol=boundary_grad_atol,
    )
    _assert_close_with_summary(
        "rank 0 packed boundary1 gradient against segmented L-F-L reference",
        results[0]["packed_boundary1_grad"],
        reference["segmented_packed_boundary1_grad"],
        rtol=boundary_grad_rtol,
        atol=boundary_grad_atol,
    )

    for rank, result in enumerate(results):
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        _assert_close_with_summary(
            f"rank {rank} output against segmented L-F-L reference",
            result["output"],
            segmented_outputs[rank],
            rtol=output_rtol,
            atol=output_atol,
        )
        _assert_close_with_summary(
            f"rank {rank} output against full L-F-L reference",
            result["output"],
            reference["output"][:, shard.start : shard.end, :],
            rtol=output_rtol,
            atol=output_atol,
        )
        _assert_close_with_summary(
            f"rank {rank} hidden_grad against segmented L-F-L reference",
            result["hidden_grad"],
            reference["segmented_hidden_grad"][:, shard.start : shard.end, :],
            rtol=hidden_grad_rtol,
            atol=hidden_grad_atol,
        )
        _assert_close_with_summary(
            f"rank {rank} hidden_grad against full L-F-L reference",
            result["hidden_grad"],
            reference["hidden_grad"][:, shard.start : shard.end, :],
            rtol=hidden_grad_rtol,
            atol=hidden_grad_atol,
        )
        _assert_close_with_summary(
            f"rank {rank} loss against segmented L-F-L reference",
            result["loss"],
            segmented_losses[rank],
            rtol=loss_rtol,
            atol=loss_atol,
        )

    distributed_loss = results[0]["loss"].clone()
    for result in results[1:]:
        distributed_loss = distributed_loss + result["loss"]
    _assert_close_with_summary("distributed loss sum", distributed_loss, reference["segmented_loss"], rtol=loss_rtol, atol=loss_atol)
    _assert_close_with_summary(
        "distributed loss sum against full L-F-L reference",
        distributed_loss,
        reference["loss"],
        rtol=loss_rtol,
        atol=loss_atol,
    )

    for name in ("placeholder0_grad", "placeholder1_grad"):
        if name in results[1]:
            _assert_close_with_summary(
                f"rank 1 {name}",
                results[1][name],
                torch.zeros_like(results[1][name]),
                rtol=0.0,
                atol=0.0,
            )

    for result in results:
        if set(result["param_grads"]) != set(segmented_param_grads):
            raise RuntimeError(f"rank {result['rank']} param grad key mismatch")
    for name, segmented_grad in segmented_param_grads.items():
        summed = results[0]["param_grads"][name].clone()
        for result in results[1:]:
            summed = summed + result["param_grads"][name]
        _assert_close_with_summary(
            f"summed parameter gradient for {name}",
            summed,
            segmented_grad,
            rtol=param_grad_rtol,
            atol=param_grad_atol,
        )
        _assert_close_with_summary(
            f"summed parameter gradient for {name} against full L-F-L reference",
            summed,
            full_param_grads[name],
            rtol=param_grad_rtol,
            atol=param_grad_atol,
        )

    return {
        "case": "linear_full_linear_staged",
        "status": "passed",
        "loss": float(reference["segmented_loss"].item()),
    }

def run_smoke(
    *,
    tmp_dir: Path | None = None,
    timeout_seconds: float = 300.0,
    seed: int = DEFAULT_SEED,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    output_rtol: float = DEFAULT_OUTPUT_RTOL,
    output_atol: float = DEFAULT_OUTPUT_ATOL,
    hidden_grad_rtol: float = DEFAULT_HIDDEN_GRAD_RTOL,
    hidden_grad_atol: float = DEFAULT_HIDDEN_GRAD_ATOL,
    boundary_rtol: float = DEFAULT_BOUNDARY_RTOL,
    boundary_atol: float = DEFAULT_BOUNDARY_ATOL,
    boundary_grad_rtol: float = DEFAULT_BOUNDARY_GRAD_RTOL,
    boundary_grad_atol: float = DEFAULT_BOUNDARY_GRAD_ATOL,
    param_grad_rtol: float = DEFAULT_PARAM_GRAD_RTOL,
    param_grad_atol: float = DEFAULT_PARAM_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    """Run the CUDA/NCCL Qwen3.5 L-F-L linear/full/linear correctness smoke."""

    check_runtime_requirements()
    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_nccl_lfl_sequence_parallel_smoke_") as tmp:
            return run_smoke(
                tmp_dir=Path(tmp),
                timeout_seconds=timeout_seconds,
                seed=seed,
                rtol=rtol,
                atol=atol,
                output_rtol=output_rtol,
                output_atol=output_atol,
                hidden_grad_rtol=hidden_grad_rtol,
                hidden_grad_atol=hidden_grad_atol,
                boundary_rtol=boundary_rtol,
                boundary_atol=boundary_atol,
                boundary_grad_rtol=boundary_grad_rtol,
                boundary_grad_atol=boundary_grad_atol,
                param_grad_rtol=param_grad_rtol,
                param_grad_atol=param_grad_atol,
                loss_rtol=loss_rtol,
                loss_atol=loss_atol,
            )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    reference = reference_result(seed=seed)
    results = run_distributed_case(tmp_dir=tmp_dir, timeout_seconds=timeout_seconds, seed=seed)
    case_summary = compare_results(
        reference,
        results,
        rtol=rtol,
        atol=atol,
        output_rtol=output_rtol,
        output_atol=output_atol,
        hidden_grad_rtol=hidden_grad_rtol,
        hidden_grad_atol=hidden_grad_atol,
        boundary_rtol=boundary_rtol,
        boundary_atol=boundary_atol,
        boundary_grad_rtol=boundary_grad_rtol,
        boundary_grad_atol=boundary_grad_atol,
        param_grad_rtol=param_grad_rtol,
        param_grad_atol=param_grad_atol,
        loss_rtol=loss_rtol,
        loss_atol=loss_atol,
    )
    return {
        "status": "passed",
        "backend": "nccl",
        "world_size": WORLD_SIZE,
        "device_count": torch.cuda.device_count(),
        "seq_len": SEQ_LEN,
        "shard_len": SHARD_LEN,
        "batch": BATCH,
        "hidden": HIDDEN,
        "case": case_summary,
        "note": "CUDA/NCCL two-rank Qwen3.5 linear-attention -> full-attention local-output CP -> linear-attention two-boundary collective handoff smoke; FSDP and 128k training are out of scope.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny Qwen3.5 CUDA/NCCL L-F-L linear/full/linear smoke.")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--output-rtol", type=float, default=DEFAULT_OUTPUT_RTOL)
    parser.add_argument("--output-atol", type=float, default=DEFAULT_OUTPUT_ATOL)
    parser.add_argument("--hidden-grad-rtol", type=float, default=DEFAULT_HIDDEN_GRAD_RTOL)
    parser.add_argument("--hidden-grad-atol", type=float, default=DEFAULT_HIDDEN_GRAD_ATOL)
    parser.add_argument("--boundary-rtol", type=float, default=DEFAULT_BOUNDARY_RTOL)
    parser.add_argument("--boundary-atol", type=float, default=DEFAULT_BOUNDARY_ATOL)
    parser.add_argument("--boundary-grad-rtol", type=float, default=DEFAULT_BOUNDARY_GRAD_RTOL)
    parser.add_argument("--boundary-grad-atol", type=float, default=DEFAULT_BOUNDARY_GRAD_ATOL)
    parser.add_argument("--param-grad-rtol", type=float, default=DEFAULT_PARAM_GRAD_RTOL)
    parser.add_argument("--param-grad-atol", type=float, default=DEFAULT_PARAM_GRAD_ATOL)
    parser.add_argument("--loss-rtol", type=float, default=DEFAULT_LOSS_RTOL)
    parser.add_argument("--loss-atol", type=float, default=DEFAULT_LOSS_ATOL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_smoke(
        tmp_dir=args.tmp_dir,
        timeout_seconds=args.timeout_seconds,
        seed=args.seed,
        rtol=args.rtol,
        atol=args.atol,
        output_rtol=args.output_rtol,
        output_atol=args.output_atol,
        hidden_grad_rtol=args.hidden_grad_rtol,
        hidden_grad_atol=args.hidden_grad_atol,
        boundary_rtol=args.boundary_rtol,
        boundary_atol=args.boundary_atol,
        boundary_grad_rtol=args.boundary_grad_rtol,
        boundary_grad_atol=args.boundary_grad_atol,
        param_grad_rtol=args.param_grad_rtol,
        param_grad_atol=args.param_grad_atol,
        loss_rtol=args.loss_rtol,
        loss_atol=args.loss_atol,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
