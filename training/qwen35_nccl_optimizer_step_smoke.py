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
import torch.nn.functional as F

from training import qwen35_nccl_hybrid_sequence_parallel_smoke as hybrid_smoke
from training.qwen35_sequence_parallel import (
    Qwen35BackwardHandoff,
    Qwen35LayerPlanEntry,
    ensure_qwen35_linear_shard_alignment,
    pack_qwen35_linear_boundary_state,
    qwen35_linear_boundary_numel,
    run_qwen35_decoder_layer_segment,
    run_qwen35_full_decoder_layer_local_output,
    run_qwen35_layer_plan_staged_backward,
    unpack_qwen35_linear_boundary_state,
)
from training.sequence_parallel_primitives import (
    collective_recurrent_state_handoff,
    collective_right_label_halo,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
)

WORLD_SIZE = hybrid_smoke.WORLD_SIZE
BATCH = hybrid_smoke.BATCH
SEQ_LEN = hybrid_smoke.SEQ_LEN
SHARD_LEN = hybrid_smoke.SHARD_LEN
HIDDEN = hybrid_smoke.HIDDEN
VOCAB_SIZE = hybrid_smoke.VOCAB_SIZE
FULL_LAYER_IDX = hybrid_smoke.FULL_LAYER_IDX
LINEAR_LAYER_IDX = hybrid_smoke.LINEAR_LAYER_IDX
DEFAULT_SEED = hybrid_smoke.DEFAULT_SEED
DEFAULT_LEARNING_RATE = 1e-2
# Optimizer-step parameter checks compare all-reduced CUDA/NCCL gradients and
# post-SGD state against a segmented CUDA oracle.  The accumulation order differs
# from the single-process segmented path enough to need a slightly wider absolute
# floor than the forward/backward-only hybrid smoke, while still keeping loss and
# boundary-gradient tolerances at the stricter hybrid defaults.
DEFAULT_PARAM_GRAD_RTOL = hybrid_smoke.DEFAULT_PARAM_GRAD_RTOL
DEFAULT_PARAM_GRAD_ATOL = 2e-4
DEFAULT_POST_STEP_RTOL = DEFAULT_PARAM_GRAD_RTOL
DEFAULT_POST_STEP_ATOL = 2e-4
DEFAULT_LOSS_RTOL = hybrid_smoke.DEFAULT_LOSS_RTOL
DEFAULT_LOSS_ATOL = hybrid_smoke.DEFAULT_LOSS_ATOL
DEFAULT_BOUNDARY_GRAD_RTOL = hybrid_smoke.DEFAULT_BOUNDARY_GRAD_RTOL
DEFAULT_BOUNDARY_GRAD_ATOL = hybrid_smoke.DEFAULT_BOUNDARY_GRAD_ATOL
HANDOFF_ID = hybrid_smoke.HANDOFF_ID

# Re-export the runtime checks/helpers under this module so tests can monkeypatch
# the optimizer-step runner without reaching into the forward/backward smoke.
import_qwen35_modules = hybrid_smoke.import_qwen35_modules
build_tiny_qwen35_hybrid_text_model = hybrid_smoke.build_tiny_qwen35_hybrid_text_model
seed_module = hybrid_smoke.seed_module
_assert_cuda_linear_attention_backend = hybrid_smoke._assert_cuda_linear_attention_backend
_assert_full_attention_local_output_backend = hybrid_smoke._assert_full_attention_local_output_backend
_assert_close_with_summary = hybrid_smoke._assert_close_with_summary
_worker_diagnostic_path = hybrid_smoke._worker_diagnostic_path
_write_worker_diagnostic = hybrid_smoke._write_worker_diagnostic
_worker_diagnostics_suffix = hybrid_smoke._worker_diagnostics_suffix
_full_position_embeddings_for_local_run = hybrid_smoke._full_position_embeddings_for_local_run
_position_embeddings = hybrid_smoke._position_embeddings
_attention_mask = hybrid_smoke._attention_mask
_first_output = hybrid_smoke._first_output


def check_runtime_requirements() -> None:
    """Validate this smoke runner's intentionally narrow CUDA/NCCL target."""

    import_qwen35_modules()
    if hybrid_smoke.differentiable_all_gather is None or hybrid_smoke.long_context.differentiable_all_gather is None:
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


def token_ids(*, device: torch.device | None = None) -> torch.Tensor:
    """Return deterministic tiny token IDs for the CUDA optimizer-step smoke."""

    base = torch.arange(BATCH * SEQ_LEN, dtype=torch.long).reshape(BATCH, SEQ_LEN)
    batch_offsets = torch.arange(BATCH, dtype=torch.long).view(BATCH, 1) * 11
    ids = (base * 17 + batch_offsets + 5) % VOCAB_SIZE
    return ids if device is None else ids.to(device=device)


def _clone_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def _clone_param_grads(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"expected gradient for parameter {name}, but it was None")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"gradient for parameter {name} contains non-finite values")
        grads[name] = param.grad.detach().cpu().clone()
    return grads


def _tensor_tree_norm(tensors: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors.values():
        total += float(tensor.detach().double().square().sum().item())
    return total**0.5


def _state_update_norm(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    if set(before) != set(after):
        raise RuntimeError("state-dict key mismatch while computing update norm")
    total = 0.0
    for name in before:
        delta = after[name].detach().double() - before[name].detach().double()
        total += float(delta.square().sum().item())
    return total**0.5


def _global_shifted_lm_loss(output: torch.Tensor, lm_head_weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        F.linear(output[:, :-1, :], lm_head_weight).reshape(-1, VOCAB_SIZE),
        ids[:, 1:].reshape(-1),
        reduction="mean",
    )



def _build_seeded_model_parts(*, device: torch.device, seed: int) -> tuple[Any, torch.nn.Module, torch.nn.Linear, torch.nn.ModuleDict]:
    qwen35, _ = import_qwen35_modules()
    _assert_full_attention_local_output_backend()
    model = build_tiny_qwen35_hybrid_text_model(device=device)
    lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32, device=device)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    seed_module(model_parts, seed=seed)
    _assert_cuda_linear_attention_backend(model.layers[LINEAR_LAYER_IDX], qwen35)
    model_parts.zero_grad(set_to_none=True)
    return qwen35, model, lm_head, model_parts


def _full_sequence_optimizer_step_result(
    *,
    seed: int,
    learning_rate: float,
    device: torch.device,
) -> dict[str, Any]:
    qwen35, model, lm_head, model_parts = _build_seeded_model_parts(device=device, seed=seed)
    del qwen35
    optimizer = torch.optim.SGD(model_parts.parameters(), lr=float(learning_rate), momentum=0.0, weight_decay=0.0)

    ids = token_ids(device=device)
    embedding_output = model.embed_tokens(ids)
    position_embeddings = _position_embeddings(model, embedding_output)
    attention_mask = _attention_mask(dtype=embedding_output.dtype, device=device)
    hidden_after_full = _first_output(
        model.layers[FULL_LAYER_IDX](
            embedding_output,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=None,
        )
    )
    hidden_after_linear = _first_output(
        model.layers[LINEAR_LAYER_IDX](
            hidden_after_full,
            position_embeddings=position_embeddings,
            attention_mask=None,
            past_key_values=None,
        )
    )
    output = model.norm(hidden_after_linear)
    loss = _global_shifted_lm_loss(output, lm_head.weight, ids)
    loss.backward()
    torch.cuda.synchronize(device)

    pre_step_state = _clone_state_dict(model_parts)
    param_grads = _clone_param_grads(model_parts)
    grad_norm = _tensor_tree_norm(param_grads)
    if grad_norm == 0.0:
        raise RuntimeError("full CUDA reference optimizer-step gradient norm was zero")
    optimizer.step()
    torch.cuda.synchronize(device)
    post_step_state = _clone_state_dict(model_parts)
    update_norm = _state_update_norm(pre_step_state, post_step_state)
    if update_norm == 0.0:
        raise RuntimeError("full CUDA reference optimizer step did not change any state tensors")

    result = {
        "loss": loss.detach().cpu(),
        "param_grads": param_grads,
        "pre_step_state_dict": pre_step_state,
        "post_step_state_dict": post_step_state,
        "grad_norm": grad_norm,
        "update_norm": update_norm,
    }
    del model_parts, model, lm_head, embedding_output, hidden_after_full, hidden_after_linear, output, loss
    torch.cuda.empty_cache()
    return result


def _segmented_optimizer_step_result(
    *,
    seed: int,
    learning_rate: float,
    device: torch.device,
) -> dict[str, Any]:
    qwen35, model, lm_head, model_parts = _build_seeded_model_parts(device=device, seed=seed)
    optimizer = torch.optim.SGD(model_parts.parameters(), lr=float(learning_rate), momentum=0.0, weight_decay=0.0)

    ids = token_ids(device=device)
    embedding_output = model.embed_tokens(ids)
    position_embeddings = _position_embeddings(model, embedding_output)
    attention_mask = _attention_mask(dtype=embedding_output.dtype, device=device)
    hidden_after_full = _first_output(
        model.layers[FULL_LAYER_IDX](
            embedding_output,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=None,
        )
    )
    local0 = hidden_after_full[:, :SHARD_LEN, :]
    local1 = hidden_after_full[:, SHARD_LEN:, :]
    ensure_qwen35_linear_shard_alignment(local0)
    ensure_qwen35_linear_shard_alignment(local1)

    output0, next_conv_context, next_recurrent_state = run_qwen35_decoder_layer_segment(
        model.layers[LINEAR_LAYER_IDX],
        local0,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=None,
        recurrent_state=None,
        need_final_state=True,
    )
    if next_conv_context is None or next_recurrent_state is None:
        raise RuntimeError("segmented optimizer reference first linear shard did not return a boundary state")
    packed_boundary = pack_qwen35_linear_boundary_state(next_conv_context, next_recurrent_state)
    packed_boundary.retain_grad()
    boundary_grad_holder: dict[str, torch.Tensor] = {}

    def capture_boundary_grad(grad: torch.Tensor) -> torch.Tensor:
        boundary_grad_holder["grad"] = grad.detach()
        return grad

    packed_boundary.register_hook(capture_boundary_grad)
    conv_context, recurrent_state = unpack_qwen35_linear_boundary_state(
        model.layers[LINEAR_LAYER_IDX].linear_attn,
        packed_boundary,
        batch_size=BATCH,
    )
    output1, _, _ = run_qwen35_decoder_layer_segment(
        model.layers[LINEAR_LAYER_IDX],
        local1,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=conv_context,
        recurrent_state=recurrent_state,
        need_final_state=False,
    )
    output0 = model.norm(output0)
    output1 = model.norm(output1)
    output = torch.cat([output0, output1], dim=1)
    loss = _global_shifted_lm_loss(output, lm_head.weight, ids)
    loss.backward()
    torch.cuda.synchronize(device)

    boundary_grad = boundary_grad_holder.get("grad", packed_boundary.grad)
    if boundary_grad is None:
        raise RuntimeError("segmented optimizer reference packed boundary gradient was not produced")
    if not torch.isfinite(boundary_grad).all():
        raise RuntimeError("segmented optimizer reference packed boundary gradient contains non-finite values")
    boundary_grad_norm = float(boundary_grad.detach().double().norm().item())
    if boundary_grad_norm == 0.0:
        raise RuntimeError("segmented optimizer reference packed boundary gradient was zero")
    pre_step_state = _clone_state_dict(model_parts)
    param_grads = _clone_param_grads(model_parts)
    grad_norm = _tensor_tree_norm(param_grads)
    if grad_norm == 0.0:
        raise RuntimeError("segmented CUDA reference optimizer-step gradient norm was zero")
    optimizer.step()
    torch.cuda.synchronize(device)
    post_step_state = _clone_state_dict(model_parts)
    update_norm = _state_update_norm(pre_step_state, post_step_state)
    if update_norm == 0.0:
        raise RuntimeError("segmented CUDA reference optimizer step did not change any state tensors")

    result = {
        "segmented_loss": loss.detach().cpu(),
        "segmented_param_grads": param_grads,
        "segmented_pre_step_state_dict": pre_step_state,
        "segmented_post_step_state_dict": post_step_state,
        "segmented_grad_norm": grad_norm,
        "segmented_update_norm": update_norm,
        "segmented_packed_boundary_grad": boundary_grad.detach().cpu().clone(),
    }
    del (
        model_parts,
        model,
        lm_head,
        embedding_output,
        hidden_after_full,
        local0,
        local1,
        output0,
        output1,
        output,
        loss,
    )
    torch.cuda.empty_cache()
    return result


def reference_optimizer_step_result(
    *,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> dict[str, Any]:
    """Run full and segmented single-process CUDA optimizer-step oracles."""

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    try:
        full = _full_sequence_optimizer_step_result(seed=seed, learning_rate=learning_rate, device=device)
        segmented = _segmented_optimizer_step_result(seed=seed, learning_rate=learning_rate, device=device)
        return {**full, **segmented}
    except Exception as exc:
        raise RuntimeError(
            "Qwen3.5 NCCL optimizer-step CUDA reference failed; this smoke requires installed CUDA-capable "
            "Qwen3.5/FLA linear-attention kernels, differentiable full-attention K/V gather, and 64-token shards"
        ) from exc


def optimizer_step_worker(
    rank: int,
    init_method: str,
    result_prefix: str,
    seed: int,
    learning_rate: float,
    process_group_timeout_seconds: float,
) -> None:
    """Worker for the two-rank CUDA/NCCL Qwen3.5 optimizer-step smoke."""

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
        qwen35, model, lm_head, model_parts = _build_seeded_model_parts(device=device, seed=seed)
        optimizer = torch.optim.SGD(model_parts.parameters(), lr=float(learning_rate), momentum=0.0, weight_decay=0.0)
        upstream_params = tuple(model.embed_tokens.parameters()) + tuple(model.layers[FULL_LAYER_IDX].parameters())
        downstream_params = tuple(model.layers[LINEAR_LAYER_IDX].parameters()) + tuple(model.norm.parameters()) + tuple(lm_head.parameters())

        stage = "build_inputs"
        ids = token_ids(device=device)
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        local_ids = ids[:, shard.start : shard.end].contiguous()
        right_label_halo = collective_right_label_halo(
            local_ids,
            rank=rank,
            world_size=WORLD_SIZE,
            group=dist.group.WORLD,
        )
        local_hidden = model.embed_tokens(local_ids)
        local_hidden.retain_grad()
        position_embeddings = _full_position_embeddings_for_local_run(
            model,
            dtype=local_hidden.dtype,
            device=device,
        )
        attention_mask = _attention_mask(dtype=local_hidden.dtype, device=device)

        stage = "full_attention_forward"
        hidden_after_full = run_qwen35_full_decoder_layer_local_output(
            model.layers[FULL_LAYER_IDX],
            local_hidden,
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

        trigger: torch.Tensor | None = None
        placeholder: torch.Tensor | None = None
        boundary_grad_holder: dict[str, torch.Tensor] = {}
        boundary_grad_norm = 0.0
        packed_boundary_grad_cpu: torch.Tensor | None = None
        placeholder_grad_cpu: torch.Tensor | None = None
        if rank == 0:
            stage = "rank0_linear_forward"
            hidden_after_linear, next_conv_context, next_recurrent_state = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            if next_conv_context is None or next_recurrent_state is None:
                raise RuntimeError("rank 0 linear-attention segment did not return final boundary state")
            packed_boundary = pack_qwen35_linear_boundary_state(next_conv_context, next_recurrent_state)
            packed_boundary.retain_grad()

            def capture_boundary_grad(grad: torch.Tensor) -> torch.Tensor:
                boundary_grad_holder["grad"] = grad.detach()
                return grad

            packed_boundary.register_hook(capture_boundary_grad)
            trigger = collective_recurrent_state_handoff(
                packed_boundary,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF_ID,
            )
        else:
            stage = "rank1_linear_forward"
            placeholder = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LINEAR_LAYER_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                device=device,
                requires_grad=True,
            )
            received_packed_boundary = collective_recurrent_state_handoff(
                placeholder,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF_ID,
            )
            conv_context, recurrent_state = unpack_qwen35_linear_boundary_state(
                model.layers[LINEAR_LAYER_IDX].linear_attn,
                received_packed_boundary,
                batch_size=BATCH,
            )
            hidden_after_linear, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
        output = model.norm(hidden_after_linear)
        loss = sequence_sharded_shifted_lm_loss(
            output,
            local_ids,
            lm_head.weight,
            shard=shard,
            right_label_halo=right_label_halo,
            chunk_tokens=17,
            group=dist.group.WORLD,
        )
        torch.cuda.synchronize(device)

        stage = "staged_backward"
        local_hidden_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name="full-attention-prefix",
                    layer_idx=FULL_LAYER_IDX,
                    kind="full_attention",
                    input=local_hidden,
                    output=hidden_after_full,
                    params=upstream_params,
                ),
                Qwen35LayerPlanEntry(
                    name="linear-loss-handoff",
                    layer_idx=LINEAR_LAYER_IDX,
                    kind="linear_attention",
                    input=hidden_after_full,
                    output=None,
                    params=downstream_params,
                    handoff=Qwen35BackwardHandoff(trigger=trigger, placeholder=placeholder),
                ),
            ],
            loss=loss,
        )
        torch.cuda.synchronize(device)
        if local_hidden_grad is None:
            raise RuntimeError(f"rank {rank} local hidden gradient was not produced by staged backward")
        local_hidden_grad_norm = float(local_hidden_grad.detach().double().norm().item())
        if local_hidden_grad_norm == 0.0:
            raise RuntimeError(f"rank {rank} local hidden gradient was zero")

        if rank == 0:
            packed_boundary_grad = boundary_grad_holder.get("grad", packed_boundary.grad)
            if packed_boundary_grad is None:
                raise RuntimeError("rank 0 packed boundary gradient was not produced")
            if not torch.isfinite(packed_boundary_grad).all():
                raise RuntimeError("rank 0 packed boundary gradient contains non-finite values")
            boundary_grad_norm = float(packed_boundary_grad.detach().double().norm().item())
            if boundary_grad_norm == 0.0:
                raise RuntimeError("rank 0 packed boundary gradient was zero")
            packed_boundary_grad_cpu = packed_boundary_grad.detach().cpu().clone()
        else:
            if placeholder is None:
                raise RuntimeError("rank 1 boundary placeholder was not constructed")
            placeholder_grad = placeholder.grad if placeholder.grad is not None else torch.zeros_like(placeholder)
            if not torch.isfinite(placeholder_grad).all():
                raise RuntimeError("rank 1 boundary placeholder gradient contains non-finite values")
            placeholder_grad_cpu = placeholder_grad.detach().cpu().clone()

        stage = "all_reduce_grads"
        pre_step_state = _clone_state_dict(model_parts)
        all_reduced_grads: dict[str, torch.Tensor] = {}
        for name, param in model_parts.named_parameters():
            if param.grad is None:
                raise RuntimeError(f"rank {rank}: expected gradient for parameter {name}, but it was None")
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"rank {rank}: gradient for parameter {name} contains non-finite values")
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
            all_reduced_grads[name] = param.grad.detach().cpu().clone()
        torch.cuda.synchronize(device)

        grad_norm = _tensor_tree_norm(all_reduced_grads)
        if grad_norm == 0.0:
            raise RuntimeError(f"rank {rank}: all-reduced gradient norm was zero")
        stage = "optimizer_step"
        optimizer.step()
        torch.cuda.synchronize(device)
        post_step_state = _clone_state_dict(model_parts)
        update_norm = _state_update_norm(pre_step_state, post_step_state)
        if update_norm == 0.0:
            raise RuntimeError(f"rank {rank}: optimizer step did not change any state tensors")

        result: dict[str, Any] = {
            "rank": rank,
            "loss": loss.detach().cpu(),
            "param_grads": all_reduced_grads,
            "post_step_state_dict": post_step_state,
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "local_hidden_grad_norm": local_hidden_grad_norm,
            "boundary_grad_norm": boundary_grad_norm,
        }
        if packed_boundary_grad_cpu is not None:
            result["packed_boundary_grad"] = packed_boundary_grad_cpu
        if placeholder_grad_cpu is not None:
            result["placeholder_grad"] = placeholder_grad_cpu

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
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> list[dict[str, Any]]:
    """Launch the two-rank NCCL optimizer-step worker pair and collect results."""

    run_id = f"{os.getpid()}_{time.time_ns()}"
    rendezvous_path = tmp_dir / f"rdzv_qwen35_nccl_optimizer_step_smoke_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(tmp_dir / f"qwen35_nccl_optimizer_step_smoke_{run_id}")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=optimizer_step_worker,
            args=(rank, init_method, result_prefix, int(seed), float(learning_rate), max(1.0, float(timeout_seconds) * 0.75)),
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
                f"Qwen3.5 NCCL optimizer-step smoke timed out after {timeout_seconds}s"
                f"{_worker_diagnostics_suffix(result_prefix)}"
            )
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(
                f"Qwen3.5 NCCL optimizer-step smoke failed with worker exit codes {bad}"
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
            raise RuntimeError(f"missing Qwen3.5 NCCL optimizer-step worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def _as_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)



def compare_results(
    reference: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    param_grad_rtol: float = DEFAULT_PARAM_GRAD_RTOL,
    param_grad_atol: float = DEFAULT_PARAM_GRAD_ATOL,
    post_step_rtol: float = DEFAULT_POST_STEP_RTOL,
    post_step_atol: float = DEFAULT_POST_STEP_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
    boundary_grad_rtol: float = DEFAULT_BOUNDARY_GRAD_RTOL,
    boundary_grad_atol: float = DEFAULT_BOUNDARY_GRAD_ATOL,
) -> dict[str, Any]:
    """Compare NCCL optimizer-step workers against the segmented CUDA oracle."""

    if len(results) != WORLD_SIZE:
        raise RuntimeError(f"expected {WORLD_SIZE} rank results, got {len(results)}")
    required_segmented_keys = {
        "segmented_loss",
        "segmented_param_grads",
        "segmented_post_step_state_dict",
        "segmented_grad_norm",
        "segmented_update_norm",
        "segmented_packed_boundary_grad",
    }
    missing_segmented_keys = sorted(required_segmented_keys - set(reference))
    if missing_segmented_keys:
        raise RuntimeError(
            "segmented optimizer-step reference missing required keys: " + ", ".join(missing_segmented_keys)
        )

    reference_loss: torch.Tensor = reference["segmented_loss"]
    reference_grads: dict[str, torch.Tensor] = reference["segmented_param_grads"]
    reference_post: dict[str, torch.Tensor] = reference["segmented_post_step_state_dict"]
    reference_grad_norm = float(reference["segmented_grad_norm"])
    reference_update_norm = float(reference["segmented_update_norm"])
    reference_boundary_grad: torch.Tensor = reference["segmented_packed_boundary_grad"]
    if reference_grad_norm == 0.0 or reference_update_norm == 0.0:
        raise RuntimeError("reference optimizer-step diagnostics were zero")
    if not torch.isfinite(reference_boundary_grad).all():
        raise RuntimeError("segmented optimizer reference packed boundary gradient contains non-finite values")
    if float(reference_boundary_grad.detach().double().norm().item()) == 0.0:
        raise RuntimeError("segmented optimizer reference packed boundary gradient was zero")

    if "segmented_param_grads" in reference and "param_grads" in reference:
        if set(reference["segmented_param_grads"]) != set(reference["param_grads"]):
            raise RuntimeError("segmented/full reference param grad key mismatch")
        for name, segmented_grad in reference["segmented_param_grads"].items():
            _assert_close_with_summary(
                f"segmented-vs-full reference parameter gradient for {name}",
                segmented_grad,
                reference["param_grads"][name],
                rtol=param_grad_rtol,
                atol=param_grad_atol,
            )
    if "segmented_post_step_state_dict" in reference and "post_step_state_dict" in reference:
        if set(reference["segmented_post_step_state_dict"]) != set(reference["post_step_state_dict"]):
            raise RuntimeError("segmented/full reference post-step state-dict key mismatch")
        for name, segmented_tensor in reference["segmented_post_step_state_dict"].items():
            _assert_close_with_summary(
                f"segmented-vs-full reference post-step state for {name}",
                segmented_tensor,
                reference["post_step_state_dict"][name],
                rtol=post_step_rtol,
                atol=post_step_atol,
            )
    if "segmented_loss" in reference and "loss" in reference:
        _assert_close_with_summary(
            "segmented-vs-full reference loss",
            reference["segmented_loss"],
            reference["loss"],
            rtol=loss_rtol,
            atol=loss_atol,
        )

    for rank, result in enumerate(results):
        if result["rank"] != rank:
            raise RuntimeError(f"result order mismatch at index {rank}: got rank {result['rank']}")
        _assert_close_with_summary(
            f"rank {rank} loss",
            result["loss"],
            reference_loss,
            rtol=loss_rtol,
            atol=loss_atol,
        )
        if set(result["param_grads"]) != set(reference_grads):
            raise RuntimeError(f"rank {rank}: param grad key mismatch")
        if set(result["post_step_state_dict"]) != set(reference_post):
            raise RuntimeError(f"rank {rank}: post-step state-dict key mismatch")
        if float(result["grad_norm"]) == 0.0:
            raise RuntimeError(f"rank {rank}: all-reduced grad norm was zero")
        if float(result["update_norm"]) == 0.0:
            raise RuntimeError(f"rank {rank}: update norm was zero")
        if float(result["local_hidden_grad_norm"]) == 0.0:
            raise RuntimeError(f"rank {rank}: local hidden grad norm was zero")
        if rank == 0 and float(result["boundary_grad_norm"]) == 0.0:
            raise RuntimeError("rank 0: boundary grad norm was zero")
        for name, reference_grad in reference_grads.items():
            _assert_close_with_summary(
                f"rank {rank} all-reduced param grad for {name}",
                result["param_grads"][name],
                reference_grad,
                rtol=param_grad_rtol,
                atol=param_grad_atol,
            )
        for name, reference_tensor in reference_post.items():
            _assert_close_with_summary(
                f"rank {rank} post-step state for {name}",
                result["post_step_state_dict"][name],
                reference_tensor,
                rtol=post_step_rtol,
                atol=post_step_atol,
            )

    for name in reference_grads:
        _assert_close_with_summary(
            f"cross-rank all-reduced param grad for {name}",
            results[0]["param_grads"][name],
            results[1]["param_grads"][name],
            rtol=param_grad_rtol,
            atol=param_grad_atol,
        )
    for name in reference_post:
        _assert_close_with_summary(
            f"cross-rank post-step state for {name}",
            results[0]["post_step_state_dict"][name],
            results[1]["post_step_state_dict"][name],
            rtol=post_step_rtol,
            atol=post_step_atol,
        )
    if "packed_boundary_grad" not in results[0]:
        raise RuntimeError("rank 0 result must contain packed_boundary_grad")
    rank0_boundary_grad = results[0]["packed_boundary_grad"]
    if not torch.isfinite(rank0_boundary_grad).all():
        raise RuntimeError("rank 0 packed boundary gradient contains non-finite values")
    if float(rank0_boundary_grad.detach().double().norm().item()) == 0.0:
        raise RuntimeError("rank 0 packed boundary gradient was zero")
    _assert_close_with_summary(
        "rank 0 packed boundary gradient against segmented optimizer reference",
        rank0_boundary_grad,
        reference_boundary_grad,
        rtol=boundary_grad_rtol,
        atol=boundary_grad_atol,
    )
    if "placeholder_grad" not in results[1]:
        raise RuntimeError("rank 1 result must contain placeholder_grad")
    rank1_placeholder_grad = results[1]["placeholder_grad"]
    if not torch.isfinite(rank1_placeholder_grad).all():
        raise RuntimeError("rank 1 placeholder gradient contains non-finite values")
    if float(rank1_placeholder_grad.detach().double().norm().item()) != 0.0:
        raise RuntimeError("rank 1 placeholder gradient was non-zero")
    _assert_close_with_summary(
        "rank 1 placeholder_grad",
        rank1_placeholder_grad,
        torch.zeros_like(rank1_placeholder_grad),
        rtol=0.0,
        atol=0.0,
    )

    return {
        "case": "hybrid_optimizer_step_cuda_segmented_reference",
        "status": "passed",
        "loss": _as_float(reference_loss),
        "grad_norm": reference_grad_norm,
        "update_norm": reference_update_norm,
    }


def run_smoke(
    *,
    tmp_dir: Path | None = None,
    timeout_seconds: float = 300.0,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    param_grad_rtol: float = DEFAULT_PARAM_GRAD_RTOL,
    param_grad_atol: float = DEFAULT_PARAM_GRAD_ATOL,
    post_step_rtol: float = DEFAULT_POST_STEP_RTOL,
    post_step_atol: float = DEFAULT_POST_STEP_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
    boundary_grad_rtol: float = DEFAULT_BOUNDARY_GRAD_RTOL,
    boundary_grad_atol: float = DEFAULT_BOUNDARY_GRAD_ATOL,
) -> dict[str, Any]:
    """Run the CUDA/NCCL Qwen3.5 optimizer-step correctness smoke."""

    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_nccl_optimizer_step_smoke_") as tmp:
            return run_smoke(
                tmp_dir=Path(tmp),
                timeout_seconds=timeout_seconds,
                seed=seed,
                learning_rate=learning_rate,
                param_grad_rtol=param_grad_rtol,
                param_grad_atol=param_grad_atol,
                post_step_rtol=post_step_rtol,
                post_step_atol=post_step_atol,
                loss_rtol=loss_rtol,
                loss_atol=loss_atol,
                boundary_grad_rtol=boundary_grad_rtol,
                boundary_grad_atol=boundary_grad_atol,
            )

    check_runtime_requirements()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    reference = reference_optimizer_step_result(seed=seed, learning_rate=learning_rate)
    results = run_distributed_case(
        tmp_dir=tmp_dir,
        timeout_seconds=timeout_seconds,
        seed=seed,
        learning_rate=learning_rate,
    )
    case_summary = compare_results(
        reference,
        results,
        param_grad_rtol=param_grad_rtol,
        param_grad_atol=param_grad_atol,
        post_step_rtol=post_step_rtol,
        post_step_atol=post_step_atol,
        loss_rtol=loss_rtol,
        loss_atol=loss_atol,
        boundary_grad_rtol=boundary_grad_rtol,
        boundary_grad_atol=boundary_grad_atol,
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
        "optimizer": "sgd",
        "learning_rate": float(learning_rate),
        "seed": int(seed),
        "case": case_summary,
        "note": "CUDA/NCCL two-rank Qwen3.5 sequence-sharded optimizer-step smoke; not FSDP or 128k training.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny Qwen3.5 CUDA/NCCL sequence-sharded optimizer-step smoke.")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--param-grad-rtol", type=float, default=DEFAULT_PARAM_GRAD_RTOL)
    parser.add_argument("--param-grad-atol", type=float, default=DEFAULT_PARAM_GRAD_ATOL)
    parser.add_argument("--post-step-rtol", type=float, default=DEFAULT_POST_STEP_RTOL)
    parser.add_argument("--post-step-atol", type=float, default=DEFAULT_POST_STEP_ATOL)
    parser.add_argument("--loss-rtol", type=float, default=DEFAULT_LOSS_RTOL)
    parser.add_argument("--loss-atol", type=float, default=DEFAULT_LOSS_ATOL)
    parser.add_argument("--boundary-grad-rtol", type=float, default=DEFAULT_BOUNDARY_GRAD_RTOL)
    parser.add_argument("--boundary-grad-atol", type=float, default=DEFAULT_BOUNDARY_GRAD_ATOL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_smoke(
        tmp_dir=args.tmp_dir,
        timeout_seconds=args.timeout_seconds,
        seed=args.seed,
        learning_rate=args.learning_rate,
        param_grad_rtol=args.param_grad_rtol,
        param_grad_atol=args.param_grad_atol,
        post_step_rtol=args.post_step_rtol,
        post_step_atol=args.post_step_atol,
        loss_rtol=args.loss_rtol,
        loss_atol=args.loss_atol,
        boundary_grad_rtol=args.boundary_grad_rtol,
        boundary_grad_atol=args.boundary_grad_atol,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
