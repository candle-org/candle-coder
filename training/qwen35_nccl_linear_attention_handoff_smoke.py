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

from training import qwen35_nccl_smoke_utils as smoke_utils

from training.qwen35_sequence_parallel import (
    ensure_qwen35_linear_shard_alignment,
    pack_qwen35_linear_boundary_state,
    qwen35_linear_boundary_numel,
    qwen35_position_embeddings,
    run_qwen35_decoder_layer_segment,
    unpack_qwen35_linear_boundary_state,
)
from training.sequence_parallel_primitives import collective_recurrent_state_handoff


WORLD_SIZE = 2
BATCH = 2
SEQ_LEN = 128
SHARD_LEN = SEQ_LEN // WORLD_SIZE
HIDDEN = 32
VOCAB_SIZE = 64
LINEAR_LAYER_IDX = 0
DEFAULT_SEED = 123456
DEFAULT_RTOL = 1e-4
DEFAULT_ATOL = 1e-5
DEFAULT_LOSS_RTOL = 1e-5
DEFAULT_LOSS_ATOL = 1e-5
HANDOFF_ID = 0


def import_qwen35_modules() -> tuple[Any, Any]:
    """Import installed Hugging Face Qwen3.5 modeling/configuration modules."""

    return smoke_utils.import_qwen35_modules(
        "Transformers Qwen3.5 modules are required for this NCCL smoke runner"
    )


def check_runtime_requirements() -> None:
    """Validate this smoke runner's intentionally narrow CUDA/NCCL target."""

    import_qwen35_modules()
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


def build_tiny_qwen35_linear_text_model(*, device: torch.device) -> torch.nn.Module:
    """Build a tiny single-linear-attention Qwen3.5 text model on ``device``."""

    qwen35, qwen35_config = import_qwen35_modules()
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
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
        layer_types=["linear_attention"],
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = qwen35.Qwen3_5TextModel(config).to(device=device, dtype=torch.float32)
    if not hasattr(model.layers[LINEAR_LAYER_IDX], "linear_attn"):
        raise RuntimeError("NCCL linear-attention smoke expected layer 0 to be linear_attention")
    model.eval()
    return model


def _assert_cuda_linear_attention_backend(layer: torch.nn.Module, qwen35: Any) -> None:
    """Fail fast unless the layer is using the CUDA/FLA Qwen3.5 linear-attention path."""

    smoke_utils.assert_cuda_linear_attention_backend(layer, qwen35)


def _linear_layer(model: torch.nn.Module) -> torch.nn.Module:
    return model.layers[LINEAR_LAYER_IDX]


def _hidden_states(*, device: torch.device, requires_grad: bool) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(240604)
    hidden = (torch.rand((BATCH, SEQ_LEN, HIDDEN), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.to(device=device).detach().requires_grad_(requires_grad)


def _position_embeddings(model: torch.nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return qwen35_position_embeddings(model, hidden_states)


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
        start = int(rank) * SHARD_LEN
        weights = full_weights[:, start : start + output.size(1), :]
    return (output * weights).sum() / (BATCH * SEQ_LEN * HIDDEN)


def _require_param_grads(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"expected gradient for Qwen3.5 linear-attention smoke parameter {name}, but it was None")
        grads[name] = param.grad.detach().cpu()
    return grads


def _segmented_reference_boundary_result(*, seed: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Run a single-process two-segment reference and capture the boundary gradient."""

    qwen35, _ = import_qwen35_modules()
    model = build_tiny_qwen35_linear_text_model(device=device)
    seed_module(model, seed=seed)
    layer = _linear_layer(model)
    _assert_cuda_linear_attention_backend(layer, qwen35)

    hidden = _hidden_states(device=device, requires_grad=False)
    local0 = hidden[:, :SHARD_LEN, :].detach().clone().requires_grad_(True)
    local1 = hidden[:, SHARD_LEN:, :].detach().clone().requires_grad_(True)
    ensure_qwen35_linear_shard_alignment(local0)
    ensure_qwen35_linear_shard_alignment(local1)

    output0, next_conv_context, next_recurrent_state = run_qwen35_decoder_layer_segment(
        layer,
        local0,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=None,
        recurrent_state=None,
        need_final_state=True,
    )
    if next_conv_context is None or next_recurrent_state is None:
        raise RuntimeError("segmented reference first shard did not return final boundary state")
    packed_boundary = pack_qwen35_linear_boundary_state(next_conv_context, next_recurrent_state)
    packed_boundary.retain_grad()
    conv_context, recurrent_state = unpack_qwen35_linear_boundary_state(
        layer.linear_attn,
        packed_boundary,
        batch_size=BATCH,
    )
    output1, _, _ = run_qwen35_decoder_layer_segment(
        layer,
        local1,
        qwen35=qwen35,
        attention_mask=None,
        conv_context=conv_context,
        recurrent_state=recurrent_state,
        need_final_state=False,
    )
    torch.cuda.synchronize(device)

    loss = _loss_for_output(output0, rank=0) + _loss_for_output(output1, rank=1)
    loss.backward()
    torch.cuda.synchronize(device)
    if packed_boundary.grad is None:
        raise RuntimeError("segmented reference packed boundary gradient was not produced")
    result = {
        "segmented_packed_boundary": packed_boundary.detach().cpu(),
        "segmented_packed_boundary_grad": packed_boundary.grad.detach().cpu(),
    }
    del model, hidden, local0, local1, output0, output1, loss
    torch.cuda.empty_cache()
    return result


def reference_result(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run the single-process CUDA reference for the full linear-attention sequence."""

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    try:
        qwen35, _ = import_qwen35_modules()
        model = build_tiny_qwen35_linear_text_model(device=device)
        seed_module(model, seed=seed)
        layer = _linear_layer(model)
        _assert_cuda_linear_attention_backend(layer, qwen35)

        hidden = _hidden_states(device=device, requires_grad=True)
        position_embeddings = _position_embeddings(model, hidden)
        output = _first_output(
            layer(
                hidden_states=hidden,
                position_embeddings=position_embeddings,
                attention_mask=None,
                past_key_values=None,
            )
        )
        if tuple(output.shape) != (BATCH, SEQ_LEN, HIDDEN):
            raise RuntimeError(f"reference linear-attention layer returned shape {tuple(output.shape)}")
        loss = _loss_for_output(output)
        loss.backward()
        if hidden.grad is None:
            raise RuntimeError("reference hidden gradient was not produced")

        torch.cuda.synchronize(device)
        result = {
            "output": output.detach().cpu(),
            "loss": loss.detach().cpu(),
            "hidden_grad": hidden.grad.detach().cpu(),
            "param_grads": _require_param_grads(layer),
        }
        result.update(_segmented_reference_boundary_result(seed=seed, device=device))
        del model, hidden, output, loss
        torch.cuda.empty_cache()
        return result
    except Exception as exc:
        raise RuntimeError(
            "Qwen3.5 linear-attention CUDA reference failed; this smoke requires installed CUDA-capable "
            "Qwen3.5/FLA linear-attention kernels and 64-token aligned sequence shards"
        ) from exc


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
    )


def _worker_diagnostics_suffix(result_prefix: str) -> str:
    return smoke_utils.worker_diagnostics_suffix(result_prefix, world_size=WORLD_SIZE)


def linear_attention_handoff_worker(
    rank: int,
    init_method: str,
    result_prefix: str,
    seed: int,
    process_group_timeout_seconds: float,
) -> None:
    """Worker for the two-rank CUDA/NCCL Qwen3.5 linear-attention handoff smoke."""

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
        model = build_tiny_qwen35_linear_text_model(device=device)
        seed_module(model, seed=seed)
        layer = _linear_layer(model)
        _assert_cuda_linear_attention_backend(layer, qwen35)

        stage = "build_inputs"
        hidden = _hidden_states(device=device, requires_grad=False)
        position_embeddings = _position_embeddings(model, hidden)
        start = rank * SHARD_LEN
        end = start + SHARD_LEN
        local_hidden = hidden[:, start:end, :].detach().clone().requires_grad_(True)
        ensure_qwen35_linear_shard_alignment(local_hidden)

        if rank == 0:
            stage = "rank0_forward"
            output, next_conv_context, next_recurrent_state = run_qwen35_decoder_layer_segment(
                layer,
                local_hidden,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            torch.cuda.synchronize(device)
            if next_conv_context is None or next_recurrent_state is None:
                raise RuntimeError("rank 0 linear-attention segment did not return final boundary state")
            packed_boundary = pack_qwen35_linear_boundary_state(next_conv_context, next_recurrent_state)
            packed_boundary.retain_grad()
            trigger = collective_recurrent_state_handoff(
                packed_boundary,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=HANDOFF_ID,
            )
            loss = _loss_for_output(output, rank=rank)

            stage = "rank0_backward"
            (loss + trigger.sum() * 0.0).backward()
            torch.cuda.synchronize(device)
            if local_hidden.grad is None:
                raise RuntimeError("rank 0 local hidden gradient was not produced")
            if packed_boundary.grad is None:
                raise RuntimeError("rank 0 packed boundary gradient was not produced")
            if packed_boundary.grad.detach().abs().max().item() == 0.0:
                raise RuntimeError("rank 0 packed boundary gradient was zero")
            result = {
                "rank": rank,
                "output": output.detach().cpu(),
                "loss": loss.detach().cpu(),
                "hidden_grad": local_hidden.grad.detach().cpu(),
                "packed_boundary": packed_boundary.detach().cpu(),
                "packed_boundary_grad": packed_boundary.grad.detach().cpu(),
                "param_grads": _require_param_grads(layer),
            }
        else:
            stage = "rank1_forward"
            placeholder = torch.empty(
                qwen35_linear_boundary_numel(layer.linear_attn, batch_size=BATCH),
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
                layer.linear_attn,
                received_packed_boundary,
                batch_size=BATCH,
            )
            output, _, _ = run_qwen35_decoder_layer_segment(
                layer,
                local_hidden,
                qwen35=qwen35,
                attention_mask=None,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
            torch.cuda.synchronize(device)
            loss = _loss_for_output(output, rank=rank)

            stage = "rank1_backward"
            loss.backward()
            torch.cuda.synchronize(device)
            if local_hidden.grad is None:
                raise RuntimeError("rank 1 local hidden gradient was not produced")
            if placeholder.grad is None:
                raise RuntimeError("rank 1 boundary placeholder gradient was not produced")
            result = {
                "rank": rank,
                "output": output.detach().cpu(),
                "loss": loss.detach().cpu(),
                "hidden_grad": local_hidden.grad.detach().cpu(),
                "received_packed_boundary": received_packed_boundary.detach().cpu(),
                "placeholder_grad": placeholder.grad.detach().cpu(),
                "param_grads": _require_param_grads(layer),
            }

        stage = "synchronize"
        torch.cuda.synchronize(device)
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
    rendezvous_path = tmp_dir / f"rdzv_qwen35_nccl_linear_attention_handoff_smoke_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(tmp_dir / f"qwen35_nccl_linear_attention_handoff_smoke_{run_id}")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=linear_attention_handoff_worker,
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
                f"Qwen3.5 NCCL linear-attention handoff smoke timed out after {timeout_seconds}s"
                f"{_worker_diagnostics_suffix(result_prefix)}"
            )
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(
                f"Qwen3.5 NCCL linear-attention handoff smoke failed with worker exit codes {bad}"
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
            raise RuntimeError(f"missing Qwen3.5 NCCL linear-attention handoff worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def compare_results(
    reference: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    """Compare sharded Qwen3.5 linear-attention NCCL results against CUDA reference."""

    if len(results) != WORLD_SIZE:
        raise RuntimeError(f"expected {WORLD_SIZE} rank results, got {len(results)}")
    for rank, result in enumerate(results):
        if result["rank"] != rank:
            raise RuntimeError(f"result order mismatch at index {rank}: got rank {result['rank']}")
        start = rank * SHARD_LEN
        end = start + SHARD_LEN
        try:
            torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=rtol, atol=atol)
        except AssertionError as exc:
            raise AssertionError(f"rank {rank} output mismatch") from exc
        try:
            torch.testing.assert_close(result["hidden_grad"], reference["hidden_grad"][:, start:end, :], rtol=rtol, atol=atol)
        except AssertionError as exc:
            raise AssertionError(f"rank {rank} hidden_grad mismatch") from exc

    distributed_loss = results[0]["loss"].clone()
    for result in results[1:]:
        distributed_loss = distributed_loss + result["loss"]
    try:
        torch.testing.assert_close(distributed_loss, reference["loss"], rtol=loss_rtol, atol=loss_atol)
    except AssertionError as exc:
        raise AssertionError("distributed loss sum mismatch") from exc

    try:
        torch.testing.assert_close(results[0]["packed_boundary"], results[1]["received_packed_boundary"], rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise AssertionError("rank 1 received packed boundary mismatch") from exc
    try:
        torch.testing.assert_close(results[0]["packed_boundary"], reference["segmented_packed_boundary"], rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise AssertionError("rank 0 packed boundary mismatch against segmented reference") from exc
    try:
        torch.testing.assert_close(
            results[0]["packed_boundary_grad"],
            reference["segmented_packed_boundary_grad"],
            rtol=rtol,
            atol=atol,
        )
    except AssertionError as exc:
        raise AssertionError("rank 0 packed boundary gradient mismatch against segmented reference") from exc
    torch.testing.assert_close(
        results[1]["placeholder_grad"],
        torch.zeros_like(results[1]["placeholder_grad"]),
        rtol=0.0,
        atol=0.0,
    )

    for result in results:
        if set(result["param_grads"]) != set(reference["param_grads"]):
            raise RuntimeError(f"rank {result['rank']} param grad key mismatch")
    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name].clone()
        for result in results[1:]:
            summed = summed + result["param_grads"][name]
        try:
            torch.testing.assert_close(summed, reference_grad, rtol=rtol, atol=atol)
        except AssertionError as exc:
            raise AssertionError(f"summed parameter gradient mismatch for {name}") from exc

    return {
        "case": "linear_attention_collective_boundary_handoff",
        "status": "passed",
        "loss": float(reference["loss"].item()),
    }


def run_smoke(
    *,
    tmp_dir: Path | None = None,
    timeout_seconds: float = 300.0,
    seed: int = DEFAULT_SEED,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    """Run the CUDA/NCCL Qwen3.5 linear-attention boundary-handoff smoke."""

    check_runtime_requirements()
    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_nccl_linear_attention_handoff_smoke_") as tmp:
            return run_smoke(
                tmp_dir=Path(tmp),
                timeout_seconds=timeout_seconds,
                seed=seed,
                rtol=rtol,
                atol=atol,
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
        "note": "CUDA/NCCL two-rank Qwen3.5 linear-attention boundary-handoff correctness smoke; full-attention CP, multi-layer scheduling, and 128k training are out of scope.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny Qwen3.5 CUDA/NCCL linear-attention boundary-handoff smoke.")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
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
        loss_rtol=args.loss_rtol,
        loss_atol=args.loss_atol,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
