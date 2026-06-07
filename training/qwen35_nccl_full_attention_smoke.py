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
from training.qwen35_sequence_parallel import qwen35_causal_attention_mask, qwen35_position_embeddings

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]


WORLD_SIZE = 2
BATCH = 2
SEQ_LEN = 8
SHARD_LEN = SEQ_LEN // WORLD_SIZE
HIDDEN = 32
VOCAB_SIZE = 64
FULL_LAYER_IDX = 0
DEFAULT_SEED = 123456
DEFAULT_RTOL = 1e-4
DEFAULT_ATOL = 1e-5
DEFAULT_LOSS_RTOL = 1e-5
DEFAULT_LOSS_ATOL = 1e-5
GRAD_NAMES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
)


def import_qwen35_modules() -> tuple[Any, Any]:
    """Import installed Hugging Face Qwen3.5 modeling/configuration modules."""

    return smoke_utils.import_qwen35_modules(
        "Transformers Qwen3.5 modules are required for this NCCL smoke runner"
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


def seed_module(module: torch.nn.Module, *, seed: int = DEFAULT_SEED) -> None:
    """Deterministically seed tiny CUDA smoke modules from a CPU generator.

    A CPU generator keeps reference and worker parameters byte-identical across
    devices without relying on CUDA RNG state or current-device ordering.
    """

    smoke_utils.seed_module(module, seed=seed)


def build_tiny_qwen35_full_attention_text_model(*, device: torch.device) -> torch.nn.Module:
    """Build a tiny single-full-attention Qwen3.5 text model on ``device``."""

    qwen35, qwen35_config = import_qwen35_modules()
    # Keep this full-attention-only correctness smoke on the unfused eager path
    # without polluting the cached Transformers module for later linear-attention
    # NCCL smokes, which require FusedRMSNormGated to remain available.
    missing = object()
    original_fused_norm = getattr(qwen35, "FusedRMSNormGated", missing)
    try:
        qwen35.FusedRMSNormGated = None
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
            layer_types=["full_attention"],
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        model = qwen35.Qwen3_5TextModel(config).to(device=device, dtype=torch.float32)
    finally:
        if original_fused_norm is missing:
            try:
                delattr(qwen35, "FusedRMSNormGated")
            except AttributeError:
                pass
        else:
            qwen35.FusedRMSNormGated = original_fused_norm
    if not hasattr(model.layers[FULL_LAYER_IDX], "self_attn"):
        raise RuntimeError("NCCL full-attention smoke expected layer 0 to be full_attention")
    model.eval()
    return model


def _attention_module(model: torch.nn.Module) -> torch.nn.Module:
    return model.layers[FULL_LAYER_IDX].self_attn


def _hidden_states(*, device: torch.device, requires_grad: bool) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(240604)
    hidden = (torch.rand((BATCH, SEQ_LEN, HIDDEN), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.to(device=device).detach().requires_grad_(requires_grad)


def _position_embeddings(model: torch.nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return qwen35_position_embeddings(model, hidden_states)


def _attention_mask(*, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return qwen35_causal_attention_mask(seq_len=SEQ_LEN, dtype=dtype, device=device)


def _first_output(result: Any) -> torch.Tensor:
    return smoke_utils.first_output(result)


def _loss_for_output(output: torch.Tensor, *, rank: int | None = None) -> torch.Tensor:
    full_shape = (BATCH, SEQ_LEN, HIDDEN)
    full_weights = torch.linspace(
        -0.5,
        0.5,
        BATCH * SEQ_LEN * HIDDEN,
        dtype=output.dtype,
        device=output.device,
    ).reshape(full_shape)
    if rank is None:
        weights = full_weights
    else:
        start = int(rank) * SHARD_LEN
        weights = full_weights[:, start : start + output.size(1), :]
    return (output * weights).sum() / (BATCH * SEQ_LEN * HIDDEN)


def _require_attention_param_grads(attention: torch.nn.Module) -> dict[str, torch.Tensor]:
    params = dict(attention.named_parameters())
    missing = [name for name in GRAD_NAMES if name not in params]
    if missing:
        raise RuntimeError(f"missing expected Qwen3.5 attention parameters: {missing}")
    grads: dict[str, torch.Tensor] = {}
    for name in GRAD_NAMES:
        param = params[name]
        if param.grad is None:
            raise RuntimeError(f"expected gradient for Qwen3.5 attention parameter {name}, but it was None")
        grads[name] = param.grad.detach().cpu()
    return grads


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
    """Best-effort per-rank diagnostics for opaque NCCL worker failures."""

    smoke_utils.write_worker_diagnostic(
        result_prefix=result_prefix,
        rank=rank,
        stage=stage,
        exc=exc,
        device=device,
    )


def _worker_diagnostics_suffix(result_prefix: str) -> str:
    return smoke_utils.worker_diagnostics_suffix(result_prefix, world_size=WORLD_SIZE)


def reference_result(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run the single-process CUDA reference for the full-attention module."""

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    model = build_tiny_qwen35_full_attention_text_model(device=device)
    seed_module(model, seed=seed)
    attention = _attention_module(model)

    hidden = _hidden_states(device=device, requires_grad=True)
    position_embeddings = _position_embeddings(model, hidden)
    attention_mask = _attention_mask(dtype=hidden.dtype, device=device)
    output = _first_output(
        attention(
            hidden_states=hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=None,
        )
    )
    if tuple(output.shape) != (BATCH, SEQ_LEN, HIDDEN):
        raise RuntimeError(f"reference attention returned shape {tuple(output.shape)}")
    loss = _loss_for_output(output)
    loss.backward()
    if hidden.grad is None:
        raise RuntimeError("reference hidden gradient was not produced")

    torch.cuda.synchronize(device)
    result = {
        "output": output.detach().cpu(),
        "loss": loss.detach().cpu(),
        "hidden_grad": hidden.grad.detach().cpu(),
        "param_grads": _require_attention_param_grads(attention),
    }
    del model, hidden, output, loss
    torch.cuda.empty_cache()
    return result


def nccl_full_attention_worker(
    rank: int,
    init_method: str,
    result_prefix: str,
    seed: int,
    process_group_timeout_seconds: float,
) -> None:
    """Worker for the two-rank CUDA/NCCL local-output full-attention smoke."""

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
        model = build_tiny_qwen35_full_attention_text_model(device=device)
        seed_module(model, seed=seed)
        attention = _attention_module(model)
        state = long_context.ContextParallelState(
            cp_size=WORLD_SIZE,
            cp_rank=rank,
            group_ranks=tuple(range(WORLD_SIZE)),
            group=dist.group.WORLD,
            initialized=True,
        )
        wrapped = long_context.Qwen35LocalOutputContextParallelAttention(attention, state, FULL_LAYER_IDX)
        wrapped.eval()

        stage = "build_inputs"
        hidden = _hidden_states(device=device, requires_grad=False)
        position_embeddings = _position_embeddings(model, hidden)
        attention_mask = _attention_mask(dtype=hidden.dtype, device=device)
        start = rank * SHARD_LEN
        end = start + SHARD_LEN
        local_hidden = hidden[:, start:end, :].detach().clone().requires_grad_(True)

        stage = "forward"
        output = _first_output(
            wrapped(
                hidden_states=local_hidden,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=None,
            )
        )
        if tuple(output.shape) != (BATCH, SHARD_LEN, HIDDEN):
            raise RuntimeError(f"rank {rank} local-output attention returned shape {tuple(output.shape)}")
        loss = _loss_for_output(output, rank=rank)

        stage = "backward"
        loss.backward()
        if local_hidden.grad is None:
            raise RuntimeError(f"rank {rank} local hidden gradient was not produced")

        stage = "synchronize"
        torch.cuda.synchronize(device)
        stage = "barrier"
        dist.barrier(device_ids=[rank])

        stage = "save"
        torch.save(
            {
                "rank": rank,
                "output": output.detach().cpu(),
                "loss": loss.detach().cpu(),
                "hidden_grad": local_hidden.grad.detach().cpu(),
                "param_grads": _require_attention_param_grads(attention),
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    except BaseException as exc:
        _write_worker_diagnostic(result_prefix=result_prefix, rank=rank, stage=stage, exc=exc, device=device)
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def run_distributed_case(
    *,
    tmp_dir: Path,
    timeout_seconds: float,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Launch the two-rank NCCL worker pair and collect CPU-detached results."""

    run_id = f"{os.getpid()}_{time.time_ns()}"
    rendezvous_path = tmp_dir / f"rdzv_qwen35_nccl_full_attention_smoke_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(tmp_dir / f"qwen35_nccl_full_attention_smoke_{run_id}")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=nccl_full_attention_worker,
            args=(rank, init_method, result_prefix, int(seed), float(timeout_seconds)),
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
                f"Qwen3.5 NCCL full-attention smoke timed out after {timeout_seconds}s"
                f"{_worker_diagnostics_suffix(result_prefix)}"
            )
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(
                f"Qwen3.5 NCCL full-attention smoke failed with worker exit codes {bad}"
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
            raise RuntimeError(f"missing Qwen3.5 NCCL full-attention worker result: {path}")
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
    """Compare local-output NCCL results against the single-process CUDA reference."""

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
        "case": "full_attention_local_output",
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
    """Run the CUDA/NCCL full-attention-only correctness smoke."""

    check_runtime_requirements()
    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_nccl_full_attention_smoke_") as tmp:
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
        "batch": BATCH,
        "hidden": HIDDEN,
        "case": case_summary,
        "note": "CUDA/NCCL two-rank full-attention-only local-output CP correctness smoke; recurrent handoff and 128k training are out of scope.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny Qwen3.5 CUDA/NCCL full-attention local-output CP smoke.")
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
