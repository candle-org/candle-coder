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
from training.sequence_parallel_primitives import collective_recurrent_state_handoff


WORLD_SIZE = 2
BATCH = 2
STATE_DIM = 3
TOKEN_DIM = 4
DEFAULT_SEED = 123456
DEFAULT_RTOL = 1e-5
DEFAULT_ATOL = 1e-6
DEFAULT_LOSS_RTOL = 1e-6
DEFAULT_LOSS_ATOL = 1e-6


def check_runtime_requirements() -> None:
    """Validate this smoke runner's intentionally narrow CUDA/NCCL target."""

    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_nccl_available():
        raise RuntimeError("NCCL backend is unavailable")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() < WORLD_SIZE:
        raise RuntimeError(f"at least {WORLD_SIZE} CUDA devices are required, got {torch.cuda.device_count()}")


def _seeded_cpu_tensor(shape: tuple[int, ...], *, seed: int, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return (torch.rand(shape, generator=gen, dtype=torch.float32) - 0.5) * float(scale)


def _toy_tensors(*, device: torch.device, seed: int = DEFAULT_SEED, requires_grad: bool) -> dict[str, torch.Tensor]:
    """Deterministic tiny tensors shared by reference and distributed workers."""

    tensors = {
        "source_leaf": _seeded_cpu_tensor((BATCH, STATE_DIM), seed=seed + 1, scale=0.7),
        "source_w": _seeded_cpu_tensor((STATE_DIM, STATE_DIM), seed=seed + 2, scale=0.5),
        "dest_token": _seeded_cpu_tensor((BATCH, TOKEN_DIM), seed=seed + 3, scale=0.6),
        "dest_w": _seeded_cpu_tensor((TOKEN_DIM, STATE_DIM), seed=seed + 4, scale=0.5),
        "loss_w": _seeded_cpu_tensor((STATE_DIM,), seed=seed + 5, scale=0.9),
    }
    moved = {name: tensor.to(device=device) for name, tensor in tensors.items()}
    if requires_grad:
        moved["source_leaf"] = moved["source_leaf"].detach().requires_grad_(True)
        moved["source_w"] = moved["source_w"].detach().requires_grad_(True)
        moved["dest_w"] = moved["dest_w"].detach().requires_grad_(True)
    return moved


def _source_state(source_leaf: torch.Tensor, source_w: torch.Tensor) -> torch.Tensor:
    return torch.tanh(source_leaf @ source_w)


def _dest_forward(received_state: torch.Tensor, dest_token: torch.Tensor, dest_w: torch.Tensor) -> torch.Tensor:
    return torch.tanh(received_state + dest_token @ dest_w)


def _loss(final_state: torch.Tensor, loss_w: torch.Tensor) -> torch.Tensor:
    return (final_state * loss_w).sum() / final_state.numel() + final_state.square().mean() * 0.05


def reference_result(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run the single-process CUDA reference for the toy recurrent boundary."""

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    tensors = _toy_tensors(device=device, seed=seed, requires_grad=True)
    state = _source_state(tensors["source_leaf"], tensors["source_w"])
    state.retain_grad()
    final_state = _dest_forward(state, tensors["dest_token"], tensors["dest_w"])
    loss = _loss(final_state, tensors["loss_w"])
    loss.backward()
    for name in ("source_leaf", "source_w", "dest_w"):
        if tensors[name].grad is None:
            raise RuntimeError(f"reference did not produce gradient for {name}")
    if state.grad is None:
        raise RuntimeError("reference did not produce gradient for source state")
    torch.cuda.synchronize(device)
    result = {
        "received_state": state.detach().cpu(),
        "source_state_grad": state.grad.detach().cpu(),
        "final_state": final_state.detach().cpu(),
        "loss": loss.detach().cpu(),
        "source_leaf_grad": tensors["source_leaf"].grad.detach().cpu(),
        "source_w_grad": tensors["source_w"].grad.detach().cpu(),
        "dest_w_grad": tensors["dest_w"].grad.detach().cpu(),
    }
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
    )


def _worker_diagnostics_suffix(result_prefix: str) -> str:
    return smoke_utils.worker_diagnostics_suffix(result_prefix, world_size=WORLD_SIZE)


def recurrent_handoff_worker(
    rank: int,
    init_method: str,
    result_prefix: str,
    seed: int,
    process_group_timeout_seconds: float,
) -> None:
    """Worker for the two-rank CUDA/NCCL collective recurrent-handoff smoke."""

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

        stage = "build_tensors"
        tensors = _toy_tensors(device=device, seed=seed, requires_grad=True)

        if rank == 0:
            stage = "source_forward"
            source_state = _source_state(tensors["source_leaf"], tensors["source_w"])
            source_state.retain_grad()
            trigger = collective_recurrent_state_handoff(
                source_state,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=0,
            )
            loss = trigger.sum() * 0.0

            stage = "source_backward"
            loss.backward()
            if tensors["source_leaf"].grad is None or tensors["source_w"].grad is None:
                raise RuntimeError("source gradients were not produced")
            if source_state.grad is None:
                raise RuntimeError("source state gradient was not produced")

            result = {
                "rank": rank,
                "source_state": source_state.detach().cpu(),
                "source_state_grad": source_state.grad.detach().cpu(),
                "source_leaf_grad": tensors["source_leaf"].grad.detach().cpu(),
                "source_w_grad": tensors["source_w"].grad.detach().cpu(),
                "loss": loss.detach().cpu(),
            }
        else:
            stage = "destination_forward"
            placeholder = torch.empty((BATCH, STATE_DIM), dtype=torch.float32, device=device, requires_grad=True)
            received = collective_recurrent_state_handoff(
                placeholder,
                src_rank=0,
                dst_rank=1,
                group=dist.group.WORLD,
                handoff_id=0,
            )
            final_state = _dest_forward(received, tensors["dest_token"], tensors["dest_w"])
            loss = _loss(final_state, tensors["loss_w"])

            stage = "destination_backward"
            loss.backward()
            if placeholder.grad is None:
                raise RuntimeError("destination placeholder gradient was not produced")
            if tensors["dest_w"].grad is None:
                raise RuntimeError("destination parameter gradient was not produced")

            result = {
                "rank": rank,
                "received_state": received.detach().cpu(),
                "final_state": final_state.detach().cpu(),
                "loss": loss.detach().cpu(),
                "placeholder_grad": placeholder.grad.detach().cpu(),
                "dest_w_grad": tensors["dest_w"].grad.detach().cpu(),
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
            dist.destroy_process_group()


def run_distributed_case(
    *,
    tmp_dir: Path,
    timeout_seconds: float,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Launch the two-rank NCCL worker pair and collect CPU-detached results."""

    run_id = f"{os.getpid()}_{time.time_ns()}"
    rendezvous_path = tmp_dir / f"rdzv_qwen35_nccl_recurrent_handoff_smoke_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(tmp_dir / f"qwen35_nccl_recurrent_handoff_smoke_{run_id}")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=recurrent_handoff_worker,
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
                f"Qwen3.5 NCCL recurrent-handoff smoke timed out after {timeout_seconds}s"
                f"{_worker_diagnostics_suffix(result_prefix)}"
            )
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(
                f"Qwen3.5 NCCL recurrent-handoff smoke failed with worker exit codes {bad}"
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
            raise RuntimeError(f"missing Qwen3.5 NCCL recurrent-handoff worker result: {path}")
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
    """Compare collective NCCL recurrent handoff results against the CUDA reference."""

    if len(results) != WORLD_SIZE:
        raise RuntimeError(f"expected {WORLD_SIZE} rank results, got {len(results)}")
    rank0, rank1 = results
    if rank0["rank"] != 0 or rank1["rank"] != 1:
        raise RuntimeError(f"unexpected result ranks: {[item['rank'] for item in results]}")

    checks = [
        ("rank0 source_state", rank0["source_state"], reference["received_state"], rtol, atol),
        ("rank1 received_state", rank1["received_state"], reference["received_state"], rtol, atol),
        ("rank0 source_state_grad", rank0["source_state_grad"], reference["source_state_grad"], rtol, atol),
        ("rank1 final_state", rank1["final_state"], reference["final_state"], rtol, atol),
        ("rank0 source_leaf_grad", rank0["source_leaf_grad"], reference["source_leaf_grad"], rtol, atol),
        ("rank0 source_w_grad", rank0["source_w_grad"], reference["source_w_grad"], rtol, atol),
        ("rank1 dest_w_grad", rank1["dest_w_grad"], reference["dest_w_grad"], rtol, atol),
        ("rank1 placeholder_grad", rank1["placeholder_grad"], torch.zeros_like(rank1["placeholder_grad"]), rtol, atol),
        ("rank1 loss", rank1["loss"], reference["loss"], loss_rtol, loss_atol),
    ]
    for label, got, expected, check_rtol, check_atol in checks:
        try:
            torch.testing.assert_close(got, expected, rtol=check_rtol, atol=check_atol)
        except AssertionError as exc:
            raise AssertionError(f"{label} mismatch") from exc

    return {
        "case": "collective_recurrent_handoff",
        "status": "passed",
        "loss": float(reference["loss"].item()),
    }


def run_smoke(
    *,
    tmp_dir: Path | None = None,
    timeout_seconds: float = 120.0,
    seed: int = DEFAULT_SEED,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    """Run the CUDA/NCCL collective recurrent-handoff correctness smoke."""

    check_runtime_requirements()
    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_nccl_recurrent_handoff_smoke_") as tmp:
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
        "batch": BATCH,
        "state_dim": STATE_DIM,
        "token_dim": TOKEN_DIM,
        "case": case_summary,
        "note": "CUDA/NCCL two-rank collective recurrent-handoff toy correctness smoke; Qwen3.5 linear-attention integration and 128k training are out of scope.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny CUDA/NCCL collective recurrent-handoff smoke.")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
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
