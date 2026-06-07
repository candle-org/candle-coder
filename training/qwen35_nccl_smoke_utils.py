from __future__ import annotations

import importlib
import json
import os
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from training import long_context_qwen35 as long_context

DEFAULT_QWEN35_IMPORT_ERROR = "Transformers Qwen3.5 modules are required for this NCCL smoke runner"


def import_qwen35_modules(
    error_message: str = DEFAULT_QWEN35_IMPORT_ERROR,
) -> tuple[Any, Any]:
    """Import installed Hugging Face Qwen3.5 modeling/configuration modules."""

    try:
        qwen35 = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        qwen35_config = importlib.import_module("transformers.models.qwen3_5.configuration_qwen3_5")
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(error_message) from exc
    return qwen35, qwen35_config


def seed_module(module: torch.nn.Module, *, seed: int = 123456) -> None:
    """Deterministically seed tiny smoke modules from a CPU generator."""

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for name, param in module.named_parameters():
            values = torch.rand(param.shape, generator=gen, dtype=torch.float32)
            if name.endswith("A_log"):
                values = values * 0.2 - 1.0
            elif name.endswith("dt_bias"):
                values = values * 0.2
            elif param.ndim == 1:
                values = values * 0.2 + 0.9
            else:
                values = (values - 0.5) * 0.25
            param.copy_(values.to(device=param.device, dtype=param.dtype))


def assert_cuda_linear_attention_backend(layer: torch.nn.Module, qwen35: Any) -> None:
    """Fail fast unless the layer is using the CUDA/FLA Qwen3.5 linear-attention path."""

    module = getattr(layer, "linear_attn", layer)
    try:
        device = next(module.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("Qwen3.5 linear-attention module has no parameters") from exc
    if device.type != "cuda":
        raise RuntimeError(f"Qwen3.5 linear-attention CUDA smoke expected a CUDA module, got device {device}")

    if getattr(module, "causal_conv1d_fn", None) is None:
        raise RuntimeError("Qwen3.5 linear-attention CUDA smoke expected causal_conv1d_fn to be available")

    chunk_rule = getattr(module, "chunk_gated_delta_rule", None)
    torch_chunk_rule = getattr(qwen35, "torch_chunk_gated_delta_rule", None)
    chunk_rule_name = getattr(chunk_rule, "__name__", "")
    if chunk_rule is None or chunk_rule is torch_chunk_rule or chunk_rule_name == "torch_chunk_gated_delta_rule":
        raise RuntimeError("Qwen3.5 linear-attention CUDA smoke expected the FLA chunk_gated_delta_rule kernel, not the torch fallback")

    fused_norm_cls = getattr(qwen35, "FusedRMSNormGated", None)
    if fused_norm_cls is None:
        raise RuntimeError("Qwen3.5 linear-attention CUDA smoke expected FusedRMSNormGated to be available")
    norm = getattr(module, "norm", None)
    if not isinstance(norm, fused_norm_cls):
        raise RuntimeError(
            "Qwen3.5 linear-attention CUDA smoke expected the fused RMSNorm-gated norm, "
            f"got {type(norm).__name__}"
        )


def assert_full_attention_local_output_backend(
    *,
    differentiable_all_gather: Any,
    missing_wrapper_message: str,
) -> None:
    """Validate shared full-attention local-output CP prerequisites."""

    if differentiable_all_gather is None or long_context.differentiable_all_gather is None:
        raise RuntimeError("Qwen3.5 full-attention CP smoke requires differentiable_all_gather")
    if not hasattr(long_context, "Qwen35LocalOutputContextParallelAttention"):
        raise RuntimeError(missing_wrapper_message)


def first_output(result: Any) -> torch.Tensor:
    """Return the tensor payload from a bare tensor or tuple-like module output."""

    return result[0] if isinstance(result, tuple) else result


def captured_grad(tensor: torch.Tensor, holder: dict[str, torch.Tensor], *, label: str) -> torch.Tensor:
    """Return a captured hook gradient, falling back to ``tensor.grad`` with a clear error."""

    grad = holder.get("grad")
    if grad is None:
        grad = tensor.grad
    if grad is None:
        raise RuntimeError(f"{label} gradient was not produced")
    return grad.detach()


def _unravel_index(flat_index: int, shape: torch.Size) -> tuple[int, ...]:
    if len(shape) == 0:
        return ()
    coords: list[int] = []
    for size in reversed(shape):
        coords.append(flat_index % int(size))
        flat_index //= int(size)
    return tuple(reversed(coords))


def tensor_diff_summary(actual: torch.Tensor, expected: torch.Tensor, *, rtol: float, atol: float) -> str:
    """Summarize tensor mismatch magnitude for smoke-runner assertion errors."""

    actual_detached = actual.detach().cpu()
    expected_detached = expected.detach().cpu()
    if actual_detached.shape != expected_detached.shape:
        return f"shape actual={tuple(actual_detached.shape)} expected={tuple(expected_detached.shape)}"
    diff = (actual_detached - expected_detached).abs()
    denom = expected_detached.abs().clamp_min(1e-12)
    rel = diff / denom
    finite = bool(torch.isfinite(actual_detached).all() and torch.isfinite(expected_detached).all())
    mismatch = diff > (float(atol) + float(rtol) * expected_detached.abs())
    if diff.numel() == 0:
        return f"shape={tuple(actual_detached.shape)} finite={finite} empty tensor"

    flat_diff = diff.reshape(-1)
    flat_finite = torch.isfinite(flat_diff)
    if bool(flat_finite.any().item()):
        finite_positions = torch.nonzero(flat_finite, as_tuple=False).flatten()
        finite_values = flat_diff[finite_positions]
        max_position = int(finite_positions[int(torch.argmax(finite_values).item())].item())
    else:
        max_position = 0
    max_abs = flat_diff[max_position]
    max_index = _unravel_index(max_position, diff.shape)
    actual_at_max = actual_detached.reshape(-1)[max_position]
    expected_at_max = expected_detached.reshape(-1)[max_position]
    return (
        f"shape={tuple(actual_detached.shape)} dtype={actual_detached.dtype} finite={finite} "
        f"max_abs={float(max_abs.item()):.8g} max_rel={float(rel.max().item()):.8g} "
        f"mean_abs={float(diff.mean().item()):.8g} rms_abs={float(diff.square().mean().sqrt().item()):.8g} "
        f"mismatch_count={int(mismatch.sum().item())}/{diff.numel()} max_index={max_index} "
        f"actual_at_max={float(actual_at_max.item()):.8g} "
        f"expected_at_max={float(expected_at_max.item()):.8g}"
    )


def assert_close_with_summary(
    label: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> None:
    """Assert close and attach ``tensor_diff_summary`` to failures."""

    if actual.shape != expected.shape:
        raise AssertionError(f"{label} shape mismatch: actual={tuple(actual.shape)} expected={tuple(expected.shape)}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"{label} dtype mismatch: actual={actual.dtype} expected={expected.dtype}")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError(f"{label} contains non-finite values; {tensor_diff_summary(actual, expected, rtol=rtol, atol=atol)}")
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as exc:
        summary = tensor_diff_summary(actual, expected, rtol=rtol, atol=atol)
        raise AssertionError(f"{label} mismatch: {summary}\n{exc}") from exc


def worker_diagnostic_path(result_prefix: str, rank: int) -> Path:
    """Return the per-rank diagnostic JSON path for an NCCL smoke worker."""

    return Path(f"{result_prefix}.rank{rank}.error.json")


def write_worker_diagnostic(
    *,
    result_prefix: str,
    rank: int,
    stage: str,
    exc: BaseException,
    device: torch.device,
    extra: dict[str, Any] | None = None,
) -> None:
    """Best-effort per-rank diagnostics for opaque NCCL worker failures."""

    diagnostic: dict[str, Any] = {
        "rank": int(rank),
        "pid": os.getpid(),
        "stage": stage,
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        "traceback": traceback.format_exc(),
        "device": str(device),
        "dist_initialized": bool(dist.is_available() and dist.is_initialized()),
    }
    if extra:
        diagnostic.update(extra)
    try:
        diagnostic["cuda_current_device"] = int(torch.cuda.current_device()) if torch.cuda.is_available() else None
        if torch.cuda.is_available() and device.type == "cuda":
            index = int(device.index or 0)
            diagnostic["cuda_memory_allocated"] = int(torch.cuda.memory_allocated(index))
            diagnostic["cuda_memory_reserved"] = int(torch.cuda.memory_reserved(index))
    except Exception as cuda_exc:  # pragma: no cover - diagnostic best effort
        diagnostic["cuda_diagnostic_error"] = f"{type(cuda_exc).__name__}: {cuda_exc}"
    try:
        worker_diagnostic_path(result_prefix, int(rank)).write_text(json.dumps(diagnostic, indent=2, sort_keys=True))
    except Exception:
        pass


def worker_diagnostics_suffix(result_prefix: str, *, world_size: int) -> str:
    """Return the existing sorted JSON diagnostic suffix, or an empty suffix."""

    diagnostics: list[dict[str, Any]] = []
    for rank in range(int(world_size)):
        path = worker_diagnostic_path(result_prefix, rank)
        if not path.exists():
            continue
        try:
            diagnostics.append(json.loads(path.read_text()))
        except Exception as exc:  # pragma: no cover - diagnostic best effort
            diagnostics.append({"rank": rank, "diagnostic_read_error": f"{type(exc).__name__}: {exc}"})
    if not diagnostics:
        return ""
    return "; diagnostics=" + json.dumps(diagnostics, sort_keys=True)


__all__ = [
    "DEFAULT_QWEN35_IMPORT_ERROR",
    "assert_close_with_summary",
    "assert_cuda_linear_attention_backend",
    "assert_full_attention_local_output_backend",
    "captured_grad",
    "first_output",
    "import_qwen35_modules",
    "seed_module",
    "tensor_diff_summary",
    "worker_diagnostic_path",
    "worker_diagnostics_suffix",
    "write_worker_diagnostic",
]
