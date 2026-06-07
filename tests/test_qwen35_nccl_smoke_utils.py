from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import qwen35_nccl_smoke_utils as utils  # noqa: E402


def test_import_qwen35_modules_preserves_custom_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_import(name: str) -> Any:
        raise ImportError(f"missing {name}")

    monkeypatch.setattr(utils.importlib, "import_module", fail_import)

    with pytest.raises(RuntimeError, match="custom Qwen3.5 import failure"):
        utils.import_qwen35_modules("custom Qwen3.5 import failure")


def test_seed_module_is_deterministic() -> None:
    left = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4))
    right = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4))

    utils.seed_module(left, seed=123)
    utils.seed_module(right, seed=123)

    for left_param, right_param in zip(left.parameters(), right.parameters(), strict=True):
        torch.testing.assert_close(left_param, right_param, rtol=0.0, atol=0.0)


def test_assert_cuda_linear_attention_backend_rejects_cpu_module() -> None:
    module = torch.nn.Linear(2, 2)
    module.linear_attn = module  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="expected a CUDA module"):
        utils.assert_cuda_linear_attention_backend(module, qwen35=object())


def test_assert_full_attention_local_output_backend_preserves_missing_gather_message() -> None:
    with pytest.raises(RuntimeError, match="requires differentiable_all_gather"):
        utils.assert_full_attention_local_output_backend(
            differentiable_all_gather=None,
            missing_wrapper_message="missing wrapper",
        )


def test_first_output_unwraps_tuple_only() -> None:
    tensor = torch.tensor([1.0])
    assert utils.first_output((tensor, "metadata")) is tensor
    assert utils.first_output(tensor) is tensor


def test_captured_grad_prefers_hook_holder_and_falls_back_to_tensor_grad() -> None:
    tensor = torch.tensor([2.0], requires_grad=True)
    holder_grad = torch.tensor([3.0])
    torch.testing.assert_close(
        utils.captured_grad(tensor, {"grad": holder_grad}, label="hooked"),
        holder_grad,
    )

    (tensor.square().sum()).backward()
    torch.testing.assert_close(utils.captured_grad(tensor, {}, label="fallback"), tensor.grad)

    missing = torch.tensor([1.0], requires_grad=True)
    with pytest.raises(RuntimeError, match="missing gradient was not produced"):
        utils.captured_grad(missing, {}, label="missing")


def test_tensor_diff_summary_and_assert_close_with_summary() -> None:
    actual = torch.tensor([1.0, 4.0])
    expected = torch.tensor([1.0, 2.0])

    summary = utils.tensor_diff_summary(actual, expected, rtol=1e-5, atol=1e-5)
    assert "shape=(2,)" in summary
    assert "max_abs=2" in summary
    assert "mismatch_count=1/2" in summary

    with pytest.raises(AssertionError, match="example mismatch: .*max_abs=2"):
        utils.assert_close_with_summary("example", actual, expected, rtol=1e-5, atol=1e-5)


def test_tensor_diff_summary_handles_nonfinite_values_without_index_error() -> None:
    actual = torch.tensor([float("nan"), float("inf")])
    expected = torch.tensor([0.0, 1.0])

    summary = utils.tensor_diff_summary(actual, expected, rtol=1e-5, atol=1e-5)
    assert "finite=False" in summary
    assert "shape=(2,)" in summary

    with pytest.raises(AssertionError, match="nonfinite contains non-finite values; .*finite=False"):
        utils.assert_close_with_summary("nonfinite", actual, expected, rtol=1e-5, atol=1e-5)


def test_worker_diagnostic_helpers_round_trip_extra_metadata(tmp_path: Path) -> None:
    prefix = str(tmp_path / "worker")
    try:
        raise ValueError("boom")
    except ValueError as exc:
        utils.write_worker_diagnostic(
            result_prefix=prefix,
            rank=1,
            stage="forward",
            exc=exc,
            device=torch.device("cpu"),
            extra={"handoff_ids": [0, 1]},
        )

    path = utils.worker_diagnostic_path(prefix, 1)
    diagnostic = json.loads(path.read_text())
    assert diagnostic["rank"] == 1
    assert diagnostic["stage"] == "forward"
    assert diagnostic["exception_type"] == "ValueError"
    assert diagnostic["exception"] == "boom"
    assert diagnostic["device"] == "cpu"
    assert diagnostic["handoff_ids"] == [0, 1]

    suffix = utils.worker_diagnostics_suffix(prefix, world_size=2)
    assert suffix.startswith("; diagnostics=")
    assert '"handoff_ids": [0, 1]' in suffix


def test_worker_diagnostics_suffix_is_empty_without_diagnostics(tmp_path: Path) -> None:
    assert utils.worker_diagnostics_suffix(str(tmp_path / "missing"), world_size=2) == ""
