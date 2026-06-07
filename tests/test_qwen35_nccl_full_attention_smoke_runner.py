from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import qwen35_nccl_full_attention_smoke as smoke  # noqa: E402
from training.qwen35_nccl_full_attention_smoke import (  # noqa: E402
    DEFAULT_ATOL,
    DEFAULT_LOSS_ATOL,
    DEFAULT_LOSS_RTOL,
    DEFAULT_RTOL,
    DEFAULT_SEED,
    parse_args,
    run_smoke,
)

RUN_NCCL_SMOKE = os.environ.get("CANDLE_RUN_NCCL_SMOKE") == "1"
REQUIRE_NCCL_SMOKE = os.environ.get("CANDLE_REQUIRE_NCCL_SMOKE") == "1"


def test_qwen35_nccl_full_attention_smoke_cli_parser_defaults() -> None:
    args = parse_args([])
    assert args.timeout_seconds == 300.0
    assert args.tmp_dir is None
    assert args.seed == DEFAULT_SEED
    assert args.rtol == DEFAULT_RTOL
    assert args.atol == DEFAULT_ATOL
    assert args.loss_rtol == DEFAULT_LOSS_RTOL
    assert args.loss_atol == DEFAULT_LOSS_ATOL


def test_qwen35_nccl_full_attention_smoke_cli_parser_overrides(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--tmp-dir",
            str(tmp_path),
            "--timeout-seconds",
            "123.5",
            "--seed",
            "77",
            "--rtol",
            "0.01",
            "--atol",
            "0.02",
            "--loss-rtol",
            "0.03",
            "--loss-atol",
            "0.04",
        ]
    )
    assert args.tmp_dir == tmp_path
    assert args.timeout_seconds == 123.5
    assert args.seed == 77
    assert args.rtol == 0.01
    assert args.atol == 0.02
    assert args.loss_rtol == 0.03
    assert args.loss_atol == 0.04


def test_qwen35_nccl_full_attention_build_model_restores_fused_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeConfig:
        _attn_implementation: str | None = None

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLayer:
        self_attn = object()

    class FakeModel(torch.nn.Module):
        def __init__(self, config: FakeConfig) -> None:
            super().__init__()
            self.config = config
            self.layers = [FakeLayer()]

        def to(self, *, device: torch.device, dtype: torch.dtype) -> "FakeModel":
            return self

    class FakeQwen35:
        FusedRMSNormGated = object()
        Qwen3_5TextModel = FakeModel

    class FakeQwen35Config:
        Qwen3_5TextConfig = FakeConfig

    original_fused_norm = FakeQwen35.FusedRMSNormGated
    monkeypatch.setattr(smoke, "import_qwen35_modules", lambda: (FakeQwen35, FakeQwen35Config))

    model = smoke.build_tiny_qwen35_full_attention_text_model(device=torch.device("cpu"))

    assert isinstance(model, FakeModel)
    assert FakeQwen35.FusedRMSNormGated is original_fused_norm


def test_qwen35_nccl_full_attention_run_smoke_orchestration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}

    def fake_reference_result(*, seed: int) -> dict[str, Any]:
        calls["reference_seed"] = seed
        return {"ref": True}

    def fake_run_distributed_case(*, tmp_dir: Path, timeout_seconds: float, seed: int) -> list[dict[str, Any]]:
        calls["distributed"] = {"tmp_dir": tmp_dir, "timeout_seconds": timeout_seconds, "seed": seed}
        return [{"rank": 0}, {"rank": 1}]

    def fake_compare_results(
        reference: dict[str, Any],
        results: list[dict[str, Any]],
        *,
        rtol: float,
        atol: float,
        loss_rtol: float,
        loss_atol: float,
    ) -> dict[str, Any]:
        calls["compare"] = {
            "reference": reference,
            "results": results,
            "rtol": rtol,
            "atol": atol,
            "loss_rtol": loss_rtol,
            "loss_atol": loss_atol,
        }
        return {"case": "full_attention_local_output", "status": "passed", "loss": 1.25}

    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    monkeypatch.setattr(smoke, "reference_result", fake_reference_result)
    monkeypatch.setattr(smoke, "run_distributed_case", fake_run_distributed_case)
    monkeypatch.setattr(smoke, "compare_results", fake_compare_results)
    monkeypatch.setattr(smoke.torch.cuda, "device_count", lambda: 2)

    summary = run_smoke(
        tmp_dir=tmp_path,
        timeout_seconds=42.0,
        seed=99,
        rtol=0.11,
        atol=0.12,
        loss_rtol=0.13,
        loss_atol=0.14,
    )

    assert tmp_path.exists()
    assert calls["reference_seed"] == 99
    assert calls["distributed"] == {"tmp_dir": tmp_path, "timeout_seconds": 42.0, "seed": 99}
    assert calls["compare"] == {
        "reference": {"ref": True},
        "results": [{"rank": 0}, {"rank": 1}],
        "rtol": 0.11,
        "atol": 0.12,
        "loss_rtol": 0.13,
        "loss_atol": 0.14,
    }
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == 2
    assert summary["device_count"] == 2
    assert summary["case"]["loss"] == 1.25


def _require_or_skip_full_attention_smoke() -> None:
    if not RUN_NCCL_SMOKE and not REQUIRE_NCCL_SMOKE:
        pytest.skip("set CANDLE_RUN_NCCL_SMOKE=1 to run the heavy Qwen3.5 NCCL full-attention smoke")
    try:
        smoke.check_runtime_requirements()
    except RuntimeError as exc:
        if REQUIRE_NCCL_SMOKE:
            raise
        pytest.skip(str(exc))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.nccl
@pytest.mark.skipif(sys.platform == "win32", reason="NCCL smoke requires a Unix-like distributed runtime")
def test_qwen35_nccl_full_attention_smoke_runner(tmp_path: Path) -> None:
    _require_or_skip_full_attention_smoke()

    summary = run_smoke(tmp_dir=tmp_path, timeout_seconds=300.0)
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == 2
    assert summary["seq_len"] == 8
    assert summary["case"]["case"] == "full_attention_local_output"
    assert summary["case"]["status"] == "passed"
    assert isinstance(summary["case"]["loss"], float)
