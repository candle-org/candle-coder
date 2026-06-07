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

from training import qwen35_nccl_linear_attention_handoff_smoke as smoke  # noqa: E402
from training.qwen35_nccl_linear_attention_handoff_smoke import (  # noqa: E402
    DEFAULT_ATOL,
    DEFAULT_LOSS_ATOL,
    DEFAULT_LOSS_RTOL,
    DEFAULT_RTOL,
    DEFAULT_SEED,
    SHARD_LEN,
    WORLD_SIZE,
    parse_args,
    run_smoke,
)

RUN_NCCL_SMOKE = os.environ.get("CANDLE_RUN_NCCL_SMOKE") == "1"
REQUIRE_NCCL_SMOKE = os.environ.get("CANDLE_REQUIRE_NCCL_SMOKE") == "1"


def test_qwen35_nccl_linear_attention_handoff_smoke_constants() -> None:
    assert WORLD_SIZE == 2
    assert smoke.SEQ_LEN == 128
    assert SHARD_LEN == 64


def test_qwen35_nccl_linear_attention_handoff_smoke_cli_parser_defaults() -> None:
    args = parse_args([])
    assert args.timeout_seconds == 300.0
    assert args.tmp_dir is None
    assert args.seed == DEFAULT_SEED
    assert args.rtol == DEFAULT_RTOL
    assert args.atol == DEFAULT_ATOL
    assert args.loss_rtol == DEFAULT_LOSS_RTOL
    assert args.loss_atol == DEFAULT_LOSS_ATOL


def test_qwen35_nccl_linear_attention_handoff_smoke_cli_parser_overrides(tmp_path: Path) -> None:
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


def test_qwen35_nccl_linear_attention_handoff_compare_results_validates_boundary_gradient() -> None:
    reference = {
        "output": torch.zeros(smoke.BATCH, smoke.SEQ_LEN, smoke.HIDDEN),
        "hidden_grad": torch.zeros(smoke.BATCH, smoke.SEQ_LEN, smoke.HIDDEN),
        "loss": torch.tensor(0.25),
        "segmented_packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
        "segmented_packed_boundary_grad": torch.tensor([0.5, -0.25, 0.125]),
        "param_grads": {"weight": torch.tensor([0.75, -0.5])},
    }
    results = [
        {
            "rank": 0,
            "output": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "hidden_grad": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "loss": torch.tensor(0.1),
            "packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
            "packed_boundary_grad": torch.tensor([0.5, -0.25, 0.125]),
            "param_grads": {"weight": torch.tensor([0.25, -0.75])},
        },
        {
            "rank": 1,
            "output": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "hidden_grad": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "loss": torch.tensor(0.15),
            "received_packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
            "placeholder_grad": torch.zeros(3),
            "param_grads": {"weight": torch.tensor([0.5, 0.25])},
        },
    ]

    summary = smoke.compare_results(reference, results)

    assert summary["status"] == "passed"
    assert summary["case"] == "linear_attention_collective_boundary_handoff"


def test_qwen35_nccl_linear_attention_handoff_compare_results_rejects_bad_boundary_gradient() -> None:
    reference = {
        "output": torch.zeros(smoke.BATCH, smoke.SEQ_LEN, smoke.HIDDEN),
        "hidden_grad": torch.zeros(smoke.BATCH, smoke.SEQ_LEN, smoke.HIDDEN),
        "loss": torch.tensor(0.25),
        "segmented_packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
        "segmented_packed_boundary_grad": torch.tensor([0.5, -0.25, 0.125]),
        "param_grads": {"weight": torch.tensor([0.75, -0.5])},
    }
    results = [
        {
            "rank": 0,
            "output": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "hidden_grad": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "loss": torch.tensor(0.1),
            "packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
            "packed_boundary_grad": torch.tensor([0.0, 0.0, 0.0]),
            "param_grads": {"weight": torch.tensor([0.25, -0.75])},
        },
        {
            "rank": 1,
            "output": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "hidden_grad": torch.zeros(smoke.BATCH, smoke.SHARD_LEN, smoke.HIDDEN),
            "loss": torch.tensor(0.15),
            "received_packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
            "placeholder_grad": torch.zeros(3),
            "param_grads": {"weight": torch.tensor([0.5, 0.25])},
        },
    ]

    with pytest.raises(AssertionError, match="packed boundary gradient mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_linear_attention_handoff_skip_gate_without_run_or_require(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    monkeypatch.setattr(sys.modules[__name__], "RUN_NCCL_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_NCCL_SMOKE", False)

    with pytest.raises(pytest.skip.Exception, match="CANDLE_RUN_NCCL_SMOKE=1"):
        _require_or_skip_linear_handoff_smoke()


def test_qwen35_nccl_linear_attention_handoff_require_mode_reraises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_NCCL_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_NCCL_SMOKE", True)
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: (_ for _ in ()).throw(RuntimeError("no nccl")))

    with pytest.raises(RuntimeError, match="no nccl"):
        _require_or_skip_linear_handoff_smoke()


def test_qwen35_nccl_linear_attention_handoff_run_mode_skips_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_NCCL_SMOKE", True)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_NCCL_SMOKE", False)
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: (_ for _ in ()).throw(RuntimeError("no cuda")))

    with pytest.raises(pytest.skip.Exception, match="no cuda"):
        _require_or_skip_linear_handoff_smoke()


def test_qwen35_nccl_linear_attention_handoff_run_smoke_orchestration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}

    def fake_reference_result(*, seed: int) -> dict[str, Any]:
        calls["reference_seed"] = seed
        return {"ref": True, "loss": 0.0}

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
        return {"case": "linear_attention_collective_boundary_handoff", "status": "passed", "loss": 1.25}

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
        "reference": {"ref": True, "loss": 0.0},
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


def _require_or_skip_linear_handoff_smoke() -> None:
    if not RUN_NCCL_SMOKE and not REQUIRE_NCCL_SMOKE:
        pytest.skip("set CANDLE_RUN_NCCL_SMOKE=1 to run the heavy Qwen3.5 NCCL linear-attention smoke")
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
def test_qwen35_nccl_linear_attention_handoff_smoke_runner(tmp_path: Path) -> None:
    _require_or_skip_linear_handoff_smoke()

    summary = run_smoke(tmp_dir=tmp_path, timeout_seconds=300.0)
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == 2
    assert summary["seq_len"] == 128
    assert summary["shard_len"] == 64
    assert summary["case"]["case"] == "linear_attention_collective_boundary_handoff"
    assert summary["case"]["status"] == "passed"
    assert isinstance(summary["case"]["loss"], float)
