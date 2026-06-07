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

from training import qwen35_sp_optimizer_step_smoke as smoke  # noqa: E402
from training.qwen35_sp_optimizer_step_smoke import (  # noqa: E402
    DEFAULT_GRAD_ATOL,
    DEFAULT_GRAD_RTOL,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOSS_ATOL,
    DEFAULT_LOSS_RTOL,
    DEFAULT_PARAM_ATOL,
    DEFAULT_SEED,
    SEQ_LEN,
    WORLD_SIZE,
    parse_args,
    run_smoke,
)

RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE = os.environ.get("CANDLE_RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE") == "1"
REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE = os.environ.get("CANDLE_REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE") == "1"


def _require_or_skip_optimizer_step_smoke() -> None:
    if not RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE and not REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE:
        pytest.skip("set CANDLE_RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE=1 to run the Qwen3.5 SP optimizer-step smoke")
    try:
        smoke.check_runtime_requirements()
    except RuntimeError:
        if REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE:
            raise
        pytest.skip("Qwen3.5 SP optimizer-step smoke requirements are unavailable")


def _fake_reference_and_results() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    param_grads = {
        "model.layers.0.weight": torch.tensor([0.75, -0.5], dtype=torch.float32),
        "lm_head.weight": torch.tensor([0.25], dtype=torch.float32),
    }
    post_step = {
        "model.layers.0.weight": torch.tensor([1.25, -2.0], dtype=torch.float32),
        "lm_head.weight": torch.tensor([0.5], dtype=torch.float32),
    }
    reference = {
        "loss": torch.tensor(0.25, dtype=torch.float32),
        "param_grads": {name: tensor.clone() for name, tensor in param_grads.items()},
        "post_step_state_dict": {name: tensor.clone() for name, tensor in post_step.items()},
        "grad_norm": 1.0,
        "update_norm": 0.5,
    }
    results = []
    for rank in range(WORLD_SIZE):
        results.append(
            {
                "rank": rank,
                "loss": reference["loss"].clone(),
                "param_grads": {name: tensor.clone() for name, tensor in param_grads.items()},
                "post_step_state_dict": {name: tensor.clone() for name, tensor in post_step.items()},
                "grad_norm": 1.0,
                "update_norm": 0.5,
                "local_hidden_grad_norm": 1.0,
                "boundary_grad_norm": 1.0 if rank == 0 else 0.0,
            }
        )
    return reference, results


def test_optimizer_step_smoke_cli_parser_defaults() -> None:
    args = parse_args([])
    assert args.tmp_dir is None
    assert args.timeout_seconds == 300.0
    assert args.seed == DEFAULT_SEED
    assert args.learning_rate == DEFAULT_LEARNING_RATE
    assert args.rtol == DEFAULT_GRAD_RTOL
    assert args.atol == DEFAULT_GRAD_ATOL
    assert args.loss_rtol == DEFAULT_LOSS_RTOL
    assert args.loss_atol == DEFAULT_LOSS_ATOL
    assert args.param_atol == DEFAULT_PARAM_ATOL


def test_optimizer_step_smoke_cli_parser_overrides(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--tmp-dir",
            str(tmp_path),
            "--timeout-seconds",
            "12.5",
            "--seed",
            "77",
            "--learning-rate",
            "0.125",
            "--rtol",
            "0.01",
            "--atol",
            "0.02",
            "--loss-rtol",
            "0.03",
            "--loss-atol",
            "0.04",
            "--param-atol",
            "0.05",
        ]
    )
    assert args.tmp_dir == tmp_path
    assert args.timeout_seconds == 12.5
    assert args.seed == 77
    assert args.learning_rate == 0.125
    assert args.rtol == 0.01
    assert args.atol == 0.02
    assert args.loss_rtol == 0.03
    assert args.loss_atol == 0.04
    assert args.param_atol == 0.05


def test_optimizer_step_smoke_main_forwards_args(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_run_smoke(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"status": "passed", "case": {"status": "passed"}}

    monkeypatch.setattr(smoke, "run_smoke", fake_run_smoke)
    rc = smoke.main(
        [
            "--tmp-dir",
            str(tmp_path),
            "--timeout-seconds",
            "12.5",
            "--seed",
            "77",
            "--learning-rate",
            "0.125",
            "--rtol",
            "0.01",
            "--atol",
            "0.02",
            "--loss-rtol",
            "0.03",
            "--loss-atol",
            "0.04",
            "--param-atol",
            "0.05",
        ]
    )
    assert rc == 0
    assert captured == {
        "tmp_dir": tmp_path,
        "timeout_seconds": 12.5,
        "seed": 77,
        "learning_rate": 0.125,
        "rtol": 0.01,
        "atol": 0.02,
        "loss_rtol": 0.03,
        "loss_atol": 0.04,
        "param_atol": 0.05,
    }
    assert '"status": "passed"' in capsys.readouterr().out


def test_compare_results_accepts_matching_optimizer_step_fixture() -> None:
    reference, results = _fake_reference_and_results()
    summary = smoke.compare_results(reference, results)
    assert summary["status"] == "passed"
    assert summary["case"] == "hybrid_optimizer_step_layer_plan_staged_backward"
    assert summary["loss"] == pytest.approx(0.25)
    assert summary["grad_norm"] == pytest.approx(1.0)
    assert summary["update_norm"] == pytest.approx(0.5)


def test_compare_results_rejects_wrong_result_count() -> None:
    reference, results = _fake_reference_and_results()
    with pytest.raises(RuntimeError, match="expected 2 rank results, got 1"):
        smoke.compare_results(reference, results[:1])


def test_compare_results_rejects_result_order_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["rank"] = 3
    with pytest.raises(RuntimeError, match="result order mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_loss_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["loss"] = results[0]["loss"] + torch.tensor(1.0)
    with pytest.raises(AssertionError):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_param_grad_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["param_grads"] = {"wrong.weight": torch.tensor([1.0])}
    with pytest.raises(RuntimeError, match="param grad key mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_post_step_state_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["post_step_state_dict"] = {"wrong.weight": torch.tensor([1.0])}
    with pytest.raises(RuntimeError, match="post-step state-dict key mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_annotates_param_grad_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["param_grads"]["model.layers.0.weight"] = results[0]["param_grads"]["model.layers.0.weight"] + 1.0
    with pytest.raises(AssertionError, match="rank 0: all-reduced param grad mismatch for model.layers.0.weight"):
        smoke.compare_results(reference, results)


def test_compare_results_annotates_post_step_state_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["post_step_state_dict"]["lm_head.weight"] = results[1]["post_step_state_dict"]["lm_head.weight"] + 1.0
    with pytest.raises(AssertionError, match="rank 1: post-step state mismatch for lm_head.weight"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_zero_reference_diagnostics() -> None:
    reference, results = _fake_reference_and_results()
    reference["grad_norm"] = 0.0
    with pytest.raises(RuntimeError, match="reference optimizer-step diagnostics were zero"):
        smoke.compare_results(reference, results)


@pytest.mark.parametrize(
    ("rank", "field", "message"),
    [
        (0, "grad_norm", "rank 0: all-reduced grad norm was zero"),
        (1, "update_norm", "rank 1: update norm was zero"),
        (1, "local_hidden_grad_norm", "rank 1: local hidden grad norm was zero"),
        (0, "boundary_grad_norm", "rank 0: boundary grad norm was zero"),
    ],
)
def test_compare_results_rejects_zero_result_diagnostics(rank: int, field: str, message: str) -> None:
    reference, results = _fake_reference_and_results()
    results[rank][field] = 0.0
    with pytest.raises(RuntimeError, match=message):
        smoke.compare_results(reference, results)


def test_compare_results_enforces_cross_rank_post_step_equality() -> None:
    reference, results = _fake_reference_and_results()
    key = "lm_head.weight"
    reference["post_step_state_dict"][key] = torch.tensor([0.0])
    results[0]["post_step_state_dict"][key] = torch.tensor([0.04])
    results[1]["post_step_state_dict"][key] = torch.tensor([-0.04])
    with pytest.raises(AssertionError):
        smoke.compare_results(reference, results, param_atol=0.05)


def _patch_run_smoke_dependencies(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    def fake_reference_optimizer_step_result(*, seed: int, learning_rate: float) -> dict[str, Any]:
        captured["reference"] = {"seed": seed, "learning_rate": learning_rate}
        return {"loss": torch.tensor(0.0), "ref": True}

    def fake_run_distributed_case(*, tmp_dir: Path, timeout_seconds: float, seed: int, learning_rate: float) -> list[dict[str, Any]]:
        captured["distributed"] = {
            "tmp_dir": tmp_dir,
            "timeout_seconds": timeout_seconds,
            "seed": seed,
            "learning_rate": learning_rate,
        }
        return [{"rank": 0}, {"rank": 1}]

    def fake_compare_results(
        reference: dict[str, Any],
        results: list[dict[str, Any]],
        *,
        rtol: float,
        atol: float,
        loss_rtol: float,
        loss_atol: float,
        param_atol: float,
    ) -> dict[str, Any]:
        captured["compare"] = {
            "reference": reference,
            "results": results,
            "rtol": rtol,
            "atol": atol,
            "loss_rtol": loss_rtol,
            "loss_atol": loss_atol,
            "param_atol": param_atol,
        }
        return {
            "case": "hybrid_optimizer_step_layer_plan_staged_backward",
            "status": "passed",
            "loss": 1.25,
            "grad_norm": 2.0,
            "update_norm": 0.2,
        }

    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    monkeypatch.setattr(smoke, "reference_optimizer_step_result", fake_reference_optimizer_step_result)
    monkeypatch.setattr(smoke, "run_distributed_case", fake_run_distributed_case)
    monkeypatch.setattr(smoke, "compare_results", fake_compare_results)


def test_run_smoke_orchestrates_optimizer_step_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    _patch_run_smoke_dependencies(monkeypatch, captured)

    summary = run_smoke(
        tmp_dir=tmp_path,
        timeout_seconds=42.0,
        seed=99,
        learning_rate=0.3,
        rtol=0.11,
        atol=0.12,
        loss_rtol=0.13,
        loss_atol=0.14,
        param_atol=0.15,
    )

    assert tmp_path.exists()
    assert captured["reference"] == {"seed": 99, "learning_rate": 0.3}
    assert captured["distributed"] == {
        "tmp_dir": tmp_path,
        "timeout_seconds": 42.0,
        "seed": 99,
        "learning_rate": 0.3,
    }
    assert captured["compare"]["rtol"] == 0.11
    assert captured["compare"]["atol"] == 0.12
    assert captured["compare"]["loss_rtol"] == 0.13
    assert captured["compare"]["loss_atol"] == 0.14
    assert captured["compare"]["param_atol"] == 0.15
    assert summary["status"] == "passed"
    assert summary["backend"] == "gloo"
    assert summary["world_size"] == WORLD_SIZE
    assert summary["seq_len"] == SEQ_LEN
    assert summary["shard_len"] == SEQ_LEN // WORLD_SIZE
    assert summary["optimizer"] == "sgd"
    assert summary["learning_rate"] == 0.3
    assert summary["seed"] == 99
    assert summary["case"]["loss"] == 1.25


def test_run_smoke_forwards_default_tolerances(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    _patch_run_smoke_dependencies(monkeypatch, captured)

    run_smoke(tmp_dir=tmp_path, timeout_seconds=42.0, seed=99)

    assert captured["reference"] == {"seed": 99, "learning_rate": DEFAULT_LEARNING_RATE}
    assert captured["distributed"]["learning_rate"] == DEFAULT_LEARNING_RATE
    assert captured["compare"]["rtol"] == DEFAULT_GRAD_RTOL
    assert captured["compare"]["atol"] == DEFAULT_GRAD_ATOL
    assert captured["compare"]["loss_rtol"] == DEFAULT_LOSS_RTOL
    assert captured["compare"]["loss_atol"] == DEFAULT_LOSS_ATOL
    assert captured["compare"]["param_atol"] == DEFAULT_PARAM_ATOL


def test_run_smoke_temporary_directory_branch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    auto_tmp = tmp_path / "auto_tmp"
    _patch_run_smoke_dependencies(monkeypatch, captured)

    class FakeTemporaryDirectory:
        def __init__(self, prefix: str) -> None:
            self.prefix = prefix

        def __enter__(self) -> str:
            return str(auto_tmp)

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

    monkeypatch.setattr(smoke.tempfile, "TemporaryDirectory", FakeTemporaryDirectory)
    run_smoke(tmp_dir=None, timeout_seconds=5.0, seed=101, learning_rate=0.02)

    assert captured["distributed"]["tmp_dir"] == auto_tmp
    assert captured["distributed"]["timeout_seconds"] == 5.0
    assert captured["distributed"]["seed"] == 101
    assert captured["distributed"]["learning_rate"] == 0.02


def test_optimizer_step_smoke_gate_skips_when_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE", False)
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    with pytest.raises(pytest.skip.Exception, match="CANDLE_RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE"):
        _require_or_skip_optimizer_step_smoke()


def test_optimizer_step_smoke_gate_skips_missing_requirements_in_run_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE", True)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE", False)

    def fail_requirements() -> None:
        raise RuntimeError("missing deps")

    monkeypatch.setattr(smoke, "check_runtime_requirements", fail_requirements)
    with pytest.raises(pytest.skip.Exception, match="requirements are unavailable"):
        _require_or_skip_optimizer_step_smoke()


def test_optimizer_step_smoke_gate_raises_missing_requirements_in_require_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_QWEN35_SP_OPTIMIZER_STEP_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_QWEN35_SP_OPTIMIZER_STEP_SMOKE", True)

    def fail_requirements() -> None:
        raise RuntimeError("missing deps")

    monkeypatch.setattr(smoke, "check_runtime_requirements", fail_requirements)
    with pytest.raises(RuntimeError, match="missing deps"):
        _require_or_skip_optimizer_step_smoke()


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="distributed Gloo smoke requires a Unix-like runtime")
def test_qwen35_sp_optimizer_step_smoke_real_run(tmp_path: Path) -> None:
    _require_or_skip_optimizer_step_smoke()
    summary = run_smoke(tmp_dir=tmp_path, timeout_seconds=300.0)
    assert summary["status"] == "passed"
    assert summary["backend"] == "gloo"
    assert summary["world_size"] == WORLD_SIZE
    assert summary["seq_len"] == SEQ_LEN
    assert summary["shard_len"] == SEQ_LEN // WORLD_SIZE
    assert summary["optimizer"] == "sgd"
    assert summary["case"]["case"] == "hybrid_optimizer_step_layer_plan_staged_backward"
    assert summary["case"]["status"] == "passed"
    assert isinstance(summary["case"]["loss"], float)
    assert isinstance(summary["case"]["grad_norm"], float)
    assert isinstance(summary["case"]["update_norm"], float)
