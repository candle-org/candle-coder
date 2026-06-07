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

from training import qwen35_nccl_optimizer_step_smoke as smoke  # noqa: E402
from training.qwen35_nccl_optimizer_step_smoke import (  # noqa: E402
    DEFAULT_BOUNDARY_GRAD_ATOL,
    DEFAULT_BOUNDARY_GRAD_RTOL,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOSS_ATOL,
    DEFAULT_LOSS_RTOL,
    DEFAULT_PARAM_GRAD_ATOL,
    DEFAULT_PARAM_GRAD_RTOL,
    DEFAULT_POST_STEP_ATOL,
    DEFAULT_POST_STEP_RTOL,
    DEFAULT_SEED,
    SEQ_LEN,
    SHARD_LEN,
    WORLD_SIZE,
    parse_args,
    run_smoke,
)

RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE = os.environ.get("CANDLE_RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE") == "1"
REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE = os.environ.get("CANDLE_REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE") == "1"


def _require_or_skip_nccl_optimizer_step_smoke() -> None:
    if not RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE and not REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE:
        pytest.skip("set CANDLE_RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE=1 to run the Qwen3.5 NCCL optimizer-step smoke")
    try:
        smoke.check_runtime_requirements()
    except RuntimeError as exc:
        if REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE:
            raise
        pytest.skip(str(exc))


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
        "segmented_loss": torch.tensor(0.25, dtype=torch.float32),
        "segmented_param_grads": {name: tensor.clone() for name, tensor in param_grads.items()},
        "segmented_post_step_state_dict": {name: tensor.clone() for name, tensor in post_step.items()},
        "segmented_grad_norm": 1.0,
        "segmented_update_norm": 0.5,
        "segmented_packed_boundary_grad": torch.tensor([0.5, -0.25, 0.125], dtype=torch.float32),
    }
    results = []
    for rank in range(WORLD_SIZE):
        result: dict[str, Any] = {
            "rank": rank,
            "loss": reference["segmented_loss"].clone(),
            "param_grads": {name: tensor.clone() for name, tensor in param_grads.items()},
            "post_step_state_dict": {name: tensor.clone() for name, tensor in post_step.items()},
            "grad_norm": 1.0,
            "update_norm": 0.5,
            "local_hidden_grad_norm": 1.0,
            "boundary_grad_norm": 1.0 if rank == 0 else 0.0,
        }
        if rank == 0:
            result["packed_boundary_grad"] = reference["segmented_packed_boundary_grad"].clone()
        else:
            result["placeholder_grad"] = torch.zeros_like(reference["segmented_packed_boundary_grad"])
        results.append(result)
    return reference, results


def test_qwen35_nccl_optimizer_step_smoke_constants() -> None:
    assert WORLD_SIZE == 2
    assert SEQ_LEN == 128
    assert SHARD_LEN == 64
    assert smoke.BATCH == 2
    assert smoke.HIDDEN == 32
    assert smoke.VOCAB_SIZE == 64
    assert smoke.FULL_LAYER_IDX == 0
    assert smoke.LINEAR_LAYER_IDX == 1
    assert smoke.HANDOFF_ID == 0


def test_qwen35_nccl_optimizer_step_token_ids_are_deterministic() -> None:
    first = smoke.token_ids()
    second = smoke.token_ids()
    torch.testing.assert_close(first, second)
    assert tuple(first.shape) == (smoke.BATCH, smoke.SEQ_LEN)
    assert first.dtype == torch.long
    assert int(first.min().item()) >= 0
    assert int(first.max().item()) < smoke.VOCAB_SIZE


def test_qwen35_nccl_optimizer_step_smoke_cli_parser_defaults() -> None:
    args = parse_args([])
    assert args.tmp_dir is None
    assert args.timeout_seconds == 300.0
    assert args.seed == DEFAULT_SEED
    assert args.learning_rate == DEFAULT_LEARNING_RATE
    assert args.param_grad_rtol == DEFAULT_PARAM_GRAD_RTOL
    assert args.param_grad_atol == DEFAULT_PARAM_GRAD_ATOL
    assert args.post_step_rtol == DEFAULT_POST_STEP_RTOL
    assert args.post_step_atol == DEFAULT_POST_STEP_ATOL
    assert args.loss_rtol == DEFAULT_LOSS_RTOL
    assert args.loss_atol == DEFAULT_LOSS_ATOL
    assert args.boundary_grad_rtol == DEFAULT_BOUNDARY_GRAD_RTOL
    assert args.boundary_grad_atol == DEFAULT_BOUNDARY_GRAD_ATOL


def test_qwen35_nccl_optimizer_step_smoke_cli_parser_overrides(tmp_path: Path) -> None:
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
            "--param-grad-rtol",
            "0.01",
            "--param-grad-atol",
            "0.02",
            "--post-step-rtol",
            "0.03",
            "--post-step-atol",
            "0.04",
            "--loss-rtol",
            "0.05",
            "--loss-atol",
            "0.06",
            "--boundary-grad-rtol",
            "0.07",
            "--boundary-grad-atol",
            "0.08",
        ]
    )
    assert args.tmp_dir == tmp_path
    assert args.timeout_seconds == 12.5
    assert args.seed == 77
    assert args.learning_rate == 0.125
    assert args.param_grad_rtol == 0.01
    assert args.param_grad_atol == 0.02
    assert args.post_step_rtol == 0.03
    assert args.post_step_atol == 0.04
    assert args.loss_rtol == 0.05
    assert args.loss_atol == 0.06
    assert args.boundary_grad_rtol == 0.07
    assert args.boundary_grad_atol == 0.08


def test_qwen35_nccl_optimizer_step_smoke_main_forwards_args(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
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
            "--param-grad-rtol",
            "0.01",
            "--param-grad-atol",
            "0.02",
            "--post-step-rtol",
            "0.03",
            "--post-step-atol",
            "0.04",
            "--loss-rtol",
            "0.05",
            "--loss-atol",
            "0.06",
            "--boundary-grad-rtol",
            "0.07",
            "--boundary-grad-atol",
            "0.08",
        ]
    )
    assert rc == 0
    assert captured == {
        "tmp_dir": tmp_path,
        "timeout_seconds": 12.5,
        "seed": 77,
        "learning_rate": 0.125,
        "param_grad_rtol": 0.01,
        "param_grad_atol": 0.02,
        "post_step_rtol": 0.03,
        "post_step_atol": 0.04,
        "loss_rtol": 0.05,
        "loss_atol": 0.06,
        "boundary_grad_rtol": 0.07,
        "boundary_grad_atol": 0.08,
    }
    assert '"status": "passed"' in capsys.readouterr().out


def test_compare_results_accepts_matching_nccl_optimizer_step_fixture() -> None:
    reference, results = _fake_reference_and_results()
    summary = smoke.compare_results(reference, results)
    assert summary["status"] == "passed"
    assert summary["case"] == "hybrid_optimizer_step_cuda_segmented_reference"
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


def test_compare_results_rejects_zero_reference_diagnostics() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_grad_norm"] = 0.0
    with pytest.raises(RuntimeError, match="reference optimizer-step diagnostics were zero"):
        smoke.compare_results(reference, results)


@pytest.mark.parametrize(
    "key",
    [
        "segmented_loss",
        "segmented_param_grads",
        "segmented_post_step_state_dict",
        "segmented_grad_norm",
        "segmented_update_norm",
        "segmented_packed_boundary_grad",
    ],
)
def test_compare_results_requires_segmented_optimizer_reference_keys(key: str) -> None:
    reference, results = _fake_reference_and_results()
    del reference[key]

    with pytest.raises(RuntimeError, match=f"segmented optimizer-step reference missing required keys: .*{key}"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_nonfinite_segmented_packed_boundary_grad() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_packed_boundary_grad"] = reference["segmented_packed_boundary_grad"].clone()
    reference["segmented_packed_boundary_grad"][0] = torch.nan

    with pytest.raises(RuntimeError, match="segmented optimizer reference packed boundary gradient contains non-finite values"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_zero_segmented_packed_boundary_grad() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_packed_boundary_grad"] = torch.zeros_like(reference["segmented_packed_boundary_grad"])

    with pytest.raises(RuntimeError, match="segmented optimizer reference packed boundary gradient was zero"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_segmented_full_reference_grad_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_param_grads"]["model.layers.0.weight"] = reference["segmented_param_grads"]["model.layers.0.weight"] + 1.0
    with pytest.raises(AssertionError, match="segmented-vs-full reference parameter gradient.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_segmented_full_reference_post_step_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_post_step_state_dict"]["lm_head.weight"] = reference["segmented_post_step_state_dict"]["lm_head.weight"] + 1.0
    with pytest.raises(AssertionError, match="segmented-vs-full reference post-step state.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_segmented_full_reference_loss_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_loss"] = reference["segmented_loss"] + torch.tensor(1.0)
    results[0]["loss"] = reference["segmented_loss"].clone()
    results[1]["loss"] = reference["segmented_loss"].clone()
    with pytest.raises(AssertionError, match="segmented-vs-full reference loss.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_loss_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["loss"] = results[0]["loss"] + torch.tensor(1.0)
    with pytest.raises(AssertionError, match="rank 0 loss.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_param_grad_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["param_grads"] = {"wrong.weight": torch.tensor([1.0])}
    with pytest.raises(RuntimeError, match="rank 1: param grad key mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_post_step_state_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["post_step_state_dict"] = {"wrong.weight": torch.tensor([1.0])}
    with pytest.raises(RuntimeError, match="rank 1: post-step state-dict key mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_default_param_grad_tolerance_allows_sparse_cuda_drift() -> None:
    reference, results = _fake_reference_and_results()
    key = "model.layers.0.weight"
    results[0]["param_grads"][key] = results[0]["param_grads"][key].clone()
    results[0]["param_grads"][key][0] = results[0]["param_grads"][key][0] + 1.4e-4

    summary = smoke.compare_results(reference, results)
    assert summary["status"] == "passed"


def test_compare_results_annotates_param_grad_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["param_grads"]["model.layers.0.weight"] = results[0]["param_grads"]["model.layers.0.weight"] + 1.0
    with pytest.raises(AssertionError, match="rank 0 all-reduced param grad for model.layers.0.weight.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_annotates_post_step_state_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["post_step_state_dict"]["lm_head.weight"] = results[1]["post_step_state_dict"]["lm_head.weight"] + 1.0
    with pytest.raises(AssertionError, match="rank 1 post-step state for lm_head.weight.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_requires_rank0_packed_boundary_grad_when_reference_has_oracle() -> None:
    reference, results = _fake_reference_and_results()
    del results[0]["packed_boundary_grad"]

    with pytest.raises(RuntimeError, match="rank 0 result must contain packed_boundary_grad"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_packed_boundary_grad_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary_grad"] = results[0]["packed_boundary_grad"] + 1.0

    with pytest.raises(AssertionError, match="rank 0 packed boundary gradient against segmented optimizer reference.*mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_uses_boundary_grad_tolerance() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary_grad"] = reference["segmented_packed_boundary_grad"].clone()
    results[0]["packed_boundary_grad"][0] += 0.04

    summary = smoke.compare_results(reference, results, boundary_grad_atol=0.05)
    assert summary["status"] == "passed"

    with pytest.raises(AssertionError, match="rank 0 packed boundary gradient against segmented optimizer reference.*mismatch"):
        smoke.compare_results(reference, results, boundary_grad_atol=0.01)


def test_compare_results_rejects_nonfinite_rank0_packed_boundary_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary_grad"] = results[0]["packed_boundary_grad"].clone()
    results[0]["packed_boundary_grad"][0] = torch.nan

    with pytest.raises(RuntimeError, match="rank 0 packed boundary gradient contains non-finite values"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_zero_rank0_packed_boundary_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary_grad"] = torch.zeros_like(results[0]["packed_boundary_grad"])

    with pytest.raises(RuntimeError, match="rank 0 packed boundary gradient was zero"):
        smoke.compare_results(reference, results)


def test_compare_results_accepts_zero_rank1_placeholder_grad() -> None:
    reference, results = _fake_reference_and_results()
    assert "placeholder_grad" in results[1]
    assert float(results[1]["placeholder_grad"].detach().double().norm().item()) == 0.0

    summary = smoke.compare_results(reference, results)

    assert summary["status"] == "passed"


def test_compare_results_requires_rank1_placeholder_grad() -> None:
    reference, results = _fake_reference_and_results()
    del results[1]["placeholder_grad"]

    with pytest.raises(RuntimeError, match="rank 1 result must contain placeholder_grad"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_nonzero_rank1_placeholder_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["placeholder_grad"] = results[1]["placeholder_grad"].clone()
    results[1]["placeholder_grad"][0] = 1.0

    with pytest.raises(RuntimeError, match="rank 1 placeholder gradient was non-zero"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_nonfinite_rank1_placeholder_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["placeholder_grad"] = results[1]["placeholder_grad"].clone()
    results[1]["placeholder_grad"][0] = torch.nan

    with pytest.raises(RuntimeError, match="rank 1 placeholder gradient contains non-finite values"):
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


def test_compare_results_enforces_cross_rank_all_reduced_grad_equality() -> None:
    reference, results = _fake_reference_and_results()
    key = "lm_head.weight"
    reference["param_grads"][key] = torch.tensor([0.0])
    reference["segmented_param_grads"][key] = torch.tensor([0.0])
    results[0]["param_grads"][key] = torch.tensor([0.04])
    results[1]["param_grads"][key] = torch.tensor([-0.04])
    with pytest.raises(AssertionError, match="cross-rank all-reduced param grad.*mismatch"):
        smoke.compare_results(reference, results, param_grad_atol=0.05)


def test_compare_results_enforces_cross_rank_post_step_equality() -> None:
    reference, results = _fake_reference_and_results()
    key = "lm_head.weight"
    reference["post_step_state_dict"][key] = torch.tensor([0.0])
    reference["segmented_post_step_state_dict"][key] = torch.tensor([0.0])
    results[0]["post_step_state_dict"][key] = torch.tensor([0.04])
    results[1]["post_step_state_dict"][key] = torch.tensor([-0.04])
    with pytest.raises(AssertionError, match="cross-rank post-step state.*mismatch"):
        smoke.compare_results(reference, results, post_step_atol=0.05)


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
        param_grad_rtol: float,
        param_grad_atol: float,
        post_step_rtol: float,
        post_step_atol: float,
        loss_rtol: float,
        loss_atol: float,
        boundary_grad_rtol: float,
        boundary_grad_atol: float,
    ) -> dict[str, Any]:
        captured["compare"] = {
            "reference": reference,
            "results": results,
            "param_grad_rtol": param_grad_rtol,
            "param_grad_atol": param_grad_atol,
            "post_step_rtol": post_step_rtol,
            "post_step_atol": post_step_atol,
            "loss_rtol": loss_rtol,
            "loss_atol": loss_atol,
            "boundary_grad_rtol": boundary_grad_rtol,
            "boundary_grad_atol": boundary_grad_atol,
        }
        return {
            "case": "hybrid_optimizer_step_cuda_segmented_reference",
            "status": "passed",
            "loss": 1.25,
            "grad_norm": 2.0,
            "update_norm": 0.2,
        }

    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    monkeypatch.setattr(smoke, "reference_optimizer_step_result", fake_reference_optimizer_step_result)
    monkeypatch.setattr(smoke, "run_distributed_case", fake_run_distributed_case)
    monkeypatch.setattr(smoke, "compare_results", fake_compare_results)
    monkeypatch.setattr(smoke.torch.cuda, "device_count", lambda: 2)


def test_run_smoke_orchestrates_nccl_optimizer_step_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    _patch_run_smoke_dependencies(monkeypatch, captured)

    summary = run_smoke(
        tmp_dir=tmp_path,
        timeout_seconds=42.0,
        seed=99,
        learning_rate=0.3,
        param_grad_rtol=0.11,
        param_grad_atol=0.12,
        post_step_rtol=0.13,
        post_step_atol=0.14,
        loss_rtol=0.15,
        loss_atol=0.16,
        boundary_grad_rtol=0.17,
        boundary_grad_atol=0.18,
    )

    assert tmp_path.exists()
    assert captured["reference"] == {"seed": 99, "learning_rate": 0.3}
    assert captured["distributed"] == {
        "tmp_dir": tmp_path,
        "timeout_seconds": 42.0,
        "seed": 99,
        "learning_rate": 0.3,
    }
    assert captured["compare"]["param_grad_rtol"] == 0.11
    assert captured["compare"]["param_grad_atol"] == 0.12
    assert captured["compare"]["post_step_rtol"] == 0.13
    assert captured["compare"]["post_step_atol"] == 0.14
    assert captured["compare"]["loss_rtol"] == 0.15
    assert captured["compare"]["loss_atol"] == 0.16
    assert captured["compare"]["boundary_grad_rtol"] == 0.17
    assert captured["compare"]["boundary_grad_atol"] == 0.18
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == WORLD_SIZE
    assert summary["device_count"] == 2
    assert summary["seq_len"] == SEQ_LEN
    assert summary["shard_len"] == SHARD_LEN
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
    assert captured["compare"]["param_grad_rtol"] == DEFAULT_PARAM_GRAD_RTOL
    assert captured["compare"]["param_grad_atol"] == DEFAULT_PARAM_GRAD_ATOL
    assert captured["compare"]["post_step_rtol"] == DEFAULT_POST_STEP_RTOL
    assert captured["compare"]["post_step_atol"] == DEFAULT_POST_STEP_ATOL
    assert captured["compare"]["loss_rtol"] == DEFAULT_LOSS_RTOL
    assert captured["compare"]["loss_atol"] == DEFAULT_LOSS_ATOL
    assert captured["compare"]["boundary_grad_rtol"] == DEFAULT_BOUNDARY_GRAD_RTOL
    assert captured["compare"]["boundary_grad_atol"] == DEFAULT_BOUNDARY_GRAD_ATOL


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


def test_optimizer_step_check_runtime_requirements_uses_local_import_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_import() -> None:
        raise RuntimeError("optimizer-local import failure")

    monkeypatch.setattr(smoke, "import_qwen35_modules", fail_import)

    with pytest.raises(RuntimeError, match="optimizer-local import failure"):
        smoke.check_runtime_requirements()


def test_optimizer_step_smoke_gate_skips_when_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE", False)
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    with pytest.raises(pytest.skip.Exception, match="CANDLE_RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE"):
        _require_or_skip_nccl_optimizer_step_smoke()


def test_optimizer_step_smoke_gate_skips_missing_requirements_in_run_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE", True)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE", False)

    def fail_requirements() -> None:
        raise RuntimeError("missing deps")

    monkeypatch.setattr(smoke, "check_runtime_requirements", fail_requirements)
    with pytest.raises(pytest.skip.Exception, match="missing deps"):
        _require_or_skip_nccl_optimizer_step_smoke()


def test_optimizer_step_smoke_gate_raises_missing_requirements_in_require_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_QWEN35_NCCL_OPTIMIZER_STEP_SMOKE", True)

    def fail_requirements() -> None:
        raise RuntimeError("missing deps")

    monkeypatch.setattr(smoke, "check_runtime_requirements", fail_requirements)
    with pytest.raises(RuntimeError, match="missing deps"):
        _require_or_skip_nccl_optimizer_step_smoke()


def test_compare_results_rejects_segmented_full_reference_param_grad_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_param_grads"] = {"wrong.weight": torch.tensor([1.0])}

    with pytest.raises(RuntimeError, match="segmented/full reference param grad key mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_segmented_full_reference_post_step_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_post_step_state_dict"] = {"wrong.weight": torch.tensor([1.0])}

    with pytest.raises(RuntimeError, match="segmented/full reference post-step state-dict key mismatch"):
        smoke.compare_results(reference, results)


def test_compare_results_rejects_rank_local_non_sum_reduced_grads() -> None:
    reference, results = _fake_reference_and_results()
    for result in results:
        result["param_grads"] = {name: grad * 0.5 for name, grad in reference["segmented_param_grads"].items()}

    with pytest.raises(AssertionError, match="rank 0 all-reduced param grad for model.layers.0.weight.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_optimizer_step_backend_assert_rejects_cpu_module() -> None:
    module = torch.nn.Linear(2, 2)
    module.linear_attn = module  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="expected a CUDA module"):
        smoke._assert_cuda_linear_attention_backend(module, qwen35=object())


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.nccl
@pytest.mark.skipif(sys.platform == "win32", reason="NCCL smoke requires a Unix-like distributed runtime")
def test_qwen35_nccl_optimizer_step_smoke_real_run(tmp_path: Path) -> None:
    _require_or_skip_nccl_optimizer_step_smoke()
    summary = run_smoke(tmp_dir=tmp_path, timeout_seconds=300.0)
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == WORLD_SIZE
    assert summary["device_count"] >= WORLD_SIZE
    assert summary["seq_len"] == SEQ_LEN
    assert summary["shard_len"] == SHARD_LEN
    assert summary["optimizer"] == "sgd"
    assert summary["learning_rate"] == DEFAULT_LEARNING_RATE
    assert summary["case"]["case"] == "hybrid_optimizer_step_cuda_segmented_reference"
    assert summary["case"]["status"] == "passed"
    assert isinstance(summary["case"]["loss"], float)
    assert isinstance(summary["case"]["grad_norm"], float)
    assert isinstance(summary["case"]["update_norm"], float)
