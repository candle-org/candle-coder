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

from training import qwen35_nccl_hybrid_sequence_parallel_smoke as smoke  # noqa: E402
from training.qwen35_nccl_hybrid_sequence_parallel_smoke import (  # noqa: E402
    DEFAULT_ATOL,
    DEFAULT_BOUNDARY_ATOL,
    DEFAULT_BOUNDARY_GRAD_ATOL,
    DEFAULT_BOUNDARY_GRAD_RTOL,
    DEFAULT_BOUNDARY_RTOL,
    DEFAULT_HIDDEN_GRAD_ATOL,
    DEFAULT_HIDDEN_GRAD_RTOL,
    DEFAULT_LOSS_ATOL,
    DEFAULT_LOSS_RTOL,
    DEFAULT_OUTPUT_ATOL,
    DEFAULT_OUTPUT_RTOL,
    DEFAULT_PARAM_GRAD_ATOL,
    DEFAULT_PARAM_GRAD_RTOL,
    DEFAULT_RTOL,
    DEFAULT_SEED,
    SHARD_LEN,
    WORLD_SIZE,
    parse_args,
    run_smoke,
)

RUN_NCCL_SMOKE = os.environ.get("CANDLE_RUN_NCCL_SMOKE") == "1"
REQUIRE_NCCL_SMOKE = os.environ.get("CANDLE_REQUIRE_NCCL_SMOKE") == "1"


def _fake_reference_and_results() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output = torch.arange(smoke.BATCH * smoke.SEQ_LEN * smoke.HIDDEN, dtype=torch.float32).reshape(
        smoke.BATCH,
        smoke.SEQ_LEN,
        smoke.HIDDEN,
    )
    hidden_after_full = output + 10_000.0
    hidden_grad = output - 10_000.0
    segmented_outputs = [
        output[:, rank * smoke.SHARD_LEN : (rank + 1) * smoke.SHARD_LEN, :].clone()
        for rank in range(smoke.WORLD_SIZE)
    ]
    segmented_output = torch.cat(segmented_outputs, dim=1)
    reference = {
        "output": output,
        "hidden_after_full": hidden_after_full,
        "hidden_grad": hidden_grad,
        "loss": torch.tensor(0.25),
        "segmented_output": segmented_output,
        "segmented_outputs": segmented_outputs,
        "segmented_losses": [torch.tensor(0.1), torch.tensor(0.15)],
        "segmented_loss": torch.tensor(0.25),
        "segmented_hidden_grad": hidden_grad.clone(),
        "segmented_packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
        "segmented_packed_boundary_grad": torch.tensor([0.5, -0.25, 0.125]),
        "segmented_param_grads": {"layers.0.weight": torch.tensor([0.75, -0.5])},
        "param_grads": {"layers.0.weight": torch.tensor([0.75, -0.5])},
    }
    results = [
        {
            "rank": 0,
            "output": segmented_outputs[0].clone(),
            "hidden_after_full": hidden_after_full[:, : smoke.SHARD_LEN, :].clone(),
            "hidden_grad": hidden_grad[:, : smoke.SHARD_LEN, :].clone(),
            "loss": torch.tensor(0.1),
            "packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
            "packed_boundary_grad": torch.tensor([0.5, -0.25, 0.125]),
            "param_grads": {"layers.0.weight": torch.tensor([0.25, -0.75])},
        },
        {
            "rank": 1,
            "output": segmented_outputs[1].clone(),
            "hidden_after_full": hidden_after_full[:, smoke.SHARD_LEN :, :].clone(),
            "hidden_grad": hidden_grad[:, smoke.SHARD_LEN :, :].clone(),
            "loss": torch.tensor(0.15),
            "received_packed_boundary": torch.tensor([1.0, -2.0, 3.0]),
            "placeholder_grad": torch.zeros(3),
            "param_grads": {"layers.0.weight": torch.tensor([0.5, 0.25])},
        },
    ]
    return reference, results


def _require_or_skip_hybrid_smoke() -> None:
    if not RUN_NCCL_SMOKE and not REQUIRE_NCCL_SMOKE:
        pytest.skip("set CANDLE_RUN_NCCL_SMOKE=1 to run the heavy Qwen3.5 NCCL hybrid smoke")
    try:
        smoke.check_runtime_requirements()
    except RuntimeError as exc:
        if REQUIRE_NCCL_SMOKE:
            raise
        pytest.skip(str(exc))


def test_qwen35_nccl_hybrid_sequence_parallel_smoke_constants() -> None:
    assert WORLD_SIZE == 2
    assert smoke.SEQ_LEN == 128
    assert SHARD_LEN == 64
    assert smoke.FULL_LAYER_IDX == 0
    assert smoke.LINEAR_LAYER_IDX == 1


def test_qwen35_nccl_hybrid_sequence_parallel_smoke_cli_parser_defaults() -> None:
    args = parse_args([])
    assert args.timeout_seconds == 300.0
    assert args.tmp_dir is None
    assert args.seed == DEFAULT_SEED
    assert args.rtol == DEFAULT_RTOL
    assert args.atol == DEFAULT_ATOL
    assert args.output_rtol == DEFAULT_OUTPUT_RTOL
    assert args.output_atol == DEFAULT_OUTPUT_ATOL
    assert args.hidden_grad_rtol == DEFAULT_HIDDEN_GRAD_RTOL
    assert args.hidden_grad_atol == DEFAULT_HIDDEN_GRAD_ATOL
    assert args.boundary_rtol == DEFAULT_BOUNDARY_RTOL
    assert args.boundary_atol == DEFAULT_BOUNDARY_ATOL
    assert args.boundary_grad_rtol == DEFAULT_BOUNDARY_GRAD_RTOL
    assert args.boundary_grad_atol == DEFAULT_BOUNDARY_GRAD_ATOL
    assert args.param_grad_rtol == DEFAULT_PARAM_GRAD_RTOL
    assert args.param_grad_atol == DEFAULT_PARAM_GRAD_ATOL
    assert args.loss_rtol == DEFAULT_LOSS_RTOL
    assert args.loss_atol == DEFAULT_LOSS_ATOL


def test_qwen35_nccl_hybrid_sequence_parallel_smoke_cli_parser_overrides(tmp_path: Path) -> None:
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
            "--output-rtol",
            "0.05",
            "--output-atol",
            "0.06",
            "--hidden-grad-rtol",
            "0.07",
            "--hidden-grad-atol",
            "0.08",
            "--boundary-rtol",
            "0.09",
            "--boundary-atol",
            "0.10",
            "--boundary-grad-rtol",
            "0.11",
            "--boundary-grad-atol",
            "0.12",
            "--param-grad-rtol",
            "0.13",
            "--param-grad-atol",
            "0.14",
            "--loss-rtol",
            "0.15",
            "--loss-atol",
            "0.16",
        ]
    )
    assert args.tmp_dir == tmp_path
    assert args.timeout_seconds == 123.5
    assert args.seed == 77
    assert args.rtol == 0.01
    assert args.atol == 0.02
    assert args.output_rtol == 0.05
    assert args.output_atol == 0.06
    assert args.hidden_grad_rtol == 0.07
    assert args.hidden_grad_atol == 0.08
    assert args.boundary_rtol == 0.09
    assert args.boundary_atol == 0.10
    assert args.boundary_grad_rtol == 0.11
    assert args.boundary_grad_atol == 0.12
    assert args.param_grad_rtol == 0.13
    assert args.param_grad_atol == 0.14
    assert args.loss_rtol == 0.15
    assert args.loss_atol == 0.16



def test_qwen35_nccl_hybrid_sequence_parallel_main_forwards_cli_tolerance_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: dict[str, Any] = {}

    def fake_run_smoke(**kwargs: Any) -> dict[str, Any]:
        calls["run_smoke"] = kwargs
        return {"status": "passed"}

    monkeypatch.setattr(smoke, "run_smoke", fake_run_smoke)

    result = smoke.main(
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
            "--output-rtol",
            "0.05",
            "--output-atol",
            "0.06",
            "--hidden-grad-rtol",
            "0.07",
            "--hidden-grad-atol",
            "0.08",
            "--boundary-rtol",
            "0.09",
            "--boundary-atol",
            "0.10",
            "--boundary-grad-rtol",
            "0.11",
            "--boundary-grad-atol",
            "0.12",
            "--param-grad-rtol",
            "0.13",
            "--param-grad-atol",
            "0.14",
            "--loss-rtol",
            "0.15",
            "--loss-atol",
            "0.16",
        ]
    )

    assert result == 0
    assert calls["run_smoke"] == {
        "tmp_dir": tmp_path,
        "timeout_seconds": 123.5,
        "seed": 77,
        "rtol": 0.01,
        "atol": 0.02,
        "output_rtol": 0.05,
        "output_atol": 0.06,
        "hidden_grad_rtol": 0.07,
        "hidden_grad_atol": 0.08,
        "boundary_rtol": 0.09,
        "boundary_atol": 0.10,
        "boundary_grad_rtol": 0.11,
        "boundary_grad_atol": 0.12,
        "param_grad_rtol": 0.13,
        "param_grad_atol": 0.14,
        "loss_rtol": 0.15,
        "loss_atol": 0.16,
    }
    assert '"status": "passed"' in capsys.readouterr().out


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_passes_valid_fixture() -> None:
    reference, results = _fake_reference_and_results()

    summary = smoke.compare_results(reference, results)

    assert summary["status"] == "passed"
    assert summary["case"] == "hybrid_full_attention_linear_attention_staged"
    assert summary["loss"] == pytest.approx(0.25)



@pytest.mark.parametrize(
    "missing_key",
    [
        "segmented_output",
        "segmented_outputs",
        "segmented_losses",
        "segmented_loss",
        "segmented_hidden_grad",
        "segmented_param_grads",
        "segmented_packed_boundary",
        "segmented_packed_boundary_grad",
    ],
)
def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_requires_segmented_oracle_fields(
    missing_key: str,
) -> None:
    reference, results = _fake_reference_and_results()
    del reference[missing_key]

    with pytest.raises(RuntimeError, match=f"reference must contain {missing_key}"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_bad_segmented_output_oracle() -> None:
    reference, results = _fake_reference_and_results()
    bad_rank0 = reference["segmented_outputs"][0] + 1.0
    reference["segmented_outputs"][0] = bad_rank0
    reference["segmented_output"] = torch.cat(reference["segmented_outputs"], dim=1)
    results[0]["output"] = bad_rank0.clone()

    with pytest.raises(AssertionError, match="segmented-vs-full reference output.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_bad_segmented_hidden_grad_oracle() -> None:
    reference, results = _fake_reference_and_results()
    bad_hidden_grad = reference["segmented_hidden_grad"].clone()
    bad_hidden_grad[:, smoke.SHARD_LEN :, :] = bad_hidden_grad[:, smoke.SHARD_LEN :, :] - 1.0
    reference["segmented_hidden_grad"] = bad_hidden_grad
    results[1]["hidden_grad"] = bad_hidden_grad[:, smoke.SHARD_LEN :, :].clone()

    with pytest.raises(AssertionError, match="segmented-vs-full reference hidden_grad.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_bad_segmented_param_grad_oracle() -> None:
    reference, results = _fake_reference_and_results()
    bad_grad = torch.tensor([1.0, -1.0])
    reference["segmented_param_grads"] = {"layers.0.weight": bad_grad}
    results[0]["param_grads"] = {"layers.0.weight": torch.tensor([0.25, -0.75])}
    results[1]["param_grads"] = {"layers.0.weight": torch.tensor([0.75, -0.25])}

    with pytest.raises(AssertionError, match="segmented-vs-full reference parameter gradient.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_rank_output() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["output"] = results[1]["output"].clone()

    with pytest.raises(AssertionError, match="rank 0 output.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_hidden_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["hidden_grad"] = results[0]["hidden_grad"].clone()

    with pytest.raises(AssertionError, match="rank 1 hidden_grad.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_hidden_after_full() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["hidden_after_full"] = results[1]["hidden_after_full"].clone()

    with pytest.raises(AssertionError, match="rank 0 hidden_after_full.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_uses_generic_tolerance_for_hidden_after_full() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["hidden_after_full"] = results[0]["hidden_after_full"] + 2.0

    with pytest.raises(AssertionError, match="rank 0 hidden_after_full.*mismatch"):
        smoke.compare_results(reference, results)

    summary = smoke.compare_results(reference, results, rtol=0.0, atol=2.1)
    assert summary["status"] == "passed"


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_received_boundary() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["received_packed_boundary"] = torch.tensor([1.0, -2.0, 4.0])

    with pytest.raises(AssertionError, match="received packed boundary.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_packed_boundary() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary"] = torch.tensor([1.0, -2.0, 4.0])
    results[1]["received_packed_boundary"] = results[0]["packed_boundary"].clone()

    with pytest.raises(AssertionError, match="packed boundary against segmented hybrid reference.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_uses_output_tolerance_floor_for_packed_boundary() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary"] = results[0]["packed_boundary"] + torch.tensor([0.0, 0.0, 0.05])
    results[1]["received_packed_boundary"] = results[0]["packed_boundary"].clone()

    with pytest.raises(AssertionError, match="packed boundary against segmented hybrid reference.*mismatch"):
        smoke.compare_results(
            reference,
            results,
            output_rtol=0.0,
            output_atol=0.01,
            boundary_rtol=0.0,
            boundary_atol=0.0,
        )

    summary = smoke.compare_results(
        reference,
        results,
        output_rtol=0.0,
        output_atol=0.06,
        boundary_rtol=0.0,
        boundary_atol=0.0,
    )
    assert summary["status"] == "passed"


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_keeps_received_boundary_exact_despite_output_tolerance() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["received_packed_boundary"] = results[1]["received_packed_boundary"] + torch.tensor([0.0, 0.0, 0.001])

    with pytest.raises(AssertionError, match="received packed boundary.*mismatch"):
        smoke.compare_results(reference, results, output_rtol=0.0, output_atol=1.0)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_uses_boundary_tolerance_for_packed_boundary() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary"] = results[0]["packed_boundary"] + torch.tensor([0.0, 0.0, 0.05])
    results[1]["received_packed_boundary"] = results[0]["packed_boundary"].clone()

    summary = smoke.compare_results(
        reference,
        results,
        output_rtol=0.0,
        output_atol=0.01,
        boundary_rtol=0.0,
        boundary_atol=0.06,
    )
    assert summary["status"] == "passed"


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_uses_custom_loss_tolerance_for_rank_losses() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["loss"] = results[0]["loss"] + torch.tensor(5e-4)
    results[1]["loss"] = results[1]["loss"] - torch.tensor(5e-4)

    with pytest.raises(AssertionError, match="rank 0 loss against segmented hybrid reference.*mismatch"):
        smoke.compare_results(reference, results)

    summary = smoke.compare_results(reference, results, loss_rtol=0.0, loss_atol=1e-3)
    assert summary["status"] == "passed"


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_uses_custom_loss_tolerance_for_segmented_loss_sum() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_loss"] = reference["segmented_loss"] + torch.tensor(5e-4)
    reference["loss"] = reference["loss"] + torch.tensor(5e-4)
    results[1]["loss"] = results[1]["loss"] + torch.tensor(5e-4)

    with pytest.raises(AssertionError, match="segmented_losses-vs-segmented_loss reference.*mismatch"):
        smoke.compare_results(reference, results)

    summary = smoke.compare_results(reference, results, loss_rtol=0.0, loss_atol=1e-3)
    assert summary["status"] == "passed"


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_result_order() -> None:
    reference, results = _fake_reference_and_results()
    results = [results[1], results[0]]

    with pytest.raises(RuntimeError, match="result order mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_bad_rank() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["rank"] = 2

    with pytest.raises(RuntimeError, match="result order mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_wrong_result_count() -> None:
    reference, results = _fake_reference_and_results()

    with pytest.raises(RuntimeError, match="expected 2 rank results, got 1"):
        smoke.compare_results(reference, results[:1])


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_segmented_loss_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_losses"] = [torch.tensor(0.1), torch.tensor(0.4)]
    reference["segmented_loss"] = torch.tensor(0.5)
    results[1]["loss"] = torch.tensor(0.4)

    with pytest.raises(AssertionError, match="segmented-vs-full reference loss.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_segmented_losses_sum_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    reference["segmented_losses"] = [torch.tensor(0.1), torch.tensor(0.20)]

    with pytest.raises(AssertionError, match="segmented_losses-vs-segmented_loss reference.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_rank_local_loss_even_when_sum_matches() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["loss"] = torch.tensor(0.05)
    results[1]["loss"] = torch.tensor(0.20)

    with pytest.raises(AssertionError, match="rank 0 loss against segmented hybrid reference.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_boundary_gradient() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["packed_boundary_grad"] = torch.zeros(3)

    with pytest.raises(AssertionError, match="packed boundary gradient.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_double_counted_loss() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["loss"] = reference["loss"].clone()
    results[1]["loss"] = reference["loss"].clone()

    with pytest.raises(AssertionError, match="rank 0 loss against segmented hybrid reference.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_param_key_mismatch() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["param_grads"] = {"wrong.weight": torch.tensor([0.5, 0.25])}

    with pytest.raises(RuntimeError, match="param grad key mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_world_size_scaled_param_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[0]["param_grads"] = {"layers.0.weight": reference["param_grads"]["layers.0.weight"].clone()}
    results[1]["param_grads"] = {"layers.0.weight": reference["param_grads"]["layers.0.weight"].clone()}

    with pytest.raises(AssertionError, match="summed parameter gradient.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_compare_results_rejects_nonzero_placeholder_grad() -> None:
    reference, results = _fake_reference_and_results()
    results[1]["placeholder_grad"] = torch.tensor([0.0, 1.0, 0.0])

    with pytest.raises(AssertionError, match="placeholder_grad.*mismatch"):
        smoke.compare_results(reference, results)


def test_qwen35_nccl_hybrid_sequence_parallel_skip_gate_without_run_or_require(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    monkeypatch.setattr(sys.modules[__name__], "RUN_NCCL_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_NCCL_SMOKE", False)

    with pytest.raises(pytest.skip.Exception, match="CANDLE_RUN_NCCL_SMOKE=1"):
        _require_or_skip_hybrid_smoke()


def test_qwen35_nccl_hybrid_sequence_parallel_require_mode_reraises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_NCCL_SMOKE", False)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_NCCL_SMOKE", True)
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: (_ for _ in ()).throw(RuntimeError("no nccl")))

    with pytest.raises(RuntimeError, match="no nccl"):
        _require_or_skip_hybrid_smoke()


def test_qwen35_nccl_hybrid_sequence_parallel_run_mode_skips_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "RUN_NCCL_SMOKE", True)
    monkeypatch.setattr(sys.modules[__name__], "REQUIRE_NCCL_SMOKE", False)
    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: (_ for _ in ()).throw(RuntimeError("no cuda")))

    with pytest.raises(pytest.skip.Exception, match="no cuda"):
        _require_or_skip_hybrid_smoke()


def test_qwen35_nccl_hybrid_sequence_parallel_backend_assert_rejects_cpu_module() -> None:
    module = torch.nn.Linear(2, 2)
    module.linear_attn = module  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="expected a CUDA module"):
        smoke._assert_cuda_linear_attention_backend(module, qwen35=object())



def _install_run_smoke_orchestration_fakes(monkeypatch: pytest.MonkeyPatch, calls: dict[str, Any]) -> None:
    def fake_reference_result(*, seed: int) -> dict[str, Any]:
        calls["reference_seed"] = seed
        return {"ref": True, "loss": torch.tensor(0.0)}

    def fake_run_distributed_case(*, tmp_dir: Path, timeout_seconds: float, seed: int) -> list[dict[str, Any]]:
        calls["distributed"] = {"tmp_dir": tmp_dir, "timeout_seconds": timeout_seconds, "seed": seed}
        return [{"rank": 0}, {"rank": 1}]

    def fake_compare_results(
        reference: dict[str, Any],
        results: list[dict[str, Any]],
        *,
        rtol: float,
        atol: float,
        output_rtol: float,
        output_atol: float,
        hidden_grad_rtol: float,
        hidden_grad_atol: float,
        boundary_rtol: float,
        boundary_atol: float,
        boundary_grad_rtol: float,
        boundary_grad_atol: float,
        param_grad_rtol: float,
        param_grad_atol: float,
        loss_rtol: float,
        loss_atol: float,
    ) -> dict[str, Any]:
        calls["compare"] = {
            "reference": reference,
            "results": results,
            "rtol": rtol,
            "atol": atol,
            "output_rtol": output_rtol,
            "output_atol": output_atol,
            "hidden_grad_rtol": hidden_grad_rtol,
            "hidden_grad_atol": hidden_grad_atol,
            "boundary_rtol": boundary_rtol,
            "boundary_atol": boundary_atol,
            "boundary_grad_rtol": boundary_grad_rtol,
            "boundary_grad_atol": boundary_grad_atol,
            "param_grad_rtol": param_grad_rtol,
            "param_grad_atol": param_grad_atol,
            "loss_rtol": loss_rtol,
            "loss_atol": loss_atol,
        }
        return {"case": "hybrid_full_attention_linear_attention_staged", "status": "passed", "loss": 1.25}

    monkeypatch.setattr(smoke, "check_runtime_requirements", lambda: None)
    monkeypatch.setattr(smoke, "reference_result", fake_reference_result)
    monkeypatch.setattr(smoke, "run_distributed_case", fake_run_distributed_case)
    monkeypatch.setattr(smoke, "compare_results", fake_compare_results)
    monkeypatch.setattr(smoke.torch.cuda, "device_count", lambda: 2)


def test_qwen35_nccl_hybrid_sequence_parallel_run_smoke_orchestration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: dict[str, Any] = {}
    _install_run_smoke_orchestration_fakes(monkeypatch, calls)

    summary = run_smoke(
        tmp_dir=tmp_path,
        timeout_seconds=42.0,
        seed=99,
        rtol=0.11,
        atol=0.12,
        output_rtol=0.13,
        output_atol=0.14,
        hidden_grad_rtol=0.15,
        hidden_grad_atol=0.16,
        boundary_rtol=0.17,
        boundary_atol=0.18,
        boundary_grad_rtol=0.19,
        boundary_grad_atol=0.20,
        param_grad_rtol=0.21,
        param_grad_atol=0.22,
        loss_rtol=0.23,
        loss_atol=0.24,
    )

    assert tmp_path.exists()
    assert calls["reference_seed"] == 99
    assert calls["distributed"] == {"tmp_dir": tmp_path, "timeout_seconds": 42.0, "seed": 99}
    assert calls["compare"] == {
        "reference": {"ref": True, "loss": torch.tensor(0.0)},
        "results": [{"rank": 0}, {"rank": 1}],
        "rtol": 0.11,
        "atol": 0.12,
        "output_rtol": 0.13,
        "output_atol": 0.14,
        "hidden_grad_rtol": 0.15,
        "hidden_grad_atol": 0.16,
        "boundary_rtol": 0.17,
        "boundary_atol": 0.18,
        "boundary_grad_rtol": 0.19,
        "boundary_grad_atol": 0.20,
        "param_grad_rtol": 0.21,
        "param_grad_atol": 0.22,
        "loss_rtol": 0.23,
        "loss_atol": 0.24,
    }
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == 2
    assert summary["device_count"] == 2
    assert summary["case"]["loss"] == 1.25


def test_qwen35_nccl_hybrid_sequence_parallel_run_smoke_orchestration_forwards_default_tolerances(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: dict[str, Any] = {}
    _install_run_smoke_orchestration_fakes(monkeypatch, calls)

    summary = run_smoke(tmp_dir=tmp_path, timeout_seconds=42.0, seed=99)

    assert summary["status"] == "passed"
    assert calls["reference_seed"] == 99
    assert calls["distributed"] == {"tmp_dir": tmp_path, "timeout_seconds": 42.0, "seed": 99}
    assert calls["compare"] == {
        "reference": {"ref": True, "loss": torch.tensor(0.0)},
        "results": [{"rank": 0}, {"rank": 1}],
        "rtol": DEFAULT_RTOL,
        "atol": DEFAULT_ATOL,
        "output_rtol": DEFAULT_OUTPUT_RTOL,
        "output_atol": DEFAULT_OUTPUT_ATOL,
        "hidden_grad_rtol": DEFAULT_HIDDEN_GRAD_RTOL,
        "hidden_grad_atol": DEFAULT_HIDDEN_GRAD_ATOL,
        "boundary_rtol": DEFAULT_BOUNDARY_RTOL,
        "boundary_atol": DEFAULT_BOUNDARY_ATOL,
        "boundary_grad_rtol": DEFAULT_BOUNDARY_GRAD_RTOL,
        "boundary_grad_atol": DEFAULT_BOUNDARY_GRAD_ATOL,
        "param_grad_rtol": DEFAULT_PARAM_GRAD_RTOL,
        "param_grad_atol": DEFAULT_PARAM_GRAD_ATOL,
        "loss_rtol": DEFAULT_LOSS_RTOL,
        "loss_atol": DEFAULT_LOSS_ATOL,
    }


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.nccl
@pytest.mark.skipif(sys.platform == "win32", reason="NCCL smoke requires a Unix-like distributed runtime")
def test_qwen35_nccl_hybrid_sequence_parallel_smoke_runner(tmp_path: Path) -> None:
    _require_or_skip_hybrid_smoke()

    summary = run_smoke(tmp_dir=tmp_path, timeout_seconds=300.0)
    assert summary["status"] == "passed"
    assert summary["backend"] == "nccl"
    assert summary["world_size"] == 2
    assert summary["seq_len"] == 128
    assert summary["shard_len"] == 64
    assert summary["case"]["case"] == "hybrid_full_attention_linear_attention_staged"
    assert summary["case"]["status"] == "passed"
    assert isinstance(summary["case"]["loss"], float)
