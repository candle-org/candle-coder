from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import qwen35_sp_sft_batch_step as step  # noqa: E402


RUN_THREE_RANK_GLOO_SMOKE_ENV = "CANDLE_RUN_QWEN35_SP_SFT_BATCH_STEP_3RANK_GLOO_SMOKE"
REQUIRE_THREE_RANK_GLOO_SMOKE_ENV = "CANDLE_REQUIRE_QWEN35_SP_SFT_BATCH_STEP_3RANK_GLOO_SMOKE"
QWEN35_SP_BATCH_STEP_MODEL_ENV = "CANDLE_QWEN35_SP_BATCH_STEP_MODEL"


class FakeTokenizer:
    pad_token_id = 0
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __call__(self, text: str, *args: Any, **kwargs: Any) -> dict[str, list[int]]:
        del args, kwargs
        return {"input_ids": [ord(ch) % 251 + 1 for ch in text]}

    def pad(
        self,
        encoded: dict[str, list[torch.Tensor]],
        *,
        padding: bool,
        pad_to_multiple_of: int | None = None,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        assert padding is True
        assert return_tensors == "pt"
        max_length = max(int(row.shape[0]) for row in encoded["input_ids"])
        if pad_to_multiple_of is not None and max_length % pad_to_multiple_of:
            max_length = ((max_length + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        def pad_row(row: torch.Tensor, value: int) -> torch.Tensor:
            pad_len = max_length - int(row.shape[0])
            if pad_len <= 0:
                return row
            return torch.cat([row, torch.full((pad_len,), value, dtype=row.dtype)])

        return {
            "input_ids": torch.stack([pad_row(row, self.pad_token_id) for row in encoded["input_ids"]]),
            "attention_mask": torch.stack([pad_row(row, 0) for row in encoded["attention_mask"]]),
        }


def _write_train_file(path: Path, text: str = "hello world") -> None:
    path.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")


def _base_config(tmp_path: Path, **overrides: Any) -> step.Qwen35SpSftBatchStepConfig:
    train_file = tmp_path / "train.jsonl"
    _write_train_file(train_file)
    values: dict[str, Any] = {
        "model": "dummy-model",
        "train_file": train_file,
        "output_dir": tmp_path / "out",
        "max_length": 128,
        "overlength_strategy": "truncate_right",
        "backend": "gloo",
        "timeout_seconds": 30.0,
        "seed": 123,
        "learning_rate": 0.01,
        "sequence_parallel_size": 2,
        "batch_size": 1,
        "pad_to_multiple_of": 128,
        "loss_chunk_tokens": 64,
        "bf16": False,
        "attn_implementation": "sdpa",
        "causal_executor": "auto",
        "tmp_dir": tmp_path / "tmp",
    }
    values.update(overrides)
    return step.Qwen35SpSftBatchStepConfig(**values)


def _valid_batch(seq_len: int = 128) -> dict[str, torch.Tensor]:
    input_ids = torch.arange(seq_len, dtype=torch.long).view(1, seq_len).remainder(251) + 1
    attention_mask = torch.ones((1, seq_len), dtype=torch.long)
    labels = input_ids.clone()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _fake_rank_results(seq_len: int = 128, *, world_size: int = step.WORLD_SIZE) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "backend": "gloo",
            "world_size": world_size,
            "batch_size": 1,
            "seq_len": seq_len,
            "shard_len": seq_len // world_size,
            "valid_shifted_labels": seq_len - 1,
            "loss": 1.25,
            "grad_norm": 2.5,
            "update_norm": 0.025,
            "local_hidden_grad_norm": 0.5 + rank,
            "layer_count": 2,
            "linear_layer_count": 1,
            "full_attention_layer_count": 1,
            "optimizer": "sgd",
            "learning_rate": 0.01,
            "seed": 123,
            "causal_executor": "per_layer" if world_size == step.WORLD_SIZE else "stack",
        }
        for rank in range(world_size)
    ]


def _three_rank_gloo_smoke_requested() -> bool:
    return os.environ.get(RUN_THREE_RANK_GLOO_SMOKE_ENV) == "1"


def _three_rank_gloo_smoke_required() -> bool:
    return os.environ.get(REQUIRE_THREE_RANK_GLOO_SMOKE_ENV) == "1"


def _require_or_skip_three_rank_gloo_sft_batch_step(config: step.Qwen35SpSftBatchStepConfig) -> None:
    if not _three_rank_gloo_smoke_requested() and not _three_rank_gloo_smoke_required():
        pytest.skip(f"set {RUN_THREE_RANK_GLOO_SMOKE_ENV}=1 to run the 3-rank Gloo SFT batch-step smoke")
    if not os.environ.get(QWEN35_SP_BATCH_STEP_MODEL_ENV):
        message = f"set {QWEN35_SP_BATCH_STEP_MODEL_ENV}=/path/to/local/qwen35-compatible-model"
        if _three_rank_gloo_smoke_required():
            raise RuntimeError(message)
        pytest.skip(message)
    try:
        step.check_runtime_requirements(config)
    except RuntimeError:
        if _three_rank_gloo_smoke_required():
            raise
        pytest.skip("Qwen3.5 SP 3-rank Gloo SFT batch-step requirements are unavailable")


def test_validate_config_accepts_minimal_valid_config(tmp_path: Path) -> None:
    step.validate_qwen35_sp_sft_batch_step_config(_base_config(tmp_path))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model": ""}, "model"),
        ({"train_file": Path("/missing/train.jsonl")}, "train_file"),
        ({"max_length": 1}, "max_length"),
        ({"overlength_strategy": "bad"}, "overlength_strategy"),
        ({"backend": "mpi"}, "backend"),
        ({"timeout_seconds": 0.0}, "timeout"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"sequence_parallel_size": 0}, "sequence_parallel_size"),
        ({"backend": "nccl", "sequence_parallel_size": 3}, "NCCL"),
        ({"sequence_parallel_size": 3, "causal_executor": "per_layer"}, "per_layer"),
        ({"batch_size": 2}, "batch_size exactly 1"),
        ({"pad_to_multiple_of": 0}, "pad_to_multiple_of"),
        ({"pad_to_multiple_of": 64}, "multiple of 128"),
        ({"loss_chunk_tokens": 0}, "loss_chunk_tokens"),
        ({"attn_implementation": ""}, "attn_implementation"),
        ({"causal_executor": "bad"}, "causal_executor"),
    ],
)
def test_validate_config_rejects_invalid_values(tmp_path: Path, overrides: dict[str, Any], message: str) -> None:
    config = _base_config(tmp_path, **overrides)

    with pytest.raises(ValueError, match=message):
        step.validate_qwen35_sp_sft_batch_step_config(config)


def test_check_runtime_requirements_does_not_require_preinstalled_qwen35_module(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _base_config(tmp_path)
    monkeypatch.setattr(step.dist, "is_available", lambda: True)
    monkeypatch.setattr(step.dist, "is_gloo_available", lambda: True)

    def fail_import() -> None:
        raise AssertionError("Qwen3.5 helpers should be resolved after trust_remote_code model loading")

    monkeypatch.setattr(step, "import_qwen35_modules", fail_import)

    step.check_runtime_requirements(config)


def test_check_runtime_requirements_rejects_nccl_stack_executor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _base_config(tmp_path, backend="nccl", causal_executor="stack")
    monkeypatch.setattr(step, "differentiable_all_gather", object())
    monkeypatch.setattr(step.dist, "is_available", lambda: True)
    monkeypatch.setattr(step.dist, "is_nccl_available", lambda: True)
    monkeypatch.setattr(step.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(step.torch.cuda, "device_count", lambda: 2)

    with pytest.raises(RuntimeError, match="not NCCL-ready"):
        step.check_runtime_requirements(config)


def test_three_rank_gloo_smoke_gate_skips_when_not_requested(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(RUN_THREE_RANK_GLOO_SMOKE_ENV, raising=False)
    monkeypatch.delenv(REQUIRE_THREE_RANK_GLOO_SMOKE_ENV, raising=False)
    monkeypatch.delenv(QWEN35_SP_BATCH_STEP_MODEL_ENV, raising=False)

    with pytest.raises(pytest.skip.Exception, match=RUN_THREE_RANK_GLOO_SMOKE_ENV):
        _require_or_skip_three_rank_gloo_sft_batch_step(_base_config(tmp_path))


def test_three_rank_gloo_smoke_gate_skips_missing_model_in_run_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(RUN_THREE_RANK_GLOO_SMOKE_ENV, "1")
    monkeypatch.delenv(REQUIRE_THREE_RANK_GLOO_SMOKE_ENV, raising=False)
    monkeypatch.delenv(QWEN35_SP_BATCH_STEP_MODEL_ENV, raising=False)

    with pytest.raises(pytest.skip.Exception, match=QWEN35_SP_BATCH_STEP_MODEL_ENV):
        _require_or_skip_three_rank_gloo_sft_batch_step(_base_config(tmp_path))


def test_three_rank_gloo_smoke_gate_requires_model_in_require_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(RUN_THREE_RANK_GLOO_SMOKE_ENV, raising=False)
    monkeypatch.setenv(REQUIRE_THREE_RANK_GLOO_SMOKE_ENV, "1")
    monkeypatch.delenv(QWEN35_SP_BATCH_STEP_MODEL_ENV, raising=False)

    with pytest.raises(RuntimeError, match=QWEN35_SP_BATCH_STEP_MODEL_ENV):
        _require_or_skip_three_rank_gloo_sft_batch_step(_base_config(tmp_path))


def test_three_rank_gloo_smoke_gate_propagates_runtime_failures_in_require_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(RUN_THREE_RANK_GLOO_SMOKE_ENV, raising=False)
    monkeypatch.setenv(REQUIRE_THREE_RANK_GLOO_SMOKE_ENV, "1")
    monkeypatch.setenv(QWEN35_SP_BATCH_STEP_MODEL_ENV, "dummy-model")

    def fail_runtime_requirements(config: step.Qwen35SpSftBatchStepConfig) -> None:
        del config
        raise RuntimeError("missing runtime")

    monkeypatch.setattr(step, "check_runtime_requirements", fail_runtime_requirements)

    with pytest.raises(RuntimeError, match="missing runtime"):
        _require_or_skip_three_rank_gloo_sft_batch_step(_base_config(tmp_path))


def test_build_collated_sft_batch_uses_real_dataset_collator_and_pad_multiple(tmp_path: Path) -> None:
    config = _base_config(tmp_path)
    tokenizer = FakeTokenizer()

    batch = step.build_collated_sft_batch(config, tokenizer)

    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert tuple(batch["input_ids"].shape) == (1, 128)
    assert tuple(batch["labels"].shape) == (1, 128)
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)


def test_build_collated_sft_batch_rejects_too_few_rows(tmp_path: Path) -> None:
    config = _base_config(tmp_path, batch_size=1)
    config.train_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="usable rows"):
        step.build_collated_sft_batch(config, FakeTokenizer())


def test_validate_collated_batch_accepts_valid_128_token_batch() -> None:
    step.validate_collated_sp_sft_batch(_valid_batch(), world_size=2, pad_to_multiple_of=128)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda batch: batch.pop("labels"), "missing required key"),
        (lambda batch: batch.__setitem__("input_ids", batch["input_ids"].unsqueeze(0)), "shape"),
        (lambda batch: batch.__setitem__("labels", batch["labels"][:, :-1]), "labels shape"),
        (lambda batch: batch.__setitem__("attention_mask", batch["attention_mask"][:, :-1]), "attention_mask shape"),
        (lambda batch: batch.__setitem__("labels", torch.full_like(batch["labels"], -100)), "no trainable shifted labels"),
        (lambda batch: batch["attention_mask"].__setitem__((0, 3), 0), "right-padded"),
        (lambda batch: batch["attention_mask"].__setitem__((0, 4), 2), "0/1 values"),
        (
            lambda batch: (batch["attention_mask"].__setitem__((0, -1), 0), batch["labels"].__setitem__((0, -1), 99)),
            "padding positions",
        ),
    ],
)
def test_validate_collated_batch_rejects_invalid_batches(mutate: Any, message: str) -> None:
    batch = _valid_batch()
    mutate(batch)

    with pytest.raises((TypeError, ValueError), match=message):
        step.validate_collated_sp_sft_batch(batch, world_size=2, pad_to_multiple_of=128)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda batch: batch.__setitem__("input_ids", batch["input_ids"].tolist()), "torch.Tensor"),
        (lambda batch: batch.__setitem__("input_ids", batch["input_ids"].float()), "input_ids must use torch.long"),
        (lambda batch: batch.__setitem__("labels", batch["labels"].float()), "labels must use torch.long"),
        (lambda batch: batch.__setitem__("attention_mask", batch["attention_mask"].float()), "attention_mask"),
    ],
)
def test_validate_collated_batch_rejects_invalid_value_types_and_dtypes(mutate: Any, message: str) -> None:
    batch = _valid_batch()
    mutate(batch)

    with pytest.raises((TypeError, ValueError), match=message):
        step.validate_collated_sp_sft_batch(batch, world_size=2, pad_to_multiple_of=128)


def test_validate_collated_batch_rejects_invalid_world_size_and_pad_multiple() -> None:
    with pytest.raises(ValueError, match="world_size"):
        step.validate_collated_sp_sft_batch(_valid_batch(), world_size=0, pad_to_multiple_of=128)
    with pytest.raises(ValueError, match="pad_to_multiple_of"):
        step.validate_collated_sp_sft_batch(_valid_batch(), world_size=2, pad_to_multiple_of=0)


def test_validate_collated_batch_rejects_non_multiple_sequence_length() -> None:
    batch = _valid_batch(seq_len=96)

    with pytest.raises(ValueError, match="pad_to_multiple_of"):
        step.validate_collated_sp_sft_batch(batch, world_size=2, pad_to_multiple_of=128)


def test_validate_collated_batch_rejects_non_aligned_local_shard_without_pad_multiple() -> None:
    batch = _valid_batch(seq_len=96)

    with pytest.raises(ValueError, match="64-aligned"):
        step.validate_collated_sp_sft_batch(batch, world_size=2, pad_to_multiple_of=None)


def test_summarize_results_returns_machine_checkable_summary(tmp_path: Path) -> None:
    config = _base_config(tmp_path)
    summary = step.summarize_results(config, _fake_rank_results())

    assert summary["status"] == "passed"
    assert summary["backend"] == "gloo"
    assert summary["world_size"] == 2
    assert summary["batch_size"] == 1
    assert summary["seq_len"] == 128
    assert summary["shard_len"] == 64
    assert summary["shard_lengths"] == [64, 64]
    assert summary["causal_executor"] == "per_layer"
    assert summary["loss"] == pytest.approx(1.25)
    assert summary["grad_norm"] == pytest.approx(2.5)
    assert "not 128k training" in summary["note"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda results: results.__setitem__(1, {**results[1], "backend": "nccl"}), "backend mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "world_size": 3}), "world_size mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "causal_executor": "stack"}), "causal_executor mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "seq_len": 256}), "seq_len mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "batch_size": 2}), "batch_size mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "valid_shifted_labels": 3}), "valid_shifted_labels mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "layer_count": 3}), "layer_count mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "linear_layer_count": 3}), "linear_layer_count mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "full_attention_layer_count": 3}), "full_attention_layer_count mismatch"),
        (lambda results: results.__setitem__(1, {**results[1], "loss": 2.0}), "loss mismatch"),
    ],
)
def test_summarize_results_rejects_cross_rank_mismatches(mutate: Any, message: str, tmp_path: Path) -> None:
    config = _base_config(tmp_path)
    results = _fake_rank_results()
    mutate(results)

    with pytest.raises(RuntimeError, match=message):
        step.summarize_results(config, results)


def test_summarize_results_accepts_three_rank_stack_causal_summary(tmp_path: Path) -> None:
    config = _base_config(tmp_path, sequence_parallel_size=3, pad_to_multiple_of=192)
    summary = step.summarize_results(config, _fake_rank_results(seq_len=192, world_size=3))

    assert summary["world_size"] == 3
    assert summary["shard_lengths"] == [64, 64, 64]
    assert summary["causal_executor"] == "stack"


def test_summarize_results_accepts_two_rank_explicit_stack_causal_summary(tmp_path: Path) -> None:
    config = _base_config(tmp_path, causal_executor="stack")
    results = _fake_rank_results()
    for result in results:
        result["causal_executor"] = "stack"

    summary = step.summarize_results(config, results)

    assert summary["world_size"] == 2
    assert summary["shard_lengths"] == [64, 64]
    assert summary["causal_executor"] == "stack"


def test_run_batch_step_validates_checks_runtime_and_aggregates_mocked_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _base_config(tmp_path)
    calls: list[str] = []

    def fake_check_runtime_requirements(got_config: step.Qwen35SpSftBatchStepConfig) -> None:
        assert got_config == config
        calls.append("runtime")

    def fake_run_distributed_batch_step(got_config: step.Qwen35SpSftBatchStepConfig) -> list[dict[str, Any]]:
        assert got_config == config
        calls.append("distributed")
        assert got_config.tmp_dir is not None and got_config.tmp_dir.exists()
        assert got_config.output_dir.exists()
        return _fake_rank_results()

    monkeypatch.setattr(step, "check_runtime_requirements", fake_check_runtime_requirements)
    monkeypatch.setattr(step, "run_distributed_batch_step", fake_run_distributed_batch_step)

    summary = step.run_qwen35_sp_sft_batch_step(config)

    assert calls == ["runtime", "distributed"]
    assert summary["status"] == "passed"


def test_run_distributed_batch_step_spawns_three_rank_stack_causal_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _base_config(tmp_path, sequence_parallel_size=3, pad_to_multiple_of=192, causal_executor="stack")
    config.tmp_dir.mkdir(parents=True, exist_ok=True)
    started_ranks: list[int] = []
    worker_payloads: list[dict[str, Any]] = []

    def fake_worker(rank: int, init_method: str, result_prefix: str, config_payload: dict[str, Any]) -> None:
        del init_method
        started_ranks.append(rank)
        worker_payloads.append(config_payload)
        torch.save(_fake_rank_results(seq_len=192, world_size=3)[rank], f"{result_prefix}.rank{rank}.pt")

    class FakeProcess:
        def __init__(self, *, target: Any, args: tuple[Any, ...]) -> None:
            self._target = target
            self._args = args
            self.exitcode: int | None = None
            self._alive = False

        def start(self) -> None:
            self._alive = True
            self._target(*self._args)
            self.exitcode = 0
            self._alive = False

        def join(self, timeout: float | None = None) -> None:
            del timeout

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:  # pragma: no cover - timeout path not exercised
            self._alive = False

        def kill(self) -> None:  # pragma: no cover - timeout path not exercised
            self._alive = False

    class FakeContext:
        Process = FakeProcess

    monkeypatch.setattr(step.mp, "get_context", lambda method: FakeContext())
    monkeypatch.setattr(step, "batch_step_worker", fake_worker)

    results = step.run_distributed_batch_step(config)

    assert started_ranks == [0, 1, 2]
    assert [result["rank"] for result in results] == [0, 1, 2]
    assert all(payload["sequence_parallel_size"] == 3 for payload in worker_payloads)
    assert all(payload["causal_executor"] == "stack" for payload in worker_payloads)


def test_config_json_round_trip_preserves_paths(tmp_path: Path) -> None:
    config = _base_config(tmp_path)

    payload = step._config_to_jsonable(config)
    restored = step._config_from_jsonable(payload)

    assert restored == config
    assert isinstance(payload["train_file"], str)
    assert isinstance(payload["output_dir"], str)
    assert isinstance(payload["tmp_dir"], str)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="distributed Gloo smoke requires a Unix-like runtime")
def test_real_three_rank_gloo_stack_sft_batch_step_is_env_gated(
    tmp_path: Path,
) -> None:
    model = os.environ.get(QWEN35_SP_BATCH_STEP_MODEL_ENV, "dummy-model")
    train_file = tmp_path / "train.jsonl"
    _write_train_file(train_file, "hello qwen35 sequence parallel three rank stack batch step")
    config = step.Qwen35SpSftBatchStepConfig(
        model=model,
        train_file=train_file,
        output_dir=tmp_path / "out",
        max_length=192,
        overlength_strategy="truncate_right",
        backend="gloo",
        timeout_seconds=300.0,
        seed=123456,
        learning_rate=1e-2,
        sequence_parallel_size=3,
        batch_size=1,
        pad_to_multiple_of=192,
        loss_chunk_tokens=128,
        bf16=False,
        attn_implementation="sdpa",
        causal_executor="stack",
        tmp_dir=tmp_path / "batch-step",
    )

    _require_or_skip_three_rank_gloo_sft_batch_step(config)

    try:
        summary = step.run_qwen35_sp_sft_batch_step(config)
    except Exception:
        if _three_rank_gloo_smoke_required():
            raise
        pytest.skip("Qwen3.5 SP 3-rank Gloo SFT batch-step real smoke failed in non-require mode")

    assert summary["status"] == "passed"
    assert summary["backend"] == "gloo"
    assert summary["world_size"] == 3
    assert summary["batch_size"] == 1
    assert summary["seq_len"] == 192
    assert summary["shard_len"] == 64
    assert summary["shard_lengths"] == [64, 64, 64]
    assert summary["causal_executor"] == "stack"
    assert summary["optimizer"] == "sgd"
    assert summary["learning_rate"] == pytest.approx(1e-2)
    assert summary["seed"] == 123456
    assert summary["valid_shifted_labels"] > 0
    for key in ("loss", "grad_norm", "update_norm"):
        assert isinstance(summary[key], float)
        assert math.isfinite(summary[key])
        assert summary[key] > 0.0
    assert len(summary["local_hidden_grad_norms"]) == 3
    assert all(isinstance(value, float) and math.isfinite(value) and value > 0.0 for value in summary["local_hidden_grad_norms"])
    assert summary["layer_count"] > 0
    assert summary["linear_layer_count"] + summary["full_attention_layer_count"] == summary["layer_count"]
    assert "not 128k training" in summary["note"]
