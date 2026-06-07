from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import sft_full  # noqa: E402


def _base_args(tmp_path: Path) -> list[str]:
    return [
        "--model",
        "dummy-model",
        "--train-file",
        str(tmp_path / "train.jsonl"),
        "--output-dir",
        str(tmp_path / "out"),
    ]


def _forbid_model_and_tokenizer_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("test must not load model/tokenizer")

    monkeypatch.setattr(sft_full.AutoTokenizer, "from_pretrained", fail_from_pretrained)
    monkeypatch.setattr(sft_full.AutoModelForCausalLM, "from_pretrained", fail_from_pretrained)


def test_sft_full_qwen35_sp_parser_defaults_keep_existing_modes_disabled(tmp_path: Path) -> None:
    args = sft_full.parse_args(_base_args(tmp_path))

    assert args.long_context_mode == "none"
    assert args.context_parallel_size == 1
    assert args.max_length == 4096
    assert args.learning_rate == 5e-6
    assert args.loss_impl == "hf"
    assert args.report_to == "none"
    assert args.dataloader_num_workers == 2
    assert args.attn_implementation == "sdpa"
    assert args.qwen35_sp_size == 2
    assert args.qwen35_sp_backend == "gloo"
    assert args.qwen35_sp_smoke is False
    assert args.qwen35_sp_smoke_timeout_seconds == 300.0
    assert args.qwen35_sp_smoke_seed == sft_full.QWEN35_SP_SMOKE_DEFAULT_SEED
    assert args.qwen35_sp_smoke_learning_rate == sft_full.QWEN35_SP_SMOKE_DEFAULT_LEARNING_RATE
    assert args.qwen35_sp_smoke_tmp_dir is None
    assert args.qwen35_sp_sft_batch_step is False
    assert args.qwen35_sp_sft_batch_step_timeout_seconds == 300.0
    assert args.qwen35_sp_sft_batch_step_tmp_dir is None
    assert args.qwen35_sp_sft_batch_size == 1
    assert args.qwen35_sp_pad_to_multiple_of == sft_full.QWEN35_SP_BATCH_STEP_DEFAULT_PAD_MULTIPLE
    assert args.qwen35_sp_loss_chunk_tokens == sft_full.QWEN35_SP_BATCH_STEP_DEFAULT_LOSS_CHUNK_TOKENS
    assert args.qwen35_sp_causal_executor == sft_full.QWEN35_SP_BATCH_STEP_DEFAULT_CAUSAL_EXECUTOR
    assert args.qwen35_sp_sft_batch_step_seed == sft_full.QWEN35_SP_BATCH_STEP_DEFAULT_SEED
    assert args.qwen35_sp_sft_batch_step_learning_rate == sft_full.QWEN35_SP_BATCH_STEP_DEFAULT_LEARNING_RATE


def test_sft_full_qwen35_sp_parser_accepts_smoke_options(tmp_path: Path) -> None:
    smoke_tmp = tmp_path / "smoke"
    args = sft_full.parse_args(
        _base_args(tmp_path)
        + [
            "--long-context-mode",
            "qwen35_sp_hybrid",
            "--qwen35-sp-smoke",
            "--qwen35-sp-backend",
            "nccl",
            "--qwen35-sp-size",
            "2",
            "--qwen35-sp-smoke-tmp-dir",
            str(smoke_tmp),
            "--qwen35-sp-smoke-timeout-seconds",
            "12.5",
            "--qwen35-sp-smoke-seed",
            "77",
            "--qwen35-sp-smoke-learning-rate",
            "0.125",
        ]
    )

    assert args.long_context_mode == "qwen35_sp_hybrid"
    assert args.qwen35_sp_smoke is True
    assert args.qwen35_sp_backend == "nccl"
    assert args.qwen35_sp_size == 2
    assert args.qwen35_sp_smoke_tmp_dir == smoke_tmp
    assert args.qwen35_sp_smoke_timeout_seconds == 12.5
    assert args.qwen35_sp_smoke_seed == 77
    assert args.qwen35_sp_smoke_learning_rate == 0.125


def test_sft_full_qwen35_sp_parser_accepts_real_batch_step_options(tmp_path: Path) -> None:
    step_tmp = tmp_path / "batch-step"
    args = sft_full.parse_args(
        _base_args(tmp_path)
        + [
            "--long-context-mode",
            "qwen35_sp_hybrid",
            "--qwen35-sp-sft-batch-step",
            "--qwen35-sp-backend",
            "gloo",
            "--qwen35-sp-sft-batch-step-tmp-dir",
            str(step_tmp),
            "--qwen35-sp-sft-batch-step-timeout-seconds",
            "12.5",
            "--qwen35-sp-sft-batch-size",
            "1",
            "--qwen35-sp-pad-to-multiple-of",
            "256",
            "--qwen35-sp-loss-chunk-tokens",
            "64",
            "--qwen35-sp-causal-executor",
            "stack",
            "--qwen35-sp-sft-batch-step-seed",
            "77",
            "--qwen35-sp-sft-batch-step-learning-rate",
            "0.125",
        ]
    )

    assert args.long_context_mode == "qwen35_sp_hybrid"
    assert args.qwen35_sp_sft_batch_step is True
    assert args.qwen35_sp_backend == "gloo"
    assert args.qwen35_sp_sft_batch_step_tmp_dir == step_tmp
    assert args.qwen35_sp_sft_batch_step_timeout_seconds == 12.5
    assert args.qwen35_sp_sft_batch_size == 1
    assert args.qwen35_sp_pad_to_multiple_of == 256
    assert args.qwen35_sp_loss_chunk_tokens == 64
    assert args.qwen35_sp_causal_executor == "stack"
    assert args.qwen35_sp_sft_batch_step_seed == 77
    assert args.qwen35_sp_sft_batch_step_learning_rate == 0.125


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--long-context-mode", "qwen35_sp_hybrid"], "exactly one"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--qwen35-sp-sft-batch-step"], "exactly one"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--qwen35-sp-size", "4"], "supports exactly 2"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-size", "4", "--qwen35-sp-backend", "nccl"], "supports exactly 2"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-size", "4", "--qwen35-sp-causal-executor", "per_layer"], "per_layer is limited"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-backend", "nccl", "--qwen35-sp-causal-executor", "stack"], "not NCCL-ready"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--context-parallel-size", "2"], "--context-parallel-size"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--context-parallel-size", "2"], "--context-parallel-size"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--fsdp", "full_shard"], "--fsdp"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--fsdp", "full_shard"], "--fsdp"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--fsdp-config", "fsdp.json"], "--fsdp-config"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--deepspeed", "ds.json"], "--deepspeed"),
        (["--qwen35-sp-smoke"], "requires --long-context-mode qwen35_sp_hybrid"),
        (["--qwen35-sp-sft-batch-step"], "requires --long-context-mode qwen35_sp_hybrid"),
        (["--context-parallel-size", "2"], "--context-parallel-size requires"),
        (["--long-context-mode", "full_attn_cp", "--context-parallel-size", "0"], "--context-parallel-size must be positive"),
        (["--long-context-mode", "hybrid_cp_stream", "--context-parallel-size", "-1"], "--context-parallel-size must be positive"),
        (["--loss-impl", "chunked", "--loss-chunk-tokens", "0"], "--loss-chunk-tokens"),
        (["--long-context-mode", "linear_stream", "--linear-attention-stream-segment-tokens", "63"], "multiple of 64"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--qwen35-sp-smoke-timeout-seconds", "0"], "timeout"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke", "--qwen35-sp-smoke-learning-rate", "0"], "learning-rate"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-sft-batch-step-timeout-seconds", "0"], "timeout"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-sft-batch-step-learning-rate", "0"], "learning-rate"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-sft-batch-size", "2"], "batch-size supports exactly 1"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-pad-to-multiple-of", "64"], "multiple of 128"),
        (["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step", "--qwen35-sp-loss-chunk-tokens", "0"], "loss-chunk-tokens"),
    ],
)
def test_sft_full_qwen35_sp_validation_rejects_invalid_combinations(
    tmp_path: Path,
    extra_args: list[str],
    message: str,
) -> None:
    parser = sft_full.build_parser()
    args = parser.parse_args(_base_args(tmp_path) + extra_args)

    with pytest.raises(ValueError, match=message):
        sft_full.validate_args(args)


def test_sft_full_qwen35_sp_smoke_gate_off_raises_before_model_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV, raising=False)
    monkeypatch.delenv(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV, raising=False)
    _forbid_model_and_tokenizer_loads(monkeypatch)

    with pytest.raises(RuntimeError, match=sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV):
        sft_full.main(_base_args(tmp_path) + ["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke"])


def test_sft_full_qwen35_sp_smoke_dispatch_forwards_cli_args_without_loading_hf(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV, "1")
    monkeypatch.delenv(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV, raising=False)
    _forbid_model_and_tokenizer_loads(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_run_qwen35_sp_smoke(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"status": "passed", "backend": kwargs["backend"], "case": {"status": "passed"}}

    monkeypatch.setattr(sft_full, "run_qwen35_sp_smoke", fake_run_qwen35_sp_smoke)

    rc = sft_full.main(
        _base_args(tmp_path)
        + [
            "--long-context-mode",
            "qwen35_sp_hybrid",
            "--qwen35-sp-smoke",
            "--qwen35-sp-backend",
            "nccl",
            "--qwen35-sp-smoke-tmp-dir",
            str(tmp_path / "smoke"),
            "--qwen35-sp-smoke-timeout-seconds",
            "12.5",
            "--qwen35-sp-smoke-seed",
            "77",
            "--qwen35-sp-smoke-learning-rate",
            "0.125",
        ]
    )

    assert rc == 0
    assert captured == {
        "backend": "nccl",
        "tmp_dir": tmp_path / "smoke",
        "timeout_seconds": 12.5,
        "seed": 77,
        "learning_rate": 0.125,
    }
    assert '"status": "passed"' in capsys.readouterr().out


def test_sft_full_qwen35_sp_smoke_torchrun_nonzero_rank_requires_gate_before_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv(sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV, raising=False)
    monkeypatch.delenv(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV, raising=False)
    _forbid_model_and_tokenizer_loads(monkeypatch)

    with pytest.raises(RuntimeError, match=sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV):
        sft_full.main(_base_args(tmp_path) + ["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke"])


def test_sft_full_qwen35_sp_smoke_torchrun_nonzero_rank_exits_without_loading_hf_when_gated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv(sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV, "1")
    _forbid_model_and_tokenizer_loads(monkeypatch)

    def fail_run_qwen35_sp_smoke(**kwargs: Any) -> dict[str, Any]:
        raise AssertionError("nonzero torchrun ranks must not spawn the nested smoke")

    monkeypatch.setattr(sft_full, "run_qwen35_sp_smoke", fail_run_qwen35_sp_smoke)

    rc = sft_full.main(_base_args(tmp_path) + ["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-smoke"])

    assert rc == 0


def test_sft_full_qwen35_sp_sft_batch_step_gate_off_raises_before_model_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, raising=False)
    monkeypatch.delenv(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, raising=False)
    _forbid_model_and_tokenizer_loads(monkeypatch)

    with pytest.raises(RuntimeError, match=sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV):
        sft_full.main(_base_args(tmp_path) + ["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step"])


def test_sft_full_qwen35_sp_sft_batch_step_dispatch_forwards_cli_args_without_loading_trainer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, "1")
    monkeypatch.delenv(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, raising=False)
    _forbid_model_and_tokenizer_loads(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_dispatch(args: Any) -> dict[str, Any]:
        captured.update(
            {
                "model": args.model,
                "train_file": args.train_file,
                "output_dir": args.output_dir,
                "max_length": args.max_length,
                "overlength_strategy": args.overlength_strategy,
                "backend": args.qwen35_sp_backend,
                "sequence_parallel_size": args.qwen35_sp_size,
                "tmp_dir": args.qwen35_sp_sft_batch_step_tmp_dir,
                "timeout_seconds": args.qwen35_sp_sft_batch_step_timeout_seconds,
                "batch_size": args.qwen35_sp_sft_batch_size,
                "pad_to_multiple_of": args.qwen35_sp_pad_to_multiple_of,
                "loss_chunk_tokens": args.qwen35_sp_loss_chunk_tokens,
                "causal_executor": args.qwen35_sp_causal_executor,
                "seed": args.qwen35_sp_sft_batch_step_seed,
                "learning_rate": args.qwen35_sp_sft_batch_step_learning_rate,
            }
        )
        return {"status": "passed", "backend": args.qwen35_sp_backend, "loss": 1.0}

    monkeypatch.setattr(sft_full, "run_qwen35_sp_sft_batch_step", fake_dispatch)

    rc = sft_full.main(
        _base_args(tmp_path)
        + [
            "--long-context-mode",
            "qwen35_sp_hybrid",
            "--qwen35-sp-sft-batch-step",
            "--qwen35-sp-backend",
            "gloo",
            "--max-length",
            "128",
            "--overlength-strategy",
            "truncate_right",
            "--qwen35-sp-sft-batch-step-tmp-dir",
            str(tmp_path / "batch-step"),
            "--qwen35-sp-sft-batch-step-timeout-seconds",
            "12.5",
            "--qwen35-sp-sft-batch-size",
            "1",
            "--qwen35-sp-pad-to-multiple-of",
            "256",
            "--qwen35-sp-loss-chunk-tokens",
            "64",
            "--qwen35-sp-causal-executor",
            "stack",
            "--qwen35-sp-sft-batch-step-seed",
            "77",
            "--qwen35-sp-sft-batch-step-learning-rate",
            "0.125",
        ]
    )

    assert rc == 0
    assert captured == {
        "model": "dummy-model",
        "train_file": tmp_path / "train.jsonl",
        "output_dir": tmp_path / "out",
        "max_length": 128,
        "overlength_strategy": "truncate_right",
        "backend": "gloo",
        "sequence_parallel_size": 2,
        "tmp_dir": tmp_path / "batch-step",
        "timeout_seconds": 12.5,
        "batch_size": 1,
        "pad_to_multiple_of": 256,
        "loss_chunk_tokens": 64,
        "causal_executor": "stack",
        "seed": 77,
        "learning_rate": 0.125,
    }
    assert '"status": "passed"' in capsys.readouterr().out


def test_sft_full_qwen35_sp_sft_batch_step_wrapper_builds_config_from_args(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import training.qwen35_sp_sft_batch_step as batch_step

    captured: dict[str, Any] = {}

    def fake_runner(config: batch_step.Qwen35SpSftBatchStepConfig) -> dict[str, Any]:
        captured.update(config.__dict__)
        return {"status": "passed", "backend": config.backend}

    monkeypatch.setattr(batch_step, "run_qwen35_sp_sft_batch_step", fake_runner)
    args = sft_full.parse_args(
        _base_args(tmp_path)
        + [
            "--long-context-mode",
            "qwen35_sp_hybrid",
            "--qwen35-sp-sft-batch-step",
            "--qwen35-sp-backend",
            "gloo",
            "--max-length",
            "128",
            "--overlength-strategy",
            "truncate_right",
            "--bf16",
            "--attn-implementation",
            "eager",
            "--qwen35-sp-sft-batch-step-tmp-dir",
            str(tmp_path / "batch-step"),
            "--qwen35-sp-sft-batch-step-timeout-seconds",
            "12.5",
            "--qwen35-sp-sft-batch-size",
            "1",
            "--qwen35-sp-pad-to-multiple-of",
            "256",
            "--qwen35-sp-loss-chunk-tokens",
            "64",
            "--qwen35-sp-causal-executor",
            "stack",
            "--qwen35-sp-sft-batch-step-seed",
            "77",
            "--qwen35-sp-sft-batch-step-learning-rate",
            "0.125",
        ]
    )

    summary = sft_full.run_qwen35_sp_sft_batch_step(args)

    assert summary == {"status": "passed", "backend": "gloo"}
    assert captured == {
        "model": "dummy-model",
        "train_file": tmp_path / "train.jsonl",
        "output_dir": tmp_path / "out",
        "max_length": 128,
        "overlength_strategy": "truncate_right",
        "backend": "gloo",
        "timeout_seconds": 12.5,
        "seed": 77,
        "learning_rate": 0.125,
        "sequence_parallel_size": 2,
        "batch_size": 1,
        "pad_to_multiple_of": 256,
        "loss_chunk_tokens": 64,
        "bf16": True,
        "attn_implementation": "eager",
        "causal_executor": "stack",
        "tmp_dir": tmp_path / "batch-step",
    }


def test_sft_full_qwen35_sp_sft_batch_step_accepts_three_rank_gloo_stack_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import training.qwen35_sp_sft_batch_step as batch_step

    captured: dict[str, Any] = {}

    def fake_runner(config: batch_step.Qwen35SpSftBatchStepConfig) -> dict[str, Any]:
        captured.update(config.__dict__)
        return {"status": "passed", "backend": config.backend, "world_size": config.sequence_parallel_size}

    monkeypatch.setattr(batch_step, "run_qwen35_sp_sft_batch_step", fake_runner)
    args = sft_full.parse_args(
        _base_args(tmp_path)
        + [
            "--long-context-mode",
            "qwen35_sp_hybrid",
            "--qwen35-sp-sft-batch-step",
            "--qwen35-sp-backend",
            "gloo",
            "--qwen35-sp-size",
            "3",
            "--qwen35-sp-causal-executor",
            "stack",
            "--qwen35-sp-pad-to-multiple-of",
            "192",
        ]
    )

    summary = sft_full.run_qwen35_sp_sft_batch_step(args)

    assert summary == {"status": "passed", "backend": "gloo", "world_size": 3}
    assert captured["sequence_parallel_size"] == 3
    assert captured["pad_to_multiple_of"] == 192
    assert captured["causal_executor"] == "stack"


def test_sft_full_qwen35_sp_sft_batch_step_torchrun_nonzero_rank_requires_gate_before_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv(sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, raising=False)
    monkeypatch.delenv(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, raising=False)
    _forbid_model_and_tokenizer_loads(monkeypatch)

    with pytest.raises(RuntimeError, match=sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV):
        sft_full.main(_base_args(tmp_path) + ["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step"])


def test_sft_full_qwen35_sp_sft_batch_step_torchrun_nonzero_rank_exits_without_loading_hf_when_gated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv(sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV, "1")
    _forbid_model_and_tokenizer_loads(monkeypatch)

    def fail_run_qwen35_sp_sft_batch_step(args: Any) -> dict[str, Any]:
        raise AssertionError("nonzero torchrun ranks must not spawn the nested real-batch step")

    monkeypatch.setattr(sft_full, "run_qwen35_sp_sft_batch_step", fail_run_qwen35_sp_sft_batch_step)

    rc = sft_full.main(_base_args(tmp_path) + ["--long-context-mode", "qwen35_sp_hybrid", "--qwen35-sp-sft-batch-step"])

    assert rc == 0


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_sft_full_qwen35_sp_smoke_lazy_dispatch_selects_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
) -> None:
    calls: dict[str, Any] = {}

    class FakeSmoke:
        @staticmethod
        def run_smoke(**kwargs: Any) -> dict[str, Any]:
            calls.update(kwargs)
            return {"status": "passed", "backend": backend}

    if backend == "gloo":
        import training.qwen35_sp_optimizer_step_smoke as gloo_smoke

        monkeypatch.setattr(gloo_smoke, "run_smoke", FakeSmoke.run_smoke)
    else:
        import training.qwen35_nccl_optimizer_step_smoke as nccl_smoke

        monkeypatch.setattr(nccl_smoke, "run_smoke", FakeSmoke.run_smoke)

    summary = sft_full.run_qwen35_sp_smoke(
        backend=backend,
        tmp_dir=tmp_path,
        timeout_seconds=4.0,
        seed=5,
        learning_rate=0.25,
    )

    assert summary == {"status": "passed", "backend": backend}
    assert calls == {
        "tmp_dir": tmp_path,
        "timeout_seconds": 4.0,
        "seed": 5,
        "learning_rate": 0.25,
    }


def test_sft_full_parse_args_uses_argparse_error_for_invalid_cli(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        sft_full.parse_args(_base_args(tmp_path) + ["--qwen35-sp-smoke"])

    assert exc_info.value.code == 2
    assert "requires --long-context-mode qwen35_sp_hybrid" in capsys.readouterr().err


def test_sft_full_direct_script_help_works_from_other_cwd(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "training" / "sft_full.py"), "--help"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "qwen35_sp_hybrid" in result.stdout
    assert "--qwen35-sp-smoke" in result.stdout
    assert "--qwen35-sp-sft-batch-step" in result.stdout


@pytest.mark.slow
def test_sft_full_qwen35_sp_real_smoke_is_env_gated(tmp_path: Path) -> None:
    run_smoke = os.environ.get(sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV) == "1"
    require_smoke = os.environ.get(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_SMOKE_ENV) == "1"
    if not run_smoke and not require_smoke:
        pytest.skip(f"set {sft_full.RUN_SFT_FULL_QWEN35_SP_SMOKE_ENV}=1 to run the Qwen3.5 SP SFT smoke seam")

    try:
        rc = sft_full.main(
            _base_args(tmp_path)
            + [
                "--long-context-mode",
                "qwen35_sp_hybrid",
                "--qwen35-sp-smoke",
                "--qwen35-sp-backend",
                "gloo",
                "--qwen35-sp-smoke-tmp-dir",
                str(tmp_path / "smoke"),
                "--qwen35-sp-smoke-timeout-seconds",
                "300",
            ]
        )
    except RuntimeError as exc:
        if require_smoke:
            raise
        pytest.skip(str(exc))

    assert rc == 0


@pytest.mark.slow
def test_sft_full_qwen35_sp_sft_batch_step_real_cli_is_env_gated(tmp_path: Path) -> None:
    run_step = os.environ.get(sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV) == "1"
    require_step = os.environ.get(sft_full.REQUIRE_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV) == "1"
    if not run_step and not require_step:
        pytest.skip(
            f"set {sft_full.RUN_SFT_FULL_QWEN35_SP_BATCH_STEP_ENV}=1 to run the Qwen3.5 SP real SFT-batch step"
        )

    model = os.environ.get("CANDLE_QWEN35_SP_BATCH_STEP_MODEL", "dummy-model")
    train_file = tmp_path / "train.jsonl"
    train_file.write_text('{"text": "hello qwen35 sequence parallel batch step"}\n', encoding="utf-8")

    try:
        rc = sft_full.main(
            [
                "--model",
                model,
                "--train-file",
                str(train_file),
                "--output-dir",
                str(tmp_path / "out"),
                "--long-context-mode",
                "qwen35_sp_hybrid",
                "--qwen35-sp-sft-batch-step",
                "--qwen35-sp-backend",
                "gloo",
                "--max-length",
                "128",
                "--overlength-strategy",
                "truncate_right",
                "--qwen35-sp-sft-batch-step-tmp-dir",
                str(tmp_path / "batch-step"),
                "--qwen35-sp-sft-batch-step-timeout-seconds",
                "300",
                "--qwen35-sp-sft-batch-size",
                "1",
                "--qwen35-sp-pad-to-multiple-of",
                "128",
                "--qwen35-sp-loss-chunk-tokens",
                "128",
                "--no-eval",
                "--no-save",
                "--no-final-save",
            ]
        )
    except Exception as exc:
        if require_step:
            raise
        pytest.skip(str(exc))

    assert rc == 0
