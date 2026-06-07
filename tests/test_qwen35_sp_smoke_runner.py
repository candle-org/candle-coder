from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.qwen35_sp_smoke import check_runtime_requirements, parse_args, run_smoke  # noqa: E402


def test_qwen35_sp_smoke_cli_parser_defaults_to_both() -> None:
    args = parse_args([])
    assert args.mode == "both"
    assert args.timeout_seconds == 300.0


def test_qwen35_sp_smoke_runner_hybrid_mode(tmp_path: Path) -> None:
    try:
        check_runtime_requirements()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    summary = run_smoke("hybrid", tmp_dir=tmp_path, timeout_seconds=240.0)
    assert summary["status"] == "passed"
    assert summary["mode"] == "hybrid"
    assert len(summary["cases"]) == 1
    assert summary["cases"][0]["case"] == "hybrid"
    assert summary["cases"][0]["status"] == "passed"
    assert isinstance(summary["cases"][0]["loss"], float)
