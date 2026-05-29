#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path


STEP_RE = re.compile(r"step=(\d+) loss=([0-9.]+) step_time=([0-9.]+)s")
RUNTIME_RE = re.compile(r"train_runtime: ([0-9.]+)s")


def process_alive(pid: int) -> bool:
    return subprocess.run(["ps", "-p", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def summarize_log(path: Path) -> tuple[int, str]:
    if not path.exists():
        return 0, "log_missing"
    text = path.read_text(errors="replace")
    matches = STEP_RE.findall(text)
    if matches:
        step, loss, step_time = matches[-1]
        return len(text), f"last_step={step} loss={loss} step_time={step_time}s logged_steps={len(matches)}"
    if "Traceback" in text or "FAILED" in text or "OutOfMemoryError" in text:
        return len(text), "error_seen_no_step"
    if RUNTIME_RE.search(text):
        return len(text), "completed_no_step_parse"
    return len(text), "no_steps_yet"


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight training log/process monitor.")
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        while True:
            alive = process_alive(args.pid)
            size, summary = summarize_log(args.log)
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            handle.write(f"{timestamp} alive={int(alive)} log_bytes={size} {summary}\n")
            handle.flush()
            if not alive:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
