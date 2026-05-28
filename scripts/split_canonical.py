#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Split canonical JSONL into train/eval files.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--train-output", required=True, type=Path)
    parser.add_argument("--eval-output", required=True, type=Path)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-eval", type=int, default=0)
    args = parser.parse_args()

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            buckets[str(record.get("category") or "unknown")].append(record)

    rng = random.Random(args.seed)
    train: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    for records in buckets.values():
        rng.shuffle(records)
        eval_count = max(1, int(round(len(records) * args.eval_ratio))) if len(records) > 1 else 0
        evals.extend(records[:eval_count])
        train.extend(records[eval_count:])

    rng.shuffle(train)
    rng.shuffle(evals)
    if args.max_train:
        train = train[: args.max_train]
    if args.max_eval:
        evals = evals[: args.max_eval]

    args.train_output.parent.mkdir(parents=True, exist_ok=True)
    args.eval_output.parent.mkdir(parents=True, exist_ok=True)
    with args.train_output.open("w", encoding="utf-8") as handle:
        for record in train:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    with args.eval_output.open("w", encoding="utf-8") as handle:
        for record in evals:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(f"train={len(train)} eval={len(evals)}")
    print("train_categories", dict(Counter(str(r.get("category") or "unknown") for r in train).most_common()))
    print("eval_categories", dict(Counter(str(r.get("category") or "unknown") for r in evals).most_common()))


if __name__ == "__main__":
    main()
