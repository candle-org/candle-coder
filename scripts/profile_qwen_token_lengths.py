#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from transformers import AutoTokenizer


def row_text(row: dict[str, Any], tokenizer: Any) -> str:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text = row.get("text")
    if isinstance(text, str):
        return text
    return ""


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    index = min(len(values) - 1, int((len(values) - 1) * q / 100))
    return values[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile token lengths for Qwen SFT JSONL files.")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--model", default="checkpoints/Qwen2.5-Coder-7B")
    parser.add_argument("--thresholds", nargs="*", type=int, default=[2048, 4096, 8192, 16384, 32768])
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    for path in args.files:
        lengths: list[int] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                text = row_text(json.loads(line), tokenizer)
                if not text:
                    continue
                lengths.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))

        print(path)
        print(f"  count: {len(lengths)}")
        if not lengths:
            continue
        print(f"  mean: {mean(lengths):.1f}")
        print(f"  p50: {percentile(lengths, 50)}")
        print(f"  p90: {percentile(lengths, 90)}")
        print(f"  p95: {percentile(lengths, 95)}")
        print(f"  p99: {percentile(lengths, 99)}")
        print(f"  max: {max(lengths)}")
        for threshold in args.thresholds:
            count = sum(length > threshold for length in lengths)
            print(f"  >{threshold}: {count} ({count / len(lengths):.1%})")


if __name__ == "__main__":
    main()
