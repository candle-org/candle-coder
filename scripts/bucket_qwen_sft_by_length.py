#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


def render_text(row: dict[str, Any], tokenizer: Any) -> str:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text = row.get("text")
    return text if isinstance(text, str) else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Sort Qwen SFT JSONL by token length, optionally shuffling within buckets.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="checkpoints/Qwen2.5-Coder-7B")
    parser.add_argument("--bucket-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rows: list[tuple[int, dict[str, Any]]] = []
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = render_text(row, tokenizer)
            length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            rows.append((length, row))

    rows.sort(key=lambda item: item[0])
    rng = random.Random(args.seed)
    bucketed: list[tuple[int, dict[str, Any]]] = []
    for start in range(0, len(rows), args.bucket_size):
        bucket = rows[start : start + args.bucket_size]
        rng.shuffle(bucket)
        bucketed.extend(bucket)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for length, row in bucketed:
            metadata = row.setdefault("metadata", {})
            if isinstance(metadata, dict):
                metadata["qwen_token_length"] = length
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote={len(bucketed)} output={args.output}")
    if bucketed:
        lengths = [length for length, _ in bucketed]
        print(f"min={min(lengths)} max={max(lengths)}")


if __name__ == "__main__":
    main()
