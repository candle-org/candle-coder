#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized = []
    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            role = "user" if role in {"human", "instruction"} else "assistant"
        content = str(message.get("content") or "")
        if message.get("tool_calls"):
            content = content.rstrip() + "\n" + json.dumps({"tool_calls": message["tool_calls"]}, ensure_ascii=False)
        if role == "tool":
            name = message.get("name")
            if name:
                content = f"<tool name=\"{name}\">\n{content}\n</tool>"
            role = "user"
        normalized.append({"role": role, "content": content})
    return normalized


def has_assistant_target(messages: list[dict[str, str]]) -> bool:
    return any(message["role"] == "assistant" and message["content"].strip() for message in messages)


def build_text(tokenizer: AutoTokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Format canonical JSONL for Qwen chat SFT.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Base")
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--categories", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    wanted_categories = set(args.categories)

    rows = []
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if wanted_categories and record.get("category") not in wanted_categories:
                continue
            messages = record.get("messages")
            if not isinstance(messages, list):
                continue
            normalized = normalize_messages(messages)
            if not has_assistant_target(normalized):
                continue
            rows.append(
                {
                    "id": record.get("id"),
                    "category": record.get("category"),
                    "messages": normalized,
                    "text": build_text(tokenizer, normalized),
                    "metadata": record.get("metadata", {}),
                }
            )

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.max_records:
        rows = rows[: args.max_records]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(f"wrote={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
