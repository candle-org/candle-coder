#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview canonical JSONL samples by category.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--max-lines", type=int, default=2000)
    parser.add_argument("--examples", type=int, default=8)
    args = parser.parse_args()

    counts: Counter[str] = Counter()
    examples = []
    seen_categories = set()

    with args.input.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if args.max_lines and line_no > args.max_lines:
                break
            record = json.loads(line)
            category = str(record.get("category") or "unknown")
            counts[category] += 1
            if category not in seen_categories and len(examples) < args.examples:
                seen_categories.add(category)
                messages = record.get("messages", [])
                preview_messages = []
                for message in messages[:4]:
                    content = str(message.get("content") or "").replace("\n", " ")[:180]
                    preview_messages.append(
                        {
                            "role": message.get("role"),
                            "content": content,
                            "has_tool_calls": bool(message.get("tool_calls")),
                        }
                    )
                examples.append(
                    {
                        "category": category,
                        "id": record.get("id"),
                        "metadata": record.get("metadata", {}),
                        "messages": preview_messages,
                    }
                )

    print("# Counts")
    for category, count in counts.most_common():
        print(f"- {category}: {count}")
    print("\n# Examples")
    for example in examples:
        print(json.dumps(example, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
