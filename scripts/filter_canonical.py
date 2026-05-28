#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

SECRET_PATTERNS = {
    "openai_key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "anthropic_key": re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
}


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(flatten_text(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(flatten_text(v) for v in value)
    return str(value)


def secret_hits(text: str) -> list[str]:
    return [name for name, pattern in SECRET_PATTERNS.items() if pattern.search(text)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter canonical JSONL before training.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rejects", type=Path)
    parser.add_argument("--max-chars", type=int, default=30000)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.rejects:
        args.rejects.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    reject_handle = args.rejects.open("w", encoding="utf-8") if args.rejects else None
    try:
        with args.input.open("r", encoding="utf-8") as src, args.output.open("w", encoding="utf-8") as dst:
            for line_no, line in enumerate(src, 1):
                line = line.strip()
                if not line:
                    continue
                counts["total"] += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    counts["reject_parse_error"] += 1
                    if reject_handle:
                        reject_handle.write(json.dumps({"line_no": line_no, "reason": "parse_error", "error": str(exc)}, ensure_ascii=False) + "\n")
                    continue

                text = flatten_text(record)
                hits = secret_hits(text)
                if hits:
                    counts["reject_secret"] += 1
                    for hit in hits:
                        counts[f"reject_secret_{hit}"] += 1
                    if reject_handle:
                        reject_handle.write(json.dumps({"line_no": line_no, "id": record.get("id"), "reason": "secret", "hits": hits}, ensure_ascii=False) + "\n")
                    continue

                if len(text) > args.max_chars:
                    counts["reject_too_long"] += 1
                    if reject_handle:
                        reject_handle.write(json.dumps({"line_no": line_no, "id": record.get("id"), "reason": "too_long", "chars": len(text)}, ensure_ascii=False) + "\n")
                    continue

                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts["kept"] += 1
    finally:
        if reject_handle:
            reject_handle.close()

    for key, value in counts.most_common():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
