#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

SECRET_PATTERNS = {
    "openai_key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "anthropic_key": re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
}

CODE_HINTS = {
    "python": re.compile(r"\b(def|import|from|class)\s+|\.py\b"),
    "typescript": re.compile(r"\b(import|export|interface|type)\s+|\.tsx?\b"),
    "javascript": re.compile(r"\b(const|let|var|function)\s+|\.jsx?\b"),
    "go": re.compile(r"\bpackage\s+main\b|\bfunc\s+\w+\s*\(|\.go\b"),
    "rust": re.compile(r"\bfn\s+\w+\s*\(|\blet\s+mut\b|\.rs\b"),
    "shell": re.compile(r"\b(bash|sh|pytest|npm|pnpm|git|cargo|go test)\b"),
}

TOOL_HINTS = re.compile(
    r"tool_calls?|function_call|<tool|</tool>|execute|bash|read_file|write_file|edit|grep|search|pytest|npm test",
    re.IGNORECASE,
)
FIM_HINTS = re.compile(r"<\|fim_(?:prefix|suffix|middle)\|>|fim_prefix|fim_suffix|fim_middle", re.IGNORECASE)
PATCH_HINTS = re.compile(r"diff --git|@@\s+-\d|\+\+\+ b/|--- a/|apply_patch|<<<<<<<|>>>>>>>", re.IGNORECASE)
THINKING_HINTS = re.compile(r"<thinking>|</thinking>|reasoning|reflection|self[- ]?correct|思考|反思|纠错", re.IGNORECASE)


def iter_records(path: Path) -> Iterable[tuple[int, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield line_no, json.loads(line)
                except json.JSONDecodeError as exc:
                    yield line_no, {"__parse_error__": str(exc), "__raw__": line[:500]}
        return

    with path.open("r", encoding="utf-8") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            yield 1, {"__parse_error__": str(exc)}
            return

    if isinstance(payload, list):
        for index, item in enumerate(payload, 1):
            yield index, item
    else:
        yield 1, payload


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(flatten_text(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(flatten_text(item) for item in value)
    return str(value)


def get_messages(record: Any) -> list[Any]:
    if not isinstance(record, dict):
        return []
    messages = record.get("messages") or record.get("conversations") or record.get("turns")
    return messages if isinstance(messages, list) else []


def classify_record(record: Any, text: str) -> set[str]:
    labels: set[str] = set()
    messages = get_messages(record)
    explicit_category = str(record.get("category", "")).lower() if isinstance(record, dict) else ""

    if TOOL_HINTS.search(text) or any(isinstance(m, dict) and (m.get("tool_calls") or m.get("role") == "tool") for m in messages):
        labels.add("tool_trajectory")
    if FIM_HINTS.search(text) or explicit_category == "fim" or (isinstance(record, dict) and {"prefix", "suffix", "middle"}.issubset(record)):
        labels.add("fim")
    if PATCH_HINTS.search(text):
        labels.add("repo_edit_or_patch")
    if THINKING_HINTS.search(text):
        labels.add("reasoning_trace")
    if "test" in text.lower() or "traceback" in text.lower() or "error:" in text.lower():
        labels.add("debug_or_test_feedback")
    if not labels:
        labels.add("generic_chat_or_qa")

    return labels


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile JSON/JSONL distillation data before training.")
    parser.add_argument("paths", nargs="+", type=Path, help="Input .json or .jsonl files")
    parser.add_argument("--max-records", type=int, default=0, help="Stop after N records across all files")
    parser.add_argument("--sample-errors", type=int, default=5, help="Number of parse/problem samples to show")
    args = parser.parse_args()

    total = 0
    parse_errors = []
    top_level_types = Counter()
    key_counts = Counter()
    role_counts = Counter()
    category_counts = Counter()
    explicit_category_counts = Counter()
    language_counts = Counter()
    secret_counts = Counter()
    lengths = []
    message_counts = []
    per_file = defaultdict(int)

    for path in args.paths:
        if not path.exists():
            parse_errors.append((str(path), 0, "file does not exist"))
            continue
        for line_no, record in iter_records(path):
            total += 1
            per_file[str(path)] += 1
            if args.max_records and total > args.max_records:
                break

            if isinstance(record, dict) and "__parse_error__" in record:
                parse_errors.append((str(path), line_no, record["__parse_error__"]))
                continue

            top_level_types[type(record).__name__] += 1
            if isinstance(record, dict):
                key_counts.update(record.keys())
                if record.get("category"):
                    explicit_category_counts[str(record["category"])] += 1

            messages = get_messages(record)
            message_counts.append(len(messages))
            for message in messages:
                if isinstance(message, dict):
                    role = message.get("role") or message.get("from") or "<missing>"
                    role_counts[str(role)] += 1

            text = flatten_text(record)
            lengths.append(len(text))
            category_counts.update(classify_record(record, text))

            for language, pattern in CODE_HINTS.items():
                if pattern.search(text):
                    language_counts[language] += 1

            for name, pattern in SECRET_PATTERNS.items():
                if pattern.search(text):
                    secret_counts[name] += 1

        if args.max_records and total > args.max_records:
            total = args.max_records
            break

    print("# Data Profile")
    print()
    print(f"records: {total}")
    print()

    print("## Files")
    for file_name, count in per_file.items():
        print(f"- {file_name}: {count}")
    print()

    print("## Top-level types")
    for key, count in top_level_types.most_common():
        print(f"- {key}: {count}")
    print()

    print("## Common keys")
    for key, count in key_counts.most_common(30):
        print(f"- {key}: {count}")
    print()

    print("## Message roles")
    for key, count in role_counts.most_common():
        print(f"- {key}: {count}")
    print()

    print("## Explicit categories")
    if explicit_category_counts:
        for key, count in explicit_category_counts.most_common():
            print(f"- {key}: {count}")
    else:
        print("- none")
    print()

    print("## Inferred categories")
    for key, count in category_counts.most_common():
        print(f"- {key}: {count}")
    print()

    print("## Code/language hints")
    for key, count in language_counts.most_common():
        print(f"- {key}: {count}")
    print()

    print("## Text length stats")
    if lengths:
        print(f"- min: {min(lengths)} chars")
        print(f"- median: {int(median(lengths))} chars")
        print(f"- mean: {int(mean(lengths))} chars")
        print(f"- p90: {percentile(lengths, 0.90)} chars")
        print(f"- p99: {percentile(lengths, 0.99)} chars")
        print(f"- max: {max(lengths)} chars")
    print()

    print("## Message count stats")
    if message_counts:
        print(f"- min: {min(message_counts)}")
        print(f"- median: {int(median(message_counts))}")
        print(f"- mean: {mean(message_counts):.2f}")
        print(f"- max: {max(message_counts)}")
    print()

    print("## Potential secrets")
    if secret_counts:
        for key, count in secret_counts.most_common():
            print(f"- {key}: {count}")
    else:
        print("- none detected by lightweight regex scan")
    print()

    print("## Parse/problems")
    if parse_errors:
        for file_name, line_no, error in parse_errors[: args.sample_errors]:
            print(f"- {file_name}:{line_no}: {error}")
        if len(parse_errors) > args.sample_errors:
            print(f"- ... {len(parse_errors) - args.sample_errors} more")
    else:
        print("- none")


if __name__ == "__main__":
    main()
