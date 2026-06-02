#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ASSISTANT_LITERAL_RE = re.compile(r"(^|\n)assistant\b", re.IGNORECASE)
ROLE_LITERAL_RE = re.compile(r"(^|\n)(system|user|assistant|tool)\b", re.IGNORECASE)


def row_text(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if isinstance(messages, list):
        return "\n".join(str(message.get("content", "")) for message in messages if isinstance(message, dict))
    return str(row.get("text", ""))


def assistant_contents(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return []
    return [str(message.get("content", "")) for message in messages if isinstance(message, dict) and message.get("role") == "assistant"]


def artifact_flags(row: dict[str, Any]) -> dict[str, bool]:
    text = row_text(row)
    assistants = assistant_contents(row)
    think_open = sum(content.count("<think>") for content in assistants)
    think_close = sum(content.count("</think>") for content in assistants)
    return {
        "file_sep": "<|file_sep|>" in text,
        "fim": "<|fim_" in text,
        "assistant_literal": bool(ASSISTANT_LITERAL_RE.search(text)),
        "role_literal": bool(ROLE_LITERAL_RE.search(text)),
        "multi_assistant": len(assistants) > 1,
        "missing_assistant": len(assistants) == 0,
        "unbalanced_think": think_open != think_close,
        "multi_think": think_open > 1,
        "missing_think": len(assistants) > 0 and think_open == 0,
    }


def reject_reasons(flags: dict[str, bool], args: argparse.Namespace) -> list[str]:
    reasons = []
    for name in ["file_sep", "fim", "assistant_literal", "unbalanced_think", "missing_assistant"]:
        if flags[name]:
            reasons.append(name)
    if args.reject_role_literal and flags["role_literal"]:
        reasons.append("role_literal")
    if args.reject_multi_assistant and flags["multi_assistant"]:
        reasons.append("multi_assistant")
    if args.reject_multi_think and flags["multi_think"]:
        reasons.append("multi_think")
    if args.reject_missing_think and flags["missing_think"]:
        reasons.append("missing_think")
    return reasons


def process_file(input_path: Path, output_path: Path | None, rejects_path: Path | None, args: argparse.Namespace) -> dict[str, Any]:
    total = 0
    kept = 0
    flag_counts: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    examples: dict[str, str] = {}

    output_handle = output_path.open("w", encoding="utf-8") if output_path else None
    rejects_handle = rejects_path.open("w", encoding="utf-8") if rejects_path else None
    try:
        with input_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                total += 1
                row = json.loads(line)
                flags = artifact_flags(row)
                for flag, value in flags.items():
                    if value:
                        flag_counts[flag] += 1
                        examples.setdefault(flag, str(row.get("id", total)))
                reasons = reject_reasons(flags, args)
                if reasons:
                    for reason in reasons:
                        reject_counts[reason] += 1
                    if rejects_handle:
                        rejected = dict(row)
                        rejected["reject_reasons"] = reasons
                        rejects_handle.write(json.dumps(rejected, ensure_ascii=False) + "\n")
                    continue
                kept += 1
                if output_handle:
                    output_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if output_handle:
            output_handle.close()
        if rejects_handle:
            rejects_handle.close()

    return {
        "input": str(input_path),
        "output": str(output_path) if output_path else None,
        "rejects": str(rejects_path) if rejects_path else None,
        "total": total,
        "kept": kept,
        "rejected": total - kept,
        "flags": dict(sorted(flag_counts.items())),
        "reject_reasons": dict(sorted(reject_counts.items())),
        "examples": dict(sorted(examples.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile and filter Qwen SFT JSONL artifacts.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rejects", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reject-multi-assistant", action="store_true")
    parser.add_argument("--reject-multi-think", action="store_true")
    parser.add_argument("--reject-missing-think", action="store_true")
    parser.add_argument("--reject-role-literal", action="store_true")
    args = parser.parse_args()

    summary = process_file(args.input, args.output, args.rejects, args)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
