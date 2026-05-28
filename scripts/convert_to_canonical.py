#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

TOOL_HINTS = re.compile(
    r"tool_calls?|function_call|<tool|</tool>|execute|bash|read_file|write_file|edit|grep|search|pytest|npm test",
    re.IGNORECASE,
)
FIM_HINTS = re.compile(r"<\|fim_(?:prefix|suffix|middle)\|>|fim_prefix|fim_suffix|fim_middle", re.IGNORECASE)
PATCH_HINTS = re.compile(r"diff --git|@@\s+-\d|\+\+\+ b/|--- a/|apply_patch|<<<<<<<|>>>>>>>", re.IGNORECASE)
DEBUG_HINTS = re.compile(r"traceback|error:|failed|pytest|assertionerror|exception|stack trace|compiler|lint", re.IGNORECASE)
REASONING_HINTS = re.compile(r"<thinking>|</thinking>|reasoning|reflection|self[- ]?correct|思考|反思|纠错", re.IGNORECASE)

ROLE_MAP = {
    "human": "user",
    "user": "user",
    "instruction": "user",
    "prompt": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def iter_records(path: Path) -> Iterable[tuple[int, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                yield line_no, json.loads(line)
        return

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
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


def normalize_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    return ROLE_MAP.get(role, role or "user")


def normalize_message(message: Any) -> dict[str, Any] | None:
    if isinstance(message, str):
        return {"role": "user", "content": message}
    if not isinstance(message, dict):
        return None

    role = normalize_role(
        message.get("role")
        or message.get("from")
        or message.get("speaker")
        or message.get("author")
        or message.get("name")
    )
    content = (
        message.get("content")
        if "content" in message
        else message.get("value", message.get("text", message.get("message", "")))
    )
    normalized: dict[str, Any] = {"role": role, "content": "" if content is None else str(content)}

    if message.get("name") and role == "tool":
        normalized["name"] = str(message["name"])
    if message.get("tool_calls"):
        normalized["tool_calls"] = message["tool_calls"]
    if message.get("function_call"):
        normalized["tool_calls"] = [message["function_call"]]
    return normalized


def extract_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    raw_messages = (
        record.get("messages")
        or record.get("conversations")
        or record.get("conversation")
        or record.get("turns")
        or record.get("dialogue")
    )
    if isinstance(raw_messages, list):
        return [msg for item in raw_messages if (msg := normalize_message(item))]

    instruction = record.get("instruction") or record.get("prompt") or record.get("question") or record.get("input")
    output = record.get("output") or record.get("answer") or record.get("response") or record.get("completion")
    messages: list[dict[str, Any]] = []
    if record.get("system"):
        messages.append({"role": "system", "content": str(record["system"])})
    if instruction is not None:
        messages.append({"role": "user", "content": str(instruction)})
    if output is not None:
        messages.append({"role": "assistant", "content": str(output)})
    return messages


def infer_category(record: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    explicit = str(record.get("category", "")).strip().lower()
    if explicit:
        return explicit
    if {"prefix", "suffix", "middle"}.issubset(record):
        return "fim"

    text = flatten_text(record)
    has_tool = any(message.get("role") == "tool" or message.get("tool_calls") for message in messages)
    if has_tool or TOOL_HINTS.search(text):
        return "tool_trajectory"
    if FIM_HINTS.search(text):
        return "fim"
    if PATCH_HINTS.search(text):
        return "repo_edit"
    if DEBUG_HINTS.search(text):
        return "debug_fix"
    if REASONING_HINTS.search(text):
        return "reasoning_trace"
    return "generic_chat_or_qa"


def infer_language(text: str) -> str | None:
    hints = [
        ("python", re.compile(r"\b(def|import|from|class)\s+|\.py\b")),
        ("typescript", re.compile(r"\b(import|export|interface|type)\s+|\.tsx?\b")),
        ("javascript", re.compile(r"\b(const|let|var|function)\s+|\.jsx?\b")),
        ("go", re.compile(r"\bpackage\s+main\b|\bfunc\s+\w+\s*\(|\.go\b")),
        ("rust", re.compile(r"\bfn\s+\w+\s*\(|\blet\s+mut\b|\.rs\b")),
        ("shell", re.compile(r"\b(bash|sh|pytest|npm|pnpm|git|cargo|go test)\b")),
    ]
    for language, pattern in hints:
        if pattern.search(text):
            return language
    return None


def convert_record(record: Any, source: str, index: int) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None

    if {"prefix", "suffix", "middle"}.issubset(record):
        text = flatten_text(record)
        return {
            "id": str(record.get("id") or f"{source}-{index:06d}"),
            "category": "fim",
            "source": source,
            "prefix": str(record["prefix"]),
            "suffix": str(record["suffix"]),
            "middle": str(record["middle"]),
            "metadata": {
                **(record.get("metadata") if isinstance(record.get("metadata"), dict) else {}),
                "language": infer_language(text),
                "source_index": index,
            },
        }

    messages = extract_messages(record)
    if not messages:
        return None

    text = flatten_text(record)
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return {
        "id": str(record.get("id") or record.get("uuid") or f"{source}-{index:06d}"),
        "category": infer_category(record, messages),
        "source": source,
        "messages": messages,
        "metadata": {
            **metadata,
            "language": metadata.get("language") or infer_language(text),
            "context_chars": len(text),
            "source_index": index,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert common chat/code JSON or JSONL data to canonical JSONL.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", default="unknown")
    parser.add_argument("--max-records", type=int, default=0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    with args.output.open("w", encoding="utf-8") as output:
        for input_path in args.inputs:
            for _, record in iter_records(input_path):
                if args.max_records and written >= args.max_records:
                    break
                converted = convert_record(record, args.source, written + skipped + 1)
                if converted is None:
                    skipped += 1
                    continue
                output.write(json.dumps(converted, ensure_ascii=False, separators=(",", ":")) + "\n")
                written += 1
            if args.max_records and written >= args.max_records:
                break

    print(f"wrote={written} skipped={skipped} output={args.output}")


if __name__ == "__main__":
    main()
