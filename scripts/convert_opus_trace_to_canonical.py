#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
}


def iter_records(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if isinstance(record, dict):
                yield line_no, record


def normalize_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    return ROLE_MAP.get(role, role or "user")


def normalize_message(message: Any) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return None
    role = normalize_role(message.get("role") or message.get("from"))
    content = message.get("content") if "content" in message else message.get("value", "")
    normalized: dict[str, Any] = {"role": role, "content": "" if content is None else str(content)}
    if message.get("tool_calls"):
        normalized["tool_calls"] = message["tool_calls"]
    if message.get("name") and role == "tool":
        normalized["name"] = str(message["name"])
    return normalized


def extract_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    raw = record.get("messages") or record.get("conversations") or []
    if isinstance(raw, list):
        return [msg for item in raw if (msg := normalize_message(item))]

    messages = []
    if record.get("input"):
        messages.append({"role": "user", "content": str(record["input"])})
    if record.get("output"):
        messages.append({"role": "assistant", "content": str(record["output"])})
    return messages


def has_think_tags(text: str) -> bool:
    return "<think>" in text or "</think>" in text or "<thinking>" in text or "</thinking>" in text


def build_reasoning_prefix(record: dict[str, Any]) -> str:
    parts = []
    for key in ("inverted_reasoning", "reasoning_bubble"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
        elif isinstance(value, list):
            joined = "\n".join(str(item).strip() for item in value if str(item).strip())
            if joined:
                parts.append(joined)
    if not parts:
        return ""
    merged = "\n\n".join(parts).strip()
    if has_think_tags(merged):
        return merged
    return f"<think>\n{merged}\n</think>"


def inject_reasoning(record: dict[str, Any], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reasoning = build_reasoning_prefix(record)
    if not reasoning:
        return messages

    injected = False
    output = str(record.get("output") or "").strip()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        content = str(message.get("content") or "").strip()
        if has_think_tags(content):
            injected = True
            break
        if output and content and output in content:
            message["content"] = f"{reasoning}\n\n{content}"
            injected = True
            break
        if not injected:
            message["content"] = f"{reasoning}\n\n{content}" if content else reasoning
            injected = True
            break

    if not injected:
        messages.append({"role": "assistant", "content": reasoning})
    return messages


def infer_category(record: dict[str, Any]) -> str:
    category = str(record.get("category") or "").strip().lower()
    domain = str(record.get("domain") or "").strip().lower()
    text = json.dumps(record, ensure_ascii=False).lower()
    if category:
        return category
    if domain:
        return domain
    if any(token in text for token in ("def ", "class ", "```python", "pytest", "javascript", "typescript", "rust", "golang")):
        return "coding"
    if any(token in text for token in ("math", "theorem", "proof", "calculate", "equation")):
        return "math"
    if "<think>" in text or "inverted_reasoning" in record or "reasoning_bubble" in record:
        return "reasoning_trace"
    return "generic_chat_or_qa"


def infer_language(text: str) -> str | None:
    hints = [
        ("python", re.compile(r"\b(def|import|from|class)\s+|\.py\b|```python")),
        ("typescript", re.compile(r"\b(import|export|interface|type)\s+|\.tsx?\b|```ts")),
        ("javascript", re.compile(r"\b(const|let|var|function)\s+|\.jsx?\b|```js")),
        ("go", re.compile(r"\bpackage\s+main\b|\bfunc\s+\w+\s*\(|\.go\b")),
        ("rust", re.compile(r"\bfn\s+\w+\s*\(|\blet\s+mut\b|\.rs\b")),
        ("shell", re.compile(r"\b(bash|sh|pytest|npm|pnpm|git|cargo|go test)\b")),
    ]
    for language, pattern in hints:
        if pattern.search(text):
            return language
    return None


def convert_record(record: dict[str, Any], source: str, index: int) -> dict[str, Any] | None:
    messages = inject_reasoning(record, extract_messages(record))
    if not messages:
        return None
    text = json.dumps(record, ensure_ascii=False)
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return {
        "id": str(record.get("id") or f"{source}-{index:06d}"),
        "category": infer_category(record),
        "source": source,
        "messages": messages,
        "metadata": {
            **meta,
            **metadata,
            "language": metadata.get("language") or infer_language(text),
            "domain": record.get("domain"),
            "model": record.get("model"),
            "has_inverted_reasoning": bool(record.get("inverted_reasoning")),
            "has_reasoning_bubble": bool(record.get("reasoning_bubble")),
            "context_chars": len(text),
            "source_index": index,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Opus trace datasets to canonical JSONL while preserving reasoning fields.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", default="opus_trace")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with args.output.open("w", encoding="utf-8") as output:
        for input_path in args.inputs:
            for _, record in iter_records(input_path):
                converted = convert_record(record, args.source, written + skipped + 1)
                if converted is None:
                    skipped += 1
                    continue
                output.write(json.dumps(converted, ensure_ascii=False, separators=(",", ":")) + "\n")
                written += 1
    print(f"wrote={written} skipped={skipped} output={args.output}")


if __name__ == "__main__":
    main()
