#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


PROMPT_RE = re.compile(r"^## Prompt (\d+)\s*$", re.MULTILINE)


def parse_outputs(text: str) -> list[dict[str, Any]]:
    matches = list(PROMPT_RE.finditer(text))
    rows = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[start:end]
        output_marker = "\n## Output\n"
        if output_marker not in block:
            continue
        prompt_text, output = block.split(output_marker, 1)
        rows.append({"prompt_index": int(match.group(1)), "prompt": prompt_text.strip(), "output": output.strip()})
    return rows


def longest_repeated_line_run(lines: list[str]) -> int:
    longest = 1 if lines else 0
    current = 1
    previous = None
    for line in lines:
        normalized = line.strip()
        if normalized and normalized == previous:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
        previous = normalized if normalized else None
    return longest


def evaluate_output(output: str) -> dict[str, Any]:
    think_open = output.count("<think>")
    think_close = output.count("</think>")
    first_answer = output.split("</think>", 1)[1].strip() if "</think>" in output else output.strip()
    think_text = output.split("</think>", 1)[0] if "</think>" in output else output
    think_tokenish = len(think_text.split()) if "<think>" in output else 0
    answer_tokenish = len(first_answer.split())
    assistant_after_answer = bool(re.search(r"(^|\n)assistant\b", first_answer))
    repeated_answer_sentence = False
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", first_answer) if len(part.strip()) > 20]
    seen = set()
    for sentence in sentences:
        normalized = re.sub(r"\s+", " ", sentence.lower())
        if normalized in seen:
            repeated_answer_sentence = True
            break
        seen.add(normalized)
    return {
        "has_file_sep": "<|file_sep|>" in output or "<|fim_prefix|>" in output,
        "think_open": think_open,
        "think_close": think_close,
        "unclosed_think": think_open > think_close,
        "mismatched_think": think_open != think_close,
        "multiple_think_blocks": think_open > 1,
        "assistant_after_answer": assistant_after_answer,
        "think_tokenish": think_tokenish,
        "answer_tokenish": answer_tokenish,
        "think_ratio": round(think_tokenish / max(1, think_tokenish + answer_tokenish), 4),
        "repeated_answer_sentence": repeated_answer_sentence,
        "longest_repeated_line_run": longest_repeated_line_run(first_answer.splitlines()),
    }


def percentile(values: list[int | float], q: float) -> int | float:
    if not values:
        return 0
    sorted_values = sorted(values)
    index = round((len(sorted_values) - 1) * q)
    return sorted_values[index]


def length_profile(evaluated: list[dict[str, Any]], key: str) -> dict[str, int | float]:
    values = [row[key] for row in evaluated]
    return {
        "min": min(values) if values else 0,
        "p50": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "max": max(values) if values else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generation markdown files for formatting/artifact failures.")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--jsonl", action="store_true")
    args = parser.parse_args()

    summaries = []
    for file_path in args.files:
        text = file_path.read_text(errors="replace")
        rows = parse_outputs(text)
        evaluated = []
        for row in rows:
            metrics = evaluate_output(row["output"])
            result = {"file": str(file_path), "prompt_index": row["prompt_index"], **metrics}
            evaluated.append(result)
            if args.jsonl:
                print(json.dumps(result, ensure_ascii=False))
        if not args.jsonl:
            bad_counts = {
                key: sum(1 for row in evaluated if row[key])
                for key in [
                    "has_file_sep",
                    "unclosed_think",
                    "mismatched_think",
                    "multiple_think_blocks",
                    "assistant_after_answer",
                    "repeated_answer_sentence",
                ]
            }
            summary = {
                "file": str(file_path),
                "outputs": len(evaluated),
                **bad_counts,
                "think_tokenish": length_profile(evaluated, "think_tokenish"),
                "answer_tokenish": length_profile(evaluated, "answer_tokenish"),
                "think_ratio": length_profile(evaluated, "think_ratio"),
            }
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            for result in evaluated:
                print(json.dumps(result, ensure_ascii=False))
    if not args.jsonl and len(summaries) > 1:
        print("\n## Aggregate")
        aggregate = {"files": len(summaries), "outputs": sum(item["outputs"] for item in summaries)}
        for key in ["has_file_sep", "unclosed_think", "mismatched_think", "multiple_think_blocks", "assistant_after_answer", "repeated_answer_sentence"]:
            aggregate[key] = sum(item[key] for item in summaries)
        aggregate["think_tokenish"] = {
            "max": max(item["think_tokenish"]["max"] for item in summaries),
            "p90_max": max(item["think_tokenish"]["p90"] for item in summaries),
        }
        aggregate["answer_tokenish"] = {
            "max": max(item["answer_tokenish"]["max"] for item in summaries),
            "p90_max": max(item["answer_tokenish"]["p90"] for item in summaries),
        }
        print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
