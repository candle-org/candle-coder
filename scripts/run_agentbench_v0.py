#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_generation_artifacts import evaluate_output, length_profile


CODE_FENCE_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_context(fixture_root: Path, task: dict[str, Any]) -> str:
    sections = []
    for relative in task.get("context_files", []):
        path = fixture_root / task["fixture"] / relative
        text = path.read_text(encoding="utf-8")
        sections.append(f"## File: {relative}\n```\n{text.rstrip()}\n```")
    return "\n\n".join(sections)


def build_messages(fixture_root: Path, task: dict[str, Any]) -> list[dict[str, str]]:
    context = read_context(fixture_root, task)
    verification = "\n".join(f"- {command}" for command in task.get("verification_commands", [])) or "- none"
    expected = ", ".join(task.get("expected_files", [])) or "none"
    content = f"""You are evaluating a local code-agent task. Use the repository context below and answer the task directly.

Repository context:

{context}

Task:
{task['task']}

Expected files to modify: {expected}
Verification commands:
{verification}

Return a concise answer. If code is requested, include the corrected code in a fenced code block.
""".strip()
    return [{"role": "user", "content": content}]


def eos_ids(tokenizer: Any, raw_eos: bool) -> int | list[int]:
    if raw_eos:
        return tokenizer.eos_token_id
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return [tokenizer.eos_token_id, im_end_id]


def generate(task: dict[str, Any], fixture_root: Path, tokenizer: Any, model: Any, args: argparse.Namespace) -> dict[str, Any]:
    messages = build_messages(fixture_root, task)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    started = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=eos_ids(tokenizer, args.raw_eos),
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - started
    generated = output[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {
        "id": task["id"],
        "family": task["family"],
        "prompt": task["task"],
        "output": text,
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "generated_tokens": int(generated.shape[0]),
        "seconds": round(elapsed, 3),
    }


def first_code_block(text: str) -> str:
    match = CODE_FENCE_RE.search(text)
    return match.group(1) if match else ""


def score_task(task: dict[str, Any], output: str) -> dict[str, Any]:
    rubric = task.get("rubric", {})
    lower_output = output.lower()
    lower_code = first_code_block(output).lower()
    haystack = lower_code or lower_output
    missing = [item for item in rubric.get("must_include", []) if item.lower() not in haystack]
    forbidden = [item for item in rubric.get("must_not_include", []) if item.lower() in haystack]
    referenced = [path for path in rubric.get("reference_files", []) if path.lower() in lower_output]
    needs_code = any(item.startswith("def ") for item in rubric.get("must_include", []))
    has_code = bool(first_code_block(output))
    too_short = len(output.strip()) < int(rubric.get("answer_min_chars", 0))
    patch_parse_failure = needs_code and not has_code
    passed = not missing and not forbidden and not too_short and not patch_parse_failure
    return {
        "passed": passed,
        "missing_required": missing,
        "forbidden_present": forbidden,
        "referenced_files": referenced,
        "patch_parse_failure": patch_parse_failure,
        "too_short": too_short,
    }


def write_outputs(results: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "generations.md").open("w", encoding="utf-8") as handle:
        for index, result in enumerate(results, 1):
            handle.write(f"\n## Prompt {index}\n\n{result['prompt']}\n\n## Output\n\n{result['output']}\n")
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")


def summarize(results: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    artifact_counts: Counter[str] = Counter()
    for result in results:
        by_family[result["family"]].append(result)
        for key in ["has_file_sep", "unclosed_think", "mismatched_think", "multiple_think_blocks", "assistant_after_answer", "repeated_answer_sentence"]:
            if result["artifacts"][key]:
                artifact_counts[key] += 1
    summary = {
        "tasks": len(results),
        "passed": sum(1 for result in results if result["score"]["passed"]),
        "patch_parse_failures": sum(1 for result in results if result["score"]["patch_parse_failure"]),
        "length_diagnostics": {
            "hit_max_new_tokens": sum(1 for result in results if result.get("hit_max_new_tokens")),
        },
        "artifact_failures": dict(sorted(artifact_counts.items())),
        "by_family": {},
        "prompt_tokens": length_profile(results, "prompt_tokens"),
        "generated_tokens": length_profile(results, "generated_tokens"),
        "think_tokenish": length_profile([result["artifacts"] for result in results], "think_tokenish"),
        "answer_tokenish": length_profile([result["artifacts"] for result in results], "answer_tokenish"),
    }
    for family, family_results in sorted(by_family.items()):
        summary["by_family"][family] = {
            "tasks": len(family_results),
            "passed": sum(1 for result in family_results if result["score"]["passed"]),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic offline AgentBench-v0 tasks against a full HF checkpoint.")
    parser.add_argument("--model")
    parser.add_argument("--adapter", default="", help="Optional legacy PEFT adapter; full-model checkpoints are the default path.")
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--fixture-root", type=Path, default=Path("eval/agentbench_v0/fixtures"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--raw-eos", action="store_true")
    parser.add_argument("--rescore-results", type=Path, help="Recompute summary from an existing results.jsonl without loading a model.")
    args = parser.parse_args()

    if args.rescore_results:
        results = load_jsonl(args.rescore_results)
        for result in results:
            if "output" in result:
                result["artifacts"] = evaluate_output(result["output"])
            result.setdefault("hit_max_new_tokens", False)
        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = summarize(results, output_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.tasks is None:
        raise SystemExit("--tasks is required unless --rescore-results is used")

    tasks = load_jsonl(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    if args.model is None:
        raise SystemExit("--model is required unless --rescore-results is used")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results = []
    for task in tasks:
        result = generate(task, args.fixture_root, tokenizer, model, args)
        result["score"] = score_task(task, result["output"])
        result["artifacts"] = evaluate_output(result["output"])
        result["hit_max_new_tokens"] = result["generated_tokens"] >= args.max_new_tokens
        results.append(result)
        print(json.dumps({"id": result["id"], "passed": result["score"]["passed"], "seconds": result["seconds"]}, ensure_ascii=False))

    write_outputs(results, args.output_dir)
    summary = summarize(results, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
