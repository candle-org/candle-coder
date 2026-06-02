#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_generation_artifacts import evaluate_output, length_profile


NEEDLE_TEMPLATE = "The unique project access code is {needle}."
FILLER_PARAGRAPH = (
    "This repository note describes ordinary implementation details, naming conventions, "
    "test setup, refactoring constraints, and examples that are not the answer. "
    "It is intentionally repetitive context used to test long-context retrieval. "
)


REPO_FILES = {
    "billing/models.py": """class Invoice:\n    def __init__(self, subtotal_cents: int, tax_cents: int):\n        self.subtotal_cents = subtotal_cents\n        self.tax_cents = tax_cents\n\n    @property\n    def total_cents(self) -> int:\n        return self.subtotal_cents + self.tax_cents\n""",
    "billing/discounts.py": """def apply_discount(total_cents: int, percent: int) -> int:\n    discount = total_cents * percent // 100\n    return total_cents - discount\n""",
    "billing/formatting.py": """def format_cents(cents: int) -> str:\n    dollars = cents / 100\n    return f\"${dollars:.2f}\"\n""",
    "billing/service.py": """from billing.discounts import apply_discount\nfrom billing.formatting import format_cents\n\n\ndef invoice_total(invoice, discount_percent=0):\n    total = invoice.subtotal_cents\n    if discount_percent:\n        total = apply_discount(total, discount_percent)\n    return format_cents(total)\n""",
    "tests/test_billing.py": """from billing.models import Invoice\nfrom billing.service import invoice_total\n\n\ndef test_invoice_total_includes_tax():\n    invoice = Invoice(subtotal_cents=1000, tax_cents=80)\n    assert invoice_total(invoice) == \"$10.80\"\n\n\ndef test_invoice_total_applies_discount_after_tax():\n    invoice = Invoice(subtotal_cents=1000, tax_cents=100)\n    assert invoice_total(invoice, discount_percent=10) == \"$9.90\"\n""",
}


def eos_ids(tokenizer: Any, raw_eos: bool) -> int | list[int]:
    if raw_eos:
        return tokenizer.eos_token_id
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return [tokenizer.eos_token_id, im_end_id]


def load_model(model_path: str, adapter: str) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def count_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def model_max_length(model: Any, tokenizer: Any, fallback: int = 32768) -> int:
    config = getattr(model, "config", None)
    for source in (config, getattr(config, "text_config", None)):
        if source is None:
            continue
        value = getattr(source, "max_position_embeddings", None)
        if isinstance(value, int) and 0 < value < 1_000_000_000:
            return int(value)
    tok_value = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_value, int) and 0 < tok_value < 1_000_000_000:
        return int(tok_value)
    return fallback


def effective_target(model: Any, tokenizer: Any, requested: int, max_new_tokens: int, margin: int) -> int:
    return min(requested, max(1, model_max_length(model, tokenizer) - max_new_tokens - margin))


def repeat_to_context(tokenizer: Any, prefix: str, filler: str, instruction: str, target_tokens: int) -> list[dict[str, str]]:
    def messages_for(filler_text: str) -> list[dict[str, str]]:
        context = prefix + ("\n\n" + filler_text if filler_text else "")
        return [{"role": "user", "content": f"{context}\n\n{instruction}"}]

    base_tokens = count_tokens(tokenizer, messages_for(""))
    filler_tokens = max(1, len(tokenizer(filler, add_special_tokens=False)["input_ids"]))
    repeats = max(0, (target_tokens - base_tokens) // filler_tokens + 128)
    filler_text = filler * repeats
    if count_tokens(tokenizer, messages_for(filler_text)) <= target_tokens:
        return messages_for(filler_text)

    low = 0
    high = len(filler_text)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = filler_text[:middle]
        if count_tokens(tokenizer, messages_for(candidate)) <= target_tokens:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return messages_for(best)


def fit_context(tokenizer: Any, instruction: str, target_tokens: int, needle: str | None = None) -> list[dict[str, str]]:
    if needle:
        prefix = FILLER_PARAGRAPH * 8 + "\n" + NEEDLE_TEMPLATE.format(needle=needle) + "\n" + FILLER_PARAGRAPH * 8
    else:
        prefix = FILLER_PARAGRAPH
    return repeat_to_context(tokenizer, prefix, FILLER_PARAGRAPH, instruction, target_tokens)


def trim_to_token_budget(tokenizer: Any, messages: list[dict[str, str]], budget: int) -> list[dict[str, str]]:
    if count_tokens(tokenizer, messages) <= budget:
        return messages
    content = messages[0]["content"]
    low = 0
    high = len(content)
    best = content[:1]
    while low <= high:
        middle = (low + high) // 2
        candidate = [{"role": "user", "content": content[:middle]}]
        if count_tokens(tokenizer, candidate) <= budget:
            best = content[:middle]
            low = middle + 1
        else:
            high = middle - 1
    return [{"role": "user", "content": best}]


def build_needle_prompt(tokenizer: Any, requested_tokens: int, prompt_budget: int) -> dict[str, Any]:
    target_tokens = min(requested_tokens, prompt_budget)
    needle = f"CANDLE-{requested_tokens}-ORBIT"
    instruction = "Find the unique project access code hidden in the context. Answer with only the code."
    messages = fit_context(tokenizer, instruction, target_tokens, needle=needle)
    messages = trim_to_token_budget(tokenizer, messages, prompt_budget)
    return {"task_set": "needle", "target_tokens": requested_tokens, "messages": messages, "expected": needle}


def repo_context_block() -> str:
    sections = []
    for path, text in REPO_FILES.items():
        sections.append(f"## File: {path}\n```python\n{text.rstrip()}\n```")
    return "\n\n".join(sections)


def build_repo_prompt(tokenizer: Any, requested_tokens: int, prompt_budget: int) -> dict[str, Any]:
    target_tokens = min(requested_tokens, prompt_budget)
    instruction = (
        "The tests fail because invoice_total does not include tax before formatting or discounting. "
        "Identify the file to change and provide the corrected invoice_total function in a Python code block."
    )
    messages = repeat_to_context(tokenizer, repo_context_block(), FILLER_PARAGRAPH, instruction, target_tokens)
    messages = trim_to_token_budget(tokenizer, messages, prompt_budget)
    return {
        "task_set": "repo_context",
        "target_tokens": requested_tokens,
        "messages": messages,
        "expected": "invoice.subtotal_cents + invoice.tax_cents",
    }


def peak_memory_stats() -> dict[str, float] | None:
    if not torch.cuda.is_available():
        return None
    values = [torch.cuda.max_memory_allocated(device) / 1024**3 for device in range(torch.cuda.device_count())]
    return {
        "max": round(max(values), 3),
        "sum": round(sum(values), 3),
    }


def generate_case(case: dict[str, Any], tokenizer: Any, model: Any, args: argparse.Namespace) -> dict[str, Any]:
    prompt = tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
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
    seconds = time.time() - started
    generated = output[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    peak_memory = None
    if torch.cuda.is_available():
        peak_memory = peak_memory_stats()
    expected = str(case["expected"]).lower()
    output_lower = text.lower()
    success = expected in output_lower
    if case["task_set"] == "repo_context":
        success = success and "def invoice_total" in output_lower
    artifacts = evaluate_output(text)
    return {
        "task_set": case["task_set"],
        "target_tokens": case["target_tokens"],
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "generated_tokens": int(generated.shape[0]),
        "seconds": round(seconds, 3),
        "peak_memory_gb": peak_memory,
        "success": success,
        "expected": case["expected"],
        "output": text,
        "artifacts": artifacts,
    }


def write_outputs(results: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    with (output_dir / "generations.md").open("w", encoding="utf-8") as handle:
        for index, result in enumerate(results, 1):
            handle.write(f"\n## Prompt {index}\n\n{result['task_set']} target={result['target_tokens']} prompt_tokens={result['prompt_tokens']}\n\n## Output\n\n{result['output']}\n")


def summarize(results: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    artifact_keys = ["has_file_sep", "unclosed_think", "mismatched_think", "multiple_think_blocks", "assistant_after_answer", "repeated_answer_sentence"]
    artifact_failures = {key: sum(1 for result in results if result["artifacts"][key]) for key in artifact_keys}
    by_task_set: dict[str, dict[str, int]] = {}
    for task_set in sorted({result["task_set"] for result in results}):
        rows = [result for result in results if result["task_set"] == task_set]
        by_task_set[task_set] = {"cases": len(rows), "success": sum(1 for row in rows if row["success"])}
    summary = {
        "cases": len(results),
        "success": sum(1 for result in results if result["success"]),
        "by_task_set": by_task_set,
        "artifact_failures": {key: value for key, value in artifact_failures.items() if value},
        "prompt_tokens": length_profile(results, "prompt_tokens"),
        "generated_tokens": length_profile(results, "generated_tokens"),
        "seconds": length_profile(results, "seconds"),
        "think_tokenish": length_profile([result["artifacts"] for result in results], "think_tokenish"),
        "answer_tokenish": length_profile([result["artifacts"] for result in results], "answer_tokenish"),
    }
    memory_values = []
    memory_sums = []
    for result in results:
        peak_memory = result.get("peak_memory_gb")
        if isinstance(peak_memory, dict):
            memory_values.append(peak_memory["max"])
            memory_sums.append(peak_memory["sum"])
        elif peak_memory is not None:
            memory_values.append(peak_memory)
    if memory_values:
        summary["peak_memory_gb"] = {
            "min": min(memory_values),
            "p50": sorted(memory_values)[len(memory_values) // 2],
            "max": max(memory_values),
        }
    if memory_sums:
        summary["peak_memory_sum_gb"] = {
            "min": min(memory_sums),
            "p50": sorted(memory_sums)[len(memory_sums) // 2],
            "max": max(memory_sums),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run long-context smoke eval for full HF checkpoints.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="", help="Optional legacy PEFT adapter; full-model checkpoints are the default path.")
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 16384, 32768])
    parser.add_argument("--task-set", choices=["needle", "repo_context", "both"], default="both")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--raw-eos", action="store_true")
    parser.add_argument("--prompt-margin", type=int, default=64)
    args = parser.parse_args()

    tokenizer, model = load_model(args.model, args.adapter)
    builders = []
    if args.task_set in {"needle", "both"}:
        builders.append(build_needle_prompt)
    if args.task_set in {"repo_context", "both"}:
        builders.append(build_repo_prompt)

    results = []
    for length in args.lengths:
        prompt_budget = effective_target(model, tokenizer, length, args.max_new_tokens, args.prompt_margin)
        for builder in builders:
            case = builder(tokenizer, length, prompt_budget)
            result = generate_case(case, tokenizer, model, args)
            results.append(result)
            print(json.dumps({"task_set": result["task_set"], "target_tokens": length, "success": result["success"], "seconds": result["seconds"], "prompt_tokens": result["prompt_tokens"]}, ensure_ascii=False))

    write_outputs(results, args.output_dir)
    summary = summarize(results, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
