#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_STOP_STRINGS = [
    "<|file_sep|>",
    "<|fim_prefix|>",
    "\nassistant\n",
    "\nassistant\n<think>",
    "\nAssistant:",
    "<|im_end|>",
]


def trim_at_stop(text: str, stop_strings: list[str]) -> tuple[str, str]:
    earliest_index = None
    matched = ""
    for stop_string in stop_strings:
        index = text.find(stop_string)
        if index >= 0 and (earliest_index is None or index < earliest_index):
            earliest_index = index
            matched = stop_string
    if earliest_index is None:
        return text, ""
    return text[:earliest_index], matched


def load_prompts(path: Path | None, limit: int | None = None, drop_assistant: bool = False) -> list[list[dict[str, str]]]:
    if path is None:
        prompts = [
            [{"role": "user", "content": "Explain why binary search is O(log n), using concise reasoning."}],
            [{"role": "user", "content": "Write a Python function add(a, b) and briefly explain it."}],
        ]
        return prompts[:limit] if limit is not None else prompts
    prompts = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if isinstance(messages, list):
                prompt_messages = messages
                if drop_assistant:
                    prompt_messages = [message for message in messages if message.get("role") != "assistant"]
                prompts.append(prompt_messages)
                if limit is not None and len(prompts) >= limit:
                    break
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate from a full Hugging Face Qwen checkpoint, with optional legacy PEFT adapter.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--drop-assistant", action="store_true")
    parser.add_argument("--raw-eos", action="store_true", help="Use only tokenizer.eos_token_id; diagnostic mode for non-chat generation behavior.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--stop", action="append", default=[], help="Stop string; can be passed multiple times.")
    parser.add_argument("--use-artifact-stops", action="store_true", help="Use heuristic artifact stop strings for debugging only.")
    parser.add_argument("--show-stop-reason", action="store_true")
    args = parser.parse_args()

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

    eos_token_id = tokenizer.eos_token_id
    if not args.raw_eos:
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_token_id = [tokenizer.eos_token_id, im_end_id]

    for index, messages in enumerate(load_prompts(args.prompts, args.limit, args.drop_assistant), 1):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True)
        stop_strings = (DEFAULT_STOP_STRINGS if args.use_artifact_stops else []) + args.stop
        text, stop_reason = trim_at_stop(text, stop_strings)
        print(f"\n## Prompt {index}\n")
        print(messages[-1].get("content", ""))
        print("\n## Output\n")
        print(text.strip())
        if args.show_stop_reason and stop_reason:
            print(f"\n[stopped at: {stop_reason!r}]")


if __name__ == "__main__":
    main()
