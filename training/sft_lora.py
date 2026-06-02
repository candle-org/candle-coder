#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import os

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments


class TextDataset(Dataset):
    def __init__(self, path: Path, tokenizer: Any, max_length: int, overlength_strategy: str) -> None:
        self.rows = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlength_strategy = overlength_strategy
        self.total_rows = 0
        self.dropped_overlength = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                messages = row.get("messages")
                candidate: Any
                if isinstance(messages, list) and messages:
                    candidate = messages
                elif isinstance(row.get("text"), str) and row["text"].strip():
                    candidate = row["text"]
                else:
                    continue
                self.total_rows += 1
                if overlength_strategy == "drop" and self._token_length(candidate) > max_length:
                    self.dropped_overlength += 1
                    continue
                self.rows.append(candidate)

    def __len__(self) -> int:
        return len(self.rows)

    def _token_length(self, row: Any) -> int:
        if isinstance(row, str):
            return len(self.tokenizer(row, add_special_tokens=False)["input_ids"])
        text = self.tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=False)
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _clip(self, input_ids: list[int], labels: list[int]) -> tuple[list[int], list[int]]:
        if len(input_ids) <= self.max_length:
            return input_ids, labels
        if self.overlength_strategy == "error":
            raise ValueError(
                f"Sample has {len(input_ids)} tokens, exceeding max_length={self.max_length}. "
                "Increase --max-length or use --overlength-strategy drop/truncate_left/truncate_right explicitly."
            )
        if self.overlength_strategy == "truncate_left":
            return input_ids[-self.max_length:], labels[-self.max_length:]
        if self.overlength_strategy == "truncate_right":
            return input_ids[: self.max_length], labels[: self.max_length]
        raise ValueError(f"Unsupported overlength strategy after dataset filtering: {self.overlength_strategy}")

    def _encode_text_only(self, text: str) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            text,
            truncation=False,
            padding=False,
            return_tensors=None,
        )
        input_ids = encoded["input_ids"]
        labels = list(input_ids)
        input_ids, labels = self._clip(input_ids, labels)
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def _encode_messages(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        input_ids: list[int] = []
        labels: list[int] = []

        for index, message in enumerate(messages):
            prefix = self.tokenizer.apply_chat_template(messages[:index], tokenize=False, add_generation_prompt=False) if index else ""
            upto = self.tokenizer.apply_chat_template(messages[: index + 1], tokenize=False, add_generation_prompt=False)
            piece = upto[len(prefix):]
            piece_ids = self.tokenizer(piece, add_special_tokens=False)["input_ids"]
            input_ids.extend(piece_ids)
            if message.get("role") == "assistant":
                labels.extend(piece_ids)
            else:
                labels.extend([-100] * len(piece_ids))

        input_ids, labels = self._clip(input_ids, labels)
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        if isinstance(row, str):
            return self._encode_text_only(row)
        try:
            return self._encode_messages(row)
        except Exception:
            # Some Qwen3.5 chat-template paths reject malformed or assistant-only prefixes.
            # Fall back to a simple role-prefixed text smoke sample instead of failing the run.
            text = "\n".join(f"{message.get('role', 'unknown')}: {message.get('content', '')}" for message in row)
            return self._encode_text_only(text)


@dataclass
class DataCollator:
    tokenizer: Any

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            {
                "input_ids": [feature["input_ids"] for feature in features],
                "attention_mask": [feature["attention_mask"] for feature in features],
            },
            padding=True,
            return_tensors="pt",
        )
        max_length = batch["input_ids"].shape[1]
        label_rows = []
        for feature in features:
            label = feature["labels"]
            pad_length = max_length - label.shape[0]
            if pad_length > 0:
                label = torch.cat([label, torch.full((pad_length,), -100, dtype=torch.long)])
            label_rows.append(label)
        batch["labels"] = torch.stack(label_rows)
        return batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Qwen SFT trainer for sanity experiments.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Base")
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--eval-file", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--overlength-strategy",
        choices=["error", "drop", "truncate_left", "truncate_right"],
        default="error",
    )
    parser.add_argument("--train-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--fsdp", default=None)
    parser.add_argument("--fsdp-config", default=None)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-final-save", action="store_true")
    parser.add_argument("--report-to", default="tensorboard", help="Trainer reporting backend, or 'none' to disable reporting.")
    args = parser.parse_args()

    fsdp_activation_checkpointing = False
    if args.fsdp_config is not None:
        with open(args.fsdp_config, "r", encoding="utf-8") as handle:
            fsdp_activation_checkpointing = bool(json.load(handle).get("activation_checkpointing", False))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        trust_remote_code=True,
        attn_implementation="sdpa",
        quantization_config=quantization_config,
        device_map="auto" if args.load_in_4bit else None,
    )
    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    if args.train_mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)
        if args.bf16:
            model = model.to(torch.bfloat16)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    elif args.bf16:
        model = model.to(torch.bfloat16)
    use_training_gradient_checkpointing = not fsdp_activation_checkpointing
    if use_training_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.train_mode == "lora":
        model.print_trainable_parameters()
    else:
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in model.parameters())
        print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {100 * trainable / total:.4f}")

    train_dataset = TextDataset(args.train_file, tokenizer, args.max_length, args.overlength_strategy)
    eval_dataset = None if args.no_eval or args.eval_file is None else TextDataset(args.eval_file, tokenizer, args.max_length, args.overlength_strategy)
    print(
        f"train rows: kept={len(train_dataset)} total={train_dataset.total_rows} "
        f"dropped_overlength={train_dataset.dropped_overlength} max_length={args.max_length} "
        f"overlength_strategy={args.overlength_strategy}"
    )
    if eval_dataset is not None:
        print(
            f"eval rows: kept={len(eval_dataset)} total={eval_dataset.total_rows} "
            f"dropped_overlength={eval_dataset.dropped_overlength} max_length={args.max_length} "
            f"overlength_strategy={args.overlength_strategy}"
        )

    report_to = [] if args.report_to.lower() in {"none", "no", "false", "0"} else [args.report_to]

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_strategy="no" if eval_dataset is None else "steps",
        eval_steps=args.eval_steps,
        save_strategy="no" if args.no_save else "steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=args.bf16,
        fp16=not args.bf16,
        gradient_checkpointing=use_training_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_training_gradient_checkpointing else None,
        ddp_find_unused_parameters=False,
        report_to=report_to,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        fsdp=args.fsdp,
        fsdp_config=args.fsdp_config,
        deepspeed=args.deepspeed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(tokenizer),
    )
    trainer.train()
    if not args.no_final_save:
        trainer.save_model(str(args.output_dir / "final"))
        tokenizer.save_pretrained(str(args.output_dir / "final"))


if __name__ == "__main__":
    main()
