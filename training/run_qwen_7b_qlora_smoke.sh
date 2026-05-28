#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python training/sft_lora.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --train-file data/processed/qwen_sft_reasoning_train_512.jsonl \
  --eval-file data/processed/qwen_sft_reasoning_eval_64.jsonl \
  --output-dir outputs/qwen_7b_qlora_smoke \
  --max-length 1024 \
  --epochs 1 \
  --max-steps 5 \
  --learning-rate 1e-4 \
  --per-device-train-batch-size 1 \
  --per-device-eval-batch-size 1 \
  --gradient-accumulation-steps 2 \
  --logging-steps 1 \
  --eval-steps 5 \
  --save-steps 5 \
  --lora-r 16 \
  --lora-alpha 32 \
  --bf16 \
  --load-in-4bit
