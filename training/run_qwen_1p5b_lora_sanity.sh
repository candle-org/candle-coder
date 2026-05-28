#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python training/sft_lora.py \
  --model Qwen/Qwen2.5-Coder-1.5B \
  --train-file data/processed/qwen_sft_reasoning_train_512.jsonl \
  --eval-file data/processed/qwen_sft_reasoning_eval_64.jsonl \
  --output-dir outputs/qwen_1p5b_lora_sanity \
  --max-length 2048 \
  --epochs 1 \
  --max-steps 100 \
  --learning-rate 1e-4 \
  --per-device-train-batch-size 1 \
  --per-device-eval-batch-size 1 \
  --gradient-accumulation-steps 4 \
  --logging-steps 5 \
  --eval-steps 25 \
  --save-steps 50 \
  --bf16
