#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

NUM_GPUS=${NUM_GPUS:-8}

python -m torch.distributed.run --nproc_per_node ${NUM_GPUS} training/sft_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --train-file data/processed/qwen_sft_reasoning_train_full.jsonl \
  --eval-file data/processed/qwen_sft_reasoning_eval_full.jsonl \
  --output-dir outputs/qwen_7b_lora_fsdp_8gpu_8k_baseline \
  --max-length 8192 \
  --overlength-strategy drop \
  --epochs 1 \
  --max-steps 200 \
  --learning-rate 1e-4 \
  --per-device-train-batch-size 1 \
  --per-device-eval-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --logging-steps 5 \
  --eval-steps 25 \
  --save-steps 50 \
  --lora-r 16 \
  --lora-alpha 32 \
  --bf16 \
  --fsdp "full_shard auto_wrap" \
  --fsdp-config training/configs/fsdp_qwen2.json
