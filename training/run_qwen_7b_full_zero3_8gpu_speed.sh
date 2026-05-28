#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

NUM_GPUS=${NUM_GPUS:-8}
MAX_LENGTH=${MAX_LENGTH:-4096}
MAX_STEPS=${MAX_STEPS:-5}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/qwen_7b_full_zero3_8gpu_${MAX_LENGTH}_speed}
TRAIN_FILE=${TRAIN_FILE:-data/processed/qwen_sft_reasoning_train_full.bucketed.jsonl}

python -m torch.distributed.run --nproc_per_node ${NUM_GPUS} training/sft_lora.py \
  --train-mode full \
  --model checkpoints/Qwen2.5-Coder-7B \
  --train-file ${TRAIN_FILE} \
  --output-dir ${OUTPUT_DIR} \
  --max-length ${MAX_LENGTH} \
  --overlength-strategy drop \
  --epochs 1 \
  --max-steps ${MAX_STEPS} \
  --learning-rate 5e-6 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --logging-steps 1 \
  --bf16 \
  --deepspeed training/configs/deepspeed_zero3_bf16.json \
  --no-eval \
  --no-save \
  --no-final-save
