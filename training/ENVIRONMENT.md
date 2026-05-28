# Training Environment

## Recommended environment

Use the cloned environment:

```bash
conda activate slm-coder-qwen3
```

Environment path:

```text
/workspace/condaenvs/slm-coder-qwen3
```

This environment was cloned from the existing `qwen3` environment to avoid re-downloading large CUDA/PyTorch wheels.

## Hardware verified

```text
8 x NVIDIA GeForce RTX 4090
24GB VRAM each
```

Verified with:

```bash
conda run -n slm-coder-qwen3 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
```

Result:

```text
torch 2.8.0+cu128
CUDA runtime 12.8
GPU count 8
```

The system driver reports CUDA 13.0 via `nvidia-smi`, but PyTorch uses its bundled CUDA 12.8 runtime, which is fine with the installed driver.

## Framework choice

Initial experiments should use:

- PyTorch + Transformers for model loading and baseline SFT.
- Accelerate / DeepSpeed for multi-GPU training.
- PEFT for LoRA/QLoRA first-pass experiments.
- TRL for later DPO/GRPO-style alignment experiments.
- vLLM for local inference and gateway testing.

Do not bind the project to LLaMA-Factory yet. It can be added later if we want faster config-driven training, but starting from Transformers/PEFT/TRL keeps the first experiments easier to inspect and customize.

## Verified core package versions

```text
torch        2.8.0+cu128
transformers 4.57.1
accelerate   1.11.0
datasets     4.8.5
peft         0.19.1
trl          1.5.1
deepspeed    0.19.0
vllm         0.11.0
```

## Notes

A previous environment named `slm-coder-train` was created from scratch but PyTorch installation was stopped because downloading the full CUDA stack was slow. Prefer `slm-coder-qwen3` for actual experiments.

Recommended first training mode:

1. 1.5B LoRA sanity check.
2. 7B LoRA/QLoRA baseline.
3. 7B full SFT or partial-layer SFT only after data and eval are stable.
