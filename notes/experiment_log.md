# SLM Coder Experiment Log

## Current objective

Build a small/medium Coder SLM training pipeline that can eventually support Claude Code / Codex-like agent workflows. The current stage is not model quality yet; it is validating data, environment, training, and checkpoint flow.

## Hardware

```text
8 x NVIDIA GeForce RTX 4090, 24GB each
```

Verified in environment:

```bash
conda activate slm-coder-qwen3
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
```

Result:

```text
torch 2.8.0+cu128
CUDA runtime 12.8
GPU count 8
```

## Environment

Main environment:

```bash
conda activate slm-coder-qwen3
```

Key packages:

```text
transformers 4.57.1
accelerate   1.11.0
datasets     4.8.5
peft         0.19.1
trl          1.5.1
deepspeed    0.19.0
vllm         0.11.0
modelscope   1.32.0
bitsandbytes 0.49.2
```

Notes:

- `slm-coder-train` was created earlier but is incomplete; do not use it.
- Use `slm-coder-qwen3` for current experiments.
- Hugging Face direct access may hang; `hf-mirror.com` works for dataset/model metadata.
- Qwen 7B checkpoint should be downloaded through ModelScope for speed.

## Repository structure created

```text
data/
  raw/          # ignored
  processed/    # ignored
  eval/         # ignored
scripts/
training/
  configs/
eval/
gateway/
models/
  thinker_talker/
notes/
outputs/        # ignored
logs/           # ignored
checkpoints/    # ignored
runs/           # ignored
```

Important ignore policy:

- Raw/processed data is ignored.
- Checkpoints and outputs are ignored.
- `.env`, model weights, logs, caches are ignored.

## Research / planning docs

```text
SLM_CODER_RESEARCH_AND_PLAN.md
notes/training_plan.md
notes/hf_datasets_inspection.md
notes/data_schema.md
training/ENVIRONMENT.md
training/README.md
```

## Target datasets

Configured in:

```text
training/configs/datasets_opus_trace.yaml
```

Datasets:

```text
Jackrong/Claude-opus-4.6-TraceInversion-9000x
Jackrong/Claude-opus-4.7-TraceInversion-5000x
angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k
Roman1111111/claude-opus-4.6-10000x
```

Confirmed files:

```text
Jackrong/Claude-opus-4.6-TraceInversion-9000x
- claude-opus-4.6-traceInversion-9000x.jsonl

Jackrong/Claude-opus-4.7-TraceInversion-5000x
- claude-opus-4.7-traceInversion-5000x.jsonl

angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k
- code_train.jsonl
- code_train_no_reasoning.jsonl
- full_train.jsonl
- full_train_no_reasoning.jsonl
- instruct_train.jsonl
- instruct_train_no_reasoning.jsonl
- roleplay_train.jsonl
- roleplay_train_no_reasoning.jsonl

Roman1111111/claude-opus-4.6-10000x
- opus46_final.jsonl
```

## Data access utilities

```text
scripts/list_hf_dataset_files.py
scripts/sample_hf_dataset_file.py
scripts/inspect_hf_datasets.py
```

Useful commands:

```bash
python scripts/list_hf_dataset_files.py \
  Jackrong/Claude-opus-4.6-TraceInversion-9000x \
  Jackrong/Claude-opus-4.7-TraceInversion-5000x \
  angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  Roman1111111/claude-opus-4.6-10000x \
  --mirror
```

```bash
python scripts/sample_hf_dataset_file.py \
  Jackrong/Claude-opus-4.6-TraceInversion-9000x \
  claude-opus-4.6-traceInversion-9000x.jsonl \
  --mirror \
  --lines 1000 \
  --output data/raw/opus46_trace_1k.jsonl
```

## Controlled data sample

Downloaded 1000 lines from each source:

```text
data/raw/opus46_trace_1k.jsonl
data/raw/opus47_trace_1k.jsonl
data/raw/angry_code_1k.jsonl
data/raw/roman_opus46_1k.jsonl
```

These files are ignored by Git.

## Data profiling

Profiler:

```text
scripts/profile_data.py
```

Reports generated:

```text
notes/raw_1k_profile_report.md
notes/canonical_4k_profile_report.md
notes/canonical_4k_clean_profile_report.md
notes/canonical_4k_reasoning_clean_profile_report.md
notes/sanity_train_profile_report.md
notes/sanity_eval_profile_report.md
notes/sanity_reasoning_train_preview.md
notes/qwen_sft_reasoning_profile_report.md
```

## Canonical conversion

Generic converter:

```text
scripts/convert_to_canonical.py
```

Reasoning-preserving Opus converter:

```text
scripts/convert_opus_trace_to_canonical.py
```

Important decision:

The Gemini discussion and data inspection showed that reasoning fields are important. The generic converter was not enough because it did not explicitly preserve fields like:

```text
inverted_reasoning
reasoning_bubble
```

The current source-specific converter injects these fields into assistant content as:

```text
<think>
...
</think>
```

This is the preferred canonical data path for now.

## Clean reasoning-preserved canonical dataset

Generated:

```text
data/processed/opus_trace_reasoning_canonical_4k.jsonl
data/processed/opus_trace_reasoning_canonical_4k.clean.jsonl
data/processed/opus_trace_reasoning_canonical_4k.rejects.jsonl
```

Filtering command used `scripts/filter_canonical.py`.

Result:

```text
total=4000
kept=3995
reject_too_long=4
reject_secret=1
reject_secret_openai_key=1
```

Clean profile:

```text
records: 3995
explicit categories:
- math: 2104
- general: 999
- coding: 892

inferred categories:
- reasoning_trace: 3995
- debug_or_test_feedback: 539
- tool_trajectory: 457
- python: 1808
- javascript: 606
- typescript: 496
- shell: 181
- rust: 28
- go: 28

text length:
- median: 1752 chars
- mean: 3197 chars
- p90: 7821 chars
- p99: 19894 chars
- max: 54897 chars

potential secrets:
- none detected after filtering
```

## Sanity split

Splitter:

```text
scripts/split_canonical.py
```

Generated:

```text
data/processed/sanity_reasoning_train.jsonl 3795 records
data/processed/sanity_reasoning_eval.jsonl  200 records
```

Category mix:

```text
train:
- math: 1999
- general: 949
- coding: 847

eval:
- math: 105
- general: 50
- coding: 45
```

## Qwen SFT formatting

Formatter:

```text
scripts/format_qwen_sft.py
```

Important correction:

The first smoke version trained on the entire rendered chat text. This was corrected. The current trainer uses assistant-only labels:

```text
system/user/tool labels: -100
assistant labels: target tokens
```

Generated small SFT files:

```text
data/processed/qwen_sft_reasoning_train_512.jsonl
data/processed/qwen_sft_reasoning_eval_64.jsonl
```

Each row includes:

```json
{
  "id": "...",
  "category": "...",
  "messages": [...],
  "text": "rendered chat template",
  "metadata": {...}
}
```

Training uses `messages`, while `text` is kept for inspection.

## 1.5B LoRA sanity

Model:

```text
Qwen/Qwen2.5-Coder-1.5B
```

Trainer:

```text
training/sft_lora.py
```

Scripts:

```text
training/run_qwen_1p5b_lora_smoke.sh
training/run_qwen_1p5b_lora_sanity.sh
```

Smoke output:

```text
outputs/qwen_1p5b_lora_smoke/final
```

100-step sanity output:

```text
outputs/qwen_1p5b_lora_sanity/final
```

100-step sanity metrics:

```text
trainable params: 18,464,768 / 1,562,179,072 = 1.1820%
train runtime: 793.5s
train loss: 1.2383

eval loss:
- step 25: 1.0411
- step 50: 0.9963
- step 75: 0.9805
- step 100: 0.9747
```

Generation comparison:

```text
notes/base_generation_small.md
notes/lora_generation_small.md
```

Observation:

- Base model answered normally but drifted into unrelated repetition on one debug prompt.
- LoRA adapter clearly learned `<think>` reasoning style.
- The 100-step adapter also repeated itself on simple code prompts. This is expected for a tiny sanity run and should not be treated as model quality.

## 7B checkpoint

User requested ModelScope for checkpoint download because it is faster.

Downloader:

```text
scripts/download_modelscope.py
```

Download command:

```bash
conda run -n slm-coder-qwen3 python scripts/download_modelscope.py \
  Qwen/Qwen2.5-Coder-7B \
  --output-dir checkpoints/Qwen2.5-Coder-7B
```

Downloaded checkpoint:

```text
checkpoints/Qwen2.5-Coder-7B
```

Size:

```text
15G
```

Files:

```text
config.json
configuration.json
generation_config.json
LICENSE
merges.txt
model-00001-of-00004.safetensors
model-00002-of-00004.safetensors
model-00003-of-00004.safetensors
model-00004-of-00004.safetensors
model.safetensors.index.json
README.md
tokenizer_config.json
tokenizer.json
vocab.json
```

Local load smoke:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n slm-coder-qwen3 python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; import torch; p='checkpoints/Qwen2.5-Coder-7B'; tok=AutoTokenizer.from_pretrained(p, trust_remote_code=True); print('tok', tok.__class__.__name__, tok.vocab_size); m=AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation='sdpa', device_map='auto'); print('model', m.__class__.__name__)"
```

Result:

```text
tok Qwen2TokenizerFast 151643
model Qwen2ForCausalLM
```

## 7B LoRA plan

Do not use QLoRA as the main path because the machine has 8 × 4090.

Current preferred 7B path:

```text
bf16 LoRA on 8 GPUs first
then multi-GPU LoRA sanity/full run
then partial-layer or full continued SFT after baseline is meaningful
```

Scripts:

```text
training/run_qwen_7b_lora_8gpu_smoke.sh
training/run_qwen_7b_lora_smoke.sh
training/run_qwen_7b_qlora_smoke.sh  # fallback only, not main path
```

The 8-GPU script now loads local checkpoint:

```text
checkpoints/Qwen2.5-Coder-7B
```

Planned next command:

```bash
conda activate slm-coder-qwen3
training/run_qwen_7b_lora_8gpu_smoke.sh
```

## 7B 8-GPU LoRA smoke result

First attempt crashed with:

```text
RuntimeError: Expected to mark a variable ready only once.
```

Cause: DDP + PEFT LoRA + reentrant gradient checkpointing on Qwen2.

Fixes applied in `training/sft_lora.py`:

```text
- call get_peft_model BEFORE gradient_checkpointing_enable
- model.enable_input_require_grads()
- gradient_checkpointing_kwargs={"use_reentrant": False} on both model and TrainingArguments
- ddp_find_unused_parameters=False
```

Re-ran with `training/run_qwen_7b_lora_8gpu_smoke.sh` on 8 × 4090, 10 steps,
bf16, per-device bs=1, grad-accum=1, max-length=2048, lr=1e-4, lora_r=16.

```text
trainable params: 40,370,176 / 7,655,986,688 = 0.5273%
train runtime: 55.5s
train loss: 1.2251
eval loss step 5:  1.2113
eval loss step 10: 1.1882
```

Adapter saved at:

```text
outputs/qwen_7b_lora_8gpu_smoke/final
outputs/qwen_7b_lora_8gpu_smoke/checkpoint-10
```

The crash signature is now resolved; 8 卡 bf16 LoRA 通路验证通过。

## 7B base vs 10-step LoRA generation check

Command shape:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n slm-coder-qwen3 python training/generate_with_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --max-new-tokens 160

CUDA_VISIBLE_DEVICES=1 conda run -n slm-coder-qwen3 python training/generate_with_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --adapter outputs/qwen_7b_lora_8gpu_smoke/final \
  --max-new-tokens 160
```

Observation:

- Base 7B answered both simple prompts normally.
- 10-step LoRA answered the binary-search prompt correctly at first, then drifted into a `<|file_sep|>` / Java source artifact.
- 10-step LoRA answered the simple `add(a, b)` prompt similarly to base.

Conclusion: the adapter loads and generates, but this run is only a pipeline smoke. Quality needs a longer run and eval prompts should explicitly watch for `<|file_sep|>`, unrelated source-file continuation, and repetition.

## Length / parallelism correction

The 7B 8-GPU DDP run is now treated as a pipeline smoke only, not the main training path. DDP replicates the full 7B model on every GPU, so it improves throughput but does not use 8 × 4090 memory to support longer context. The main 7B multi-GPU path is now FSDP.

The previous `--max-length 2048` setting is also smoke-only. It is not a reasonable reasoning-trace SFT length because it silently cuts many examples and can destroy the reasoning/answer boundary.

Current Qwen-tokenized small SFT sample length profile:

```text
data/processed/qwen_sft_reasoning_train_512.jsonl
count: 512
mean: 834.9
p50: 526
p90: 2046
p95: 2934
p99: 4134
max: 6625
>2048: 52 (10.2%)
>4096: 7 (1.4%)
>8192: 0 (0.0%)

data/processed/qwen_sft_reasoning_eval_64.jsonl
count: 64
mean: 1066.1
p50: 667
p90: 2636
p95: 3400
p99: 4195
max: 4916
>2048: 12 (18.8%)
>4096: 2 (3.1%)
>8192: 0 (0.0%)
```

Changes made:

```text
scripts/profile_qwen_token_lengths.py
training/configs/fsdp_qwen2.json
training/run_qwen_7b_lora_fsdp_8gpu_8k_smoke.sh
```

Trainer changes:

```text
- default --max-length is now 8192
- --overlength-strategy is explicit: error/drop/truncate_left/truncate_right
- default strategy is error, so long samples cannot be silently truncated
- FSDP arguments are exposed via --fsdp and --fsdp-config
```

Current next training command:

```bash
conda activate slm-coder-qwen3
training/run_qwen_7b_lora_fsdp_8gpu_8k_smoke.sh
```

## Full Qwen SFT files and token length profile

Generated full Qwen-formatted SFT files from the reasoning-preserved sanity split:

```text
data/processed/qwen_sft_reasoning_train_full.jsonl 3793 records
data/processed/qwen_sft_reasoning_eval_full.jsonl  200 records
```

Token profile with `scripts/profile_qwen_token_lengths.py`:

```text
data/processed/qwen_sft_reasoning_train_full.jsonl
count: 3793
mean: 814.2
p50: 505
p90: 1945
p95: 2886
p99: 4689
max: 16279
>2048: 358 (9.4%)
>4096: 66 (1.7%)
>8192: 4 (0.1%)
>16384: 0 (0.0%)

data/processed/qwen_sft_reasoning_eval_full.jsonl
count: 200
mean: 907.9
p50: 527
p90: 2219
p95: 3429
p99: 4916
max: 5503
>2048: 25 (12.5%)
>4096: 6 (3.0%)
>8192: 0 (0.0%)
```

Decision: use 8k for the next baseline. 16k is not necessary yet because only 4 train examples exceed 8k and eval has none above 8k.

Next baseline script:

```text
training/run_qwen_7b_lora_fsdp_8gpu_8k_baseline.sh
```

Baseline settings:

```text
train: data/processed/qwen_sft_reasoning_train_full.jsonl
eval:  data/processed/qwen_sft_reasoning_eval_full.jsonl
max_length: 8192
overlength_strategy: drop
max_steps: 200
eval_steps: 25
save_steps: 50
fsdp: full_shard auto_wrap
activation_checkpointing: false for now
```

## FSDP 8k smoke result

A 1-step FSDP 8k LoRA smoke completed successfully after disabling FSDP activation checkpointing.

Command shape:

```bash
python -m torch.distributed.run --nproc_per_node 8 training/sft_lora.py \
  --model checkpoints/Qwen2.5-Coder-7B \
  --train-file data/processed/qwen_sft_reasoning_train_512.jsonl \
  --eval-file data/processed/qwen_sft_reasoning_eval_64.jsonl \
  --output-dir outputs/qwen_7b_lora_fsdp_8gpu_8k_arg_smoke \
  --max-length 8192 \
  --overlength-strategy drop \
  --max-steps 1 \
  --bf16 \
  --fsdp "full_shard auto_wrap" \
  --fsdp-config training/configs/fsdp_qwen2.json
```

Result:

```text
trainable params: 40,370,176 / 7,655,986,688 = 0.5273%
train rows: kept=512 total=512 dropped_overlength=0 max_length=8192
eval rows:  kept=64  total=64  dropped_overlength=0 max_length=8192
loss: 1.0975
eval_loss: 1.2122
train_runtime: 461.2s
```

Notes:

- `training/configs/fsdp_qwen2.json` currently sets `activation_checkpointing=false`.
- With `activation_checkpointing=true`, PyTorch checkpoint recompute hit a bf16/float32 metadata mismatch in backward.
- The FSDP path is now validated for 8k context, but it is slow without activation checkpointing; next optimization is fixing checkpointing or trying a compatible mixed-precision/FSDP config before longer runs.

## Full-model distributed training speed tests

Switched from LoRA probing to full-model SFT speed tests. Trainer now supports:

```text
--train-mode full
--no-eval
--no-save
--no-final-save
--deepspeed <config>
```

Pure train speed tests used no eval and no checkpoint/final save, so the numbers reflect forward/backward/optimizer step only.

### FSDP full shard, unbucketed 4k

```text
script: training/run_qwen_7b_full_fsdp_8gpu_speed.sh
max_length: 4096
max_steps: 5
kept: 3727 / 3793
dropped_overlength: 66
train_runtime: 202.0s
train_steps_per_second: 0.025
step time: ~40.4s
train_loss: 1.2837
```

### FSDP full shard, length-bucketed 4k

```text
script: training/run_qwen_7b_full_fsdp_8gpu_bucketed_speed.sh
train_file: data/processed/qwen_sft_reasoning_train_full.bucketed.jsonl
max_length: 4096
max_steps: 5
train_runtime: 207.2s
train_steps_per_second: 0.024
step time: ~41.4s
train_loss: 1.2270
```

Bucketed data did not improve short-run speed; FSDP communication / checkpointing dominates over padding skew at this scale.

### DeepSpeed ZeRO-3, length-bucketed 4k

```text
script: training/run_qwen_7b_full_zero3_8gpu_speed.sh
config: training/configs/deepspeed_zero3_bf16.json
max_length: 4096
max_steps: 5
train_runtime: 239.4s
train_steps_per_second: 0.021
step time: ~47.9s
train_loss: 1.2269
```

DeepSpeed ZeRO-3 was slower than FSDP and emitted allocator cache flush warnings, suggesting high memory pressure. Current best path is FSDP full_shard unbucketed at 4k.

Current performance baseline:

```text
7B full-model SFT, 8 x RTX 4090, bf16, FSDP full_shard, 4k context: ~40s/step
100 steps: ~67 min train-only
200 steps: ~2.2 h train-only
```

### FSDP2 full shard, unbucketed 4k

```text
config: training/configs/fsdp2_qwen2.json
script: training/run_qwen_7b_full_fsdp2_8gpu_speed.sh
fsdp_version: 2
max_length: 4096
max_steps: 5
train_runtime: 202.1s
train_steps_per_second: 0.025
step time: ~40.4s
train_loss: 1.2836
```

FSDP2 works but did not improve short-run training speed versus FSDP1 in this Trainer-based setup.

## Thinker-Talker / MoE discussion status

No MoE or Thinker-Talker implementation has been started yet.

Reason:

- Current priority is establishing reliable data and baseline training.
- Architecture changes should be driven by observed baseline failures.
- 1.5B LoRA already showed one relevant failure: `<think>` style is learned, but simple prompts can become repetitive.

Recommended architecture path:

1. Finish 7B baseline first.
2. Build Talker-v0 as a post-hoc formatter / de-repetition / output controller.
3. Then experiment with hidden-state Talker.
4. Only later consider MoE upcycling, likely only high-layer MLP MoE rather than full Qwen rewrite.

## DeepSpeed Pipeline Parallel + ZeRO-1 full-model training probe

Implemented a custom DeepSpeed PipelineModule trainer for Qwen2.5-Coder-7B:

```text
training/pp_qwen2_full_zero1.py
training/configs/deepspeed_pp_zero1_bf16.json
training/run_qwen_7b_full_pp_zero1_8gpu_speed.sh
```

Setup:

```text
model: checkpoints/Qwen2.5-Coder-7B
train mode: full-parameter SFT
parallelism: pipeline parallel, 8 stages, data parallel size 1
optimizer: DeepSpeed FusedAdam
ZeRO: stage 1
max_length: 4096
overlength_strategy: drop
train rows: kept=3727 / 3793, dropped_overlength=66
micro batch: 1
bf16: true
eval/save: disabled for speed probe
```

Important implementation details:

- The PP trainer avoids Hugging Face Trainer and builds a `PipelineModule` directly.
- Each rank loads only local pipeline-stage tensors from safetensors using `model.safetensors.index.json`.
- Cross-stage activations pass only one floating tensor (`hidden_states`) plus integer masks/positions; causal mask and RoPE are recomputed locally to avoid DeepSpeed trying to transmit gradients for non-gradient float tensors.
- PyTorch AdamW caused an OOM around step 72 because foreach Adam temporarily allocated ~3.77 GiB on rank 7; switching to DeepSpeed `FusedAdam` fixed it.

5-step speed probe:

```text
step 1: 29.47s  # warmup / first pipeline step
step 2: 4.75s
step 3: 2.45s
step 4: 1.75s
step 5: 1.69s
train_runtime: 40.1s
average including warmup: ~8.0s/step
```

100-step short training with FusedAdam:

```text
output dir: outputs/qwen_7b_full_pp_zero1_8gpu_4096_train100_fusedadam
logged_steps: 100
first_step_time: 27.21s
mean_all: 1.588s/step
mean_after_first: 1.329s/step
median_after_first: 1.28s/step
min_after_first: 0.54s
max_after_first: 4.49s
train_runtime: 158.8s
train_steps_per_second: 0.6298
loss_first10_mean: 0.9207
loss_last10_mean: 0.6928
```

Conclusion:

PP+ZeRO-1 is currently much faster than the earlier Trainer/FSDP full-model path for this 4k, batch=1 speed probe. The prior FSDP baseline was ~40.4s/step, while PP+ZeRO-1 stabilizes around ~1.3s/step after warmup. This is now the preferred full-model training path to continue testing. Checkpoint save/resume support is now available in the PP trainer.

Added CLI / script controls:

```text
--save-steps / SAVE_STEPS
--save-final / SAVE_FINAL
--resume-from / RESUME_FROM
--resume-tag / RESUME_TAG
```

Save smoke:

```text
command shape:
MAX_STEPS=3 SAVE_STEPS=2 SAVE_FINAL=1 OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_ckpt_smoke \
  conda run -n slm-coder-qwen3 bash training/run_qwen_7b_full_pp_zero1_8gpu_speed.sh

saved checkpoint: tag=step2
saved final checkpoint: tag=step3_final
```

Resume smoke:

```text
command shape:
MAX_STEPS=2 RESUME_FROM=outputs/qwen_7b_full_pp_zero1_ckpt_smoke RESUME_TAG=step2 \
  OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_ckpt_resume_smoke \
  conda run -n slm-coder-qwen3 bash training/run_qwen_7b_full_pp_zero1_8gpu_speed.sh

resumed checkpoint: outputs/qwen_7b_full_pp_zero1_ckpt_smoke/step2/...
continued global steps: 3, 4
step after resume warmup: ~24.85s
next step: ~1.15s
```

Checkpoint writing is slow on the current filesystem. The 3-step save smoke took 443.9s because it wrote both model layer shards and ZeRO optimizer states. For real training, use sparse checkpoint intervals rather than frequent saves.

Conclusion: PP+ZeRO-1 full-model SFT now supports both fast short training and resumable checkpointing.

## PP checkpoint export to Hugging Face format

Exporter:

```text
scripts/export_pp_qwen2_to_hf.py
```

Mapping:

```text
PP layer_00 -> model.embed_tokens
PP layer_01..28 -> model.layers.0..27
PP layer_29 -> model.norm + lm_head
```

Smoke export command:

```bash
conda run -n slm-coder-qwen3 python scripts/export_pp_qwen2_to_hf.py \
  --base-model checkpoints/Qwen2.5-Coder-7B \
  --pp-checkpoint outputs/qwen_7b_full_pp_zero1_ckpt_smoke/step3_final \
  --output-dir outputs/qwen_7b_full_pp_zero1_ckpt_smoke_hf \
  --overwrite
```

Result:

```text
wrote model-00001-of-00004.safetensors: 104 tensors
wrote model-00002-of-00004.safetensors: 122 tensors
wrote model-00003-of-00004.safetensors: 112 tensors
wrote model-00004-of-00004.safetensors: 1 tensors
exported Hugging Face checkpoint to outputs/qwen_7b_full_pp_zero1_ckpt_smoke_hf
```

Load/generation smoke:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n slm-coder-qwen3 python training/generate_with_lora.py \
  --model outputs/qwen_7b_full_pp_zero1_ckpt_smoke_hf \
  --max-new-tokens 96
```

The exported checkpoint loads through `AutoModelForCausalLM.from_pretrained` and generates. The 3-step smoke checkpoint already shows the known artifact risk: on the binary-search prompt it answers correctly first, then drifts into `<|file_sep|>` and unrelated source-file continuation. This should be treated as a data/training-quality issue, not an export failure.

## 1000-step PP+ZeRO-1 run and step500 recovery

A 1000-step PP+ZeRO-1 run was started with:

```text
MAX_STEPS=1000
SAVE_STEPS=500
SAVE_FINAL=1
OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000
```

It reached `step500` and saved a checkpoint, then continued to `step921` before failing on rank 7 during a DeepSpeed ZeRO-1 optimizer step:

```text
logged_steps: 921
latest_step: 921
latest_loss: 0.3750
latest_step_time: 1.35s
loss_first10_mean: 0.9230
loss_last10_mean: 0.2992

error: torch.OutOfMemoryError
location: deepspeed/runtime/zero/stage_1_and_2.py optimizer step
rank: 7
attempted allocation: 3.77 GiB
```

The usable checkpoint is:

```text
outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000/step500
```

Exported step500 to Hugging Face format:

```bash
conda run -n slm-coder-qwen3 python scripts/export_pp_qwen2_to_hf.py \
  --base-model checkpoints/Qwen2.5-Coder-7B \
  --pp-checkpoint outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000/step500 \
  --output-dir outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000_step500_hf \
  --overwrite
```

Generation comparison files:

```text
notes/qwen_7b_base_generation_compare.md
notes/qwen_7b_pp_step500_generation_compare.md
notes/qwen_7b_pp_step500_generation_long.md
```

Observations:

- Base 7B answers normally but can drift into `<|file_sep|>` and unrelated source continuation after answering, so that artifact is partly inherited from the base coder distribution.
- Step500 clearly learned the `<think>...</think>` style.
- With 160 new tokens, step500 often spends the whole budget inside `<think>` and does not reach the final answer.
- With 384 new tokens, step500 closes `<think>` and gives useful final answers, but shows repetition and role-continuation artifacts such as starting another `assistant <think>` block after the answer.

Current conclusion: step500 is useful enough to continue/evaluate, but the data/training mix over-encourages verbose thinking. Future runs should include generation checks for think length, answer boundary, repetition, `<|file_sep|>`, and role-continuation artifacts.

## Step500 -> step800 resume result

Resumed from the saved step500 checkpoint to global step800:

```text
RESUME_FROM=outputs/qwen_7b_full_pp_zero1_8gpu_4096_train1000
RESUME_TAG=step500
MAX_STEPS=300
SAVE_STEPS=0
SAVE_FINAL=1
OUTPUT_DIR=outputs/qwen_7b_full_pp_zero1_8gpu_4096_resume_step500_to800
```

Result:

```text
checkpoint: outputs/qwen_7b_full_pp_zero1_8gpu_4096_resume_step500_to800/step800_final
script steps: 300
global steps: 501-800
train_runtime: 625.5s
train_steps_per_second: 0.4796
step time including load/final-save: ~2.1s
latest_loss: 0.1113
loss_first10_mean: 0.2155
loss_last10_mean: 0.1461
```

Exported step800 final to Hugging Face format:

```bash
conda run -n slm-coder-qwen3 python scripts/export_pp_qwen2_to_hf.py   --base-model checkpoints/Qwen2.5-Coder-7B   --pp-checkpoint outputs/qwen_7b_full_pp_zero1_8gpu_4096_resume_step500_to800/step800_final   --output-dir outputs/qwen_7b_full_pp_zero1_8gpu_4096_step800_hf   --overwrite
```

Generation comparison file:

```text
notes/qwen_7b_pp_step800_generation_long.md
```

Step800 observations:

- Compared with step500, the `<think>` section is shorter and more natural.
- It closes `</think>` and gives useful final answers for both smoke prompts.
- It still continues after the final answer with a new `assistant <think>` block, so role-continuation / over-generation remains unresolved.
- No `<|file_sep|>` artifact appeared in the sampled step800 outputs, but the sample size is too small to conclude it is fixed.
- The very low train loss and repeated assistant continuation suggest we should stop scaling this exact data mix and work on formatting/boundary controls before longer runs.

## Immediate next steps

1. Add generation stop controls / prompt formatting so inference stops after the first assistant answer instead of continuing into a new assistant turn.
2. Build a small eval harness with artifact detectors for `<|file_sep|>`, repeated `assistant`, unclosed `<think>`, repeated answer text, and answer-after-think latency.
3. Inspect training examples that contain multi-turn assistant continuations or file-separator artifacts and filter/rebalance them.
4. Only after format quality improves, run a longer PP+ZeRO-1 training job or an 8k context variant.
5. In parallel, design Talker-v0 data from observed repetition/format failures.
