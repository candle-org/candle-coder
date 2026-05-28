# First Experiment: Data Profile

## Purpose

The next step is not training yet. First inspect the raw distillation data to answer:

- Is it valid JSON/JSONL?
- Is it ordinary chat, code QA, or real Agent trajectory data?
- Does it contain tool calls, patches, FIM samples, test feedback, or reasoning traces?
- What are the length distributions?
- Does it contain obvious secrets or credentials?

## Environment

```bash
conda activate slm-coder-qwen3
```

See `training/ENVIRONMENT.md` for verified package versions and GPU status.

## Input location

Put raw files under:

```text
data/raw/
```

Do not commit raw data. The directory is ignored by Git except for `.gitkeep`.

Supported input formats:

- `.jsonl`: one JSON object per line;
- `.json`: either a JSON array or one JSON object.

## Hugging Face mirror access

Direct Hugging Face access may hang in this environment. Use `hf-mirror.com`:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

List target dataset files:

```bash
python scripts/list_hf_dataset_files.py \
  Jackrong/Claude-opus-4.6-TraceInversion-9000x \
  Jackrong/Claude-opus-4.7-TraceInversion-5000x \
  angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  Roman1111111/claude-opus-4.6-10000x \
  --mirror
```

Download a controlled sample from a dataset file:

```bash
python scripts/sample_hf_dataset_file.py \
  Jackrong/Claude-opus-4.6-TraceInversion-9000x \
  claude-opus-4.6-traceInversion-9000x.jsonl \
  --mirror \
  --lines 1000 \
  --output data/raw/opus46_trace_1k.jsonl
```

## Run profile

Example:

```bash
python scripts/profile_data.py data/raw/*.jsonl
```

Limit records for a quick pass:

```bash
python scripts/profile_data.py data/raw/*.jsonl --max-records 1000
```

Save report:

```bash
python scripts/profile_data.py data/raw/*.jsonl --max-records 1000 > notes/data_profile_report.md
```

## What to inspect

Important sections:

- `Common keys`: identifies whether data is ShareGPT, ChatML, Alpaca, custom traces, etc.
- `Message roles`: checks if roles are system/user/assistant/tool or nonstandard.
- `Inferred categories`: rough mix of tool trajectories, FIM, patches, reasoning traces, and generic QA.
- `Text length stats`: tells us feasible cutoff length for sanity training.
- `Potential secrets`: anything here should be quarantined before training.

## Convert to canonical JSONL

A conservative generic converter is available:

```bash
python scripts/convert_to_canonical.py data/raw/*.jsonl \
  --output data/processed/canonical.jsonl \
  --source opus_distill
```

For a quick sample:

```bash
python scripts/convert_to_canonical.py data/raw/*.jsonl \
  --output data/processed/canonical_sample.jsonl \
  --source opus_distill \
  --max-records 1000
```

Then profile the converted file:

```bash
python scripts/profile_data.py data/processed/canonical_sample.jsonl
```

If the raw format is unusual, write a source-specific converter:

```text
scripts/convert_<source>_to_canonical.py
```

The final converter should produce:

```text
data/processed/sanity_train.jsonl
data/processed/sanity_eval.jsonl
```

using the canonical schema in `notes/data_schema.md`.
