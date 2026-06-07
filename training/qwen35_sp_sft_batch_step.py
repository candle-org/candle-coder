from __future__ import annotations

import datetime as dt
import importlib
import json
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.qwen35_sequence_parallel import (
    Qwen35BackwardHandoff,
    Qwen35LayerPlanEntry,
    ensure_qwen35_linear_shard_alignment,
    full_position_embeddings_for_local_qwen35_run,
    pack_qwen35_linear_boundary_state,
    qwen35_causal_attention_mask,
    qwen35_linear_boundary_numel,
    run_qwen35_decoder_layer_segment,
    run_qwen35_decoder_stack_causal_chain,
    run_qwen35_full_decoder_layer_local_output,
    run_qwen35_layer_plan_staged_backward,
    unpack_qwen35_linear_boundary_state,
)
from training.sequence_parallel_primitives import (
    collective_recurrent_state_handoff,
    collective_right_label_halo,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
)
from training.sft_full import DataCollator, TextDataset, _get_causal_lm_parts

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]


WORLD_SIZE = 2
LINEAR_HANDOFF_ID_BASE = 410_000
CAUSAL_STACK_HANDOFF_ID_BASE = 420_000
SUPPORTED_OVERLENGTH_STRATEGIES = {"error", "drop", "truncate_left", "truncate_right"}
SUPPORTED_CAUSAL_EXECUTOR_MODES = {"auto", "per_layer", "stack"}


@dataclass(frozen=True)
class Qwen35SpSftBatchStepConfig:
    model: str
    train_file: Path
    output_dir: Path
    max_length: int
    overlength_strategy: str
    backend: str = "gloo"
    timeout_seconds: float = 300.0
    seed: int = 123456
    learning_rate: float = 1e-2
    sequence_parallel_size: int = WORLD_SIZE
    batch_size: int = 1
    pad_to_multiple_of: int = 128
    loss_chunk_tokens: int = 128
    bf16: bool = False
    attn_implementation: str = "sdpa"
    causal_executor: str = "auto"
    tmp_dir: Path | None = None


def validate_qwen35_sp_sft_batch_step_config(config: Qwen35SpSftBatchStepConfig) -> None:
    if not str(config.model):
        raise ValueError("model must be non-empty")
    if not config.train_file.is_file():
        raise ValueError(f"train_file does not exist or is not a file: {config.train_file}")
    if config.max_length < 2:
        raise ValueError(f"max_length must be at least 2, got {config.max_length}")
    if config.overlength_strategy not in SUPPORTED_OVERLENGTH_STRATEGIES:
        raise ValueError(
            f"overlength_strategy must be one of {sorted(SUPPORTED_OVERLENGTH_STRATEGIES)}, "
            f"got {config.overlength_strategy!r}"
        )
    if config.backend not in {"gloo", "nccl"}:
        raise ValueError(f"backend must be 'gloo' or 'nccl', got {config.backend!r}")
    if config.timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {config.timeout_seconds}")
    if config.learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {config.learning_rate}")
    if config.sequence_parallel_size <= 0:
        raise ValueError(f"sequence_parallel_size must be positive, got {config.sequence_parallel_size}")
    if config.backend == "nccl" and config.sequence_parallel_size != WORLD_SIZE:
        raise ValueError(
            f"NCCL real-batch Qwen3.5 SP SFT step remains limited to {WORLD_SIZE} sequence ranks in this slice; "
            f"got sequence_parallel_size={config.sequence_parallel_size}"
        )
    if config.sequence_parallel_size != WORLD_SIZE and config.causal_executor == "per_layer":
        raise ValueError(
            "causal_executor='per_layer' is limited to the original two-rank path; "
            "use causal_executor='stack' or 'auto' for N-rank Gloo correctness runs"
        )
    if config.batch_size != 1:
        raise ValueError(f"this first Qwen3.5 SP SFT batch step supports batch_size exactly 1, got {config.batch_size}")
    if config.pad_to_multiple_of <= 0:
        raise ValueError(f"pad_to_multiple_of must be positive, got {config.pad_to_multiple_of}")
    if config.pad_to_multiple_of % (config.sequence_parallel_size * 64) != 0:
        raise ValueError(
            f"pad_to_multiple_of must be a multiple of {config.sequence_parallel_size * 64} so "
            f"{config.sequence_parallel_size} sequence ranks receive 64-aligned shards, got {config.pad_to_multiple_of}"
        )
    if config.loss_chunk_tokens <= 0:
        raise ValueError(f"loss_chunk_tokens must be positive, got {config.loss_chunk_tokens}")
    if not str(config.attn_implementation):
        raise ValueError("attn_implementation must be non-empty")
    if config.causal_executor not in SUPPORTED_CAUSAL_EXECUTOR_MODES:
        raise ValueError(
            f"causal_executor must be one of {sorted(SUPPORTED_CAUSAL_EXECUTOR_MODES)}, "
            f"got {config.causal_executor!r}"
        )


def check_runtime_requirements(config: Qwen35SpSftBatchStepConfig) -> None:
    if differentiable_all_gather is None:
        raise RuntimeError("torch.distributed.nn.functional.all_gather is required for Qwen3.5 SP full-attention gather")
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if config.backend == "gloo" and not dist.is_gloo_available():
        raise RuntimeError("Gloo backend is unavailable")
    if config.backend == "nccl":
        if not dist.is_nccl_available():
            raise RuntimeError("NCCL backend is unavailable")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if torch.cuda.device_count() < config.sequence_parallel_size:
            raise RuntimeError(
                f"at least {config.sequence_parallel_size} CUDA devices are required, got {torch.cuda.device_count()}"
            )
        if _effective_causal_executor(config) == "stack":
            raise RuntimeError("causal_executor='stack' uses tag-aware P2P handoff and is not NCCL-ready")


def import_qwen35_modules() -> Any | None:
    try:
        return importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    except Exception:  # pragma: no cover - environment dependent
        return None


def resolve_qwen35_helpers_from_model(base_model: torch.nn.Module) -> Any:
    """Resolve Qwen3.5 helper functions from installed Transformers or a trust_remote_code model."""

    installed = import_qwen35_modules()
    if installed is not None:
        return installed

    candidates: list[torch.nn.Module] = [base_model]
    layers = list(getattr(base_model, "layers", []))
    candidates.extend(layers)
    for layer in layers:
        for attr in ("self_attn", "linear_attn"):
            module = getattr(layer, attr, None)
            if isinstance(module, torch.nn.Module):
                candidates.append(module)

    for candidate in candidates:
        module_name = type(candidate).__module__
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if any(
            hasattr(module, attr)
            for attr in (
                "apply_mask_to_padding_states",
                "apply_rotary_pos_emb",
                "eager_attention_forward",
                "torch_chunk_gated_delta_rule",
                "torch_recurrent_gated_delta_rule",
            )
        ):
            return module

    raise RuntimeError(
        "Qwen3.5 helper functions could not be resolved from installed Transformers or the loaded trust_remote_code model; "
        "use an environment with transformers.models.qwen3_5 or a Qwen3.5 model implementation exposing the standard helpers"
    )


def patch_qwen35_helper_modules(qwen35: Any) -> None:
    """Make shared helper modules see Qwen3.5 helpers resolved after trust_remote_code loading."""

    import training.long_context_qwen35 as long_context
    import training.qwen35_sequence_parallel as qwen35_sp

    if getattr(qwen35, "apply_mask_to_padding_states", None) is not None:
        qwen35_sp._hf_apply_mask_to_padding_states = qwen35.apply_mask_to_padding_states
        long_context.apply_mask_to_padding_states = qwen35.apply_mask_to_padding_states
    if getattr(qwen35, "apply_rotary_pos_emb", None) is not None:
        qwen35_sp._hf_apply_rotary_pos_emb = qwen35.apply_rotary_pos_emb
        long_context.apply_rotary_pos_emb = qwen35.apply_rotary_pos_emb
    if getattr(qwen35, "eager_attention_forward", None) is not None:
        long_context.eager_attention_forward = qwen35.eager_attention_forward
    if long_context.ALL_ATTENTION_FUNCTIONS is None:
        try:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

            long_context.ALL_ATTENTION_FUNCTIONS = ALL_ATTENTION_FUNCTIONS
        except Exception:
            pass


def build_collated_sft_batch(config: Qwen35SpSftBatchStepConfig, tokenizer: Any) -> dict[str, torch.Tensor]:
    dataset = TextDataset(config.train_file, tokenizer, config.max_length, config.overlength_strategy)
    if len(dataset) < config.batch_size:
        raise ValueError(
            f"train_file yielded {len(dataset)} usable rows, but qwen35 SP SFT batch step needs {config.batch_size}; "
            f"total_rows={dataset.total_rows} dropped_overlength={dataset.dropped_overlength}"
        )
    features = [dataset[index] for index in range(config.batch_size)]
    batch = DataCollator(tokenizer, pad_to_multiple_of=config.pad_to_multiple_of)(features)
    validate_collated_sp_sft_batch(
        batch,
        world_size=config.sequence_parallel_size,
        pad_to_multiple_of=config.pad_to_multiple_of,
    )
    return batch


def validate_collated_sp_sft_batch(
    batch: dict[str, torch.Tensor],
    *,
    world_size: int,
    pad_to_multiple_of: int | None,
) -> None:
    for key in ("input_ids", "attention_mask", "labels"):
        if key not in batch:
            raise ValueError(f"collated batch is missing required key {key!r}")
        if not isinstance(batch[key], torch.Tensor):
            raise TypeError(f"batch[{key!r}] must be a torch.Tensor, got {type(batch[key])!r}")
        if batch[key].dim() != 2:
            raise ValueError(f"batch[{key!r}] must have shape [batch, seq], got {tuple(batch[key].shape)}")

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    if tuple(attention_mask.shape) != tuple(input_ids.shape):
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} does not match input_ids {tuple(input_ids.shape)}")
    if tuple(labels.shape) != tuple(input_ids.shape):
        raise ValueError(f"labels shape {tuple(labels.shape)} does not match input_ids {tuple(input_ids.shape)}")
    if input_ids.dtype != torch.long:
        raise ValueError(f"input_ids must use torch.long dtype, got {input_ids.dtype}")
    if labels.dtype != torch.long:
        raise ValueError(f"labels must use torch.long dtype, got {labels.dtype}")
    if attention_mask.dtype not in {torch.long, torch.int64, torch.int32, torch.bool, torch.uint8}:
        raise ValueError(f"attention_mask must be an integer/bool mask, got {attention_mask.dtype}")

    batch_size, seq_len = input_ids.shape
    if batch_size <= 0:
        raise ValueError("batch must contain at least one sample")
    if seq_len < 2:
        raise ValueError(f"global sequence length must be at least 2, got {seq_len}")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if pad_to_multiple_of is not None:
        if pad_to_multiple_of <= 0:
            raise ValueError(f"pad_to_multiple_of must be positive, got {pad_to_multiple_of}")
        if seq_len % pad_to_multiple_of != 0:
            raise ValueError(f"sequence length {seq_len} is not a multiple of pad_to_multiple_of={pad_to_multiple_of}")

    mask_int = attention_mask.to(dtype=torch.long)
    if not torch.all((mask_int == 0) | (mask_int == 1)):
        raise ValueError("attention_mask must contain only 0/1 values")
    for row_index, row in enumerate(mask_int):
        if row.numel() > 1 and not torch.all(row[:-1] >= row[1:]):
            raise ValueError(f"attention_mask row {row_index} is not right-padded")
    if torch.any(labels[mask_int == 0] != -100):
        raise ValueError("labels under padding positions must be -100")
    if not torch.any(labels[:, 1:] != -100):
        raise ValueError("collated batch has no trainable shifted labels after the first token")

    shard_lengths = []
    for rank in range(world_size):
        shard = sequence_shard_for_rank(seq_len, world_size, rank)
        shard_lengths.append(shard.local_len)
        if shard.local_len <= 0:
            raise ValueError(f"rank {rank} would receive an empty sequence shard")
        if shard.local_len % 64 != 0:
            raise ValueError(
                f"rank {rank} local shard length must be 64-aligned for Qwen3.5 linear attention, "
                f"got {shard.local_len}; global seq_len={seq_len} shard_lengths={shard_lengths}"
            )


def run_qwen35_sp_sft_batch_step(config: Qwen35SpSftBatchStepConfig) -> dict[str, Any]:
    validate_qwen35_sp_sft_batch_step_config(config)
    check_runtime_requirements(config)
    if config.tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_sp_sft_batch_step_") as tmp:
            return run_qwen35_sp_sft_batch_step(_replace_config(config, tmp_dir=Path(tmp)))

    config.tmp_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_distributed_batch_step(config)
    return summarize_results(config, results)


def run_distributed_batch_step(config: Qwen35SpSftBatchStepConfig) -> list[dict[str, Any]]:
    run_id = f"{int(time.time_ns())}"
    rendezvous_path = config.tmp_dir / f"rdzv_qwen35_sp_sft_batch_step_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(config.tmp_dir / f"qwen35_sp_sft_batch_step_{run_id}")
    ctx = mp.get_context("spawn")
    world_size = int(config.sequence_parallel_size)
    processes = [
        ctx.Process(
            target=batch_step_worker,
            args=(rank, init_method, result_prefix, _config_to_jsonable(config)),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + float(config.timeout_seconds)
    try:
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        alive = [process for process in processes if process.is_alive()]
        if alive:
            for process in alive:
                process.terminate()
            for process in alive:
                process.join(5)
            for process in alive:
                if process.is_alive():
                    process.kill()
                    process.join(5)
            raise RuntimeError(f"Qwen3.5 SP SFT batch step timed out after {config.timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            diagnostics = _worker_error_summaries(result_prefix, world_size=world_size)
            raise RuntimeError(f"Qwen3.5 SP SFT batch step failed with worker exit codes {bad}; diagnostics={diagnostics}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)

    results = []
    for rank in range(world_size):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            raise RuntimeError(f"missing Qwen3.5 SP SFT batch-step worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: int(item["rank"]))


def batch_step_worker(rank: int, init_method: str, result_prefix: str, config_payload: dict[str, Any]) -> None:
    config = _config_from_jsonable(config_payload)
    torch.set_num_threads(1)
    world_size = int(config.sequence_parallel_size)
    if config.backend == "nccl":
        torch.cuda.set_device(int(rank))
        device = torch.device("cuda", int(rank))
    else:
        device = torch.device("cpu")
    try:
        dist.init_process_group(
            config.backend,
            init_method=init_method,
            rank=int(rank),
            world_size=world_size,
            timeout=dt.timedelta(seconds=float(config.timeout_seconds)),
        )
        torch.manual_seed(int(config.seed))
        tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        batch = build_collated_sft_batch(config, tokenizer)
        batch = {key: value.to(device=device) for key, value in batch.items()}

        dtype = _model_dtype(config)
        model = AutoModelForCausalLM.from_pretrained(
            config.model,
            torch_dtype=dtype,
            trust_remote_code=True,
            attn_implementation=config.attn_implementation,
        ).to(device)
        model.train()
        if hasattr(model, "config"):
            model.config.use_cache = False
        base_model, lm_head = _get_causal_lm_parts(model)
        qwen35 = resolve_qwen35_helpers_from_model(base_model)
        patch_qwen35_helper_modules(qwen35)
        _validate_untied_lm_head(base_model, lm_head)
        if config.backend == "gloo":
            _force_cpu_reference_linear_attention(base_model, qwen35)

        optimizer = torch.optim.SGD(model.parameters(), lr=float(config.learning_rate), momentum=0.0, weight_decay=0.0)
        optimizer.zero_grad(set_to_none=True)

        seq_len = int(batch["input_ids"].shape[1])
        batch_size = int(batch["input_ids"].shape[0])
        shard = sequence_shard_for_rank(seq_len, world_size, int(rank))
        local_input_ids = batch["input_ids"][:, shard.start : shard.end].contiguous()
        local_labels = batch["labels"][:, shard.start : shard.end].contiguous()
        local_attention_mask = batch["attention_mask"][:, shard.start : shard.end].contiguous()
        right_label_halo = collective_right_label_halo(
            local_labels,
            rank=int(rank),
            world_size=world_size,
            group=dist.group.WORLD,
        )

        local_hidden = base_model.embed_tokens(local_input_ids)
        local_hidden.retain_grad()
        full_position_embeddings = full_position_embeddings_for_local_qwen35_run(
            base_model,
            batch_size=batch_size,
            seq_len=seq_len,
            hidden_size=int(local_hidden.shape[-1]),
            dtype=local_hidden.dtype,
            device=device,
        )
        full_attention_mask = _full_causal_padding_attention_mask(
            attention_mask=batch["attention_mask"],
            dtype=local_hidden.dtype,
            device=device,
        )

        forward_plan: list[Qwen35LayerPlanEntry] = []
        hidden = local_hidden
        seen_param_ids: set[int] = set()
        layers = getattr(base_model, "layers", None)
        if layers is None or len(layers) == 0:
            raise RuntimeError("Qwen3.5 base model must expose a non-empty .layers sequence")
        layer_list = list(layers)
        embed_params = tuple(base_model.embed_tokens.parameters())
        causal_executor_mode = _effective_causal_executor(config)
        layer_idx = 0
        while layer_idx < len(layer_list):
            layer = layer_list[layer_idx]
            entry_input = hidden
            handoff = None
            if hasattr(layer, "self_attn"):
                hidden = run_qwen35_full_decoder_layer_local_output(
                    layer,
                    hidden,
                    rank=int(rank),
                    world_size=world_size,
                    qwen35=qwen35,
                    position_embeddings=full_position_embeddings,
                    attention_mask=full_attention_mask,
                    group=dist.group.WORLD,
                )
                kind = "full_attention"
                params = tuple(layer.parameters())
                if layer_idx == 0:
                    params = embed_params + params
                params = _claim_params(params, seen_param_ids, owner=f"layer-{layer_idx}")
                forward_plan.append(
                    Qwen35LayerPlanEntry(
                        name=f"layer-{layer_idx}-{kind}",
                        layer_idx=int(layer_idx),
                        kind=kind,
                        input=entry_input,
                        output=hidden,
                        params=params,
                    )
                )
                layer_idx += 1
                continue

            if hasattr(layer, "linear_attn"):
                ensure_qwen35_linear_shard_alignment(hidden)
                if causal_executor_mode == "stack":
                    block_start = layer_idx
                    block_layers = []
                    while layer_idx < len(layer_list) and hasattr(layer_list[layer_idx], "linear_attn"):
                        block_layers.append(layer_list[layer_idx])
                        layer_idx += 1
                    result = run_qwen35_decoder_stack_causal_chain(
                        block_layers,
                        hidden,
                        qwen35=qwen35,
                        attention_mask=local_attention_mask,
                        batch_size=batch_size,
                        rank=int(rank),
                        world_size=world_size,
                        group=dist.group.WORLD,
                        handoff_id=CAUSAL_STACK_HANDOFF_ID_BASE + block_start * max(world_size, 1),
                    )
                    hidden = result.local_hidden
                    block_params: list[torch.nn.Parameter] = []
                    if block_start == 0:
                        block_params.extend(embed_params)
                    for block_layer in block_layers:
                        block_params.extend(block_layer.parameters())
                    params = _claim_params(tuple(block_params), seen_param_ids, owner=f"layers-{block_start}-{layer_idx - 1}")
                    forward_plan.append(
                        Qwen35LayerPlanEntry(
                            name=f"layers-{block_start}-{layer_idx - 1}-linear-stack",
                            layer_idx=int(block_start),
                            kind="linear_attention",
                            input=entry_input,
                            output=hidden,
                            params=params,
                            handoff=result.backward_handoff,
                        )
                    )
                    continue

                handoff_id = LINEAR_HANDOFF_ID_BASE + int(layer_idx)
                if rank == 0:
                    hidden, conv_context, recurrent_state = run_qwen35_decoder_layer_segment(
                        layer,
                        hidden,
                        qwen35=qwen35,
                        attention_mask=local_attention_mask,
                        conv_context=None,
                        recurrent_state=None,
                        need_final_state=True,
                    )
                    if conv_context is None or recurrent_state is None:
                        raise RuntimeError(f"rank 0 linear layer {layer_idx} did not return a boundary state")
                    packed_boundary = pack_qwen35_linear_boundary_state(conv_context, recurrent_state)
                    trigger = collective_recurrent_state_handoff(
                        packed_boundary,
                        src_rank=0,
                        dst_rank=1,
                        group=dist.group.WORLD,
                        handoff_id=handoff_id,
                    )
                    handoff = Qwen35BackwardHandoff(trigger=trigger)
                else:
                    placeholder = torch.empty(
                        qwen35_linear_boundary_numel(layer.linear_attn, batch_size=batch_size),
                        dtype=hidden.dtype,
                        device=device,
                        requires_grad=True,
                    )
                    packed_state = collective_recurrent_state_handoff(
                        placeholder,
                        src_rank=0,
                        dst_rank=1,
                        group=dist.group.WORLD,
                        handoff_id=handoff_id,
                    )
                    conv_context, recurrent_state = unpack_qwen35_linear_boundary_state(
                        layer.linear_attn,
                        packed_state,
                        batch_size=batch_size,
                    )
                    hidden, _, _ = run_qwen35_decoder_layer_segment(
                        layer,
                        hidden,
                        qwen35=qwen35,
                        attention_mask=local_attention_mask,
                        conv_context=conv_context,
                        recurrent_state=recurrent_state,
                        need_final_state=False,
                    )
                    handoff = Qwen35BackwardHandoff(placeholder=placeholder)
                params = tuple(layer.parameters())
                if layer_idx == 0:
                    params = embed_params + params
                params = _claim_params(params, seen_param_ids, owner=f"layer-{layer_idx}")
                forward_plan.append(
                    Qwen35LayerPlanEntry(
                        name=f"layer-{layer_idx}-linear_attention",
                        layer_idx=int(layer_idx),
                        kind="linear_attention",
                        input=entry_input,
                        output=hidden,
                        params=params,
                        handoff=handoff,
                    )
                )
                layer_idx += 1
                continue

            raise RuntimeError(f"unsupported Qwen3.5 layer {layer_idx}: expected self_attn or linear_attn")

        terminal_input = hidden
        output = base_model.norm(hidden)
        loss = sequence_sharded_shifted_lm_loss(
            output,
            local_labels,
            lm_head.weight,
            lm_head_bias=getattr(lm_head, "bias", None),
            shard=shard,
            right_label_halo=right_label_halo,
            chunk_tokens=int(config.loss_chunk_tokens),
            group=dist.group.WORLD,
        )
        terminal_params = _claim_params(
            tuple(base_model.norm.parameters()) + tuple(lm_head.parameters()),
            seen_param_ids,
            owner="norm-lm-head-loss",
        )
        forward_plan.append(
            Qwen35LayerPlanEntry(
                name="norm-lm-head-loss",
                kind="output",
                input=terminal_input,
                output=None,
                params=terminal_params,
            )
        )

        local_hidden_grad = run_qwen35_layer_plan_staged_backward(forward_plan, loss=loss)
        if local_hidden_grad is None:
            raise RuntimeError("staged backward did not return local embedding-output gradient")
        if not torch.isfinite(loss.detach()).all():
            raise RuntimeError(f"rank {rank}: loss is not finite")

        grad_norm = _all_reduce_parameter_grads(model)
        if grad_norm == 0.0:
            raise RuntimeError(f"rank {rank}: all-reduced gradient norm was zero")
        optimizer.step()
        update_norm = float(config.learning_rate) * grad_norm
        dist.barrier()

        torch.save(
            {
                "rank": int(rank),
                "backend": config.backend,
                "world_size": world_size,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "shard_len": int(shard.local_len),
                "valid_shifted_labels": int((batch["labels"][:, 1:] != -100).sum().detach().cpu().item()),
                "loss": float(loss.detach().float().cpu().item()),
                "grad_norm": float(grad_norm),
                "update_norm": float(update_norm),
                "local_hidden_grad_norm": float(local_hidden_grad.detach().float().norm().cpu().item()),
                "layer_count": int(len(layers)),
                "linear_layer_count": int(sum(1 for layer in layers if hasattr(layer, "linear_attn"))),
                "full_attention_layer_count": int(sum(1 for layer in layers if hasattr(layer, "self_attn"))),
                "optimizer": "sgd",
                "learning_rate": float(config.learning_rate),
                "seed": int(config.seed),
                "causal_executor": causal_executor_mode,
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    except Exception:
        Path(f"{result_prefix}.rank{rank}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def summarize_results(config: Qwen35SpSftBatchStepConfig, results: list[dict[str, Any]]) -> dict[str, Any]:
    world_size = int(config.sequence_parallel_size)
    if len(results) != world_size:
        raise RuntimeError(f"expected {world_size} rank results, got {len(results)}")
    expected_causal_executor = _effective_causal_executor(config)
    for rank, result in enumerate(results):
        if int(result["rank"]) != rank:
            raise RuntimeError(f"result order mismatch at index {rank}: got rank {result['rank']}")
        if str(result.get("backend")) != config.backend:
            raise RuntimeError(f"rank {rank}: backend mismatch: {result.get('backend')!r} vs {config.backend!r}")
        if int(result.get("world_size", -1)) != world_size:
            raise RuntimeError(f"rank {rank}: world_size mismatch: {result.get('world_size')} vs {world_size}")
        if str(result.get("causal_executor")) != expected_causal_executor:
            raise RuntimeError(
                f"rank {rank}: causal_executor mismatch: {result.get('causal_executor')!r} vs {expected_causal_executor!r}"
            )
        for key in ("loss", "grad_norm", "update_norm", "local_hidden_grad_norm"):
            value = float(result[key])
            if not torch.isfinite(torch.tensor(value)):
                raise RuntimeError(f"rank {rank}: {key} is not finite: {value}")
            if key in {"grad_norm", "update_norm"} and value == 0.0:
                raise RuntimeError(f"rank {rank}: {key} was zero")
    first = results[0]
    for other in results[1:]:
        if int(other["seq_len"]) != int(first["seq_len"]):
            raise RuntimeError("cross-rank seq_len mismatch")
        if int(other["batch_size"]) != int(first["batch_size"]):
            raise RuntimeError("cross-rank batch_size mismatch")
        if int(other["valid_shifted_labels"]) != int(first["valid_shifted_labels"]):
            raise RuntimeError("cross-rank valid_shifted_labels mismatch")
        if int(other["layer_count"]) != int(first["layer_count"]):
            raise RuntimeError("cross-rank layer_count mismatch")
        if int(other["linear_layer_count"]) != int(first["linear_layer_count"]):
            raise RuntimeError("cross-rank linear_layer_count mismatch")
        if int(other["full_attention_layer_count"]) != int(first["full_attention_layer_count"]):
            raise RuntimeError("cross-rank full_attention_layer_count mismatch")
        if abs(float(other["loss"]) - float(first["loss"])) > 1e-4:
            raise RuntimeError(f"cross-rank loss mismatch: {first['loss']} vs {other['loss']}")

    return {
        "status": "passed",
        "backend": config.backend,
        "world_size": world_size,
        "batch_size": int(first["batch_size"]),
        "seq_len": int(first["seq_len"]),
        "shard_len": int(first["shard_len"]),
        "shard_lengths": [int(result["shard_len"]) for result in results],
        "valid_shifted_labels": int(first["valid_shifted_labels"]),
        "loss": float(first["loss"]),
        "grad_norm": float(first["grad_norm"]),
        "update_norm": float(first["update_norm"]),
        "local_hidden_grad_norms": [float(result["local_hidden_grad_norm"]) for result in results],
        "layer_count": int(first["layer_count"]),
        "linear_layer_count": int(first["linear_layer_count"]),
        "full_attention_layer_count": int(first["full_attention_layer_count"]),
        "optimizer": "sgd",
        "learning_rate": float(config.learning_rate),
        "seed": int(config.seed),
        "causal_executor": _effective_causal_executor(config),
        "note": (
            "Real SFT-batch Qwen3.5 sequence-parallel optimizer step; FSDP/DeepSpeed/Trainer disabled; "
            "Gloo stack causal executor is a correctness path only and not 128k training."
        ),
    }


def _full_causal_padding_attention_mask(
    *,
    attention_mask: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    seq_len = int(attention_mask.shape[1])
    mask = qwen35_causal_attention_mask(seq_len=seq_len, dtype=dtype, device=device)
    mask = mask.expand(int(attention_mask.shape[0]), 1, seq_len, seq_len).clone()
    key_padding = attention_mask.to(device=device).eq(0).view(int(attention_mask.shape[0]), 1, 1, seq_len)
    return mask.masked_fill(key_padding, torch.finfo(dtype).min)


def _force_cpu_reference_linear_attention(base_model: torch.nn.Module, qwen35: Any) -> None:
    for layer in getattr(base_model, "layers", []):
        linear_attn = getattr(layer, "linear_attn", None)
        if linear_attn is None:
            continue
        linear_attn.causal_conv1d_fn = None
        if hasattr(qwen35, "torch_chunk_gated_delta_rule"):
            linear_attn.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
        if hasattr(qwen35, "torch_recurrent_gated_delta_rule"):
            linear_attn.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule


def _effective_causal_executor(config: Qwen35SpSftBatchStepConfig) -> str:
    if config.causal_executor != "auto":
        return config.causal_executor
    if int(config.sequence_parallel_size) > WORLD_SIZE:
        return "stack"
    return "per_layer"


def _model_dtype(config: Qwen35SpSftBatchStepConfig) -> torch.dtype:
    if config.bf16:
        return torch.bfloat16
    if config.backend == "nccl":
        return torch.float16
    return torch.float32


def _validate_untied_lm_head(base_model: torch.nn.Module, lm_head: torch.nn.Module) -> None:
    embed_params = {id(param) for param in base_model.embed_tokens.parameters()}
    tied = [name for name, param in lm_head.named_parameters() if id(param) in embed_params]
    if tied:
        raise RuntimeError(
            "Qwen3.5 SP SFT batch step does not yet support tied embedding/lm_head parameters; "
            f"shared lm_head parameters={tied}"
        )


def _claim_params(params: Sequence[torch.nn.Parameter], seen_param_ids: set[int], *, owner: str) -> tuple[torch.nn.Parameter, ...]:
    claimed: list[torch.nn.Parameter] = []
    for param in params:
        if not param.requires_grad:
            continue
        param_id = id(param)
        if param_id in seen_param_ids:
            raise RuntimeError(f"parameter ownership overlap while building Qwen3.5 SP SFT plan at {owner}")
        seen_param_ids.add(param_id)
        claimed.append(param)
    return tuple(claimed)


def _all_reduce_parameter_grads(model: torch.nn.Module) -> float:
    total = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            raise RuntimeError(f"expected gradient for parameter {name}, but it was None")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"gradient for parameter {name} contains non-finite values")
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
        total += float(param.grad.detach().float().square().sum().item())
    return total**0.5


def _worker_error_summaries(result_prefix: str, *, world_size: int) -> dict[str, str]:
    diagnostics: dict[str, str] = {}
    for rank in range(world_size):
        path = Path(f"{result_prefix}.rank{rank}.error.txt")
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            diagnostics[f"rank{rank}"] = text[-4000:]
    return diagnostics


def _config_to_jsonable(config: Qwen35SpSftBatchStepConfig) -> dict[str, Any]:
    payload = asdict(config)
    for key in ("train_file", "output_dir", "tmp_dir"):
        if payload[key] is not None:
            payload[key] = str(payload[key])
    return payload


def _config_from_jsonable(payload: dict[str, Any]) -> Qwen35SpSftBatchStepConfig:
    values = dict(payload)
    values["train_file"] = Path(values["train_file"])
    values["output_dir"] = Path(values["output_dir"])
    if values.get("tmp_dir") is not None:
        values["tmp_dir"] = Path(values["tmp_dir"])
    return Qwen35SpSftBatchStepConfig(**values)


def _replace_config(config: Qwen35SpSftBatchStepConfig, **updates: Any) -> Qwen35SpSftBatchStepConfig:
    values = asdict(config)
    values.update(updates)
    return Qwen35SpSftBatchStepConfig(**values)


def parse_args(argv: Sequence[str] | None = None) -> Any:
    import argparse

    parser = argparse.ArgumentParser(description="Run a real-batch Qwen3.5 sequence-parallel SFT optimizer step.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--overlength-strategy", choices=sorted(SUPPORTED_OVERLENGTH_STRATEGIES), default="error")
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--sequence-parallel-size", type=int, default=WORLD_SIZE)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pad-to-multiple-of", type=int, default=128)
    parser.add_argument("--loss-chunk-tokens", type=int, default=128)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--causal-executor", choices=sorted(SUPPORTED_CAUSAL_EXECUTOR_MODES), default="auto")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_qwen35_sp_sft_batch_step(
        Qwen35SpSftBatchStepConfig(
            model=args.model,
            train_file=args.train_file,
            output_dir=args.output_dir,
            max_length=args.max_length,
            overlength_strategy=args.overlength_strategy,
            backend=args.backend,
            timeout_seconds=args.timeout_seconds,
            seed=args.seed,
            learning_rate=args.learning_rate,
            sequence_parallel_size=args.sequence_parallel_size,
            batch_size=args.batch_size,
            pad_to_multiple_of=args.pad_to_multiple_of,
            loss_chunk_tokens=args.loss_chunk_tokens,
            bf16=args.bf16,
            attn_implementation=args.attn_implementation,
            causal_executor=args.causal_executor,
            tmp_dir=args.tmp_dir,
        )
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
