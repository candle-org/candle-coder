from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from training.qwen35_sequence_parallel import (
    ensure_qwen35_linear_shard_alignment,
    full_position_embeddings_for_local_qwen35_run,
    pack_qwen35_linear_boundary_state,
    qwen35_causal_attention_mask,
    qwen35_linear_boundary_numel,
    qwen35_position_embeddings,
    run_qwen35_decoder_layer_segment,
    run_qwen35_full_decoder_layer_local_output,
    unpack_qwen35_linear_boundary_state,
)
from training.sequence_parallel_primitives import (
    exchange_right_label_halo,
    recurrent_state_handoff,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
)
from training.sequence_parallel_schedule import SequenceParallelBackwardStage, run_sequence_sharded_staged_backward

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]


SmokeMode = Literal["hybrid", "lfl"]

WORLD_SIZE = 2
BATCH = 2
SEQ_LEN = 128
HIDDEN = 32
VOCAB_SIZE = 96
FULL_LAYER_IDX = 0
LINEAR_LAYER_IDX = 1
LFL_LINEAR0_IDX = 0
LFL_FULL_IDX = 1
LFL_LINEAR2_IDX = 2
LINEAR_HANDOFF_TAG = 20501
LABEL_HALO_TAG = 20502
LFL_LINEAR0_HANDOFF_TAG = 20601
LFL_LINEAR2_HANDOFF_TAG = 20611
LFL_LABEL_HALO_TAG = 20621
DEFAULT_SEED = 123456
DEFAULT_GRAD_RTOL = 1e-4
DEFAULT_GRAD_ATOL = 1e-5
DEFAULT_LOSS_RTOL = 1e-5
DEFAULT_LOSS_ATOL = 1e-5


def import_qwen35_modules() -> tuple[Any, Any]:
    """Import installed Hugging Face Qwen3.5 modeling/configuration modules.

    This is the non-pytest equivalent of the correctness tests' importorskip
    helper.  The smoke runner is intentionally explicit: if the current Python
    environment does not expose Transformers' Qwen3.5 implementation, running the
    smoke is a configuration error rather than a skipped production command.
    """

    try:
        qwen35 = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        qwen35_config = importlib.import_module("transformers.models.qwen3_5.configuration_qwen3_5")
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Transformers Qwen3.5 modules are required for this smoke runner") from exc
    return qwen35, qwen35_config


def check_runtime_requirements() -> None:
    """Validate this smoke runner's intentionally narrow CPU/Gloo target."""

    import_qwen35_modules()
    if differentiable_all_gather is None:
        raise RuntimeError("torch.distributed.nn.functional.all_gather is required for differentiable K/V gather")
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_gloo_available():
        raise RuntimeError("Gloo backend is unavailable; this smoke is CPU/Gloo two-rank only")


def seed_module(module: torch.nn.Module, *, seed: int = DEFAULT_SEED) -> None:
    """Deterministically seed tiny smoke models and LM heads."""

    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("A_log"):
                param.copy_(torch.rand(param.shape, generator=gen, dtype=param.dtype, device=param.device) * 0.2 - 1.0)
            elif name.endswith("dt_bias"):
                param.copy_(torch.rand(param.shape, generator=gen, dtype=param.dtype, device=param.device) * 0.2)
            elif param.ndim == 1:
                param.copy_(torch.rand(param.shape, generator=gen, dtype=param.dtype, device=param.device) * 0.2 + 0.9)
            else:
                param.copy_((torch.rand(param.shape, generator=gen, dtype=param.dtype, device=param.device) - 0.5) * 0.25)


def token_ids() -> torch.Tensor:
    values = torch.arange(BATCH * SEQ_LEN, dtype=torch.long).reshape(BATCH, SEQ_LEN)
    ids = (values * 17 + 11).remainder(VOCAB_SIZE)
    if int(ids.max()) >= VOCAB_SIZE:
        raise RuntimeError("internal token-id generation exceeded vocab size")
    return ids


def force_qwen35_cpu_reference_linear_attention(module: torch.nn.Module, qwen35: Any) -> None:
    module.causal_conv1d_fn = None
    module.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
    module.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule


def build_tiny_qwen35_text_model(layer_types: Sequence[str]) -> torch.nn.Module:
    """Build a tiny CPU Qwen3.5 text model for correctness smoke tests."""

    qwen35, qwen35_config = import_qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        layer_types=list(layer_types),
    )
    config._attn_implementation = "eager"
    model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    for layer in model.layers:
        if hasattr(layer, "linear_attn"):
            force_qwen35_cpu_reference_linear_attention(layer.linear_attn, qwen35)
    model.eval()
    return model


def build_hybrid_model() -> torch.nn.Module:
    model = build_tiny_qwen35_text_model(["full_attention", "linear_attention"])
    if not hasattr(model.layers[FULL_LAYER_IDX], "self_attn"):
        raise RuntimeError("hybrid smoke expected layer 0 to be full_attention")
    if not hasattr(model.layers[LINEAR_LAYER_IDX], "linear_attn"):
        raise RuntimeError("hybrid smoke expected layer 1 to be linear_attention")
    return model


def build_lfl_model() -> torch.nn.Module:
    model = build_tiny_qwen35_text_model(["linear_attention", "full_attention", "linear_attention"])
    if not hasattr(model.layers[LFL_LINEAR0_IDX], "linear_attn"):
        raise RuntimeError("L-F-L smoke expected layer 0 to be linear_attention")
    if not hasattr(model.layers[LFL_FULL_IDX], "self_attn"):
        raise RuntimeError("L-F-L smoke expected layer 1 to be full_attention")
    if not hasattr(model.layers[LFL_LINEAR2_IDX], "linear_attn"):
        raise RuntimeError("L-F-L smoke expected layer 2 to be linear_attention")
    return model


def position_embeddings(model: torch.nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return qwen35_position_embeddings(model, hidden_states)


def full_position_embeddings_for_local_run(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return full_position_embeddings_for_local_qwen35_run(
        model,
        batch_size=BATCH,
        seq_len=SEQ_LEN,
        hidden_size=HIDDEN,
        dtype=dtype,
        device=device,
    )


def causal_attention_mask(*, dtype: torch.dtype, device: torch.device | None = None) -> torch.Tensor:
    return qwen35_causal_attention_mask(seq_len=SEQ_LEN, dtype=dtype, device=device)


def reference_hybrid_result(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    model = build_hybrid_model()
    lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    seed_module(model_parts, seed=seed)

    ids = token_ids()
    embedding_output = model.embed_tokens(ids)
    embedding_output.retain_grad()
    pos = position_embeddings(model, embedding_output)
    full_mask = causal_attention_mask(dtype=embedding_output.dtype, device=embedding_output.device)

    hidden = model.layers[FULL_LAYER_IDX](embedding_output, position_embeddings=pos, attention_mask=full_mask, past_key_values=None)
    hidden = model.layers[LINEAR_LAYER_IDX](hidden, position_embeddings=pos, attention_mask=None, past_key_values=None)
    output = model.norm(hidden)
    loss = F.cross_entropy(lm_head(output[:, :-1, :]).reshape(-1, VOCAB_SIZE), ids[:, 1:].reshape(-1), reduction="mean")
    loss.backward()
    params = dict(model_parts.named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "embedding_output_grad": embedding_output.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def reference_lfl_result(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    model = build_lfl_model()
    lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    seed_module(model_parts, seed=seed)

    ids = token_ids()
    embedding_output = model.embed_tokens(ids)
    embedding_output.retain_grad()
    pos = position_embeddings(model, embedding_output)
    full_mask = causal_attention_mask(dtype=embedding_output.dtype, device=embedding_output.device)

    hidden = model.layers[LFL_LINEAR0_IDX](embedding_output, position_embeddings=pos, attention_mask=None, past_key_values=None)
    hidden = model.layers[LFL_FULL_IDX](hidden, position_embeddings=pos, attention_mask=full_mask, past_key_values=None)
    hidden = model.layers[LFL_LINEAR2_IDX](hidden, position_embeddings=pos, attention_mask=None, past_key_values=None)
    output = model.norm(hidden)
    loss = F.cross_entropy(lm_head(output[:, :-1, :]).reshape(-1, VOCAB_SIZE), ids[:, 1:].reshape(-1), reduction="mean")
    loss.backward()
    params = dict(model_parts.named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "embedding_output_grad": embedding_output.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def hybrid_worker(rank: int, init_method: str, result_prefix: str, seed: int, process_group_timeout_seconds: float) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=WORLD_SIZE,
            timeout=dt.timedelta(seconds=float(process_group_timeout_seconds)),
        )
        qwen35, _ = import_qwen35_modules()
        model = build_hybrid_model()
        lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
        seed_module(model_parts, seed=seed)
        params = dict(model_parts.named_parameters())
        downstream_params = tuple(model.layers[LINEAR_LAYER_IDX].parameters()) + tuple(model.norm.parameters()) + tuple(lm_head.parameters())
        upstream_params = tuple(model.embed_tokens.parameters()) + tuple(model.layers[FULL_LAYER_IDX].parameters())

        ids = token_ids()
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        local_ids = ids[:, shard.start : shard.end].contiguous()
        local_hidden = model.embed_tokens(local_ids)
        local_hidden.retain_grad()
        pos = full_position_embeddings_for_local_run(model, dtype=local_hidden.dtype, device=local_hidden.device)
        full_mask = causal_attention_mask(dtype=local_hidden.dtype, device=local_hidden.device)
        right_label_halo = exchange_right_label_halo(local_ids, rank=rank, world_size=WORLD_SIZE, tag=LABEL_HALO_TAG)

        hidden_after_full = run_qwen35_full_decoder_layer_local_output(
            model.layers[FULL_LAYER_IDX],
            local_hidden,
            rank=rank,
            world_size=WORLD_SIZE,
            qwen35=qwen35,
            position_embeddings=pos,
            attention_mask=full_mask,
            group=dist.group.WORLD,
        )
        ensure_qwen35_linear_shard_alignment(hidden_after_full)

        if rank == 0:
            hidden, conv_context, recurrent_state = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            if conv_context is None or recurrent_state is None:
                raise RuntimeError("rank0 linear segment did not return boundary state")
            trigger = recurrent_state_handoff(
                pack_qwen35_linear_boundary_state(conv_context, recurrent_state),
                src_rank=0,
                dst_rank=1,
                tag=LINEAR_HANDOFF_TAG,
            )
            placeholder = None
        else:
            placeholder = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LINEAR_LAYER_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                requires_grad=True,
            )
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=LINEAR_HANDOFF_TAG)
            conv_context, recurrent_state = unpack_qwen35_linear_boundary_state(
                model.layers[LINEAR_LAYER_IDX].linear_attn,
                packed_state,
                batch_size=BATCH,
            )
            hidden, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[LINEAR_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
            trigger = None

        output = model.norm(hidden)
        loss = sequence_sharded_shifted_lm_loss(output, local_ids, lm_head.weight, shard=shard, right_label_halo=right_label_halo, chunk_tokens=17)
        embedding_output_grad = run_sequence_sharded_staged_backward(
            [
                SequenceParallelBackwardStage(
                    name="linear-loss-handoff",
                    root=loss,
                    input=hidden_after_full,
                    params=downstream_params,
                    zero_grad_roots=(trigger,) if rank == 0 else (),
                    auxiliary_inputs=(placeholder,) if rank == 1 else (),
                    use_previous_grad=False,
                ),
                SequenceParallelBackwardStage(
                    name="full-attention-prefix",
                    output=hidden_after_full,
                    input=local_hidden,
                    params=upstream_params,
                ),
            ]
        )
        if embedding_output_grad is None:
            raise RuntimeError("staged backward did not return embedding-output grad")
        _save_rank_result(result_prefix, rank, output, loss, embedding_output_grad, params)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def lfl_worker(rank: int, init_method: str, result_prefix: str, seed: int, process_group_timeout_seconds: float) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=WORLD_SIZE,
            timeout=dt.timedelta(seconds=float(process_group_timeout_seconds)),
        )
        qwen35, _ = import_qwen35_modules()
        model = build_lfl_model()
        lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
        seed_module(model_parts, seed=seed)
        params = dict(model_parts.named_parameters())
        downstream_params = tuple(model.layers[LFL_LINEAR2_IDX].parameters()) + tuple(model.norm.parameters()) + tuple(lm_head.parameters())
        full_attention_params = tuple(model.layers[LFL_FULL_IDX].parameters())
        upstream_params = tuple(model.embed_tokens.parameters()) + tuple(model.layers[LFL_LINEAR0_IDX].parameters())

        ids = token_ids()
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        local_ids = ids[:, shard.start : shard.end].contiguous()
        local_hidden = model.embed_tokens(local_ids)
        local_hidden.retain_grad()
        pos = full_position_embeddings_for_local_run(model, dtype=local_hidden.dtype, device=local_hidden.device)
        full_mask = causal_attention_mask(dtype=local_hidden.dtype, device=local_hidden.device)
        right_label_halo = exchange_right_label_halo(local_ids, rank=rank, world_size=WORLD_SIZE, tag=LFL_LABEL_HALO_TAG)

        ensure_qwen35_linear_shard_alignment(local_hidden)
        if rank == 0:
            h0, conv0, rec0 = run_qwen35_decoder_layer_segment(
                model.layers[LFL_LINEAR0_IDX], local_hidden, qwen35=qwen35, conv_context=None, recurrent_state=None, need_final_state=True
            )
            if conv0 is None or rec0 is None:
                raise RuntimeError("rank0 linear0 segment did not return boundary state")
            trigger0 = recurrent_state_handoff(
                pack_qwen35_linear_boundary_state(conv0, rec0), src_rank=0, dst_rank=1, tag=LFL_LINEAR0_HANDOFF_TAG
            )
            placeholder0 = None
        else:
            placeholder0 = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LFL_LINEAR0_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                requires_grad=True,
            )
            packed0 = recurrent_state_handoff(placeholder0, src_rank=0, dst_rank=1, tag=LFL_LINEAR0_HANDOFF_TAG)
            conv0, rec0 = unpack_qwen35_linear_boundary_state(model.layers[LFL_LINEAR0_IDX].linear_attn, packed0, batch_size=BATCH)
            h0, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[LFL_LINEAR0_IDX], local_hidden, qwen35=qwen35, conv_context=conv0, recurrent_state=rec0, need_final_state=False
            )
            trigger0 = None

        h1 = run_qwen35_full_decoder_layer_local_output(
            model.layers[LFL_FULL_IDX],
            h0,
            rank=rank,
            world_size=WORLD_SIZE,
            qwen35=qwen35,
            position_embeddings=pos,
            attention_mask=full_mask,
            group=dist.group.WORLD,
        )

        if rank == 0:
            h2, conv2, rec2 = run_qwen35_decoder_layer_segment(
                model.layers[LFL_LINEAR2_IDX], h1, qwen35=qwen35, conv_context=None, recurrent_state=None, need_final_state=True
            )
            if conv2 is None or rec2 is None:
                raise RuntimeError("rank0 linear2 segment did not return boundary state")
            trigger2 = recurrent_state_handoff(
                pack_qwen35_linear_boundary_state(conv2, rec2), src_rank=0, dst_rank=1, tag=LFL_LINEAR2_HANDOFF_TAG
            )
            placeholder2 = None
        else:
            placeholder2 = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LFL_LINEAR2_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                requires_grad=True,
            )
            packed2 = recurrent_state_handoff(placeholder2, src_rank=0, dst_rank=1, tag=LFL_LINEAR2_HANDOFF_TAG)
            conv2, rec2 = unpack_qwen35_linear_boundary_state(model.layers[LFL_LINEAR2_IDX].linear_attn, packed2, batch_size=BATCH)
            h2, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[LFL_LINEAR2_IDX], h1, qwen35=qwen35, conv_context=conv2, recurrent_state=rec2, need_final_state=False
            )
            trigger2 = None

        output = model.norm(h2)
        loss = sequence_sharded_shifted_lm_loss(output, local_ids, lm_head.weight, shard=shard, right_label_halo=right_label_halo, chunk_tokens=17)
        embedding_output_grad = run_sequence_sharded_staged_backward(
            [
                SequenceParallelBackwardStage(
                    name="linear2-loss-handoff",
                    root=loss,
                    input=h1,
                    params=downstream_params,
                    zero_grad_roots=(trigger2,) if rank == 0 else (),
                    auxiliary_inputs=(placeholder2,) if rank == 1 else (),
                    use_previous_grad=False,
                ),
                SequenceParallelBackwardStage(
                    name="full-attention-middle",
                    output=h1,
                    input=h0,
                    params=full_attention_params,
                ),
                SequenceParallelBackwardStage(
                    name="linear0-prefix-handoff",
                    output=h0,
                    input=local_hidden,
                    params=upstream_params,
                    zero_grad_roots=(trigger0,) if rank == 0 else (),
                    auxiliary_inputs=(placeholder0,) if rank == 1 else (),
                ),
            ]
        )
        if embedding_output_grad is None:
            raise RuntimeError("staged backward did not return embedding-output grad")
        _save_rank_result(result_prefix, rank, output, loss, embedding_output_grad, params)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _save_rank_result(
    result_prefix: str,
    rank: int,
    output: torch.Tensor,
    loss: torch.Tensor,
    embedding_output_grad: torch.Tensor,
    params: dict[str, torch.nn.Parameter],
) -> None:
    torch.save(
        {
            "rank": rank,
            "output": output.detach(),
            "loss": loss.detach(),
            "embedding_output_grad": embedding_output_grad.detach(),
            "param_grads": {
                name: param.grad.detach() if param.grad is not None else torch.zeros_like(param.detach())
                for name, param in params.items()
            },
        },
        f"{result_prefix}.rank{rank}.pt",
    )


def run_distributed_case(
    case: SmokeMode,
    *,
    tmp_dir: Path,
    timeout_seconds: float,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    if case not in ("hybrid", "lfl"):
        raise ValueError(f"unsupported smoke case: {case}")
    worker = hybrid_worker if case == "hybrid" else lfl_worker
    init_method = f"file://{tmp_dir / f'rdzv_qwen35_{case}_sp_smoke'}"
    result_prefix = str(tmp_dir / f"qwen35_{case}_sp_smoke")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=worker, args=(rank, init_method, result_prefix, int(seed), float(timeout_seconds)))
        for rank in range(WORLD_SIZE)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + float(timeout_seconds)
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
            raise RuntimeError(f"Qwen3.5 {case} SP smoke timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(f"Qwen3.5 {case} SP smoke failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)

    results = []
    for rank in range(WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            raise RuntimeError(f"missing Qwen3.5 {case} SP smoke worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def compare_case(
    case: SmokeMode,
    reference: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    rtol: float = DEFAULT_GRAD_RTOL,
    atol: float = DEFAULT_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    if len(results) != WORLD_SIZE:
        raise RuntimeError(f"{case}: expected {WORLD_SIZE} rank results, got {len(results)}")
    for rank, result in enumerate(results):
        if result["rank"] != rank:
            raise RuntimeError(f"{case}: result order mismatch at index {rank}: got rank {result['rank']}")
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, rank)
        torch.testing.assert_close(result["output"], reference["output"][:, shard.start : shard.end, :], rtol=rtol, atol=atol)
        torch.testing.assert_close(
            result["embedding_output_grad"],
            reference["embedding_output_grad"][:, shard.start : shard.end, :],
            rtol=rtol,
            atol=atol,
        )
        torch.testing.assert_close(result["loss"], reference["loss"], rtol=loss_rtol, atol=loss_atol)

    for result in results:
        if set(result["param_grads"]) != set(reference["param_grads"]):
            raise RuntimeError(f"{case}: param grad key mismatch on rank {result['rank']}")
    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        try:
            torch.testing.assert_close(summed, reference_grad, rtol=rtol, atol=atol)
        except AssertionError as exc:
            raise AssertionError(f"{case}: summed param grad mismatch for {name}") from exc
    return {"case": case, "status": "passed", "loss": float(reference["loss"].item())}


def run_smoke_case(
    case: SmokeMode,
    *,
    tmp_dir: Path,
    timeout_seconds: float = 300.0,
    seed: int = DEFAULT_SEED,
    rtol: float = DEFAULT_GRAD_RTOL,
    atol: float = DEFAULT_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    check_runtime_requirements()
    reference = reference_hybrid_result(seed=seed) if case == "hybrid" else reference_lfl_result(seed=seed)
    results = run_distributed_case(case, tmp_dir=tmp_dir, timeout_seconds=timeout_seconds, seed=seed)
    return compare_case(case, reference, results, rtol=rtol, atol=atol, loss_rtol=loss_rtol, loss_atol=loss_atol)


def run_smoke(
    mode: Literal["hybrid", "lfl", "both"] = "both",
    *,
    tmp_dir: Path | None = None,
    timeout_seconds: float = 300.0,
    seed: int = DEFAULT_SEED,
    rtol: float = DEFAULT_GRAD_RTOL,
    atol: float = DEFAULT_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    cases: tuple[SmokeMode, ...]
    if mode == "both":
        cases = ("hybrid", "lfl")
    elif mode in ("hybrid", "lfl"):
        cases = (mode,)
    else:
        raise ValueError(f"unsupported smoke mode: {mode}")

    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_sp_smoke_") as tmp:
            return run_smoke(
                mode,
                tmp_dir=Path(tmp),
                timeout_seconds=timeout_seconds,
                seed=seed,
                rtol=rtol,
                atol=atol,
                loss_rtol=loss_rtol,
                loss_atol=loss_atol,
            )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    summaries = [
        run_smoke_case(
            case,
            tmp_dir=tmp_dir,
            timeout_seconds=timeout_seconds,
            seed=seed,
            rtol=rtol,
            atol=atol,
            loss_rtol=loss_rtol,
            loss_atol=loss_atol,
        )
        for case in cases
    ]
    return {
        "status": "passed",
        "mode": mode,
        "world_size": WORLD_SIZE,
        "backend": "gloo",
        "seq_len": SEQ_LEN,
        "batch": BATCH,
        "hidden": HIDDEN,
        "cases": summaries,
        "note": "CPU/Gloo two-rank correctness smoke only; not a 128k production trainer.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny Qwen3.5 sequence-sharded CPU/Gloo correctness smoke.")
    parser.add_argument("--mode", choices=("hybrid", "lfl", "both"), default="both")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--rtol", type=float, default=DEFAULT_GRAD_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_GRAD_ATOL)
    parser.add_argument("--loss-rtol", type=float, default=DEFAULT_LOSS_RTOL)
    parser.add_argument("--loss-atol", type=float, default=DEFAULT_LOSS_ATOL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_smoke(
        args.mode,
        tmp_dir=args.tmp_dir,
        timeout_seconds=args.timeout_seconds,
        seed=args.seed,
        rtol=args.rtol,
        atol=args.atol,
        loss_rtol=args.loss_rtol,
        loss_atol=args.loss_atol,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
