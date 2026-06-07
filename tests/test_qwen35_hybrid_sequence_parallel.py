from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.qwen35_sequence_parallel import (  # noqa: E402
    Qwen35BackwardHandoff,
    Qwen35LayerPlanEntry,
    ensure_qwen35_linear_shard_alignment,
    full_position_embeddings_for_local_qwen35_run,
    pack_qwen35_linear_boundary_state,
    qwen35_causal_attention_mask,
    qwen35_linear_boundary_numel,
    qwen35_position_embeddings,
    run_qwen35_decoder_layer_segment,
    run_qwen35_full_decoder_layer_local_output,
    run_qwen35_layer_plan_staged_backward,
    unpack_qwen35_linear_boundary_state,
)
from tests.test_qwen35_linear_attention_sequence_shard import _qwen35_modules, _seed_module  # noqa: E402
from training.sequence_parallel_primitives import (  # noqa: E402
    exchange_right_label_halo,
    recurrent_state_handoff,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
)

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]


_WORLD_SIZE = 2
_BATCH = 2
_SEQ_LEN = 128
_SHARD_LEN = _SEQ_LEN // _WORLD_SIZE
_HIDDEN = 32
_VOCAB_SIZE = 96
_FULL_LAYER_IDX = 0
_LINEAR_LAYER_IDX = 1
_LFL_LINEAR0_IDX = 0
_LFL_FULL_IDX = 1
_LFL_LINEAR2_IDX = 2
_LINEAR_HANDOFF_TAG = 20501
_LABEL_HALO_TAG = 20502
_LFL_LINEAR0_HANDOFF_TAG = 20601
_LFL_LINEAR2_HANDOFF_TAG = 20611
_LFL_LABEL_HALO_TAG = 20621
_GRAD_RTOL = 1e-4
_GRAD_ATOL = 1e-5


def _token_ids() -> torch.Tensor:
    values = torch.arange(_BATCH * _SEQ_LEN, dtype=torch.long).reshape(_BATCH, _SEQ_LEN)
    token_ids = (values * 17 + 11).remainder(_VOCAB_SIZE)
    assert int(token_ids.max()) < _VOCAB_SIZE
    return token_ids


def _tiny_hybrid_qwen35_text_model() -> torch.nn.Module:
    qwen35, qwen35_config = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=_VOCAB_SIZE,
        hidden_size=_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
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
        layer_types=["full_attention", "linear_attention"],
    )
    config._attn_implementation = "eager"
    model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    assert hasattr(model.layers[_FULL_LAYER_IDX], "self_attn")
    assert hasattr(model.layers[_LINEAR_LAYER_IDX], "linear_attn")
    linear_attn = model.layers[_LINEAR_LAYER_IDX].linear_attn
    linear_attn.causal_conv1d_fn = None
    linear_attn.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
    linear_attn.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule
    model.eval()
    return model


def _tiny_lfl_qwen35_text_model() -> torch.nn.Module:
    qwen35, qwen35_config = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=_VOCAB_SIZE,
        hidden_size=_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=3,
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
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    config._attn_implementation = "eager"
    model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    assert hasattr(model.layers[_LFL_LINEAR0_IDX], "linear_attn")
    assert hasattr(model.layers[_LFL_FULL_IDX], "self_attn")
    assert hasattr(model.layers[_LFL_LINEAR2_IDX], "linear_attn")
    for layer_idx in (_LFL_LINEAR0_IDX, _LFL_LINEAR2_IDX):
        linear_attn = model.layers[layer_idx].linear_attn
        linear_attn.causal_conv1d_fn = None
        linear_attn.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
        linear_attn.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule
    model.eval()
    return model


def _position_embeddings(model: torch.nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return qwen35_position_embeddings(model, hidden_states)


def _causal_attention_mask(hidden_states: torch.Tensor) -> torch.Tensor:
    return qwen35_causal_attention_mask(seq_len=_SEQ_LEN, dtype=hidden_states.dtype, device=hidden_states.device)


def _full_position_embeddings_for_local_run(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return full_position_embeddings_for_local_qwen35_run(
        model,
        batch_size=_BATCH,
        seq_len=_SEQ_LEN,
        hidden_size=_HIDDEN,
        dtype=dtype,
        device=device,
    )



def _reference_result() -> dict[str, Any]:
    model = _tiny_hybrid_qwen35_text_model()
    lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    _seed_module(model_parts)

    token_ids = _token_ids()
    hidden = model.embed_tokens(token_ids)
    hidden.retain_grad()
    position_embeddings = _position_embeddings(model, hidden)
    full_mask = _causal_attention_mask(hidden)

    hidden = model.layers[_FULL_LAYER_IDX](
        hidden,
        position_embeddings=position_embeddings,
        attention_mask=full_mask,
        past_key_values=None,
    )
    hidden = model.layers[_LINEAR_LAYER_IDX](
        hidden,
        position_embeddings=position_embeddings,
        attention_mask=None,
        past_key_values=None,
    )
    output = model.norm(hidden)
    loss = F.cross_entropy(
        lm_head(output[:, :-1, :]).reshape(-1, _VOCAB_SIZE),
        token_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    loss.backward()
    params = dict(model_parts.named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "embedding_grad": hidden.grad.detach() if hidden.grad is not None else None,
        "input_embedding_grad": model.embed_tokens.weight.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def _reference_result_with_embedding_output_grad() -> dict[str, Any]:
    model = _tiny_hybrid_qwen35_text_model()
    lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    _seed_module(model_parts)

    token_ids = _token_ids()
    embedding_output = model.embed_tokens(token_ids)
    embedding_output.retain_grad()
    position_embeddings = _position_embeddings(model, embedding_output)
    full_mask = _causal_attention_mask(embedding_output)

    hidden = model.layers[_FULL_LAYER_IDX](
        embedding_output,
        position_embeddings=position_embeddings,
        attention_mask=full_mask,
        past_key_values=None,
    )
    hidden = model.layers[_LINEAR_LAYER_IDX](
        hidden,
        position_embeddings=position_embeddings,
        attention_mask=None,
        past_key_values=None,
    )
    output = model.norm(hidden)
    loss = F.cross_entropy(
        lm_head(output[:, :-1, :]).reshape(-1, _VOCAB_SIZE),
        token_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    loss.backward()
    params = dict(model_parts.named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "embedding_output_grad": embedding_output.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def _hybrid_worker(rank: int, init_method: str, result_prefix: str) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=_WORLD_SIZE,
            timeout=dt.timedelta(seconds=90),
        )
        qwen35, _ = _qwen35_modules()
        model = _tiny_hybrid_qwen35_text_model()
        lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
        _seed_module(model_parts)
        params = dict(model_parts.named_parameters())
        downstream_params = tuple(model.layers[_LINEAR_LAYER_IDX].parameters()) + tuple(model.norm.parameters()) + tuple(lm_head.parameters())
        upstream_params = tuple(model.embed_tokens.parameters()) + tuple(model.layers[_FULL_LAYER_IDX].parameters())

        token_ids = _token_ids()
        shard = sequence_shard_for_rank(_SEQ_LEN, _WORLD_SIZE, rank)
        local_token_ids = token_ids[:, shard.start : shard.end].contiguous()
        local_hidden = model.embed_tokens(local_token_ids)
        local_hidden.retain_grad()
        position_embeddings = _full_position_embeddings_for_local_run(
            model,
            dtype=local_hidden.dtype,
            device=local_hidden.device,
        )
        full_mask = _causal_attention_mask(torch.empty((_BATCH, _SEQ_LEN, _HIDDEN), dtype=local_hidden.dtype))
        right_label_halo = exchange_right_label_halo(
            local_token_ids,
            rank=rank,
            world_size=_WORLD_SIZE,
            tag=_LABEL_HALO_TAG,
        )

        hidden = run_qwen35_full_decoder_layer_local_output(
            model.layers[_FULL_LAYER_IDX],
            local_hidden,
            rank=rank,
            world_size=_WORLD_SIZE,
            qwen35=qwen35,
            position_embeddings=position_embeddings,
            attention_mask=full_mask,
            group=dist.group.WORLD,
        )

        hidden_after_full = hidden
        ensure_qwen35_linear_shard_alignment(hidden_after_full)
        if rank == 0:
            hidden, conv_context, recurrent_state = run_qwen35_decoder_layer_segment(
                model.layers[_LINEAR_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            assert conv_context is not None and recurrent_state is not None
            packed_state = pack_qwen35_linear_boundary_state(conv_context, recurrent_state)
            trigger = recurrent_state_handoff(packed_state, src_rank=0, dst_rank=1, tag=_LINEAR_HANDOFF_TAG)
            output = model.norm(hidden)
            loss = sequence_sharded_shifted_lm_loss(
                output,
                local_token_ids,
                lm_head.weight,
                shard=shard,
                right_label_halo=right_label_halo,
                chunk_tokens=17,
            )
        else:
            placeholder = torch.empty(
                qwen35_linear_boundary_numel(model.layers[_LINEAR_LAYER_IDX].linear_attn, batch_size=_BATCH),
                dtype=local_hidden.dtype,
                requires_grad=True,
            )
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=_LINEAR_HANDOFF_TAG)
            conv_context, recurrent_state = unpack_qwen35_linear_boundary_state(
                model.layers[_LINEAR_LAYER_IDX].linear_attn,
                packed_state,
                batch_size=_BATCH,
            )
            hidden, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[_LINEAR_LAYER_IDX],
                hidden_after_full,
                qwen35=qwen35,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
            output = model.norm(hidden)
            loss = sequence_sharded_shifted_lm_loss(
                output,
                local_token_ids,
                lm_head.weight,
                shard=shard,
                right_label_halo=right_label_halo,
                chunk_tokens=17,
            )

        # Stage backward in reverse communication order. First complete the
        # downstream recurrent-state handoff, then run the upstream full-attention
        # all-gather backward with the resulting activation gradient.
        embedding_output_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name="full-attention-prefix",
                    layer_idx=_FULL_LAYER_IDX,
                    kind="full_attention",
                    input=local_hidden,
                    output=hidden_after_full,
                    params=upstream_params,
                ),
                Qwen35LayerPlanEntry(
                    name="linear-loss-handoff",
                    layer_idx=_LINEAR_LAYER_IDX,
                    kind="linear_attention",
                    input=hidden_after_full,
                    output=None,
                    params=downstream_params,
                    handoff=Qwen35BackwardHandoff(
                        trigger=trigger if rank == 0 else None,
                        placeholder=placeholder if rank == 1 else None,
                    ),
                ),
            ],
            loss=loss,
        )
        assert embedding_output_grad is not None
        param_grads = {name: param.grad.detach() if param.grad is not None else torch.zeros_like(param.detach()) for name, param in params.items()}

        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "embedding_output_grad": embedding_output_grad,
                "param_grads": param_grads,
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_hybrid_case(tmp_path: Path, *, timeout_seconds: float = 240.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_hybrid_sp'}"
    result_prefix = str(tmp_path / "qwen35_hybrid_sp")
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_hybrid_worker, args=(rank, init_method, result_prefix)) for rank in range(_WORLD_SIZE)]
    for process in processes:
        process.start()
    deadline = time.monotonic() + timeout_seconds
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
            pytest.fail(f"Qwen3.5 hybrid SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 hybrid SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 hybrid SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_hybrid_text_stack_sequence_parallel_matches_full_reference(
    tmp_path: Path,
) -> None:
    _qwen35_modules()
    if differentiable_all_gather is None:
        pytest.skip("torch.distributed.nn.functional.all_gather is unavailable")
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _reference_result_with_embedding_output_grad()
    results = _run_distributed_hybrid_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            result["embedding_output_grad"],
            reference["embedding_output_grad"][:, start:end, :],
            rtol=_GRAD_RTOL,
            atol=_GRAD_ATOL,
        )
        torch.testing.assert_close(result["loss"], reference["loss"], rtol=1e-5, atol=1e-5)

    for result in results:
        assert set(result["param_grads"]) == set(reference["param_grads"])
    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference_grad, rtol=_GRAD_RTOL, atol=_GRAD_ATOL, msg=name)


def _lfl_reference_result() -> dict[str, Any]:
    model = _tiny_lfl_qwen35_text_model()
    lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    _seed_module(model_parts)

    token_ids = _token_ids()
    embedding_output = model.embed_tokens(token_ids)
    embedding_output.retain_grad()
    position_embeddings = _position_embeddings(model, embedding_output)
    full_mask = _causal_attention_mask(embedding_output)

    hidden = model.layers[_LFL_LINEAR0_IDX](
        embedding_output,
        position_embeddings=position_embeddings,
        attention_mask=None,
        past_key_values=None,
    )
    hidden = model.layers[_LFL_FULL_IDX](
        hidden,
        position_embeddings=position_embeddings,
        attention_mask=full_mask,
        past_key_values=None,
    )
    hidden = model.layers[_LFL_LINEAR2_IDX](
        hidden,
        position_embeddings=position_embeddings,
        attention_mask=None,
        past_key_values=None,
    )
    output = model.norm(hidden)
    loss = F.cross_entropy(
        lm_head(output[:, :-1, :]).reshape(-1, _VOCAB_SIZE),
        token_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    loss.backward()
    params = dict(model_parts.named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "embedding_output_grad": embedding_output.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }



def _lfl_worker(rank: int, init_method: str, result_prefix: str) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=_WORLD_SIZE,
            timeout=dt.timedelta(seconds=120),
        )
        qwen35, _ = _qwen35_modules()
        model = _tiny_lfl_qwen35_text_model()
        lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
        _seed_module(model_parts)
        params = dict(model_parts.named_parameters())
        downstream_params = tuple(model.layers[_LFL_LINEAR2_IDX].parameters()) + tuple(model.norm.parameters()) + tuple(lm_head.parameters())
        full_attention_params = tuple(model.layers[_LFL_FULL_IDX].parameters())
        upstream_params = tuple(model.embed_tokens.parameters()) + tuple(model.layers[_LFL_LINEAR0_IDX].parameters())

        token_ids = _token_ids()
        shard = sequence_shard_for_rank(_SEQ_LEN, _WORLD_SIZE, rank)
        local_token_ids = token_ids[:, shard.start : shard.end].contiguous()
        local_hidden = model.embed_tokens(local_token_ids)
        local_hidden.retain_grad()
        position_embeddings = _full_position_embeddings_for_local_run(
            model,
            dtype=local_hidden.dtype,
            device=local_hidden.device,
        )
        full_mask = _causal_attention_mask(torch.empty((_BATCH, _SEQ_LEN, _HIDDEN), dtype=local_hidden.dtype))
        right_label_halo = exchange_right_label_halo(
            local_token_ids,
            rank=rank,
            world_size=_WORLD_SIZE,
            tag=_LFL_LABEL_HALO_TAG,
        )

        ensure_qwen35_linear_shard_alignment(local_hidden)
        # Forward: linear0 handoff, then full-attention K/V all-gather, then linear2 handoff.
        if rank == 0:
            h0, conv0, rec0 = run_qwen35_decoder_layer_segment(
                model.layers[_LFL_LINEAR0_IDX], local_hidden, qwen35=qwen35,
                conv_context=None, recurrent_state=None, need_final_state=True,
            )
            trigger0 = recurrent_state_handoff(
                pack_qwen35_linear_boundary_state(conv0, rec0), src_rank=0, dst_rank=1, tag=_LFL_LINEAR0_HANDOFF_TAG
            )
            placeholder0 = None
        else:
            placeholder0 = torch.empty(
                qwen35_linear_boundary_numel(model.layers[_LFL_LINEAR0_IDX].linear_attn, batch_size=_BATCH),
                dtype=local_hidden.dtype, requires_grad=True,
            )
            packed0 = recurrent_state_handoff(placeholder0, src_rank=0, dst_rank=1, tag=_LFL_LINEAR0_HANDOFF_TAG)
            conv0, rec0 = unpack_qwen35_linear_boundary_state(
                model.layers[_LFL_LINEAR0_IDX].linear_attn,
                packed0,
                batch_size=_BATCH,
            )
            h0, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[_LFL_LINEAR0_IDX], local_hidden, qwen35=qwen35,
                conv_context=conv0, recurrent_state=rec0, need_final_state=False,
            )
            trigger0 = None

        h1 = run_qwen35_full_decoder_layer_local_output(
            model.layers[_LFL_FULL_IDX], h0, rank=rank, world_size=_WORLD_SIZE, qwen35=qwen35,
            position_embeddings=position_embeddings, attention_mask=full_mask, group=dist.group.WORLD,
        )

        if rank == 0:
            h2, conv2, rec2 = run_qwen35_decoder_layer_segment(
                model.layers[_LFL_LINEAR2_IDX], h1, qwen35=qwen35,
                conv_context=None, recurrent_state=None, need_final_state=True,
            )
            trigger2 = recurrent_state_handoff(
                pack_qwen35_linear_boundary_state(conv2, rec2), src_rank=0, dst_rank=1, tag=_LFL_LINEAR2_HANDOFF_TAG
            )
            placeholder2 = None
        else:
            placeholder2 = torch.empty(
                qwen35_linear_boundary_numel(model.layers[_LFL_LINEAR2_IDX].linear_attn, batch_size=_BATCH),
                dtype=local_hidden.dtype, requires_grad=True,
            )
            packed2 = recurrent_state_handoff(placeholder2, src_rank=0, dst_rank=1, tag=_LFL_LINEAR2_HANDOFF_TAG)
            conv2, rec2 = unpack_qwen35_linear_boundary_state(
                model.layers[_LFL_LINEAR2_IDX].linear_attn,
                packed2,
                batch_size=_BATCH,
            )
            h2, _, _ = run_qwen35_decoder_layer_segment(
                model.layers[_LFL_LINEAR2_IDX], h1, qwen35=qwen35,
                conv_context=conv2, recurrent_state=rec2, need_final_state=False,
            )
            trigger2 = None

        output = model.norm(h2)
        loss = sequence_sharded_shifted_lm_loss(
            output, local_token_ids, lm_head.weight,
            shard=shard, right_label_halo=right_label_halo, chunk_tokens=17,
        )

        # Staged backward forces reverse communication order: handoff2, then the
        # full-attention all-gather backward, then handoff0. Each handoff edge is
        # explicitly rooted in the phase that must cross it.
        embedding_output_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name="linear0-prefix-handoff",
                    layer_idx=_LFL_LINEAR0_IDX,
                    kind="linear_attention",
                    input=local_hidden,
                    output=h0,
                    params=upstream_params,
                    handoff=Qwen35BackwardHandoff(
                        trigger=trigger0 if rank == 0 else None,
                        placeholder=placeholder0 if rank == 1 else None,
                    ),
                ),
                Qwen35LayerPlanEntry(
                    name="full-attention-middle",
                    layer_idx=_LFL_FULL_IDX,
                    kind="full_attention",
                    input=h0,
                    output=h1,
                    params=full_attention_params,
                ),
                Qwen35LayerPlanEntry(
                    name="linear2-loss-handoff",
                    layer_idx=_LFL_LINEAR2_IDX,
                    kind="linear_attention",
                    input=h1,
                    output=None,
                    params=downstream_params,
                    handoff=Qwen35BackwardHandoff(
                        trigger=trigger2 if rank == 0 else None,
                        placeholder=placeholder2 if rank == 1 else None,
                    ),
                ),
            ],
            loss=loss,
        )
        assert embedding_output_grad is not None
        param_grads = {name: param.grad.detach() if param.grad is not None else torch.zeros_like(param.detach()) for name, param in params.items()}

        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "embedding_output_grad": embedding_output_grad,
                "param_grads": param_grads,
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_lfl_case(tmp_path: Path, *, timeout_seconds: float = 300.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_lfl_sp'}"
    result_prefix = str(tmp_path / "qwen35_lfl_sp")
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_lfl_worker, args=(rank, init_method, result_prefix)) for rank in range(_WORLD_SIZE)]
    for process in processes:
        process.start()
    deadline = time.monotonic() + timeout_seconds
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
            pytest.fail(f"Qwen3.5 L-F-L SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 L-F-L SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 L-F-L SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_linear_full_linear_stack_sequence_parallel_matches_full_reference(
    tmp_path: Path,
) -> None:
    _qwen35_modules()
    if differentiable_all_gather is None:
        pytest.skip("torch.distributed.nn.functional.all_gather is unavailable")
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _lfl_reference_result()
    results = _run_distributed_lfl_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            result["embedding_output_grad"],
            reference["embedding_output_grad"][:, start:end, :],
            rtol=_GRAD_RTOL,
            atol=_GRAD_ATOL,
        )
        torch.testing.assert_close(result["loss"], reference["loss"], rtol=1e-5, atol=1e-5)

    for result in results:
        assert set(result["param_grads"]) == set(reference["param_grads"])
    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference_grad, rtol=_GRAD_RTOL, atol=_GRAD_ATOL, msg=name)
