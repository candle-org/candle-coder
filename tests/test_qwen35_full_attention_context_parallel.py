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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_qwen35_linear_attention_sequence_shard import _qwen35_modules, _seed_module  # noqa: E402
from training.long_context_qwen35 import (  # noqa: E402
    Qwen35LocalOutputContextParallelAttention,
    Qwen35LocalQueryContextParallelAttention,
    create_context_parallel_state,
    differentiable_all_gather,
    patch_qwen35_full_attention_for_context_parallel,
)


_CP_WORLD_SIZE = 2
_CP_BATCH = 2
_CP_SEQ_LEN = 7
_CP_HIDDEN = 32
_CP_FULL_LAYER_IDX = 3
_CP_GRAD_NAMES = [
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
]
_LOCAL_CP_SEQ_LEN = 8
_LOCAL_CP_SHARD_LEN = _LOCAL_CP_SEQ_LEN // _CP_WORLD_SIZE
_LOCAL_CP_FULL_LAYER_IDX = 0
_LOCAL_CP_GRAD_NAMES = _CP_GRAD_NAMES


class _TinyQwen35FullAttentionWrapper(nn.Module):
    def __init__(self, text_model: nn.Module) -> None:
        super().__init__()
        self.model = text_model


def _tiny_qwen35_full_attention_text_wrapper() -> nn.Module:
    qwen35, qwen35_config = _qwen35_modules()
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=_CP_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=4,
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
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    text_model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    text_model.eval()
    return _TinyQwen35FullAttentionWrapper(text_model)


def _tiny_qwen35_single_full_attention_text_wrapper() -> nn.Module:
    qwen35, qwen35_config = _qwen35_modules()
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=_CP_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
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
        layer_types=["full_attention"],
    )
    config._attn_implementation = "eager"
    text_model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    text_model.eval()
    return _TinyQwen35FullAttentionWrapper(text_model)


def _full_attention_module(model: nn.Module) -> nn.Module:
    return model.model.layers[_CP_FULL_LAYER_IDX].self_attn


def _single_full_attention_module(model: nn.Module) -> nn.Module:
    return model.model.layers[_LOCAL_CP_FULL_LAYER_IDX].self_attn


def _hidden_states(*, requires_grad: bool) -> torch.Tensor:
    gen = torch.Generator().manual_seed(240531)
    hidden = (torch.rand((_CP_BATCH, _CP_SEQ_LEN, _CP_HIDDEN), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.requires_grad_(requires_grad)


def _position_embeddings(model: nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    position_ids = torch.arange(_CP_SEQ_LEN, device=hidden_states.device).view(1, -1).expand(_CP_BATCH, -1)
    cos, sin = model.model.rotary_emb(hidden_states, position_ids)
    assert cos.shape[-2] == _CP_SEQ_LEN
    assert sin.shape[-2] == _CP_SEQ_LEN
    return cos, sin


def _causal_attention_mask(hidden_states: torch.Tensor) -> torch.Tensor:
    min_value = torch.finfo(hidden_states.dtype).min
    q_pos = torch.arange(_CP_SEQ_LEN, device=hidden_states.device).unsqueeze(-1)
    k_pos = torch.arange(_CP_SEQ_LEN, device=hidden_states.device).unsqueeze(0)
    blocked = k_pos > q_pos
    mask = torch.zeros((_CP_SEQ_LEN, _CP_SEQ_LEN), dtype=hidden_states.dtype, device=hidden_states.device)
    mask = mask.masked_fill(blocked, min_value)
    return mask.view(1, 1, _CP_SEQ_LEN, _CP_SEQ_LEN)


def _first_output(result: Any) -> torch.Tensor:
    return result[0] if isinstance(result, tuple) else result


def _loss_for_output(output: torch.Tensor) -> torch.Tensor:
    weights = torch.linspace(-0.5, 0.5, output.numel(), dtype=output.dtype, device=output.device).reshape_as(output)
    return (output * weights).sum() / output.numel()


def _local_cp_hidden_states(*, requires_grad: bool) -> torch.Tensor:
    gen = torch.Generator().manual_seed(240604)
    hidden = (torch.rand((_CP_BATCH, _LOCAL_CP_SEQ_LEN, _CP_HIDDEN), generator=gen, dtype=torch.float32) - 0.5) * 0.5
    return hidden.requires_grad_(requires_grad)


def _local_cp_position_embeddings(model: nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    position_ids = torch.arange(_LOCAL_CP_SEQ_LEN, device=hidden_states.device).view(1, -1).expand(_CP_BATCH, -1)
    return model.model.rotary_emb(hidden_states, position_ids)


def _local_cp_causal_attention_mask(hidden_states: torch.Tensor) -> torch.Tensor:
    min_value = torch.finfo(hidden_states.dtype).min
    q_pos = torch.arange(_LOCAL_CP_SEQ_LEN, device=hidden_states.device).unsqueeze(-1)
    k_pos = torch.arange(_LOCAL_CP_SEQ_LEN, device=hidden_states.device).unsqueeze(0)
    mask = torch.zeros((_LOCAL_CP_SEQ_LEN, _LOCAL_CP_SEQ_LEN), dtype=hidden_states.dtype, device=hidden_states.device)
    mask = mask.masked_fill(k_pos > q_pos, min_value)
    return mask.view(1, 1, _LOCAL_CP_SEQ_LEN, _LOCAL_CP_SEQ_LEN)


def _local_cp_query_causal_attention_mask(
    *,
    rank: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    min_value = torch.finfo(dtype).min
    q_pos = torch.arange(
        rank * _LOCAL_CP_SHARD_LEN,
        (rank + 1) * _LOCAL_CP_SHARD_LEN,
        device=device,
    ).unsqueeze(-1)
    k_pos = torch.arange(_LOCAL_CP_SEQ_LEN, device=device).unsqueeze(0)
    mask = torch.zeros((_LOCAL_CP_SHARD_LEN, _LOCAL_CP_SEQ_LEN), dtype=dtype, device=device)
    mask = mask.masked_fill(k_pos > q_pos, min_value)
    return mask.view(1, 1, _LOCAL_CP_SHARD_LEN, _LOCAL_CP_SEQ_LEN)


def _local_cp_loss_for_output(output: torch.Tensor, *, rank: int | None = None) -> torch.Tensor:
    if rank is None:
        weights = torch.linspace(-0.5, 0.5, output.numel(), dtype=output.dtype, device=output.device).reshape_as(output)
    else:
        full_shape = (_CP_BATCH, _LOCAL_CP_SEQ_LEN, _CP_HIDDEN)
        full_weights = torch.linspace(
            -0.5,
            0.5,
            _CP_BATCH * _LOCAL_CP_SEQ_LEN * _CP_HIDDEN,
            dtype=output.dtype,
            device=output.device,
        ).reshape(full_shape)
        start = rank * _LOCAL_CP_SHARD_LEN
        weights = full_weights[:, start : start + output.size(1), :]
    return (output * weights).sum() / (_CP_BATCH * _LOCAL_CP_SEQ_LEN * _CP_HIDDEN)


def _differentiable_gather_sequence(tensor: torch.Tensor, *, group: Any = None) -> torch.Tensor:
    gathered = differentiable_all_gather(tensor, group=group)
    if isinstance(gathered, torch.Tensor):
        return gathered
    return torch.cat(list(gathered), dim=2)


def _slice_local_position_embeddings(
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = position_embeddings
    return cos[..., start:end, :], sin[..., start:end, :]


def _local_output_full_attention_forward(
    model: nn.Module,
    local_hidden: torch.Tensor,
    *,
    rank: int,
    qwen35: Any,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    group: Any = None,
) -> torch.Tensor:
    attention = _single_full_attention_module(model)
    input_shape = local_hidden.shape[:-1]
    hidden_shape = (*input_shape, -1, attention.head_dim)
    query_states, gate = torch.chunk(
        attention.q_proj(local_hidden).view(*input_shape, -1, attention.head_dim * 2),
        2,
        dim=-1,
    )
    gate = gate.reshape(*input_shape, -1)
    query_states = attention.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attention.k_norm(attention.k_proj(local_hidden).view(hidden_shape)).transpose(1, 2)
    value_states = attention.v_proj(local_hidden).view(hidden_shape).transpose(1, 2)

    start = rank * _LOCAL_CP_SHARD_LEN
    end = start + _LOCAL_CP_SHARD_LEN
    cos, sin = _slice_local_position_embeddings(position_embeddings, start=start, end=end)
    query_states, key_states = qwen35.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    key_states = _differentiable_gather_sequence(key_states, group=group)
    value_states = _differentiable_gather_sequence(value_states, group=group)
    if key_states.size(1) != query_states.size(1):
        repeats = query_states.size(1) // key_states.size(1)
        key_states = key_states.repeat_interleave(repeats, dim=1)
        value_states = value_states.repeat_interleave(repeats, dim=1)

    attn_scores = torch.matmul(query_states, key_states.transpose(-2, -1)) * attention.scaling
    if attention_mask is None:
        local_mask = _local_cp_query_causal_attention_mask(
            rank=rank,
            dtype=attn_scores.dtype,
            device=attn_scores.device,
        )
    else:
        local_mask = attention_mask[..., start:end, : key_states.shape[-2]].to(
            dtype=attn_scores.dtype,
            device=attn_scores.device,
        )
    attn_scores = attn_scores + local_mask
    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_weights = F.dropout(attn_weights, p=attention.attention_dropout, training=attention.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    return attention.o_proj(attn_output)


def _reference_attention_result() -> dict[str, Any]:
    model = _tiny_qwen35_full_attention_text_wrapper()
    _seed_module(model)
    attention = _full_attention_module(model)
    params = dict(attention.named_parameters())
    missing = [name for name in _CP_GRAD_NAMES if name not in params]
    if missing:
        raise AssertionError(f"missing expected attention parameters: {missing}")

    hidden = _hidden_states(requires_grad=True)
    pe = _position_embeddings(model, hidden)
    attention_mask = _causal_attention_mask(hidden)
    output = _first_output(
        attention(
            hidden_states=hidden,
            position_embeddings=pe,
            attention_mask=attention_mask,
            past_key_values=None,
        )
    )
    assert tuple(output.shape) == (_CP_BATCH, _CP_SEQ_LEN, _CP_HIDDEN)
    _loss_for_output(output).backward()
    return {
        "output": output.detach(),
        "hidden_grad": hidden.grad.detach(),
        "param_grads": {name: params[name].grad.detach() for name in _CP_GRAD_NAMES},
    }


def _reference_local_output_attention_result() -> dict[str, Any]:
    model = _tiny_qwen35_single_full_attention_text_wrapper()
    _seed_module(model)
    attention = _single_full_attention_module(model)
    params = dict(attention.named_parameters())
    missing = [name for name in _LOCAL_CP_GRAD_NAMES if name not in params]
    if missing:
        raise AssertionError(f"missing expected attention parameters: {missing}")

    hidden = _local_cp_hidden_states(requires_grad=True)
    pe = _local_cp_position_embeddings(model, hidden)
    attention_mask = _local_cp_causal_attention_mask(hidden)
    output = _first_output(
        attention(
            hidden_states=hidden,
            position_embeddings=pe,
            attention_mask=attention_mask,
            past_key_values=None,
        )
    )
    assert tuple(output.shape) == (_CP_BATCH, _LOCAL_CP_SEQ_LEN, _CP_HIDDEN)
    loss = _local_cp_loss_for_output(output)
    loss.backward()
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "hidden_grad": hidden.grad.detach(),
        "param_grads": {name: params[name].grad.detach() for name in _LOCAL_CP_GRAD_NAMES},
    }


def _local_output_attention_worker(rank: int, init_method: str, result_prefix: str) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=_CP_WORLD_SIZE,
            timeout=dt.timedelta(seconds=60),
        )
        model = _tiny_qwen35_single_full_attention_text_wrapper()
        _seed_module(model)
        attention = _single_full_attention_module(model)
        state = create_context_parallel_state(_CP_WORLD_SIZE)
        wrapped = Qwen35LocalOutputContextParallelAttention(attention, state, _LOCAL_CP_FULL_LAYER_IDX)
        hidden = _local_cp_hidden_states(requires_grad=False)
        position_embeddings = _local_cp_position_embeddings(model, hidden)
        attention_mask = _local_cp_causal_attention_mask(hidden)
        start = rank * _LOCAL_CP_SHARD_LEN
        end = start + _LOCAL_CP_SHARD_LEN
        local_hidden = hidden[:, start:end, :].detach().clone().requires_grad_()

        output = _first_output(
            wrapped(
                hidden_states=local_hidden,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=None,
            )
        )
        assert tuple(output.shape) == (_CP_BATCH, _LOCAL_CP_SHARD_LEN, _CP_HIDDEN)
        loss = _local_cp_loss_for_output(output, rank=rank)
        loss.backward()

        params = dict(attention.named_parameters())
        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "hidden_grad": local_hidden.grad.detach(),
                "param_grads": {name: params[name].grad.detach() for name in _LOCAL_CP_GRAD_NAMES},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_local_output_attention_case(tmp_path: Path, *, timeout_seconds: float = 120.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_full_attn_local_output_cp'}"
    result_prefix = str(tmp_path / "qwen35_full_attn_local_output_cp")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=_local_output_attention_worker, args=(rank, init_method, result_prefix))
        for rank in range(_CP_WORLD_SIZE)
    ]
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
            pytest.fail(f"qwen35 full-attention local-output CP case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"qwen35 full-attention local-output CP case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)

    results: list[dict[str, Any]] = []
    for rank in range(_CP_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing qwen35 full-attention local-output CP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def _distributed_attention_worker(rank: int, init_method: str, result_prefix: str) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=_CP_WORLD_SIZE,
            timeout=dt.timedelta(seconds=20),
        )
        model = _tiny_qwen35_full_attention_text_wrapper()
        _seed_module(model)
        original_attention = _full_attention_module(model)
        linear_attn_before = [model.model.layers[i].linear_attn for i in range(_CP_FULL_LAYER_IDX)]
        state = patch_qwen35_full_attention_for_context_parallel(
            model,
            cp_size=_CP_WORLD_SIZE,
            backend="local_ulysses",
        )
        wrapped = _full_attention_module(model)
        assert isinstance(wrapped, Qwen35LocalQueryContextParallelAttention)
        assert wrapped.attention is original_attention
        assert wrapped.layer_idx == _CP_FULL_LAYER_IDX
        assert all(model.model.layers[i].linear_attn is linear_attn_before[i] for i in range(_CP_FULL_LAYER_IDX))
        attention = wrapped.attention

        hidden = _hidden_states(requires_grad=True)
        pe = _position_embeddings(model, hidden)
        attention_mask = _causal_attention_mask(hidden)
        output = _first_output(
            wrapped(
                hidden_states=hidden,
                position_embeddings=pe,
                attention_mask=attention_mask,
                past_key_values=None,
            )
        )
        assert tuple(output.shape) == (_CP_BATCH, _CP_SEQ_LEN, _CP_HIDDEN)
        # Every rank receives the full differentiably gathered output. Scale the
        # replicated loss so the sum of rank-local query-slice gradients matches
        # one single-process reference loss rather than cp_world_size copies.
        _loss_for_output(output).div(_CP_WORLD_SIZE).backward()
        params = dict(attention.named_parameters())
        torch.save(
            {
                "rank": rank,
                "cp_rank": state.cp_rank,
                "enabled": state.enabled,
                "wrapped_type": type(wrapped).__name__,
                "wrapped_layer_idx": wrapped.layer_idx,
                "underlying_attention_preserved": wrapped.attention is original_attention,
                "linear_attention_preserved": all(
                    model.model.layers[i].linear_attn is linear_attn_before[i] for i in range(_CP_FULL_LAYER_IDX)
                ),
                "output": output.detach(),
                "hidden_grad": hidden.grad.detach(),
                "param_grads": {name: params[name].grad.detach() for name in _CP_GRAD_NAMES},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_attention_case(tmp_path: Path, *, timeout_seconds: float = 90.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_full_attn_cp'}"
    result_prefix = str(tmp_path / "qwen35_full_attn_cp")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=_distributed_attention_worker, args=(rank, init_method, result_prefix))
        for rank in range(_CP_WORLD_SIZE)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + timeout_seconds
    try:
        for process in processes:
            remaining = max(0.0, deadline - time.monotonic())
            process.join(remaining)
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
            pytest.fail(f"qwen35 full-attention CP case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"qwen35 full-attention CP case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)

    results: list[dict[str, Any]] = []
    for rank in range(_CP_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing qwen35 full-attention CP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return results


def test_qwen35_full_attention_cp_size_one_does_not_wrap() -> None:
    _qwen35_modules()
    model = _tiny_qwen35_full_attention_text_wrapper()
    original_attention = _full_attention_module(model)

    state = patch_qwen35_full_attention_for_context_parallel(
        model,
        cp_size=1,
        backend="local_ulysses",
    )

    assert state.cp_size == 1
    assert state.enabled is False
    assert _full_attention_module(model) is original_attention


def test_qwen35_full_attention_cp_rejects_unknown_backend() -> None:
    _qwen35_modules()
    model = _tiny_qwen35_full_attention_text_wrapper()

    with pytest.raises(ValueError, match="Unsupported context-parallel backend"):
        patch_qwen35_full_attention_for_context_parallel(model, cp_size=1, backend="ring")


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_qwen35_full_attention_local_output_context_parallel_matches_reference(
    tmp_path: Path,
) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")
    if differentiable_all_gather is None:
        pytest.skip("torch.distributed.nn.functional.all_gather is unavailable")

    reference = _reference_local_output_attention_result()
    results = _run_local_output_attention_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _LOCAL_CP_SHARD_LEN
        end = start + _LOCAL_CP_SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(result["hidden_grad"], reference["hidden_grad"][:, start:end, :], rtol=1e-4, atol=1e-5)

    distributed_loss = sum(result["loss"] for result in results)
    torch.testing.assert_close(distributed_loss, reference["loss"], rtol=1e-5, atol=1e-5)
    for name in _LOCAL_CP_GRAD_NAMES:
        summed = sum(result["param_grads"][name] for result in results)
        torch.testing.assert_close(summed, reference["param_grads"][name], rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_qwen35_full_attention_context_parallel_matches_reference(tmp_path: Path) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")
    if differentiable_all_gather is None:
        pytest.skip("torch.distributed.nn.functional.all_gather is unavailable")

    reference = _reference_attention_result()
    results = _run_distributed_attention_case(tmp_path)
    results = sorted(results, key=lambda item: item["rank"])

    for rank, result in enumerate(results):
        assert result["rank"] == rank
        assert result["cp_rank"] == rank
        assert result["enabled"] is True
        assert result["wrapped_type"] == "Qwen35LocalQueryContextParallelAttention"
        assert result["wrapped_layer_idx"] == _CP_FULL_LAYER_IDX
        assert result["underlying_attention_preserved"] is True
        assert result["linear_attention_preserved"] is True
        torch.testing.assert_close(result["output"], reference["output"], rtol=1e-4, atol=1e-5)

    summed_hidden_grad = sum(result["hidden_grad"] for result in results)
    torch.testing.assert_close(summed_hidden_grad, reference["hidden_grad"], rtol=1e-4, atol=1e-5)

    for name in _CP_GRAD_NAMES:
        summed = sum(result["param_grads"][name] for result in results)
        torch.testing.assert_close(summed, reference["param_grads"][name], rtol=1e-4, atol=1e-5, msg=name)
