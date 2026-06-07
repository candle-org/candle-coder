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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_qwen35_linear_attention_sequence_shard import (  # noqa: E402
    _force_qwen35_cpu_reference_linear_attention,
    _hidden_states,
    _qwen35_modules,
    _seed_module,
)
from tests.test_qwen35_linear_attention_sequence_parallel import (  # noqa: E402
    _run_qwen35_linear_segment,
)
from training.sequence_parallel_primitives import recurrent_state_handoff  # noqa: E402


_WORLD_SIZE = 2
_BATCH = 2
_SEQ_LEN = 128
_SHARD_LEN = 64
_HIDDEN = 32
_HANDOFF_TAG = 20203
_DECODER_PARAM_NAMES = [
    "input_layernorm.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "linear_attn.out_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]


class _TinyQwen35SingleLinearLayerWrapper(nn.Module):
    def __init__(self, text_model: nn.Module) -> None:
        super().__init__()
        self.model = text_model


def _tiny_qwen35_single_linear_layer_text_wrapper() -> nn.Module:
    qwen35, qwen35_config = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = qwen35_config.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=_HIDDEN,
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
        layer_types=["linear_attention"],
    )
    text_model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    _force_qwen35_cpu_reference_linear_attention(text_model.layers[0].linear_attn, qwen35)
    text_model.eval()
    return _TinyQwen35SingleLinearLayerWrapper(text_model)


def _decoder_layer(model: nn.Module) -> nn.Module:
    return model.model.layers[0]


def _position_embeddings(model: nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    position_ids = torch.arange(_SEQ_LEN, device=hidden_states.device).view(1, -1).expand(_BATCH, -1)
    return model.model.rotary_emb(hidden_states, position_ids)


def _loss_weights(output: torch.Tensor) -> torch.Tensor:
    return torch.linspace(-0.5, 0.5, output.numel(), dtype=output.dtype, device=output.device).reshape_as(output)


def _numel(shape: tuple[int, ...]) -> int:
    total = 1
    for size in shape:
        total *= int(size)
    return total


def _weighted_decoder_loss(output: torch.Tensor, *, rank: int | None = None) -> torch.Tensor:
    if rank is None:
        weights = _loss_weights(output)
    else:
        full_shape = (output.size(0), _SEQ_LEN, output.size(-1))
        full_weights = torch.linspace(
            -0.5,
            0.5,
            _numel(full_shape),
            dtype=output.dtype,
            device=output.device,
        ).reshape(full_shape)
        start = rank * _SHARD_LEN
        weights = full_weights[:, start : start + output.size(1), :]
    return (output * weights).sum() / _numel((output.size(0), _SEQ_LEN, output.size(-1)))


def _pack_decoder_boundary_state(conv_context: torch.Tensor, recurrent_state: torch.Tensor) -> torch.Tensor:
    return torch.cat([conv_context.reshape(-1), recurrent_state.reshape(-1)], dim=0)


def _unpack_decoder_boundary_state(module: nn.Module, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    linear_attn = module.linear_attn
    conv_shape = (_BATCH, linear_attn.conv_dim, linear_attn.conv_kernel_size - 1)
    recurrent_shape = (_BATCH, linear_attn.num_v_heads, linear_attn.head_k_dim, linear_attn.head_v_dim)
    conv_numel = _numel(conv_shape)
    recurrent_numel = _numel(recurrent_shape)
    if packed.numel() != conv_numel + recurrent_numel:
        raise ValueError(f"packed state has {packed.numel()} elements, expected {conv_numel + recurrent_numel}")
    conv_context = packed[:conv_numel].reshape(conv_shape)
    recurrent_state = packed[conv_numel:].reshape(recurrent_shape)
    return conv_context, recurrent_state


def _packed_decoder_boundary_numel(module: nn.Module) -> int:
    linear_attn = module.linear_attn
    return (
        _BATCH * linear_attn.conv_dim * (linear_attn.conv_kernel_size - 1)
        + _BATCH * linear_attn.num_v_heads * linear_attn.head_k_dim * linear_attn.head_v_dim
    )


def _run_qwen35_decoder_layer_segment(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen35: Any,
    conv_context: torch.Tensor | None,
    recurrent_state: torch.Tensor | None,
    need_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run the local-token parts of a real Qwen3.5 decoder layer on one sequence shard."""

    residual = hidden_states
    normed = layer.input_layernorm(hidden_states)
    attn_output, next_conv_context, next_recurrent_state = _run_qwen35_linear_segment(
        layer.linear_attn,
        normed,
        qwen35=qwen35,
        conv_context=conv_context,
        recurrent_state=recurrent_state,
        need_final_state=need_final_state,
    )
    hidden_states = residual + attn_output

    residual = hidden_states
    hidden_states = layer.post_attention_layernorm(hidden_states)
    hidden_states = layer.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states, next_conv_context, next_recurrent_state


def _reference_decoder_result() -> dict[str, Any]:
    _qwen35_modules()
    model = _tiny_qwen35_single_linear_layer_text_wrapper()
    _seed_module(model)
    layer = _decoder_layer(model)
    params = dict(layer.named_parameters())
    missing = [name for name in _DECODER_PARAM_NAMES if name not in params]
    if missing:
        raise AssertionError(f"missing expected Qwen3.5 decoder parameters: {missing}")

    hidden = _hidden_states(_SEQ_LEN, requires_grad=True)
    output = layer(
        hidden_states=hidden,
        position_embeddings=_position_embeddings(model, hidden),
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
    )
    assert tuple(output.shape) == (_BATCH, _SEQ_LEN, _HIDDEN)
    loss = _weighted_decoder_loss(output)
    loss.backward()
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "hidden_grad": hidden.grad.detach(),
        "param_grads": {name: params[name].grad.detach() for name in _DECODER_PARAM_NAMES},
    }


def _distributed_decoder_worker(rank: int, init_method: str, result_prefix: str) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=_WORLD_SIZE,
            timeout=dt.timedelta(seconds=20),
        )
        qwen35, _ = _qwen35_modules()
        model = _tiny_qwen35_single_linear_layer_text_wrapper()
        _seed_module(model)
        layer = _decoder_layer(model)
        assert layer.layer_type == "linear_attention"
        assert hasattr(layer, "linear_attn")
        assert not hasattr(layer, "self_attn")

        hidden = _hidden_states(_SEQ_LEN, requires_grad=False)
        local_hidden = hidden[:, rank * _SHARD_LEN : (rank + 1) * _SHARD_LEN, :].detach().clone().requires_grad_()

        if rank == 0:
            output, conv_context, recurrent_state = _run_qwen35_decoder_layer_segment(
                layer,
                local_hidden,
                qwen35=qwen35,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            assert conv_context is not None and recurrent_state is not None
            packed_state = _pack_decoder_boundary_state(conv_context, recurrent_state)
            trigger = recurrent_state_handoff(packed_state, src_rank=0, dst_rank=1, tag=_HANDOFF_TAG)
            loss = _weighted_decoder_loss(output, rank=rank)
            (loss + trigger.sum() * 0.0).backward()
        else:
            placeholder = torch.empty(_packed_decoder_boundary_numel(layer), dtype=local_hidden.dtype, requires_grad=True)
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=_HANDOFF_TAG)
            conv_context, recurrent_state = _unpack_decoder_boundary_state(layer, packed_state)
            output, _, _ = _run_qwen35_decoder_layer_segment(
                layer,
                local_hidden,
                qwen35=qwen35,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
            loss = _weighted_decoder_loss(output, rank=rank)
            loss.backward()

        params = dict(layer.named_parameters())
        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "hidden_grad": local_hidden.grad.detach(),
                "param_grads": {name: params[name].grad.detach() for name in _DECODER_PARAM_NAMES},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_decoder_case(tmp_path: Path, *, timeout_seconds: float = 90.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_decoder_layer_sp'}"
    result_prefix = str(tmp_path / "qwen35_decoder_layer_sp")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=_distributed_decoder_worker, args=(rank, init_method, result_prefix))
        for rank in range(_WORLD_SIZE)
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
            pytest.fail(f"Qwen3.5 decoder layer SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 decoder layer SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)

    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 decoder layer SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_decoder_layer_sequence_parallel_matches_full_reference(tmp_path: Path) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _reference_decoder_result()
    results = _run_distributed_decoder_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(result["hidden_grad"], reference["hidden_grad"][:, start:end, :], rtol=1e-4, atol=1e-5)

    distributed_loss = results[0]["loss"] + results[1]["loss"]
    torch.testing.assert_close(distributed_loss, reference["loss"], rtol=2e-5, atol=2e-5)
    for name in _DECODER_PARAM_NAMES:
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference["param_grads"][name], rtol=1e-4, atol=1e-5, msg=name)
