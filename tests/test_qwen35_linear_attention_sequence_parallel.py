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

from tests.test_qwen35_linear_attention_sequence_shard import (  # noqa: E402
    _hidden_states,
    _qwen35_modules,
    _seed_module,
    _tiny_qwen35_gated_delta_net,
)
from training.sequence_parallel_primitives import (  # noqa: E402
    exchange_right_label_halo,
    recurrent_state_handoff,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
)


_WORLD_SIZE = 2
_BATCH = 2
_SEQ_LEN = 128
_SHARD_LEN = 64
_HIDDEN = 32
_VOCAB_SIZE = 96
_HANDOFF_TAG = 20101
_PARAM_NAMES = [
    "in_proj_qkv.weight",
    "in_proj_z.weight",
    "in_proj_b.weight",
    "in_proj_a.weight",
    "conv1d.weight",
    "A_log",
    "dt_bias",
    "norm.weight",
    "out_proj.weight",
]


def _token_ids(seq_len: int = _SEQ_LEN) -> torch.Tensor:
    values = torch.arange(_BATCH * seq_len, dtype=torch.long).reshape(_BATCH, seq_len)
    return (values * 17 + 11).remainder(_VOCAB_SIZE)


def _loss_weights(output: torch.Tensor) -> torch.Tensor:
    return torch.linspace(-0.5, 0.5, output.numel(), dtype=output.dtype, device=output.device).reshape_as(output)


def _weighted_output_loss(output: torch.Tensor, *, rank: int | None = None) -> torch.Tensor:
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


def _pack_boundary_state(conv_context: torch.Tensor, recurrent_state: torch.Tensor) -> torch.Tensor:
    return torch.cat([conv_context.reshape(-1), recurrent_state.reshape(-1)], dim=0)


def _unpack_boundary_state(module: torch.nn.Module, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    conv_shape = (_BATCH, module.conv_dim, module.conv_kernel_size - 1)
    recurrent_shape = (_BATCH, module.num_v_heads, module.head_k_dim, module.head_v_dim)
    conv_numel = _numel(conv_shape)
    recurrent_numel = _numel(recurrent_shape)
    if packed.numel() != conv_numel + recurrent_numel:
        raise ValueError(f"packed state has {packed.numel()} elements, expected {conv_numel + recurrent_numel}")
    conv_context = packed[:conv_numel].reshape(conv_shape)
    recurrent_state = packed[conv_numel:].reshape(recurrent_shape)
    return conv_context, recurrent_state


def _packed_boundary_numel(module: torch.nn.Module) -> int:
    return _BATCH * module.conv_dim * (module.conv_kernel_size - 1) + _BATCH * module.num_v_heads * module.head_k_dim * module.head_v_dim


def _numel(shape: tuple[int, ...]) -> int:
    total = 1
    for size in shape:
        total *= int(size)
    return total


def _run_qwen35_linear_segment(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen35: Any,
    conv_context: torch.Tensor | None,
    recurrent_state: torch.Tensor | None,
    need_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    hidden_states = qwen35.apply_mask_to_padding_states(hidden_states, None)
    batch_size, segment_len, _ = hidden_states.shape

    mixed_qkv_input = module.in_proj_qkv(hidden_states).transpose(1, 2)
    z = module.in_proj_z(hidden_states).reshape(batch_size, segment_len, -1, module.head_v_dim)
    b = module.in_proj_b(hidden_states)
    a = module.in_proj_a(hidden_states)

    if conv_context is not None:
        mixed_qkv_for_conv = torch.cat([conv_context, mixed_qkv_input], dim=-1)
    else:
        mixed_qkv_for_conv = mixed_qkv_input
    mixed_qkv_segment = F.silu(module.conv1d(mixed_qkv_for_conv)[:, :, : mixed_qkv_for_conv.shape[-1]])
    next_conv_context = mixed_qkv_for_conv[:, :, -(module.conv_kernel_size - 1) :]
    mixed_qkv_segment = mixed_qkv_segment[:, :, -segment_len:].transpose(1, 2)

    query, key, value = torch.split(
        mixed_qkv_segment,
        [module.key_dim, module.key_dim, module.value_dim],
        dim=-1,
    )
    query = query.reshape(batch_size, segment_len, -1, module.head_k_dim)
    key = key.reshape(batch_size, segment_len, -1, module.head_k_dim)
    value = value.reshape(batch_size, segment_len, -1, module.head_v_dim)

    beta = b.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    if module.num_v_heads // module.num_k_heads > 1:
        query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
        key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)

    core_attn_out, next_recurrent_state = module.chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=recurrent_state,
        output_final_state=need_final_state,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out = core_attn_out.reshape(-1, module.head_v_dim)
    z_flat = z.reshape(-1, module.head_v_dim)
    core_attn_out = module.norm(core_attn_out, z_flat)
    core_attn_out = core_attn_out.reshape(batch_size, segment_len, -1)
    output = module.out_proj(core_attn_out)
    return output, next_conv_context if need_final_state else None, next_recurrent_state


def _reference_result() -> dict[str, Any]:
    _qwen35_modules()
    module = _tiny_qwen35_gated_delta_net()
    _seed_module(module)
    params = dict(module.named_parameters())
    missing = [name for name in _PARAM_NAMES if name not in params]
    if missing:
        raise AssertionError(f"missing expected Qwen3.5 linear parameters: {missing}")
    hidden = _hidden_states(_SEQ_LEN, requires_grad=True)
    output = module(hidden)
    loss = _weighted_output_loss(output)
    loss.backward()
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "hidden_grad": hidden.grad.detach(),
        "param_grads": {name: params[name].grad.detach() for name in _PARAM_NAMES},
    }


def _worker(rank: int, init_method: str, result_prefix: str) -> None:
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
        module = _tiny_qwen35_gated_delta_net()
        _seed_module(module)
        hidden = _hidden_states(_SEQ_LEN, requires_grad=False)
        local_hidden = hidden[:, rank * _SHARD_LEN : (rank + 1) * _SHARD_LEN, :].detach().clone().requires_grad_()

        if rank == 0:
            output, conv_context, recurrent_state = _run_qwen35_linear_segment(
                module,
                local_hidden,
                qwen35=qwen35,
                conv_context=None,
                recurrent_state=None,
                need_final_state=True,
            )
            assert conv_context is not None and recurrent_state is not None
            packed_state = _pack_boundary_state(conv_context, recurrent_state)
            trigger = recurrent_state_handoff(packed_state, src_rank=0, dst_rank=1, tag=_HANDOFF_TAG)
            loss = _weighted_output_loss(output, rank=rank)
            (loss + trigger.sum() * 0.0).backward()
        else:
            placeholder = torch.empty(_packed_boundary_numel(module), dtype=local_hidden.dtype, requires_grad=True)
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=_HANDOFF_TAG)
            conv_context, recurrent_state = _unpack_boundary_state(module, packed_state)
            output, _, _ = _run_qwen35_linear_segment(
                module,
                local_hidden,
                qwen35=qwen35,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
            loss = _weighted_output_loss(output, rank=rank)
            loss.backward()

        params = dict(module.named_parameters())
        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "hidden_grad": local_hidden.grad.detach(),
                "param_grads": {name: params[name].grad.detach() for name in _PARAM_NAMES},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_case(tmp_path: Path, *, timeout_seconds: float = 90.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_linear_sp'}"
    result_prefix = str(tmp_path / "qwen35_linear_sp")
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_worker, args=(rank, init_method, result_prefix)) for rank in range(_WORLD_SIZE)]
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
            pytest.fail(f"Qwen3.5 linear SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 linear SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 linear SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


_DECODER_HANDOFF_TAG = 20201
_STACK_HANDOFF_TAG = 20301
_TEXT_HANDOFF_TAG = 20401
_STACK_LAYERS = 2


def _qwen35_linear_text_config(*, num_hidden_layers: int) -> Any:
    _, qwen35_config = _qwen35_modules()
    return qwen35_config.Qwen3_5TextConfig(
        hidden_size=_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        layer_types=["linear_attention"] * num_hidden_layers,
    )


def _prepare_qwen35_linear_decoder_layer(layer: torch.nn.Module, qwen35: Any) -> torch.nn.Module:
    layer.linear_attn.causal_conv1d_fn = None
    layer.linear_attn.chunk_gated_delta_rule = qwen35.torch_chunk_gated_delta_rule
    layer.linear_attn.recurrent_gated_delta_rule = qwen35.torch_recurrent_gated_delta_rule
    layer.eval()
    return layer


def _tiny_qwen35_linear_decoder_layer() -> torch.nn.Module:
    qwen35, _ = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    layer = qwen35.Qwen3_5DecoderLayer(_qwen35_linear_text_config(num_hidden_layers=1), layer_idx=0).to(dtype=torch.float32)
    return _prepare_qwen35_linear_decoder_layer(layer, qwen35)


def _tiny_qwen35_linear_decoder_stack(*, num_layers: int = _STACK_LAYERS) -> torch.nn.ModuleList:
    qwen35, _ = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = _qwen35_linear_text_config(num_hidden_layers=num_layers)
    layers = torch.nn.ModuleList(
        qwen35.Qwen3_5DecoderLayer(config, layer_idx=layer_idx).to(dtype=torch.float32)
        for layer_idx in range(num_layers)
    )
    for layer in layers:
        _prepare_qwen35_linear_decoder_layer(layer, qwen35)
    return layers


def _tiny_qwen35_linear_text_model(*, num_layers: int = _STACK_LAYERS) -> torch.nn.Module:
    qwen35, _ = _qwen35_modules()
    qwen35.FusedRMSNormGated = None
    config = _qwen35_linear_text_config(num_hidden_layers=num_layers)
    config.vocab_size = _VOCAB_SIZE
    model = qwen35.Qwen3_5TextModel(config).to(dtype=torch.float32)
    for layer in model.layers:
        _prepare_qwen35_linear_decoder_layer(layer, qwen35)
    model.eval()
    return model


def _run_qwen35_decoder_layer_segment(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen35: Any,
    conv_context: torch.Tensor | None,
    recurrent_state: torch.Tensor | None,
    need_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    residual = hidden_states
    normed = layer.input_layernorm(hidden_states)
    attn_out, next_conv_context, next_recurrent_state = _run_qwen35_linear_segment(
        layer.linear_attn,
        normed,
        qwen35=qwen35,
        conv_context=conv_context,
        recurrent_state=recurrent_state,
        need_final_state=need_final_state,
    )
    hidden_states = residual + attn_out
    residual = hidden_states
    hidden_states = layer.post_attention_layernorm(hidden_states)
    hidden_states = layer.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states, next_conv_context, next_recurrent_state


def _decoder_reference_result() -> dict[str, Any]:
    _qwen35_modules()
    layer = _tiny_qwen35_linear_decoder_layer()
    _seed_module(layer)
    hidden = _hidden_states(_SEQ_LEN, requires_grad=True)
    output = layer(hidden, position_embeddings=None, attention_mask=None)
    loss = _weighted_output_loss(output)
    loss.backward()
    params = dict(layer.named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "hidden_grad": hidden.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def _stack_boundary_numel(layers: torch.nn.ModuleList) -> int:
    return sum(_packed_boundary_numel(layer.linear_attn) for layer in layers)


def _pack_stack_boundary_state(boundary_states: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    return torch.cat([_pack_boundary_state(conv_context, recurrent_state) for conv_context, recurrent_state in boundary_states], dim=0)


def _unpack_stack_boundary_state(layers: torch.nn.ModuleList, packed: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    expected = _stack_boundary_numel(layers)
    if packed.numel() != expected:
        raise ValueError(f"packed stack state has {packed.numel()} elements, expected {expected}")
    states: list[tuple[torch.Tensor, torch.Tensor]] = []
    offset = 0
    for layer in layers:
        state_numel = _packed_boundary_numel(layer.linear_attn)
        states.append(_unpack_boundary_state(layer.linear_attn, packed[offset : offset + state_numel]))
        offset += state_numel
    return states


def _stack_reference_result() -> dict[str, Any]:
    _qwen35_modules()
    layers = _tiny_qwen35_linear_decoder_stack()
    embedding = torch.nn.Embedding(_VOCAB_SIZE, _HIDDEN, dtype=torch.float32)
    lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
    _seed_module(torch.nn.ModuleDict({"embedding": embedding, "layers": layers, "lm_head": lm_head}))
    token_ids = _token_ids()
    hidden = embedding(token_ids)
    hidden.retain_grad()
    output = hidden
    for layer in layers:
        output = layer(output, position_embeddings=None, attention_mask=None)
    loss = F.cross_entropy(
        lm_head(output[:, :-1, :]).reshape(-1, _VOCAB_SIZE),
        token_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    loss.backward()
    params = dict(torch.nn.ModuleDict({"embedding": embedding, "layers": layers, "lm_head": lm_head}).named_parameters())
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "hidden_grad": hidden.grad.detach(),
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def _run_qwen35_decoder_stack_rank0(
    layers: torch.nn.ModuleList,
    local_hidden: torch.Tensor,
    *,
    qwen35: Any,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    boundary_states = []
    hidden = local_hidden
    for layer in layers:
        hidden, conv_context, recurrent_state = _run_qwen35_decoder_layer_segment(
            layer,
            hidden,
            qwen35=qwen35,
            conv_context=None,
            recurrent_state=None,
            need_final_state=True,
        )
        assert conv_context is not None and recurrent_state is not None
        boundary_states.append((conv_context, recurrent_state))
    return hidden, boundary_states


def _run_qwen35_decoder_stack_rank1(
    layers: torch.nn.ModuleList,
    local_hidden: torch.Tensor,
    *,
    qwen35: Any,
    boundary_states: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    if len(boundary_states) != len(layers):
        raise ValueError(f"got {len(boundary_states)} boundary states for {len(layers)} layers")
    hidden = local_hidden
    for layer, (conv_context, recurrent_state) in zip(layers, boundary_states, strict=True):
        hidden, _, _ = _run_qwen35_decoder_layer_segment(
            layer,
            hidden,
            qwen35=qwen35,
            conv_context=conv_context,
            recurrent_state=recurrent_state,
            need_final_state=False,
        )
    return hidden


def _stack_worker(rank: int, init_method: str, result_prefix: str) -> None:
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
        layers = _tiny_qwen35_linear_decoder_stack()
        embedding = torch.nn.Embedding(_VOCAB_SIZE, _HIDDEN, dtype=torch.float32)
        lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"embedding": embedding, "layers": layers, "lm_head": lm_head})
        _seed_module(model_parts)
        token_ids = _token_ids()
        shard = sequence_shard_for_rank(_SEQ_LEN, _WORLD_SIZE, rank)
        local_token_ids = token_ids[:, shard.start : shard.end].contiguous()
        local_hidden = embedding(local_token_ids)
        local_hidden.retain_grad()
        right_label_halo = exchange_right_label_halo(local_token_ids, rank=rank, world_size=_WORLD_SIZE, tag=_STACK_HANDOFF_TAG + 1)

        if rank == 0:
            output, boundary_states = _run_qwen35_decoder_stack_rank0(layers, local_hidden, qwen35=qwen35)
            packed_state = _pack_stack_boundary_state(boundary_states)
            trigger = recurrent_state_handoff(packed_state, src_rank=0, dst_rank=1, tag=_STACK_HANDOFF_TAG)
            loss = sequence_sharded_shifted_lm_loss(
                output,
                local_token_ids,
                lm_head.weight,
                shard=shard,
                right_label_halo=right_label_halo,
                chunk_tokens=17,
            )
            (loss + trigger.sum() * 0.0).backward()
        else:
            placeholder = torch.empty(_stack_boundary_numel(layers), dtype=local_hidden.dtype, requires_grad=True)
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=_STACK_HANDOFF_TAG)
            boundary_states = _unpack_stack_boundary_state(layers, packed_state)
            output = _run_qwen35_decoder_stack_rank1(layers, local_hidden, qwen35=qwen35, boundary_states=boundary_states)
            loss = sequence_sharded_shifted_lm_loss(
                output,
                local_token_ids,
                lm_head.weight,
                shard=shard,
                right_label_halo=right_label_halo,
                chunk_tokens=17,
            )
            loss.backward()

        params = dict(model_parts.named_parameters())
        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "hidden_grad": local_hidden.grad.detach(),
                "param_grads": {name: param.grad.detach() for name, param in params.items()},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_stack_case(tmp_path: Path, *, timeout_seconds: float = 180.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_stack_sp'}"
    result_prefix = str(tmp_path / "qwen35_stack_sp")
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_stack_worker, args=(rank, init_method, result_prefix)) for rank in range(_WORLD_SIZE)]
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
            pytest.fail(f"Qwen3.5 decoder stack SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 decoder stack SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 decoder stack SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def _decoder_worker(rank: int, init_method: str, result_prefix: str) -> None:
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
        layer = _tiny_qwen35_linear_decoder_layer()
        _seed_module(layer)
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
            packed_state = _pack_boundary_state(conv_context, recurrent_state)
            trigger = recurrent_state_handoff(packed_state, src_rank=0, dst_rank=1, tag=_DECODER_HANDOFF_TAG)
            loss = _weighted_output_loss(output, rank=rank)
            (loss + trigger.sum() * 0.0).backward()
        else:
            placeholder = torch.empty(_packed_boundary_numel(layer.linear_attn), dtype=local_hidden.dtype, requires_grad=True)
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=_DECODER_HANDOFF_TAG)
            conv_context, recurrent_state = _unpack_boundary_state(layer.linear_attn, packed_state)
            output, _, _ = _run_qwen35_decoder_layer_segment(
                layer,
                local_hidden,
                qwen35=qwen35,
                conv_context=conv_context,
                recurrent_state=recurrent_state,
                need_final_state=False,
            )
            loss = _weighted_output_loss(output, rank=rank)
            loss.backward()

        params = dict(layer.named_parameters())
        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "hidden_grad": local_hidden.grad.detach(),
                "param_grads": {name: param.grad.detach() for name, param in params.items()},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_decoder_case(tmp_path: Path, *, timeout_seconds: float = 90.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_decoder_sp'}"
    result_prefix = str(tmp_path / "qwen35_decoder_sp")
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_decoder_worker, args=(rank, init_method, result_prefix)) for rank in range(_WORLD_SIZE)]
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
            pytest.fail(f"Qwen3.5 decoder SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 decoder SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 decoder SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])



def _text_model_reference_result() -> dict[str, Any]:
    model = _tiny_qwen35_linear_text_model()
    lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    _seed_module(model_parts)
    token_ids = _token_ids()
    output = model(input_ids=token_ids, attention_mask=None, use_cache=False).last_hidden_state
    loss = F.cross_entropy(
        lm_head(output[:, :-1, :]).reshape(-1, _VOCAB_SIZE),
        token_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    loss.backward()
    params = dict(model_parts.named_parameters())
    embed_grad = model.embed_tokens.weight.grad.detach()
    return {
        "output": output.detach(),
        "loss": loss.detach(),
        "embedding_grad": embed_grad,
        "param_grads": {name: param.grad.detach() for name, param in params.items()},
    }


def _text_worker(rank: int, init_method: str, result_prefix: str) -> None:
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
        model = _tiny_qwen35_linear_text_model()
        lm_head = torch.nn.Linear(_HIDDEN, _VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
        _seed_module(model_parts)
        token_ids = _token_ids()
        shard = sequence_shard_for_rank(_SEQ_LEN, _WORLD_SIZE, rank)
        local_token_ids = token_ids[:, shard.start : shard.end].contiguous()
        local_hidden = model.embed_tokens(local_token_ids)
        right_label_halo = exchange_right_label_halo(local_token_ids, rank=rank, world_size=_WORLD_SIZE, tag=_TEXT_HANDOFF_TAG + 1)

        if rank == 0:
            output, boundary_states = _run_qwen35_decoder_stack_rank0(model.layers, local_hidden, qwen35=qwen35)
            packed_state = _pack_stack_boundary_state(boundary_states)
            trigger = recurrent_state_handoff(packed_state, src_rank=0, dst_rank=1, tag=_TEXT_HANDOFF_TAG)
            output = model.norm(output)
            loss = sequence_sharded_shifted_lm_loss(
                output,
                local_token_ids,
                lm_head.weight,
                shard=shard,
                right_label_halo=right_label_halo,
                chunk_tokens=17,
            )
            (loss + trigger.sum() * 0.0).backward()
        else:
            placeholder = torch.empty(_stack_boundary_numel(model.layers), dtype=local_hidden.dtype, requires_grad=True)
            packed_state = recurrent_state_handoff(placeholder, src_rank=0, dst_rank=1, tag=_TEXT_HANDOFF_TAG)
            boundary_states = _unpack_stack_boundary_state(model.layers, packed_state)
            output = _run_qwen35_decoder_stack_rank1(
                model.layers,
                local_hidden,
                qwen35=qwen35,
                boundary_states=boundary_states,
            )
            output = model.norm(output)
            loss = sequence_sharded_shifted_lm_loss(
                output,
                local_token_ids,
                lm_head.weight,
                shard=shard,
                right_label_halo=right_label_halo,
                chunk_tokens=17,
            )
            loss.backward()

        params = dict(model_parts.named_parameters())
        torch.save(
            {
                "rank": rank,
                "output": output.detach(),
                "loss": loss.detach(),
                "param_grads": {name: param.grad.detach() for name, param in params.items()},
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _run_distributed_text_case(tmp_path: Path, *, timeout_seconds: float = 180.0) -> list[dict[str, Any]]:
    init_method = f"file://{tmp_path / 'rdzv_qwen35_text_sp'}"
    result_prefix = str(tmp_path / "qwen35_text_sp")
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_text_worker, args=(rank, init_method, result_prefix)) for rank in range(_WORLD_SIZE)]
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
            pytest.fail(f"Qwen3.5 text SP distributed case timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            pytest.fail(f"Qwen3.5 text SP distributed case failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    results = []
    for rank in range(_WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            pytest.fail(f"missing Qwen3.5 text SP worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_linear_text_stack_sequence_parallel_matches_full_reference(
    tmp_path: Path,
) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _text_model_reference_result()
    results = _run_distributed_text_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["loss"], reference["loss"], rtol=1e-5, atol=1e-5)

    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference_grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_linear_decoder_stack_sequence_parallel_matches_full_reference(
    tmp_path: Path,
) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _stack_reference_result()
    results = _run_distributed_stack_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["hidden_grad"], reference["hidden_grad"][:, start:end, :], rtol=1e-4, atol=1e-5)

    for result in results:
        torch.testing.assert_close(result["loss"], reference["loss"], rtol=1e-5, atol=1e-5)
    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference_grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_linear_decoder_layer_sequence_parallel_matches_full_reference(
    tmp_path: Path,
) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _decoder_reference_result()
    results = _run_distributed_decoder_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["hidden_grad"], reference["hidden_grad"][:, start:end, :], rtol=1e-4, atol=1e-5)

    distributed_loss = results[0]["loss"] + results[1]["loss"]
    torch.testing.assert_close(distributed_loss, reference["loss"], rtol=1e-5, atol=1e-5)
    for name, reference_grad in reference["param_grads"].items():
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference_grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_two_rank_gloo_real_qwen35_linear_attention_sequence_parallel_matches_full_reference(tmp_path: Path) -> None:
    _qwen35_modules()
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend is unavailable")

    reference = _reference_result()
    results = _run_distributed_case(tmp_path)
    for rank, result in enumerate(results):
        assert result["rank"] == rank
        start = rank * _SHARD_LEN
        end = start + _SHARD_LEN
        torch.testing.assert_close(result["output"], reference["output"][:, start:end, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["hidden_grad"], reference["hidden_grad"][:, start:end, :], rtol=1e-4, atol=1e-5)

    distributed_loss = results[0]["loss"] + results[1]["loss"]
    torch.testing.assert_close(distributed_loss, reference["loss"], rtol=1e-5, atol=1e-5)
    for name in _PARAM_NAMES:
        summed = results[0]["param_grads"][name] + results[1]["param_grads"][name]
        torch.testing.assert_close(summed, reference["param_grads"][name], rtol=1e-4, atol=1e-5, msg=name)
