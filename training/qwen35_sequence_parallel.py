from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from training.long_context_qwen35 import ContextParallelState, Qwen35LocalOutputContextParallelAttention
from training.sequence_parallel_schedule import SequenceParallelBackwardStage, run_sequence_sharded_staged_backward

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_mask_to_padding_states as _hf_apply_mask_to_padding_states,
        apply_rotary_pos_emb as _hf_apply_rotary_pos_emb,
    )
except Exception:  # pragma: no cover - optional in unsupported envs
    _hf_apply_mask_to_padding_states = None  # type: ignore[assignment]
    _hf_apply_rotary_pos_emb = None  # type: ignore[assignment]


BoundaryState = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Qwen35StackChainHandoff:
    """Rank-local result of a Qwen3.5 stack boundary chain handoff.

    ``packed_boundary_state`` is the validated flat local boundary sent by this
    rank. ``received_boundary_states`` contains the previous rank's unpacked stack
    boundary states on ranks that have a previous rank. ``backward_handoff`` is the
    Qwen layer-plan projection: send triggers become zero-gradient roots and
    receive placeholders become auxiliary inputs during staged backward.
    """

    packed_boundary_state: torch.Tensor
    received_boundary_states: list[BoundaryState] | None
    backward_handoff: Qwen35BackwardHandoff


@dataclass(frozen=True)
class Qwen35CausalStackExecutorResult:
    """Rank-local result of an edge-ordered causal Qwen3.5 stack run.

    Unlike :class:`Qwen35StackChainHandoff`, this result is produced by an
    executor that receives the previous rank's boundary before computing a
    nonzero rank's local shard.  ``backward_handoff`` contains a dependency over
    the full ordered edge chain plus the local receive placeholder, so staged
    backward can enter every collective edge in reverse order.
    """

    local_hidden: torch.Tensor
    boundary_states: list[BoundaryState] | None
    packed_boundary_state: torch.Tensor | None
    received_boundary_states: list[BoundaryState] | None
    received_packed_boundary_state: torch.Tensor | None
    backward_handoff: Qwen35BackwardHandoff


def _numel(shape: tuple[int, ...]) -> int:
    total = 1
    for size in shape:
        total *= int(size)
    return total


def _apply_mask_to_padding_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None, qwen35: Any | None) -> torch.Tensor:
    helper = getattr(qwen35, "apply_mask_to_padding_states", None) if qwen35 is not None else None
    if helper is None:
        helper = _hf_apply_mask_to_padding_states
    if helper is None:
        if attention_mask is not None:
            raise RuntimeError("Qwen3.5 apply_mask_to_padding_states is unavailable")
        return hidden_states
    return helper(hidden_states, attention_mask)


def _apply_rotary_pos_emb(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    qwen35: Any | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    helper = getattr(qwen35, "apply_rotary_pos_emb", None) if qwen35 is not None else None
    if helper is None:
        helper = _hf_apply_rotary_pos_emb
    if helper is None:
        raise RuntimeError("Qwen3.5 apply_rotary_pos_emb is unavailable")
    cos, sin = position_embeddings
    return helper(query_states, key_states, cos, sin)


def qwen35_linear_boundary_numel(module: torch.nn.Module, *, batch_size: int) -> int:
    """Return the flattened conv-plus-recurrent boundary-state size for a Qwen3.5 linear-attention module."""

    return (
        int(batch_size) * module.conv_dim * (module.conv_kernel_size - 1)
        + int(batch_size) * module.num_v_heads * module.head_k_dim * module.head_v_dim
    )


def pack_qwen35_linear_boundary_state(conv_context: torch.Tensor, recurrent_state: torch.Tensor) -> torch.Tensor:
    """Flatten and concatenate the Qwen3.5 linear-attention conv and recurrent boundary states."""

    return torch.cat([conv_context.reshape(-1), recurrent_state.reshape(-1)], dim=0)


def unpack_qwen35_linear_boundary_state(
    module: torch.nn.Module,
    packed: torch.Tensor,
    *,
    batch_size: int,
) -> BoundaryState:
    """Unpack a flattened Qwen3.5 linear-attention boundary state."""

    conv_shape = (int(batch_size), module.conv_dim, module.conv_kernel_size - 1)
    recurrent_shape = (int(batch_size), module.num_v_heads, module.head_k_dim, module.head_v_dim)
    conv_numel = _numel(conv_shape)
    recurrent_numel = _numel(recurrent_shape)
    expected = conv_numel + recurrent_numel
    if packed.numel() != expected:
        raise ValueError(f"packed state has {packed.numel()} elements, expected {expected}")
    conv_context = packed[:conv_numel].reshape(conv_shape)
    recurrent_state = packed[conv_numel:].reshape(recurrent_shape)
    return conv_context, recurrent_state


def qwen35_stack_boundary_numel(layers: torch.nn.ModuleList | list[torch.nn.Module], *, batch_size: int) -> int:
    """Return the flattened boundary-state size for all linear-attention layers in a local Qwen3.5 stack."""

    return sum(qwen35_linear_boundary_numel(layer.linear_attn, batch_size=batch_size) for layer in layers)


def pack_qwen35_stack_boundary_state(boundary_states: list[BoundaryState]) -> torch.Tensor:
    """Flatten and concatenate per-layer Qwen3.5 linear-attention boundary states."""

    return torch.cat(
        [pack_qwen35_linear_boundary_state(conv_context, recurrent_state) for conv_context, recurrent_state in boundary_states],
        dim=0,
    )


def unpack_qwen35_stack_boundary_state(
    layers: torch.nn.ModuleList | list[torch.nn.Module],
    packed: torch.Tensor,
    *,
    batch_size: int,
) -> list[BoundaryState]:
    """Unpack a flattened stack boundary state into one conv/recurrent pair per linear-attention layer."""

    expected = qwen35_stack_boundary_numel(layers, batch_size=batch_size)
    if packed.numel() != expected:
        raise ValueError(f"packed stack state has {packed.numel()} elements, expected {expected}")
    states: list[BoundaryState] = []
    offset = 0
    for layer in layers:
        state_numel = qwen35_linear_boundary_numel(layer.linear_attn, batch_size=batch_size)
        states.append(
            unpack_qwen35_linear_boundary_state(
                layer.linear_attn,
                packed[offset : offset + state_numel],
                batch_size=batch_size,
            )
        )
        offset += state_numel
    return states


def run_qwen35_linear_attention_segment(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen35: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    conv_context: torch.Tensor | None,
    recurrent_state: torch.Tensor | None,
    need_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run one local sequence shard through a Qwen3.5 linear-attention module.

    The caller owns communication of the returned boundary state.  Pass the previous
    shard's ``conv_context`` and ``recurrent_state`` on non-first ranks; pass ``None``
    for both on the first shard.
    """

    hidden_states = _apply_mask_to_padding_states(hidden_states, attention_mask, qwen35)
    batch_size, segment_len, _ = hidden_states.shape

    mixed_qkv_input = module.in_proj_qkv(hidden_states).transpose(1, 2)
    z = module.in_proj_z(hidden_states).reshape(batch_size, segment_len, -1, module.head_v_dim)
    b = module.in_proj_b(hidden_states)
    a = module.in_proj_a(hidden_states)

    if conv_context is not None:
        mixed_qkv_for_conv = torch.cat([conv_context, mixed_qkv_input], dim=-1)
    else:
        mixed_qkv_for_conv = mixed_qkv_input
    if getattr(module, "causal_conv1d_fn", None) is not None:
        mixed_qkv_segment = module.causal_conv1d_fn(
            x=mixed_qkv_for_conv,
            weight=module.conv1d.weight.squeeze(1),
            bias=module.conv1d.bias,
            activation=module.activation,
            seq_idx=None,
        )
    else:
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


def run_qwen35_decoder_layer_segment(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qwen35: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    conv_context: torch.Tensor | None,
    recurrent_state: torch.Tensor | None,
    need_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run one local sequence shard through a Qwen3.5 linear-attention decoder layer."""

    residual = hidden_states
    normed = layer.input_layernorm(hidden_states)
    attn_out, next_conv_context, next_recurrent_state = run_qwen35_linear_attention_segment(
        layer.linear_attn,
        normed,
        qwen35=qwen35,
        attention_mask=attention_mask,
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


def run_qwen35_decoder_stack_first_shard(
    layers: torch.nn.ModuleList | list[torch.nn.Module],
    local_hidden: torch.Tensor,
    *,
    qwen35: Any | None = None,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[BoundaryState]]:
    """Run a first sequence shard through a stack of Qwen3.5 linear-attention decoder layers."""

    boundary_states: list[BoundaryState] = []
    hidden = local_hidden
    for layer in layers:
        hidden, conv_context, recurrent_state = run_qwen35_decoder_layer_segment(
            layer,
            hidden,
            qwen35=qwen35,
            attention_mask=attention_mask,
            conv_context=None,
            recurrent_state=None,
            need_final_state=True,
        )
        assert conv_context is not None and recurrent_state is not None
        boundary_states.append((conv_context, recurrent_state))
    return hidden, boundary_states


def run_qwen35_decoder_stack_next_shard(
    layers: torch.nn.ModuleList | list[torch.nn.Module],
    local_hidden: torch.Tensor,
    *,
    qwen35: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    boundary_states: list[BoundaryState],
) -> torch.Tensor:
    """Run a non-first sequence shard through a stack using received per-layer boundary states."""

    if len(boundary_states) != len(layers):
        raise ValueError(f"got {len(boundary_states)} boundary states for {len(layers)} layers")
    hidden = local_hidden
    for layer, (conv_context, recurrent_state) in zip(layers, boundary_states, strict=True):
        hidden, _, _ = run_qwen35_decoder_layer_segment(
            layer,
            hidden,
            qwen35=qwen35,
            attention_mask=attention_mask,
            conv_context=conv_context,
            recurrent_state=recurrent_state,
            need_final_state=False,
        )
    return hidden


def run_qwen35_decoder_stack_causal_shard(
    layers: torch.nn.ModuleList | list[torch.nn.Module],
    local_hidden: torch.Tensor,
    *,
    qwen35: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    initial_boundary_states: list[BoundaryState] | None,
    need_final_state: bool,
) -> tuple[torch.Tensor, list[BoundaryState] | None]:
    """Run one local sequence shard, optionally carrying incoming stack state forward."""

    layer_list = list(layers)
    if not layer_list:
        raise ValueError("at least one Qwen3.5 linear-attention layer is required for causal stack execution")
    if local_hidden.dim() != 3:
        raise ValueError(f"local_hidden must have shape [batch, local_seq, hidden], got {tuple(local_hidden.shape)}")
    if initial_boundary_states is not None and len(initial_boundary_states) != len(layer_list):
        raise ValueError(f"got {len(initial_boundary_states)} initial boundary states for {len(layer_list)} layers")

    boundary_states: list[BoundaryState] = []
    hidden = local_hidden
    if initial_boundary_states is None:
        boundary_iter: Sequence[BoundaryState | None] = (None,) * len(layer_list)
    else:
        boundary_iter = tuple(initial_boundary_states)
    for layer, boundary_state in zip(layer_list, boundary_iter, strict=True):
        if boundary_state is None:
            conv_context = None
            recurrent_state = None
        else:
            conv_context, recurrent_state = boundary_state
        hidden, next_conv_context, next_recurrent_state = run_qwen35_decoder_layer_segment(
            layer,
            hidden,
            qwen35=qwen35,
            attention_mask=attention_mask,
            conv_context=conv_context,
            recurrent_state=recurrent_state,
            need_final_state=need_final_state,
        )
        if need_final_state:
            assert next_conv_context is not None and next_recurrent_state is not None
            boundary_states.append((next_conv_context, next_recurrent_state))
    return hidden, boundary_states if need_final_state else None


def run_qwen35_decoder_stack_causal_chain(
    layers: torch.nn.ModuleList | list[torch.nn.Module],
    local_hidden: torch.Tensor,
    *,
    qwen35: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    batch_size: int | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
    handoff_id: int,
) -> Qwen35CausalStackExecutorResult:
    """Run a linear-attention Qwen3.5 stack over an edge-ordered N-rank causal chain.

    Rank 0 computes from empty recurrent state, sends its final stack boundary to
    rank 1, rank 1 consumes that boundary before computing and sending to rank 2,
    and so on.  This is a correctness-oriented causal executor; it does not claim
    FSDP2, Trainer, or 128k long-context readiness.
    """

    layer_list = list(layers)
    if not layer_list:
        raise ValueError("at least one Qwen3.5 linear-attention layer is required for causal stack execution")
    if local_hidden.dim() != 3:
        raise ValueError(f"local_hidden must have shape [batch, local_seq, hidden], got {tuple(local_hidden.shape)}")
    resolved_batch = int(local_hidden.size(0)) if batch_size is None else int(batch_size)
    if resolved_batch <= 0:
        raise ValueError(f"batch_size must be positive, got {resolved_batch}")
    if resolved_batch != int(local_hidden.size(0)):
        raise ValueError(f"batch_size {resolved_batch} does not match local_hidden batch {local_hidden.size(0)}")

    if rank is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when rank is not provided")
        rank = int(dist.get_rank(group=group))
    else:
        rank = int(rank)
    if world_size is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when world_size is not provided")
        world_size = int(dist.get_world_size(group=group))
    else:
        world_size = int(world_size)
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

    if world_size == 1:
        hidden, boundary_states = run_qwen35_decoder_stack_causal_shard(
            layer_list,
            local_hidden,
            qwen35=qwen35,
            attention_mask=attention_mask,
            initial_boundary_states=None,
            need_final_state=True,
        )
        assert boundary_states is not None
        _validate_qwen35_stack_boundary_states(layer_list, boundary_states, batch_size=resolved_batch)
        return Qwen35CausalStackExecutorResult(
            local_hidden=hidden,
            boundary_states=boundary_states,
            packed_boundary_state=pack_qwen35_stack_boundary_state(boundary_states),
            received_boundary_states=None,
            received_packed_boundary_state=None,
            backward_handoff=Qwen35BackwardHandoff(),
        )
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized for multi-rank causal stack execution")

    boundary_numel = qwen35_stack_boundary_numel(layer_list, batch_size=resolved_batch)
    dtype = local_hidden.dtype
    device = local_hidden.device
    pending_boundary_states: list[BoundaryState] | None = None
    pending_packed_boundary: torch.Tensor | None = None
    received_boundary_states: list[BoundaryState] | None = None
    received_packed_boundary: torch.Tensor | None = None
    receive_placeholder: torch.Tensor | None = None
    send_trigger: torch.Tensor | None = None
    local_output: torch.Tensor | None = None

    if rank == 0:
        local_output, pending_boundary_states = run_qwen35_decoder_stack_causal_shard(
            layer_list,
            local_hidden,
            qwen35=qwen35,
            attention_mask=attention_mask,
            initial_boundary_states=None,
            need_final_state=True,
        )
        assert pending_boundary_states is not None
        _validate_qwen35_stack_boundary_states(layer_list, pending_boundary_states, batch_size=resolved_batch)
        pending_packed_boundary = pack_qwen35_stack_boundary_state(pending_boundary_states)

    from training.sequence_parallel_primitives import recurrent_state_handoff

    for edge_src in range(world_size - 1):
        edge_dst = edge_src + 1
        if rank == edge_src:
            if pending_packed_boundary is None:
                raise RuntimeError(f"rank {rank} has no packed boundary for causal edge {edge_src}->{edge_dst}")
            send_trigger = recurrent_state_handoff(
                pending_packed_boundary,
                src_rank=edge_src,
                dst_rank=edge_dst,
                group=group,
                tag=int(handoff_id) + edge_src,
            )
        elif rank == edge_dst:
            receive_placeholder = torch.empty(boundary_numel, dtype=dtype, device=device, requires_grad=True)
            received_packed_boundary = recurrent_state_handoff(
                receive_placeholder,
                src_rank=edge_src,
                dst_rank=edge_dst,
                group=group,
                tag=int(handoff_id) + edge_src,
            )
            received_boundary_states = unpack_qwen35_stack_boundary_state(
                layer_list,
                received_packed_boundary,
                batch_size=resolved_batch,
            )
            need_final_state = rank < world_size - 1
            local_output, pending_boundary_states = run_qwen35_decoder_stack_causal_shard(
                layer_list,
                local_hidden,
                qwen35=qwen35,
                attention_mask=attention_mask,
                initial_boundary_states=received_boundary_states,
                need_final_state=need_final_state,
            )
            if need_final_state:
                assert pending_boundary_states is not None
                _validate_qwen35_stack_boundary_states(layer_list, pending_boundary_states, batch_size=resolved_batch)
                pending_packed_boundary = pack_qwen35_stack_boundary_state(pending_boundary_states)
            else:
                pending_boundary_states = None
                pending_packed_boundary = None
    if local_output is None:
        raise RuntimeError(f"rank {rank} did not run the causal stack executor")

    return Qwen35CausalStackExecutorResult(
        local_hidden=local_output,
        boundary_states=pending_boundary_states,
        packed_boundary_state=pending_packed_boundary,
        received_boundary_states=received_boundary_states,
        received_packed_boundary_state=received_packed_boundary,
        backward_handoff=Qwen35BackwardHandoff(
            trigger=send_trigger,
            placeholder=receive_placeholder,
        ),
    )


def qwen35_stack_previous_rank_chain_handoff(
    layers: torch.nn.ModuleList | list[torch.nn.Module],
    boundary_states: list[BoundaryState],
    *,
    batch_size: int,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
    handoff_id: int,
) -> Qwen35StackChainHandoff:
    """Exchange an already-computed Qwen3.5 stack boundary along an N-rank chain.

    ``boundary_states`` must be the structured per-layer output produced by
    :func:`run_qwen35_decoder_stack_first_shard` or equivalent Qwen layer code.
    This helper validates and packs that structured boundary, exchanges the flat
    stack boundary with :func:`previous_rank_collective_chain_handoff`, unpacks the
    previous rank's boundary on receiver ranks, and returns scheduler handoff roles.

    It does **not** execute causal rank-by-rank Qwen forwarding; a true N-rank Qwen
    executor still needs an edge-ordered protocol where rank ``r`` receives rank
    ``r-1``'s boundary before computing its own outgoing boundary.
    """

    layer_list = list(layers)
    if not layer_list:
        raise ValueError("at least one Qwen3.5 linear-attention layer is required for stack chain handoff")
    if len(boundary_states) != len(layer_list):
        raise ValueError(f"got {len(boundary_states)} boundary states for {len(layer_list)} layers")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    _validate_qwen35_stack_boundary_states(layer_list, boundary_states, batch_size=batch_size)
    packed_boundary_state = pack_qwen35_stack_boundary_state(boundary_states)

    if rank is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when rank is not provided")
        rank = int(dist.get_rank(group=group))
    else:
        rank = int(rank)
    if world_size is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when world_size is not provided")
        world_size = int(dist.get_world_size(group=group))
    else:
        world_size = int(world_size)
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if world_size == 1:
        return Qwen35StackChainHandoff(
            packed_boundary_state=packed_boundary_state,
            received_boundary_states=None,
            backward_handoff=Qwen35BackwardHandoff(),
        )

    receive_placeholder = None
    if rank > 0:
        receive_placeholder = torch.empty_like(packed_boundary_state, requires_grad=True)
    from training.sequence_parallel_primitives import previous_rank_collective_chain_handoff

    chain = previous_rank_collective_chain_handoff(
        packed_boundary_state,
        receive_placeholder=receive_placeholder,
        rank=rank,
        world_size=world_size,
        group=group,
        handoff_id=handoff_id,
    )
    received_boundary_states = None
    if chain.received_state is not None:
        received_boundary_states = unpack_qwen35_stack_boundary_state(layer_list, chain.received_state, batch_size=batch_size)
    return Qwen35StackChainHandoff(
        packed_boundary_state=packed_boundary_state,
        received_boundary_states=received_boundary_states,
        backward_handoff=Qwen35BackwardHandoff.from_previous_rank_chain(chain),
    )


def _validate_qwen35_stack_boundary_states(
    layers: Sequence[torch.nn.Module],
    boundary_states: Sequence[BoundaryState],
    *,
    batch_size: int,
) -> None:
    for index, (layer, boundary_state) in enumerate(zip(layers, boundary_states, strict=True)):
        if not isinstance(boundary_state, tuple) or len(boundary_state) != 2:
            raise TypeError(f"boundary_states[{index}] must be a (conv_context, recurrent_state) tuple")
        conv_context, recurrent_state = boundary_state
        if not isinstance(conv_context, torch.Tensor):
            raise TypeError(f"boundary_states[{index}].conv_context must be a torch.Tensor, got {type(conv_context)!r}")
        if not isinstance(recurrent_state, torch.Tensor):
            raise TypeError(f"boundary_states[{index}].recurrent_state must be a torch.Tensor, got {type(recurrent_state)!r}")
        linear_attn = layer.linear_attn
        expected_conv_shape = (int(batch_size), linear_attn.conv_dim, linear_attn.conv_kernel_size - 1)
        expected_recurrent_shape = (int(batch_size), linear_attn.num_v_heads, linear_attn.head_k_dim, linear_attn.head_v_dim)
        if tuple(conv_context.shape) != expected_conv_shape:
            raise ValueError(
                f"boundary_states[{index}].conv_context shape {tuple(conv_context.shape)} does not match {expected_conv_shape}"
            )
        if tuple(recurrent_state.shape) != expected_recurrent_shape:
            raise ValueError(
                f"boundary_states[{index}].recurrent_state shape {tuple(recurrent_state.shape)} does not match {expected_recurrent_shape}"
            )
        if recurrent_state.dtype != conv_context.dtype:
            raise ValueError(
                f"boundary_states[{index}] dtype mismatch: conv_context={conv_context.dtype}, recurrent_state={recurrent_state.dtype}"
            )
        if recurrent_state.device != conv_context.device:
            raise ValueError(
                f"boundary_states[{index}] device mismatch: conv_context={conv_context.device}, recurrent_state={recurrent_state.device}"
            )
        if not conv_context.requires_grad:
            raise ValueError(f"boundary_states[{index}].conv_context must require grad")
        if not recurrent_state.requires_grad:
            raise ValueError(f"boundary_states[{index}].recurrent_state must require grad")
        expected_numel = qwen35_linear_boundary_numel(linear_attn, batch_size=batch_size)
        actual_numel = conv_context.numel() + recurrent_state.numel()
        if actual_numel != expected_numel:
            raise ValueError(f"boundary_states[{index}] has {actual_numel} elements, expected {expected_numel}")


def ensure_qwen35_linear_shard_alignment(local_hidden: torch.Tensor, *, chunk_size: int = 64) -> None:
    """Validate that a local linear-attention shard is aligned to FLA's chunk size."""

    if local_hidden.size(1) % int(chunk_size) != 0:
        raise ValueError(f"linear-attention local shard length must be {chunk_size}-aligned, got {local_hidden.size(1)}")


def differentiable_gather_sequence(tensor: torch.Tensor, *, group: Any = None, seq_dim: int = 2) -> torch.Tensor:
    """Differentiably all-gather equal-sized sequence shards and concatenate them along ``seq_dim``."""

    if differentiable_all_gather is None:
        raise RuntimeError("torch.distributed.nn.functional.all_gather is required for differentiable sequence gather")
    gathered = differentiable_all_gather(tensor.contiguous(), group=group)
    if isinstance(gathered, torch.Tensor):
        return gathered
    return torch.cat(list(gathered), dim=seq_dim).contiguous()


def qwen35_position_embeddings(model: torch.nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Qwen3.5 rotary position embeddings for the full hidden-state sequence."""

    batch, seq_len = hidden_states.shape[:2]
    position_ids = torch.arange(seq_len, device=hidden_states.device).view(1, -1).expand(batch, -1)
    return model.rotary_emb(hidden_states, position_ids)


def full_position_embeddings_for_local_qwen35_run(
    model: torch.nn.Module,
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build full-sequence Qwen3.5 rotary embeddings without gathering residual activations."""

    dummy_hidden = torch.empty((batch_size, seq_len, hidden_size), dtype=dtype, device=device)
    return qwen35_position_embeddings(model, dummy_hidden)


def qwen35_causal_attention_mask(
    *,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a full additive causal attention mask shaped ``[1, 1, seq_len, seq_len]``."""

    min_value = torch.finfo(dtype).min
    q_pos = torch.arange(seq_len, device=device).unsqueeze(-1)
    k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
    mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
    mask = mask.masked_fill(k_pos > q_pos, min_value)
    return mask.view(1, 1, seq_len, seq_len)


def _context_parallel_state_for_helper(
    *,
    rank: int,
    world_size: int,
    group: Any,
) -> ContextParallelState:
    if world_size <= 1:
        raise ValueError(f"world_size must be > 1 for local-output context parallel attention, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if group is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized or group must be provided")
        group = dist.group.WORLD
    return ContextParallelState(
        cp_size=int(world_size),
        cp_rank=int(rank),
        group_ranks=tuple(range(int(world_size))),
        group=group,
        initialized=True,
    )


def run_qwen35_full_attention_local_output(
    attention: torch.nn.Module,
    local_hidden: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    qwen35: Any | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    group: Any = None,
) -> torch.Tensor:
    """Run production local-output Qwen3.5 full attention on a local sequence shard.

    The ``qwen35`` argument is accepted for backward compatibility with the older
    test helper API, but the implementation intentionally delegates to
    ``Qwen35LocalOutputContextParallelAttention`` so tests exercise the production
    full-attention CP wrapper rather than a hand-written eager attention copy.
    """

    del qwen35
    state = _context_parallel_state_for_helper(rank=rank, world_size=world_size, group=group)
    wrapped = Qwen35LocalOutputContextParallelAttention(attention, state, layer_idx=-1)
    result = wrapped(
        hidden_states=local_hidden,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        past_key_values=None,
    )
    output = result[0] if isinstance(result, tuple) else result
    if tuple(output.shape) != tuple(local_hidden.shape):
        raise RuntimeError(
            f"local-output full attention returned shape {tuple(output.shape)}, expected {tuple(local_hidden.shape)}"
        )
    return output


def run_qwen35_full_decoder_layer_local_output(
    layer: torch.nn.Module,
    local_hidden: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    qwen35: Any | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    group: Any = None,
) -> torch.Tensor:
    """Run a Qwen3.5 full-attention decoder layer with local residual output."""

    residual = local_hidden
    hidden = layer.input_layernorm(local_hidden)
    hidden = run_qwen35_full_attention_local_output(
        layer.self_attn,
        hidden,
        rank=rank,
        world_size=world_size,
        qwen35=qwen35,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        group=group,
    )
    hidden = residual + hidden
    residual = hidden
    hidden = layer.post_attention_layernorm(hidden)
    hidden = layer.mlp(hidden)
    return residual + hidden


@dataclass(frozen=True)
class Qwen35BackwardHandoff:
    """Rank-local recurrent-state handoff tensors for a Qwen3.5 backward stage.

    ``trigger`` is present on a handoff source/sender rank and is added to the
    stage as a zero-gradient root so the communication-side backward runs without
    changing the mathematical loss. ``placeholder`` is present on a destination /
    receiver rank and is requested as an auxiliary gradient so its backward sends
    the remote boundary gradient back to the source rank.

    ``triggers`` and ``placeholders`` extend the scalar fields for stages that
    own multiple same-stage handoff roles.  The scalar fields are preserved for
    existing two-rank callers and are normalized before the plural fields, giving
    stable stage ordering.
    """

    trigger: torch.Tensor | None = None
    placeholder: torch.Tensor | None = None
    triggers: Sequence[torch.Tensor] = field(default_factory=tuple)
    placeholders: Sequence[torch.Tensor] = field(default_factory=tuple)

    @classmethod
    def from_previous_rank_chain(cls, handoff: Any) -> "Qwen35BackwardHandoff":
        """Project a PreviousRankChainHandoff-like object into scheduler roles."""

        return cls(
            trigger=getattr(handoff, "send_trigger", None),
            placeholder=getattr(handoff, "receive_placeholder", None),
        )


@dataclass(frozen=True)
class Qwen35LayerPlanEntry:
    """One forward-order Qwen3.5 sequence-parallel layer segment.

    The layer-plan builder consumes entries in normal forward order and returns
    ``SequenceParallelBackwardStage`` objects in downstream-to-upstream backward
    order.  This keeps Qwen3.5 hybrid callers explicit about activations,
    parameter ownership, and recurrent handoff edges while centralizing the
    fragile reverse-order staged-backward boilerplate.
    """

    name: str
    input: torch.Tensor
    output: torch.Tensor | None
    params: Sequence[torch.nn.Parameter] = field(default_factory=tuple)
    kind: str = ""
    layer_idx: int | None = None
    handoff: Qwen35BackwardHandoff | None = None
    backward_name: str | None = None


def build_qwen35_layer_plan_backward_stages(
    forward_plan: Sequence[Qwen35LayerPlanEntry],
    *,
    loss: torch.Tensor | Sequence[torch.Tensor],
) -> tuple[SequenceParallelBackwardStage, ...]:
    """Build staged-backward scheduler entries from a forward Qwen3.5 layer plan.

    Parameters
    ----------
    forward_plan:
        Qwen3.5 layer segments in normal forward order.  Adjacent entries must
        form a tensor chain: entry ``i``'s ``output`` is entry ``i + 1``'s
        ``input``.  The final entry may omit ``output`` because the downstream
        backward stage is rooted by ``loss``.
    loss:
        Scalar/tensor root for the most-downstream backward stage.
    """

    plan = tuple(forward_plan)
    if not plan:
        raise ValueError("at least one Qwen3.5 layer-plan entry is required")
    _validate_qwen35_plan_roots(loss)

    names: set[str] = set()
    seen_params: dict[int, str] = {}
    normalized_params: dict[str, tuple[torch.nn.Parameter, ...]] = {}
    for index, entry in enumerate(plan):
        label = entry.name or f"entry[{index}]"
        if not entry.name:
            raise ValueError(f"{label}: name must be non-empty")
        if entry.name in names:
            raise ValueError(f"duplicate Qwen3.5 layer-plan entry name {entry.name!r}")
        names.add(entry.name)
        _validate_qwen35_plan_tensor(entry.input, f"{label}.input")
        if entry.output is None:
            if index != len(plan) - 1:
                raise ValueError(f"{label}: output is required for non-terminal layer-plan entries")
        else:
            _validate_qwen35_plan_tensor(entry.output, f"{label}.output")
        if index < len(plan) - 1:
            _validate_qwen35_plan_boundary(entry, plan[index + 1])
        _validate_qwen35_plan_handoff(entry)
        params = _validate_qwen35_plan_params(entry.params, f"{label}.params")
        normalized_params[entry.name] = params
        for param in params:
            param_id = id(param)
            owner = seen_params.get(param_id)
            if owner is not None and owner != entry.name:
                raise ValueError(
                    f"parameter appears in multiple Qwen3.5 layer-plan entries: {owner!r} and {entry.name!r}; "
                    "split shared-parameter graphs at boundaries that do not request the shared parameter twice"
                )
            seen_params[param_id] = entry.name

    stages: list[SequenceParallelBackwardStage] = []
    for backward_index, entry in enumerate(reversed(plan)):
        zero_grad_roots, auxiliary_inputs = _qwen35_handoff_stage_tensors(entry.handoff, name=entry.name)
        stage_name = entry.backward_name or entry.name
        if backward_index == 0:
            stages.append(
                SequenceParallelBackwardStage(
                    name=stage_name,
                    root=loss,
                    input=entry.input,
                    params=normalized_params[entry.name],
                    zero_grad_roots=zero_grad_roots,
                    auxiliary_inputs=auxiliary_inputs,
                    use_previous_grad=False,
                )
            )
        else:
            if entry.output is None:
                raise ValueError(f"{entry.name}: output is required for upstream backward stages")
            stages.append(
                SequenceParallelBackwardStage(
                    name=stage_name,
                    output=entry.output,
                    input=entry.input,
                    params=normalized_params[entry.name],
                    zero_grad_roots=zero_grad_roots,
                    auxiliary_inputs=auxiliary_inputs,
                )
            )
    return tuple(stages)


def run_qwen35_layer_plan_staged_backward(
    forward_plan: Sequence[Qwen35LayerPlanEntry],
    *,
    loss: torch.Tensor | Sequence[torch.Tensor],
    allow_unused: bool = False,
    accumulate_param_grads: bool = True,
) -> torch.Tensor | None:
    """Build and run Qwen3.5 layer-plan staged backward."""

    stages = build_qwen35_layer_plan_backward_stages(
        forward_plan,
        loss=loss,
    )
    return run_sequence_sharded_staged_backward(
        stages,
        allow_unused=allow_unused,
        accumulate_param_grads=accumulate_param_grads,
    )


def _validate_qwen35_plan_roots(loss: torch.Tensor | Sequence[torch.Tensor]) -> None:
    roots = (loss,) if isinstance(loss, torch.Tensor) else tuple(loss)
    if not roots:
        raise ValueError("loss/root sequence must be non-empty")
    for index, root in enumerate(roots):
        _validate_qwen35_plan_tensor(root, f"loss[{index}]")


def _validate_qwen35_plan_boundary(
    entry: Qwen35LayerPlanEntry,
    next_entry: Qwen35LayerPlanEntry,
) -> None:
    if entry.output is None:
        raise ValueError(f"{entry.name}: output is required before next layer-plan entry {next_entry.name!r}")
    if entry.output is not next_entry.input:
        raise ValueError(
            f"{entry.name}.output must be the same tensor object as {next_entry.name}.input"
        )
    if tuple(entry.output.shape) != tuple(next_entry.input.shape):
        raise ValueError(
            f"{entry.name}.output shape {tuple(entry.output.shape)} does not match "
            f"{next_entry.name}.input shape {tuple(next_entry.input.shape)}"
        )
    if entry.output.dtype != next_entry.input.dtype:
        raise ValueError(f"{entry.name}.output dtype {entry.output.dtype} does not match {next_entry.name}.input dtype {next_entry.input.dtype}")
    if entry.output.device != next_entry.input.device:
        raise ValueError(
            f"{entry.name}.output device {entry.output.device} does not match {next_entry.name}.input device {next_entry.input.device}"
        )


def _validate_qwen35_plan_handoff(entry: Qwen35LayerPlanEntry) -> None:
    if entry.handoff is None:
        return
    kind = entry.kind.replace("-", "_").lower()
    if kind not in {"linear", "linear_attention", "linear_attn"}:
        raise ValueError(
            f"{entry.name}: recurrent handoff metadata is only valid for Qwen3.5 linear-attention entries, "
            f"got kind={entry.kind!r}"
        )
    for label, tensor in _qwen35_handoff_named_tensors(entry.handoff):
        _validate_qwen35_plan_tensor(tensor, f"{entry.name}.handoff.{label}")
        if tensor.dim() != 1:
            raise ValueError(f"{entry.name}.handoff.{label} must be a flat packed boundary tensor, got shape {tuple(tensor.shape)}")


def _qwen35_handoff_named_tensors(handoff: Qwen35BackwardHandoff) -> tuple[tuple[str, torch.Tensor], ...]:
    tensors: list[tuple[str, torch.Tensor]] = []
    if handoff.trigger is not None:
        tensors.append(("trigger", handoff.trigger))
    for index, tensor in enumerate(handoff.triggers):
        tensors.append((f"triggers[{index}]", tensor))
    if handoff.placeholder is not None:
        tensors.append(("placeholder", handoff.placeholder))
    for index, tensor in enumerate(handoff.placeholders):
        tensors.append((f"placeholders[{index}]", tensor))
    return tuple(tensors)


def _qwen35_handoff_stage_tensors(
    handoff: Qwen35BackwardHandoff | None,
    *,
    name: str,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    if handoff is None:
        return (), ()
    zero_grad_roots = tuple(tensor for _, tensor in _qwen35_handoff_trigger_tensors(handoff))
    auxiliary_inputs = tuple(tensor for _, tensor in _qwen35_handoff_placeholder_tensors(handoff))
    for label, tensor in _qwen35_handoff_trigger_tensors(handoff):
        _validate_qwen35_plan_tensor(tensor, f"{name}.handoff.{label}")
    for label, tensor in _qwen35_handoff_placeholder_tensors(handoff):
        _validate_qwen35_plan_tensor(tensor, f"{name}.handoff.{label}")
    return zero_grad_roots, auxiliary_inputs


def _qwen35_handoff_trigger_tensors(handoff: Qwen35BackwardHandoff) -> tuple[tuple[str, torch.Tensor], ...]:
    tensors: list[tuple[str, torch.Tensor]] = []
    if handoff.trigger is not None:
        tensors.append(("trigger", handoff.trigger))
    for index, tensor in enumerate(handoff.triggers):
        tensors.append((f"triggers[{index}]", tensor))
    return tuple(tensors)


def _qwen35_handoff_placeholder_tensors(handoff: Qwen35BackwardHandoff) -> tuple[tuple[str, torch.Tensor], ...]:
    tensors: list[tuple[str, torch.Tensor]] = []
    if handoff.placeholder is not None:
        tensors.append(("placeholder", handoff.placeholder))
    for index, tensor in enumerate(handoff.placeholders):
        tensors.append((f"placeholders[{index}]", tensor))
    return tuple(tensors)


def _validate_qwen35_plan_params(params: Sequence[torch.nn.Parameter], label: str) -> tuple[torch.nn.Parameter, ...]:
    result: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for param in params:
        if not isinstance(param, torch.nn.Parameter):
            raise TypeError(f"{label} must contain torch.nn.Parameter objects, got {type(param)!r}")
        if not param.requires_grad:
            raise ValueError(f"{label} must contain only parameters that require grad")
        if id(param) in seen:
            continue
        seen.add(id(param))
        result.append(param)
    return tuple(result)


def _validate_qwen35_plan_tensor(tensor: torch.Tensor, label: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(tensor)!r}")
    if not tensor.requires_grad:
        raise ValueError(f"{label} must require grad")


def zero_or_grad(grad: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """Return a detached grad tensor, or a detached zero tensor with ``like``'s shape when the grad is unused."""

    return grad.detach() if grad is not None else torch.zeros_like(like.detach())


__all__ = [
    "BoundaryState",
    "Qwen35BackwardHandoff",
    "Qwen35LayerPlanEntry",
    "Qwen35StackChainHandoff",
    "Qwen35CausalStackExecutorResult",
    "build_qwen35_layer_plan_backward_stages",
    "differentiable_gather_sequence",
    "ensure_qwen35_linear_shard_alignment",
    "full_position_embeddings_for_local_qwen35_run",
    "pack_qwen35_linear_boundary_state",
    "pack_qwen35_stack_boundary_state",
    "qwen35_causal_attention_mask",
    "qwen35_linear_boundary_numel",
    "qwen35_position_embeddings",
    "qwen35_stack_boundary_numel",
    "run_qwen35_decoder_layer_segment",
    "run_qwen35_decoder_stack_causal_chain",
    "run_qwen35_decoder_stack_causal_shard",
    "run_qwen35_decoder_stack_first_shard",
    "run_qwen35_decoder_stack_next_shard",
    "qwen35_stack_previous_rank_chain_handoff",
    "run_qwen35_full_attention_local_output",
    "run_qwen35_full_decoder_layer_local_output",
    "run_qwen35_layer_plan_staged_backward",
    "run_qwen35_linear_attention_segment",
    "unpack_qwen35_linear_boundary_state",
    "unpack_qwen35_stack_boundary_state",
    "zero_or_grad",
]
