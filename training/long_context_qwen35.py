from __future__ import annotations

import importlib
import os
import platform
import sys
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import transformers
except Exception:  # pragma: no cover - diagnostics only
    transformers = None  # type: ignore[assignment]

try:
    import accelerate
except Exception:  # pragma: no cover - diagnostics only
    accelerate = None  # type: ignore[assignment]

try:
    from torch.distributed.nn.functional import all_gather as differentiable_all_gather
except Exception:  # pragma: no cover - old torch fallback
    differentiable_all_gather = None  # type: ignore[assignment]

try:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_mask_to_padding_states,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )
except Exception:  # pragma: no cover - imported lazily in unsupported envs
    ALL_ATTENTION_FUNCTIONS = None  # type: ignore[assignment]
    apply_mask_to_padding_states = None  # type: ignore[assignment]
    apply_rotary_pos_emb = None  # type: ignore[assignment]
    eager_attention_forward = None  # type: ignore[assignment]


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if _dist_ready() else 0


def get_world_size() -> int:
    return dist.get_world_size() if _dist_ready() else 1


def is_rank0() -> bool:
    return get_rank() == 0


def rank0_print(*args: Any, **kwargs: Any) -> None:
    if is_rank0():
        print(*args, flush=True, **kwargs)


def _import_status(module_name: str) -> str:
    try:
        module = importlib.import_module(module_name)
        path = getattr(module, "__file__", "<builtin>")
        return f"available ({path})"
    except Exception as exc:
        return f"missing ({type(exc).__name__}: {exc})"


def log_cuda_memory(label: str) -> None:
    if not torch.cuda.is_available():
        rank0_print(f"[memory] {label}: cuda unavailable")
        return
    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device) / 1024**2
    reserved = torch.cuda.memory_reserved(device) / 1024**2
    max_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
    max_reserved = torch.cuda.max_memory_reserved(device) / 1024**2
    print(
        f"[memory][rank={get_rank()}][cuda:{device}] {label}: "
        f"allocated={allocated:.1f}MiB reserved={reserved:.1f}MiB "
        f"max_allocated={max_allocated:.1f}MiB max_reserved={max_reserved:.1f}MiB",
        flush=True,
    )


def get_qwen35_text_model(model: nn.Module) -> nn.Module:
    for candidate in (model, getattr(model, "module", None)):
        if candidate is None:
            continue
        text_model = getattr(candidate, "model", None)
        if text_model is not None and hasattr(text_model, "layers"):
            return text_model
        language_model = getattr(getattr(candidate, "model", None), "language_model", None)
        if language_model is not None and hasattr(language_model, "layers"):
            return language_model
    raise AttributeError("Could not find a Qwen3.5 text model with decoder .layers")


def get_qwen35_layer_types(model: nn.Module) -> list[str]:
    text_model = get_qwen35_text_model(model)
    config_types = getattr(getattr(text_model, "config", None), "layer_types", None)
    if config_types is not None:
        return list(config_types)
    return [str(getattr(layer, "layer_type", "unknown")) for layer in text_model.layers]


def get_qwen35_full_attention_layer_indices(model: nn.Module) -> list[int]:
    return [index for index, layer_type in enumerate(get_qwen35_layer_types(model)) if layer_type == "full_attention"]


def inspect_qwen35_long_context_environment(
    model: nn.Module,
    *,
    print_layer_types: bool = False,
    print_kernel_env: bool = False,
    fsdp_activation_checkpointing: bool = False,
    training_gradient_checkpointing: bool = False,
) -> None:
    text_model = get_qwen35_text_model(model)
    layer_types = get_qwen35_layer_types(model)
    full_layers = [idx for idx, value in enumerate(layer_types) if value == "full_attention"]
    linear_layers = [idx for idx, value in enumerate(layer_types) if value == "linear_attention"]

    rank0_print("[inspect] python:", sys.version.replace("\n", " "))
    rank0_print("[inspect] platform:", platform.platform())
    rank0_print("[inspect] torch:", torch.__version__, "cuda:", torch.version.cuda)
    if transformers is not None:
        rank0_print("[inspect] transformers:", transformers.__version__)
    if accelerate is not None:
        rank0_print("[inspect] accelerate:", accelerate.__version__)
    rank0_print("[inspect] model_class:", type(model).__name__)
    rank0_print("[inspect] text_model_class:", type(text_model).__name__)
    rank0_print("[inspect] attn_implementation:", getattr(getattr(text_model, "config", None), "_attn_implementation", None))
    rank0_print("[inspect] gradient_checkpointing:", training_gradient_checkpointing)
    rank0_print("[inspect] fsdp_activation_checkpointing:", fsdp_activation_checkpointing)
    rank0_print(
        f"[inspect] layer_types: total={len(layer_types)} "
        f"full_attention={len(full_layers)} linear_attention={len(linear_layers)}"
    )
    rank0_print("[inspect] full_attention_layers:", full_layers)

    if print_layer_types:
        for idx, layer in enumerate(text_model.layers):
            attn_module = getattr(layer, "self_attn", getattr(layer, "linear_attn", None))
            rank0_print(
                f"[inspect] layer={idx:02d} type={layer_types[idx]} "
                f"module={type(attn_module).__name__ if attn_module is not None else '<none>'}"
            )

    if print_kernel_env:
        for module_name in (
            "flash_linear_attention",
            "fla",
            "causal_conv1d",
            "transformers.models.qwen3_5.modeling_qwen3_5",
            "torch.distributed.tensor.experimental",
            "torch.distributed.tensor.experimental._attention",
        ):
            rank0_print(f"[inspect] import {module_name}: {_import_status(module_name)}")


@dataclass
class ContextParallelState:
    cp_size: int
    cp_rank: int = 0
    group_ranks: tuple[int, ...] = (0,)
    group: dist.ProcessGroup | None = None
    debug: bool = False
    initialized: bool = False

    @property
    def enabled(self) -> bool:
        return self.cp_size > 1 and self.group is not None

    def ensure_initialized(self) -> None:
        """Create CP groups lazily after Accelerate/torchrun initializes distributed."""
        if self.cp_size <= 1 or self.initialized:
            return
        if not _dist_ready():
            return

        world_size = dist.get_world_size()
        rank = dist.get_rank()
        if self.cp_size > world_size:
            raise ValueError(f"context_parallel_size={self.cp_size} exceeds world_size={world_size}")
        if world_size % self.cp_size != 0:
            raise ValueError(f"world_size={world_size} must be divisible by context_parallel_size={self.cp_size}")

        selected_group: dist.ProcessGroup | None = None
        selected_ranks: tuple[int, ...] | None = None
        for start in range(0, world_size, self.cp_size):
            ranks = tuple(range(start, start + self.cp_size))
            group = dist.new_group(ranks=list(ranks))
            if rank in ranks:
                selected_group = group
                selected_ranks = ranks

        assert selected_group is not None and selected_ranks is not None
        self.group = selected_group
        self.group_ranks = selected_ranks
        self.cp_rank = selected_ranks.index(rank)
        self.initialized = True
        if self.debug:
            print(
                f"[context_parallel][rank={rank}] cp_size={self.cp_size} cp_rank={self.cp_rank} group_ranks={selected_ranks}",
                flush=True,
            )


def create_context_parallel_state(cp_size: int, *, debug: bool = False) -> ContextParallelState:
    if cp_size < 1:
        raise ValueError(f"context_parallel_size must be >= 1, got {cp_size}")
    state = ContextParallelState(cp_size=cp_size, debug=debug)
    state.ensure_initialized()
    return state


def _broadcast_optional_tensor(tensor: torch.Tensor | None, state: ContextParallelState) -> torch.Tensor | None:
    state.ensure_initialized()
    if tensor is None or not state.enabled:
        return tensor

    src_rank = state.group_ranks[0]
    device = tensor.device
    rank = get_rank()

    if rank == src_rank:
        shape_tensor = torch.tensor(tensor.shape, dtype=torch.long, device=device)
        ndim_tensor = torch.tensor([tensor.dim()], dtype=torch.long, device=device)
    else:
        ndim_tensor = torch.empty(1, dtype=torch.long, device=device)
        shape_tensor = torch.empty(tensor.dim(), dtype=torch.long, device=device)

    dist.broadcast(ndim_tensor, src=src_rank, group=state.group)
    ndim = int(ndim_tensor.item())
    if shape_tensor.numel() != ndim:
        shape_tensor = torch.empty(ndim, dtype=torch.long, device=device)
    dist.broadcast(shape_tensor, src=src_rank, group=state.group)
    shape = tuple(int(value) for value in shape_tensor.tolist())

    if rank == src_rank:
        synced = tensor.contiguous()
    else:
        synced = torch.empty(shape, dtype=tensor.dtype, device=device)
    dist.broadcast(synced, src=src_rank, group=state.group)
    return synced


def patch_model_forward_for_context_parallel_inputs(model: nn.Module, state: ContextParallelState) -> None:
    if state.cp_size <= 1:
        return

    original_forward = model.forward

    def synced_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        args_list = list(args)
        positional_names = ["input_ids", "attention_mask", "position_ids", "past_key_values", "inputs_embeds", "labels"]
        values: dict[str, Any] = {}
        for idx, value in enumerate(args_list[: len(positional_names)]):
            values[positional_names[idx]] = value
        values.update(kwargs)

        for key in ("input_ids", "attention_mask", "position_ids", "inputs_embeds", "labels"):
            if isinstance(values.get(key), torch.Tensor):
                values[key] = _broadcast_optional_tensor(values[key], state)

        for idx in range(min(len(args_list), len(positional_names))):
            name = positional_names[idx]
            if name in values:
                args_list[idx] = values.pop(name)
        kwargs.update(values)
        return original_forward(*args_list, **kwargs)

    model.forward = MethodType(synced_forward, model)
    setattr(model, "_context_parallel_input_sync", True)


class Qwen35LocalOutputContextParallelAttention(nn.Module):
    """Local-output context-parallel full attention for sequence-sharded Qwen3.5.

    This module wraps a real HF ``Qwen3_5Attention`` instance and preserves its
    parameters. Unlike ``Qwen35LocalQueryContextParallelAttention``, it does not
    compute from replicated full hidden states and does not gather attention
    outputs back to a full sequence. The caller must already have sharded the
    residual stream so that each CP rank passes only
    ``hidden_states=[batch, local_seq, hidden]``.

    Forward contract:
    - ``position_embeddings`` is the full-sequence ``(cos, sin)`` tuple. Its
      sequence dimension must equal ``local_seq * cp_size``. Each rank slices its
      own absolute RoPE rows and applies them to local Q/K before gathering K/V.
    - ``attention_mask`` is either ``None`` or a full additive attention mask
      broadcastable in the upstream Qwen path with at least 4 dimensions, e.g.
      ``[batch, 1, global_seq, global_seq]``. Only the local query rows and full
      key columns are passed to the attention kernel.
    - K/V are gathered with ``torch.distributed.nn.functional.all_gather`` so the
      gather remains differentiable. Parameter gradients and input gradients for
      remote K/V shards flow through the distributed autograd edge.
    - The return value is the local output tuple ``(attn_output, None)`` where
      ``attn_output=[batch, local_seq, hidden]``.

    Constraints/failure modes:
    - Requires an initialized distributed CP group when ``cp_size > 1``; otherwise
      it raises rather than falling back to an incorrect local-only/full-hidden
      computation.
    - All ranks in the CP group must pass identically shaped local shards with the
      same batch, local sequence length, dtype, device, and model weights; shape
      disagreement can fail inside the collective.
    - The full sequence length must be evenly sharded. This prototype rejects
      ragged/padded ownership because absolute local ranges are derived as
      ``cp_rank * local_seq``.
    - KV cache/incremental decoding and non-additive padding masks are not
      supported in this local-output training path.
    - ``is_causal`` is forced to ``False`` because local query rows have nonzero
      global offsets; causality is represented by the sliced additive mask, or by
      an internally built absolute causal mask when ``attention_mask is None``.
    """

    def __init__(self, attention: nn.Module, state: ContextParallelState, layer_idx: int) -> None:
        super().__init__()
        self.attention = attention
        self.state = state
        self.layer_idx = layer_idx

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            attention = super().__getattr__("attention")
            return getattr(attention, name)

    def _local_range(self, local_seq_len: int) -> tuple[int, int, int]:
        global_seq_len = local_seq_len * self.state.cp_size
        start = self.state.cp_rank * local_seq_len
        return start, start + local_seq_len, global_seq_len

    @staticmethod
    def _position_seq_len(position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> int:
        cos, sin = position_embeddings
        if cos.dim() < 2 or sin.dim() < 2:
            raise ValueError("Qwen3.5 position embeddings must have a sequence dimension")
        if cos.shape[-2] != sin.shape[-2]:
            raise ValueError(f"cos/sin sequence lengths differ: {cos.shape[-2]} vs {sin.shape[-2]}")
        return int(cos.shape[-2])

    @staticmethod
    def _slice_position_embeddings(
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        start: int,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = position_embeddings
        return cos[..., start:end, :], sin[..., start:end, :]

    def _validate_gather_shape(self, tensor: torch.Tensor, *, label: str) -> None:
        if not _dist_ready() or not self.state.enabled:
            if tensor.dim() != 4:
                raise ValueError(
                    f"{label} must have shape [batch, heads, local_seq, head_dim], got {tuple(tensor.shape)}"
                )
            return

        local_shape = tuple(int(value) for value in tensor.shape)
        local_meta = torch.full((5,), -1, dtype=torch.long, device=tensor.device)
        local_meta[0] = tensor.dim()
        for index, size in enumerate(local_shape[:4]):
            local_meta[index + 1] = size

        gathered_meta = [torch.empty_like(local_meta) for _ in range(self.state.cp_size)]
        dist.all_gather(gathered_meta, local_meta, group=self.state.group)
        rank_shapes: list[tuple[int, tuple[int, ...]]] = []
        for meta in gathered_meta:
            dim = int(meta[0].item())
            shape = tuple(int(value) for value in meta[1 : 1 + min(dim, 4)].tolist())
            rank_shapes.append((dim, shape))

        invalid_dims = [item for item in rank_shapes if item[0] != 4]
        if invalid_dims:
            raise ValueError(
                f"{label} must have rank 4 on every CP rank for sequence gather; "
                f"local_dim={tensor.dim()} local_shape={local_shape} gathered={rank_shapes}"
            )

        expected = tuple(int(value) for value in local_meta[1:].tolist())
        mismatched = [shape for _, shape in rank_shapes if shape != expected]
        if mismatched:
            raise ValueError(
                f"{label} shape mismatch across CP ranks before sequence gather: "
                f"local={expected} gathered={rank_shapes}"
            )

    def _gather_sequence(self, tensor: torch.Tensor, *, label: str) -> torch.Tensor:
        self._validate_gather_shape(tensor, label=label)
        gathered = differentiable_all_gather(tensor.contiguous(), group=self.state.group)
        if not isinstance(gathered, (tuple, list)):
            raise RuntimeError(f"Expected all_gather to return a tuple/list, got {type(gathered).__name__}")
        return torch.cat(list(gathered), dim=2).contiguous()

    @staticmethod
    def _local_attention_mask(
        attention_mask: torch.Tensor | None,
        *,
        query_states: torch.Tensor,
        start: int,
        end: int,
        global_seq_len: int,
    ) -> torch.Tensor | None:
        if attention_mask is not None:
            mask = attention_mask.to(dtype=query_states.dtype, device=query_states.device)
            if mask.dim() < 4:
                raise ValueError(
                    "local-output context-parallel attention requires a full 4D additive attention_mask "
                    f"or None; got shape={tuple(mask.shape)}"
                )
            if mask.shape[-2] < end or mask.shape[-1] < global_seq_len:
                raise ValueError(
                    "attention_mask is too small for local-output CP: "
                    f"mask={tuple(mask.shape)} local_rows=({start},{end}) global_seq_len={global_seq_len}"
                )
            return mask[..., start:end, :global_seq_len]

        min_value = torch.finfo(query_states.dtype).min
        q_pos = torch.arange(start, end, device=query_states.device).unsqueeze(-1)
        k_pos = torch.arange(global_seq_len, device=query_states.device).unsqueeze(0)
        mask = torch.zeros((end - start, global_seq_len), dtype=query_states.dtype, device=query_states.device)
        mask = mask.masked_fill(k_pos > q_pos, min_value)
        return mask.view(1, 1, end - start, global_seq_len)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.state.ensure_initialized()
        if not self.state.enabled:
            raise RuntimeError(
                "Qwen35LocalOutputContextParallelAttention requires an initialized context-parallel group "
                "with cp_size > 1; call the wrapped attention directly for non-sharded execution"
            )
        if past_key_values is not None:
            raise RuntimeError("local-output context-parallel attention does not support KV cache yet")
        if ALL_ATTENTION_FUNCTIONS is None or apply_rotary_pos_emb is None or eager_attention_forward is None:
            raise RuntimeError("Qwen3.5 attention helpers could not be imported; cannot run context-parallel attention")
        if differentiable_all_gather is None:
            raise RuntimeError("torch.distributed.nn.functional.all_gather is required for context-parallel attention")

        if hidden_states.dim() != 3:
            raise ValueError(
                "local-output context-parallel attention expects hidden_states shaped "
                f"[batch, local_seq, hidden], got {tuple(hidden_states.shape)}"
            )
        local_seq_len = int(hidden_states.shape[1])
        if local_seq_len <= 0:
            raise ValueError("local-output context-parallel attention requires local_seq_len > 0")
        start, end, expected_global_seq_len = self._local_range(local_seq_len)
        position_seq_len = self._position_seq_len(position_embeddings)
        if position_seq_len != expected_global_seq_len:
            raise ValueError(
                "local-output context parallel expects full-sequence position embeddings whose length equals "
                f"local_seq_len * cp_size; got position_seq_len={position_seq_len}, "
                f"local_seq_len={local_seq_len}, cp_size={self.state.cp_size}"
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.attention.head_dim)
        query_states, gate = torch.chunk(
            self.attention.q_proj(hidden_states).view(*input_shape, -1, self.attention.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.attention.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.attention.k_norm(self.attention.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        local_position_embeddings = self._slice_position_embeddings(position_embeddings, start=start, end=end)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, *local_position_embeddings)

        key_states = self._gather_sequence(key_states, label="key_states")
        value_states = self._gather_sequence(value_states, label="value_states")
        if key_states.shape[-2] != expected_global_seq_len or value_states.shape[-2] != expected_global_seq_len:
            raise RuntimeError(
                "gathered K/V sequence length mismatch: "
                f"key={key_states.shape[-2]} value={value_states.shape[-2]} expected={expected_global_seq_len}"
            )
        local_mask = self._local_attention_mask(
            attention_mask,
            query_states=query_states,
            start=start,
            end=end,
            global_seq_len=expected_global_seq_len,
        )

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.attention.config._attn_implementation,
            eager_attention_forward,
        )
        attn_output, _ = attention_interface(
            self.attention,
            query_states,
            key_states,
            value_states,
            local_mask,
            dropout=0.0 if not self.training else self.attention.attention_dropout,
            scaling=self.attention.scaling,
            is_causal=False,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.attention.o_proj(attn_output)

        if self.state.debug:
            print(
                f"[context_parallel_local_output][rank={get_rank()}][layer={self.layer_idx}] "
                f"local_input={tuple(hidden_states.shape)} local=({start},{end}) global_seq={expected_global_seq_len} "
                f"local_output={tuple(attn_output.shape)}",
                flush=True,
            )
        return attn_output, None


class Qwen35LocalQueryContextParallelAttention(nn.Module):
    """Experimental query-sharded full-attention wrapper for Qwen3.5.

    This is a default-off prototype. It preserves the upstream module parameters,
    computes full Q/K/V projections on every rank, computes SDPA only for a local
    query slice, applies the output projection locally, then differentiably gathers
    sequence slices back to the full sequence shape. It reduces full-attention SDPA
    workspace, but it is not whole-model sequence parallelism.
    """

    def __init__(self, attention: nn.Module, state: ContextParallelState, layer_idx: int) -> None:
        super().__init__()
        self.attention = attention
        self.state = state
        self.layer_idx = layer_idx

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            attention = super().__getattr__("attention")
            return getattr(attention, name)

    def _padded_length(self, seq_len: int) -> int:
        return ((seq_len + self.state.cp_size - 1) // self.state.cp_size) * self.state.cp_size

    def _local_range(self, seq_len: int) -> tuple[int, int]:
        padded_seq_len = self._padded_length(seq_len)
        local = padded_seq_len // self.state.cp_size
        start = self.state.cp_rank * local
        return start, start + local

    @staticmethod
    def _pad_sequence_tensor(tensor: torch.Tensor, target_seq_len: int, dim: int, value: float = 0.0) -> torch.Tensor:
        dim = dim if dim >= 0 else tensor.dim() + dim
        current = tensor.shape[dim]
        if current >= target_seq_len:
            return tensor
        pad_shape = list(tensor.shape)
        pad_shape[dim] = target_seq_len - current
        pad = torch.full(pad_shape, value, dtype=tensor.dtype, device=tensor.device)
        return torch.cat([tensor, pad], dim=dim)

    def _pad_position_embeddings(
        self,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        target_seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = position_embeddings
        # Qwen3.5 text rotary embeddings are [batch, seq, dim] in this path.
        # If the shape changes upstream, leave the tensors untouched and let
        # apply_rotary_pos_emb surface the mismatch during validation.
        if cos.dim() >= 2 and cos.shape[-2] < target_seq_len:
            cos = self._pad_sequence_tensor(cos, target_seq_len, dim=-2, value=0.0)
        if sin.dim() >= 2 and sin.shape[-2] < target_seq_len:
            sin = self._pad_sequence_tensor(sin, target_seq_len, dim=-2, value=0.0)
        return cos, sin

    def _local_attention_mask(
        self,
        attention_mask: torch.Tensor | None,
        *,
        query_states: torch.Tensor,
        start: int,
        end: int,
        original_seq_len: int,
        padded_seq_len: int,
    ) -> torch.Tensor | None:
        min_value = torch.finfo(query_states.dtype).min
        if attention_mask is not None:
            mask = attention_mask.to(dtype=query_states.dtype, device=query_states.device)
            if mask.dim() >= 4:
                if mask.shape[-1] < padded_seq_len:
                    mask = self._pad_sequence_tensor(mask, padded_seq_len, dim=-1, value=min_value)
                if mask.shape[-2] < padded_seq_len:
                    mask = self._pad_sequence_tensor(mask, padded_seq_len, dim=-2, value=min_value)
                return mask[..., start:end, :]
            return mask

        # SDPA's is_causal=True would use local query offsets and would be wrong
        # for a query shard. Build an explicit global causal mask for the local rows.
        q_pos = torch.arange(start, end, device=query_states.device).unsqueeze(-1)
        k_pos = torch.arange(padded_seq_len, device=query_states.device).unsqueeze(0)
        effective_q_pos = q_pos.clamp_max(max(original_seq_len - 1, 0))
        blocked = (k_pos > effective_q_pos) | (k_pos >= original_seq_len)
        mask = torch.zeros((end - start, padded_seq_len), dtype=query_states.dtype, device=query_states.device)
        mask = mask.masked_fill(blocked, min_value)
        return mask.view(1, 1, end - start, padded_seq_len)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.state.ensure_initialized()
        if past_key_values is not None or not self.state.enabled:
            return self.attention(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )
        if ALL_ATTENTION_FUNCTIONS is None or apply_rotary_pos_emb is None or eager_attention_forward is None:
            raise RuntimeError("Qwen3.5 attention helpers could not be imported; cannot run context-parallel attention")
        if differentiable_all_gather is None:
            raise RuntimeError("torch.distributed.nn.functional.all_gather is required for context-parallel attention")

        original_seq_len = hidden_states.shape[1]
        padded_seq_len = self._padded_length(original_seq_len)
        hidden_states_padded = self._pad_sequence_tensor(hidden_states, padded_seq_len, dim=1, value=0.0)
        input_shape = hidden_states_padded.shape[:-1]
        start, end = self._local_range(original_seq_len)
        hidden_shape = (*input_shape, -1, self.attention.head_dim)

        query_states, gate = torch.chunk(
            self.attention.q_proj(hidden_states_padded).view(*input_shape, -1, self.attention.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.attention.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.attention.k_norm(self.attention.k_proj(hidden_states_padded).view(hidden_shape)).transpose(1, 2)
        value_states = self.attention.v_proj(hidden_states_padded).view(hidden_shape).transpose(1, 2)

        cos, sin = self._pad_position_embeddings(position_embeddings, padded_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        query_states = query_states[:, :, start:end, :].contiguous()
        gate = gate[:, start:end, :].contiguous()
        local_mask = self._local_attention_mask(
            attention_mask,
            query_states=query_states,
            start=start,
            end=end,
            original_seq_len=original_seq_len,
            padded_seq_len=padded_seq_len,
        )

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.attention.config._attn_implementation, eager_attention_forward
        )
        attn_output, _ = attention_interface(
            self.attention,
            query_states,
            key_states,
            value_states,
            local_mask,
            dropout=0.0 if not self.training else self.attention.attention_dropout,
            scaling=self.attention.scaling,
            is_causal=False,
            **kwargs,
        )

        local_shape = (hidden_states.shape[0], end - start, -1)
        attn_output = attn_output.reshape(*local_shape).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.attention.o_proj(attn_output)

        gathered = differentiable_all_gather(attn_output.contiguous(), group=self.state.group)
        if not isinstance(gathered, (tuple, list)):
            raise RuntimeError(f"Expected all_gather to return a tuple/list, got {type(gathered).__name__}")
        full_output = torch.cat(list(gathered), dim=1).contiguous()[:, :original_seq_len, :]

        if self.state.debug:
            print(
                f"[context_parallel][rank={get_rank()}][layer={self.layer_idx}] "
                f"input={tuple(hidden_states.shape)} padded_seq={padded_seq_len} local=({start},{end}) output={tuple(full_output.shape)}",
                flush=True,
            )
        return full_output, None


def _make_qwen35_streaming_linear_attention_forward(
    original_forward: Any,
    *,
    segment_tokens: int,
    debug: bool,
    layer_idx: int,
) -> Any:
    def streaming_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        cache_params: Any | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        # Keep inference/cached paths and packed-varlen paths on the exact upstream
        # implementation. The streaming path is for dense long-context training.
        if cache_params is not None or kwargs.get("cu_seq_lens_q") is not None or kwargs.get("seq_idx") is not None:
            return original_forward(
                hidden_states=hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                **kwargs,
            )

        batch_size, seq_len, _ = hidden_states.shape
        if seq_len <= segment_tokens:
            return original_forward(
                hidden_states=hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                **kwargs,
            )
        if apply_mask_to_padding_states is None:
            raise RuntimeError("Qwen3.5 apply_mask_to_padding_states could not be imported; cannot stream linear attention")

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        segment_outputs: list[torch.Tensor] = []
        recurrent_state: torch.Tensor | None = None
        conv_context: torch.Tensor | None = None
        conv_context_tokens = self.conv_kernel_size - 1
        num_segments = (seq_len + segment_tokens - 1) // segment_tokens
        for start in range(0, seq_len, segment_tokens):
            end = min(start + segment_tokens, seq_len)
            segment_hidden_states = hidden_states[:, start:end]
            segment_len = end - start

            # Stream the input projection and causal depthwise conv too. The conv
            # only needs the previous kernel_size-1 raw projected tokens; keeping
            # that tiny differentiable context preserves gradients across segment
            # boundaries without materializing full-sequence post-conv QKV.
            mixed_qkv_input = self.in_proj_qkv(segment_hidden_states).transpose(1, 2)
            if conv_context is not None:
                mixed_qkv_for_conv = torch.cat([conv_context, mixed_qkv_input], dim=-1)
            else:
                mixed_qkv_for_conv = mixed_qkv_input
            if self.causal_conv1d_fn is not None:
                mixed_qkv_segment = self.causal_conv1d_fn(
                    x=mixed_qkv_for_conv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=None,
                )
            else:
                mixed_qkv_segment = F.silu(self.conv1d(mixed_qkv_for_conv)[:, :, : mixed_qkv_for_conv.shape[-1]])
            if conv_context_tokens > 0:
                conv_context = mixed_qkv_for_conv[:, :, -conv_context_tokens:]
            mixed_qkv_segment = mixed_qkv_segment[:, :, -segment_len:].transpose(1, 2)

            query, key, value = torch.split(
                mixed_qkv_segment,
                [
                    self.key_dim,
                    self.key_dim,
                    self.value_dim,
                ],
                dim=-1,
            )

            query = query.reshape(batch_size, segment_len, -1, self.head_k_dim)
            key = key.reshape(batch_size, segment_len, -1, self.head_k_dim)
            value = value.reshape(batch_size, segment_len, -1, self.head_v_dim)

            beta = self.in_proj_b(segment_hidden_states).sigmoid()
            # If the model is loaded in fp16, without the .float() here, A might be -inf.
            a = self.in_proj_a(segment_hidden_states)
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
            if self.num_v_heads // self.num_k_heads > 1:
                query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
                key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

            need_final_state = end < seq_len
            segment_out, recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=need_final_state,
                use_qk_l2norm_in_kernel=True,
            )

            z_segment = self.in_proj_z(segment_hidden_states).reshape(-1, self.head_v_dim)
            segment_out = segment_out.reshape(-1, self.head_v_dim)
            segment_out = self.norm(segment_out, z_segment)
            segment_out = segment_out.reshape(batch_size, segment_len, -1)
            segment_outputs.append(self.out_proj(segment_out))

        output = torch.cat(segment_outputs, dim=1)
        if debug:
            debug_key = "_qwen35_linear_stream_debug_printed"
            debug_steps = int(os.environ.get("LINEAR_ATTENTION_STREAM_DEBUG_STEPS", "1"))
            printed = int(getattr(self, debug_key, 0))
            if printed < debug_steps:
                setattr(self, debug_key, printed + 1)
                print(
                    f"[linear_attention_stream][rank={get_rank()}][layer={layer_idx}] "
                    f"seq_len={seq_len} segment_tokens={segment_tokens} segments={num_segments} output={tuple(output.shape)}",
                    flush=True,
                )
        return output

    return streaming_forward


def patch_qwen35_linear_attention_for_streaming(
    model: nn.Module,
    *,
    segment_tokens: int,
    debug: bool = False,
) -> list[int]:
    if segment_tokens <= 0:
        raise ValueError(f"linear attention stream segment_tokens must be positive, got {segment_tokens}")
    # FLA's chunked gated-delta-rule uses a fixed 64-token chunk. Splitting on a
    # multiple-of-64 boundary avoids inserting virtual padded tokens between real
    # tokens and keeps the segmented recurrence numerically aligned with the full
    # call, except for the unavoidable final tail padding.
    if segment_tokens % 64 != 0:
        raise ValueError(
            f"linear attention stream segment_tokens must be a multiple of 64 for FLA chunk alignment, got {segment_tokens}"
        )

    text_model = get_qwen35_text_model(model)
    layer_types = get_qwen35_layer_types(model)
    patched: list[int] = []
    for idx, layer in enumerate(text_model.layers):
        if idx >= len(layer_types) or layer_types[idx] != "linear_attention":
            continue
        linear_attn = getattr(layer, "linear_attn", None)
        if linear_attn is None:
            raise AttributeError(f"Layer {idx} is linear_attention but has no .linear_attn module")
        if getattr(linear_attn, "_qwen35_linear_stream_enabled", False):
            patched.append(idx)
            continue
        original_forward = linear_attn.forward
        linear_attn.forward = MethodType(
            _make_qwen35_streaming_linear_attention_forward(
                original_forward,
                segment_tokens=segment_tokens,
                debug=debug,
                layer_idx=idx,
            ),
            linear_attn,
        )
        setattr(linear_attn, "_qwen35_linear_stream_enabled", True)
        setattr(linear_attn, "_qwen35_linear_stream_segment_tokens", segment_tokens)
        setattr(linear_attn, "_qwen35_linear_stream_original_forward", original_forward)
        patched.append(idx)

    rank0_print(
        f"[linear_attention_stream] segment_tokens={segment_tokens} patched_linear_attention_layers={patched}"
    )
    return patched


def patch_qwen35_full_attention_for_context_parallel(
    model: nn.Module,
    *,
    cp_size: int,
    backend: str,
    debug: bool = False,
    validate_numerics: bool = False,
) -> ContextParallelState:
    if backend != "local_ulysses":
        raise ValueError(f"Unsupported context-parallel backend for current prototype: {backend}")

    state = create_context_parallel_state(cp_size, debug=debug)
    if state.cp_size <= 1:
        rank0_print("[context_parallel] disabled because context_parallel_size <= 1")
        return state
    if validate_numerics:
        rank0_print("[context_parallel] numeric validation is not implemented yet; continuing with runtime smoke validation")

    text_model = get_qwen35_text_model(model)
    layer_types = get_qwen35_layer_types(model)
    patched: list[int] = []
    for idx, layer in enumerate(text_model.layers):
        if idx >= len(layer_types) or layer_types[idx] != "full_attention":
            continue
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise AttributeError(f"Layer {idx} is full_attention but has no .self_attn module")
        if isinstance(attention, Qwen35LocalQueryContextParallelAttention):
            patched.append(idx)
            continue
        layer.self_attn = Qwen35LocalQueryContextParallelAttention(attention, state, idx)
        patched.append(idx)

    rank0_print(
        f"[context_parallel] mode=full_attn_cp backend={backend} cp_size={state.cp_size} "
        f"patched_full_attention_layers={patched}"
    )
    return state
