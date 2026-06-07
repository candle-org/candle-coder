from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F


_DEFAULT_HANDOFF_TAG = 9317
_DEFAULT_LABEL_HALO_TAG = 19317
_BACKWARD_TAG_OFFSET = 1_000_000
_META_TAG_OFFSET = 2_000_000
_ACK_TAG_OFFSET = 3_000_000
_MAX_METADATA_DIMS = 16
_DTYPE_TO_CODE = {
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.float32: 3,
    torch.float64: 4,
    torch.complex64: 5,
    torch.complex128: 6,
    torch.int64: 7,
    torch.int32: 8,
    torch.int16: 9,
    torch.int8: 10,
    torch.uint8: 11,
    torch.bool: 12,
}
_CODE_TO_DTYPE = {code: dtype for dtype, code in _DTYPE_TO_CODE.items()}
_DEVICE_TYPE_TO_CODE = {
    "cpu": 1,
    "cuda": 2,
    "xpu": 3,
    "mps": 4,
}


@dataclass(frozen=True)
class SequenceShard:
    """Pure metadata for one contiguous shard of a sequence dimension."""

    rank: int
    world_size: int
    seq_len: int
    start: int
    end: int

    @property
    def local_len(self) -> int:
        return self.end - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.end)


@dataclass(frozen=True)
class PreviousRankChainHandoff:
    """Rank-local tensors for a previous-rank recurrent handoff chain.

    ``received_state`` is populated on every rank after rank 0 and should be used
    as that rank's initial recurrent state. ``receive_placeholder`` is the same
    destination placeholder so staged backward can request its auxiliary gradient.
    ``send_trigger`` is a zero-valued dependency over the chain's collective edges;
    include it as a zero-gradient root so every rank enters every edge backward in
    the same reverse order, including ranks that are nonparticipants for an edge.
    """

    received_state: torch.Tensor | None = None
    receive_placeholder: torch.Tensor | None = None
    send_trigger: torch.Tensor | None = None


def sequence_shard_for_rank(seq_len: int, world_size: int, rank: int) -> SequenceShard:
    """Return balanced contiguous sequence-shard metadata for rank."""

    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

    base = seq_len // world_size
    extra = seq_len % world_size
    local_len = base + (1 if rank < extra else 0)
    start = rank * base + min(rank, extra)
    return SequenceShard(rank=rank, world_size=world_size, seq_len=seq_len, start=start, end=start + local_len)


def sequence_shards(seq_len: int, world_size: int) -> list[SequenceShard]:
    """Return balanced contiguous sequence-shard metadata for every rank."""

    return [sequence_shard_for_rank(seq_len, world_size, rank) for rank in range(world_size)]


def shard_sequence_tensor(tensor: torch.Tensor, shard: SequenceShard, *, seq_dim: int = 1) -> torch.Tensor:
    """Narrow ``tensor`` to ``shard`` along ``seq_dim`` without copying when possible."""

    seq_dim = _normalize_dim(seq_dim, tensor.dim())
    if tensor.size(seq_dim) != shard.seq_len:
        raise ValueError(
            f"tensor sequence dimension has length {tensor.size(seq_dim)}, expected shard seq_len={shard.seq_len}"
        )
    return tensor.narrow(seq_dim, shard.start, shard.local_len)


def shard_sequence_tensor_for_rank(
    tensor: torch.Tensor,
    *,
    world_size: int,
    rank: int,
    seq_dim: int = 1,
) -> torch.Tensor:
    """Convenience wrapper that computes metadata then narrows ``tensor``."""

    seq_dim = _normalize_dim(seq_dim, tensor.dim())
    shard = sequence_shard_for_rank(tensor.size(seq_dim), world_size, rank)
    return shard_sequence_tensor(tensor, shard, seq_dim=seq_dim)


def concat_sequence_shards(shards: Iterable[torch.Tensor], *, seq_dim: int = 1) -> torch.Tensor:
    """Concatenate local sequence shards back along ``seq_dim``."""

    shard_list = list(shards)
    if not shard_list:
        raise ValueError("at least one shard tensor is required")
    seq_dim = _normalize_dim(seq_dim, shard_list[0].dim())
    return torch.cat(shard_list, dim=seq_dim)


def serial_recurrent_scan_reference(
    inputs: torch.Tensor,
    initial_state: torch.Tensor,
    step_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | torch.Tensor],
    *,
    seq_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a local serial recurrent scan.

    ``step_fn`` is called as ``step_fn(state, token_input)``. It may return either
    ``next_state`` or ``(output, next_state)``. Outputs are stacked along
    ``seq_dim``. This is intentionally local and serial: it is a correctness
    reference for later sequence-parallel scans, not a distributed implementation.
    """

    seq_dim = _normalize_dim(seq_dim, inputs.dim())
    state = initial_state
    outputs: list[torch.Tensor] = []
    for index in range(inputs.size(seq_dim)):
        token_input = inputs.select(seq_dim, index)
        result = step_fn(state, token_input)
        if isinstance(result, tuple):
            output, state = result
        else:
            state = result
            output = state
        outputs.append(output)

    if outputs:
        scanned = torch.stack(outputs, dim=seq_dim)
    else:
        out_shape = list(initial_state.shape)
        out_shape.insert(seq_dim, 0)
        scanned = initial_state.new_empty(out_shape)
    return scanned, state


def toy_gated_delta_matrix_step(
    state: torch.Tensor,
    token: torch.Tensor,
    *,
    w_key: torch.Tensor,
    w_value: torch.Tensor,
    w_gate: torch.Tensor,
    w_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A tiny matrix-state recurrent step used to validate SP handoff math.

    This is not Qwen3.5's linear-attention kernel.  It is deliberately small CPU
    math with a Qwen-adjacent state shape: ``state`` is ``[batch, heads,
    state_dim, value_dim]`` and each token updates that matrix state before
    producing a token output.
    """

    if state.dim() != 4:
        raise ValueError(f"state must have shape [batch, heads, state_dim, value_dim], got {tuple(state.shape)}")
    if token.dim() != 2:
        raise ValueError(f"token must have shape [batch, model_dim], got {tuple(token.shape)}")
    batch, heads, state_dim, value_dim = state.shape
    token_batch, model_dim = token.shape
    if token_batch != batch:
        raise ValueError(f"token batch {token_batch} does not match state batch {batch}")
    expected_key = (model_dim, heads * state_dim)
    expected_value = (model_dim, heads * value_dim)
    expected_gate = (model_dim, heads)
    expected_out = (heads * value_dim, model_dim)
    if tuple(w_key.shape) != expected_key:
        raise ValueError(f"w_key must have shape {expected_key}, got {tuple(w_key.shape)}")
    if tuple(w_value.shape) != expected_value:
        raise ValueError(f"w_value must have shape {expected_value}, got {tuple(w_value.shape)}")
    if tuple(w_gate.shape) != expected_gate:
        raise ValueError(f"w_gate must have shape {expected_gate}, got {tuple(w_gate.shape)}")
    if tuple(w_out.shape) != expected_out:
        raise ValueError(f"w_out must have shape {expected_out}, got {tuple(w_out.shape)}")

    key = (token @ w_key).reshape(batch, heads, state_dim)
    value = (token @ w_value).reshape(batch, heads, value_dim)
    gate = torch.sigmoid(token @ w_gate).reshape(batch, heads, 1, 1)
    candidate = torch.einsum("bhs,bhv->bhsv", key, value)
    next_state = gate * state + (1.0 - gate) * candidate
    output_heads = torch.einsum("bhsv,bhs->bhv", next_state, key)
    output = output_heads.reshape(batch, heads * value_dim) @ w_out
    return output, next_state


def toy_gated_delta_matrix_scan(
    inputs: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    w_key: torch.Tensor,
    w_value: torch.Tensor,
    w_gate: torch.Tensor,
    w_out: torch.Tensor,
    seq_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``toy_gated_delta_matrix_step`` over a sequence dimension."""

    def step_fn(state: torch.Tensor, token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return toy_gated_delta_matrix_step(
            state,
            token,
            w_key=w_key,
            w_value=w_value,
            w_gate=w_gate,
            w_out=w_out,
        )

    return serial_recurrent_scan_reference(inputs, initial_state, step_fn, seq_dim=seq_dim)


def toy_sequence_sharded_decoder_layer(
    inputs: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    rec_w_key: torch.Tensor,
    rec_w_value: torch.Tensor,
    rec_w_gate: torch.Tensor,
    rec_w_out: torch.Tensor,
    mlp_w1: torch.Tensor,
    mlp_b1: torch.Tensor,
    mlp_w2: torch.Tensor,
    mlp_b2: torch.Tensor,
    seq_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A local toy decoder layer for sequence-sharded correctness tests.

    The helper intentionally performs only local-token operations plus the toy
    recurrent scan. It does not communicate or reconstruct a full sequence.
    """

    seq_dim = _normalize_dim(seq_dim, inputs.dim())
    if inputs.dim() != 3:
        raise ValueError(f"inputs must have shape [batch, seq, model_dim] up to seq_dim, got {tuple(inputs.shape)}")
    model_dim = inputs.shape[-1]
    if tuple(ln_weight.shape) != (model_dim,):
        raise ValueError(f"ln_weight must have shape {(model_dim,)}, got {tuple(ln_weight.shape)}")
    if tuple(ln_bias.shape) != (model_dim,):
        raise ValueError(f"ln_bias must have shape {(model_dim,)}, got {tuple(ln_bias.shape)}")
    if tuple(mlp_w1.shape)[0] != model_dim:
        raise ValueError(f"mlp_w1 first dimension must be model_dim={model_dim}, got {tuple(mlp_w1.shape)}")
    mlp_dim = mlp_w1.shape[1]
    if tuple(mlp_b1.shape) != (mlp_dim,):
        raise ValueError(f"mlp_b1 must have shape {(mlp_dim,)}, got {tuple(mlp_b1.shape)}")
    if tuple(mlp_w2.shape) != (mlp_dim, model_dim):
        raise ValueError(f"mlp_w2 must have shape {(mlp_dim, model_dim)}, got {tuple(mlp_w2.shape)}")
    if tuple(mlp_b2.shape) != (model_dim,):
        raise ValueError(f"mlp_b2 must have shape {(model_dim,)}, got {tuple(mlp_b2.shape)}")

    normed = F.layer_norm(inputs, (model_dim,), ln_weight, ln_bias)
    rec_out, final_state = toy_gated_delta_matrix_scan(
        normed,
        initial_state,
        w_key=rec_w_key,
        w_value=rec_w_value,
        w_gate=rec_w_gate,
        w_out=rec_w_out,
        seq_dim=seq_dim,
    )
    mlp = F.gelu(normed @ mlp_w1 + mlp_b1) @ mlp_w2 + mlp_b2
    hidden = inputs + rec_out + mlp
    return hidden, final_state


def exchange_right_label_halo(
    local_labels: torch.Tensor,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
    tag: int = _DEFAULT_LABEL_HALO_TAG,
) -> torch.Tensor | None:
    """Return the first label from the next sequence shard.

    ``local_labels`` is a rank-local contiguous label shard with shape
    ``[batch, local_seq]``.  For shifted causal-LM loss, the final local token on
    every non-final rank is trained against the first label of the next rank. The
    final global token has no next-token target and should be ignored by the
    caller.

    This helper moves only one token per batch across the boundary; it never
    gathers the full sequence. The returned halo has shape ``[batch]`` on all
    non-final ranks and is ``None`` on the final rank.
    """

    if local_labels.dim() != 2:
        raise ValueError(f"local_labels must have shape [batch, local_seq], got {tuple(local_labels.shape)}")
    if rank is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when rank is not provided")
        rank = dist.get_rank(group=group)
    if world_size is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when world_size is not provided")
        world_size = dist.get_world_size(group=group)
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if world_size == 1:
        return None
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized for multi-rank label halo exchange")
    if local_labels.size(1) == 0:
        raise ValueError("empty local label shards are not supported for halo exchange")

    batch = local_labels.size(0)
    if rank < world_size - 1:
        right_halo = torch.empty(batch, dtype=local_labels.dtype, device=local_labels.device)
        recv_req = _p2p_irecv(right_halo, group=group, group_src=rank + 1, tag=tag)
    else:
        right_halo = None
        recv_req = None

    if rank > 0:
        send_req = _p2p_isend(local_labels[:, 0].contiguous(), group=group, group_dst=rank - 1, tag=tag)
    else:
        send_req = None

    if recv_req is not None:
        recv_req.wait()
    if send_req is not None:
        send_req.wait()
    return right_halo


def collective_right_label_halo(
    local_labels: torch.Tensor,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
) -> torch.Tensor | None:
    """Return the next shard's first label using all-rank collectives only.

    This is the NCCL-safe counterpart to :func:`exchange_right_label_halo`.
    It first all-gathers small metadata so shape/dtype/device disagreements fail
    deterministically before the data collective. It then all-gathers one label
    per batch from every rank that has a non-empty local sequence shard, using a
    dummy contribution for empty shards. Non-final ranks receive the immediate
    next rank's first-label vector when that rank has one; otherwise they receive
    ``None``. ``rank`` and ``world_size`` are ranks within ``group``. All ranks in
    the group must call this helper in the same order.
    """

    supplied_rank = None if rank is None else int(rank)
    supplied_world_size = None if world_size is None else int(world_size)
    distributed_ready = dist.is_available() and dist.is_initialized()

    if not distributed_ready:
        if local_labels.dim() != 2:
            raise ValueError(f"local_labels must have shape [batch, local_seq], got {tuple(local_labels.shape)}")
        if supplied_world_size is not None and supplied_world_size <= 0:
            raise ValueError(f"world_size must be positive, got {supplied_world_size}")
        if supplied_rank is not None and supplied_world_size is not None and not 0 <= supplied_rank < supplied_world_size:
            raise ValueError(f"rank must be in [0, {supplied_world_size}), got {supplied_rank}")
        if supplied_world_size == 1:
            return None
        if supplied_rank is None:
            raise RuntimeError("torch.distributed must be initialized when rank is not provided")
        if supplied_world_size is None:
            raise RuntimeError("torch.distributed must be initialized when world_size is not provided")
        raise RuntimeError("torch.distributed must be initialized for multi-rank collective label halo exchange")

    actual_rank = int(dist.get_rank(group=group))
    actual_world_size = int(dist.get_world_size(group=group))
    if actual_world_size <= 0:
        raise RuntimeError(f"torch.distributed returned invalid world_size {actual_world_size}")
    resolved_rank = actual_rank if supplied_rank is None else supplied_rank
    resolved_world_size = actual_world_size if supplied_world_size is None else supplied_world_size

    if actual_world_size == 1:
        if local_labels.dim() != 2:
            raise ValueError(f"local_labels must have shape [batch, local_seq], got {tuple(local_labels.shape)}")
        if resolved_rank != actual_rank or resolved_world_size != actual_world_size:
            raise RuntimeError(
                "collective_right_label_halo metadata mismatch: "
                f"supplied rank/world_size=({resolved_rank}, {resolved_world_size}) but actual is "
                f"({actual_rank}, {actual_world_size})"
            )
        return None

    backend = str(dist.get_backend(group=group)).lower()
    if "nccl" in backend:
        if local_labels.is_cuda:
            metadata_device = local_labels.device
        elif torch.cuda.is_available():
            metadata_device = torch.device("cuda", torch.cuda.current_device())
        else:
            raise RuntimeError("collective_right_label_halo requires CUDA labels when the backend is NCCL")
    else:
        metadata_device = torch.device("cpu")

    shape_ok = int(local_labels.dim() == 2)
    batch = int(local_labels.size(0)) if local_labels.dim() >= 1 else -1
    dtype_code = _DTYPE_TO_CODE.get(local_labels.dtype, -1)
    device_type_code = _DEVICE_TYPE_TO_CODE.get(local_labels.device.type, -1)
    has_first_label = int(local_labels.dim() >= 2 and local_labels.size(1) > 0)
    nccl_label_device_ok = int("nccl" not in backend or local_labels.is_cuda)
    local_meta = torch.tensor(
        [
            int(resolved_rank),
            int(resolved_world_size),
            int(shape_ok),
            int(batch),
            int(dtype_code),
            int(device_type_code),
            int(has_first_label),
            int(nccl_label_device_ok),
        ],
        dtype=torch.long,
        device=metadata_device,
    )
    gathered_meta = [torch.empty_like(local_meta) for _ in range(actual_world_size)]
    dist.all_gather(gathered_meta, local_meta, group=group)

    peer_has_first_label: list[bool] = []
    mismatches: list[str] = []
    for peer_rank, peer_meta_tensor in enumerate(gathered_meta):
        (
            peer_rank_value,
            peer_world_size,
            peer_shape_ok,
            peer_batch,
            peer_dtype,
            peer_device_type,
            peer_has_first,
            peer_nccl_label_device_ok,
        ) = [int(value) for value in peer_meta_tensor.cpu().tolist()]
        peer_has_first_label.append(bool(peer_has_first))
        if peer_rank_value != peer_rank:
            mismatches.append(f"rank {peer_rank} supplied rank {peer_rank_value}")
        if peer_world_size != actual_world_size:
            mismatches.append(f"rank {peer_rank} supplied world_size {peer_world_size}, expected {actual_world_size}")
        if peer_shape_ok != 1:
            mismatches.append(f"rank {peer_rank} local_labels must have shape [batch, local_seq]")
        if shape_ok and peer_shape_ok == 1 and peer_batch != batch:
            mismatches.append(f"rank {peer_rank} batch {peer_batch}, expected {batch}")
        if peer_dtype == -1:
            mismatches.append(f"rank {peer_rank} has unsupported label dtype")
        elif dtype_code != -1 and peer_dtype != dtype_code:
            mismatches.append(f"rank {peer_rank} dtype code {peer_dtype}, expected {dtype_code}")
        if peer_device_type == -1:
            mismatches.append(f"rank {peer_rank} has unsupported device type")
        elif device_type_code != -1 and peer_device_type != device_type_code:
            mismatches.append(f"rank {peer_rank} device type code {peer_device_type}, expected {device_type_code}")
        if peer_has_first not in (0, 1):
            mismatches.append(f"rank {peer_rank} invalid first-label validity flag {peer_has_first}")
        if peer_nccl_label_device_ok != 1:
            mismatches.append(f"rank {peer_rank} requires CUDA labels when the backend is NCCL")
    if dtype_code == -1:
        mismatches.append(f"rank {actual_rank} has unsupported label dtype {local_labels.dtype}")
    if device_type_code == -1:
        mismatches.append(f"rank {actual_rank} has unsupported device type {local_labels.device.type}")
    if nccl_label_device_ok != 1:
        mismatches.append(f"rank {actual_rank} requires CUDA labels when the backend is NCCL")
    if mismatches:
        raise RuntimeError(
            "collective_right_label_halo metadata mismatch on rank "
            f"{actual_rank}: local={tuple(int(value) for value in local_meta.cpu().tolist())}; mismatches={mismatches}"
        )

    data_device = local_labels.device if "nccl" in backend else torch.device("cpu")
    if has_first_label:
        first_local_label = local_labels[:, 0].contiguous()
    else:
        first_local_label = torch.zeros(batch, dtype=local_labels.dtype, device=local_labels.device)
    if first_local_label.device != data_device:
        first_local_label = first_local_label.to(data_device)
    gathered = [torch.empty_like(first_local_label) for _ in range(actual_world_size)]
    dist.all_gather(gathered, first_local_label, group=group)
    if actual_rank < actual_world_size - 1 and peer_has_first_label[actual_rank + 1]:
        halo = gathered[actual_rank + 1]
        if halo.device != local_labels.device:
            halo = halo.to(local_labels.device)
        return halo
    return None


def shifted_labels_for_sequence_shard(
    local_labels: torch.Tensor,
    *,
    shard: SequenceShard,
    right_label_halo: torch.Tensor | None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Build local shifted next-token targets for one sequence shard."""

    if local_labels.dim() != 2:
        raise ValueError(f"local_labels must have shape [batch, local_seq], got {tuple(local_labels.shape)}")
    if local_labels.size(1) != shard.local_len:
        raise ValueError(f"local label length {local_labels.size(1)} does not match shard.local_len={shard.local_len}")
    targets = torch.full_like(local_labels, int(ignore_index))
    if shard.local_len == 0:
        return targets
    if shard.local_len > 1:
        targets[:, :-1] = local_labels[:, 1:]
    if shard.end < shard.seq_len:
        if right_label_halo is None:
            raise ValueError("right_label_halo is required for a non-final sequence shard")
        if right_label_halo.dim() != 1 or right_label_halo.size(0) != local_labels.size(0):
            raise ValueError(
                f"right_label_halo must have shape [batch={local_labels.size(0)}], got {tuple(right_label_halo.shape)}"
            )
        targets[:, -1] = right_label_halo.to(dtype=local_labels.dtype, device=local_labels.device)
    else:
        if right_label_halo is not None:
            raise ValueError("right_label_halo must be None for the final sequence shard")
        targets[:, -1] = int(ignore_index)
    return targets


def sequence_sharded_shifted_lm_loss(
    local_hidden: torch.Tensor,
    local_labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    shard: SequenceShard,
    right_label_halo: torch.Tensor | None,
    lm_head_bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_tokens: int | None = None,
    group: Any = None,
) -> torch.Tensor:
    """Compute mean shifted causal-LM loss from a local sequence shard.

    The helper never reconstructs full-sequence hidden states or logits. It builds
    local next-token targets with ``right_label_halo`` for the boundary token,
    computes local cross-entropy in optional token chunks, then all-reduces the
    summed numerator and valid-token denominator so every rank receives the same
    global mean loss.
    """

    if local_hidden.dim() != 3:
        raise ValueError(f"local_hidden must have shape [batch, local_seq, hidden], got {tuple(local_hidden.shape)}")
    if local_labels.dim() != 2:
        raise ValueError(f"local_labels must have shape [batch, local_seq], got {tuple(local_labels.shape)}")
    if local_hidden.shape[:2] != local_labels.shape:
        raise ValueError(
            f"local_hidden batch/seq {tuple(local_hidden.shape[:2])} does not match labels {tuple(local_labels.shape)}"
        )
    if local_hidden.size(1) != shard.local_len:
        raise ValueError(f"local hidden length {local_hidden.size(1)} does not match shard.local_len={shard.local_len}")
    if lm_head_weight.dim() != 2:
        raise ValueError(f"lm_head_weight must have shape [vocab, hidden], got {tuple(lm_head_weight.shape)}")
    if lm_head_weight.size(1) != local_hidden.size(-1):
        raise ValueError(
            f"lm_head hidden dim {lm_head_weight.size(1)} does not match local_hidden dim {local_hidden.size(-1)}"
        )
    if lm_head_bias is not None and tuple(lm_head_bias.shape) != (lm_head_weight.size(0),):
        raise ValueError(f"lm_head_bias must have shape {(lm_head_weight.size(0),)}, got {tuple(lm_head_bias.shape)}")
    if chunk_tokens is not None and chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive when provided, got {chunk_tokens}")

    targets = shifted_labels_for_sequence_shard(
        local_labels,
        shard=shard,
        right_label_halo=right_label_halo,
        ignore_index=ignore_index,
    )
    flat_hidden = local_hidden.reshape(-1, local_hidden.size(-1))
    flat_targets = targets.reshape(-1)
    reduction_dtype = torch.float64 if local_hidden.dtype == torch.float64 else torch.float32
    weight_for_loss = lm_head_weight.to(dtype=reduction_dtype)
    bias_for_loss = lm_head_bias.to(dtype=reduction_dtype) if lm_head_bias is not None else None
    loss_sum = local_hidden.new_zeros((), dtype=reduction_dtype)
    valid_count = (flat_targets != int(ignore_index)).sum().to(dtype=reduction_dtype, device=local_hidden.device)

    step = flat_hidden.size(0) if chunk_tokens is None else int(chunk_tokens)
    for start in range(0, flat_hidden.size(0), step):
        end = min(start + step, flat_hidden.size(0))
        chunk_targets = flat_targets[start:end]
        if not torch.any(chunk_targets != int(ignore_index)):
            continue
        logits = F.linear(flat_hidden[start:end].to(dtype=reduction_dtype), weight_for_loss, bias_for_loss)
        loss_sum = loss_sum + F.cross_entropy(logits, chunk_targets, ignore_index=ignore_index, reduction="sum")

    if valid_count.item() == 0:
        # Keep the zero-loss path connected to all differentiable inputs so
        # callers can still run backward and receive explicit zero gradients.
        loss_sum = loss_sum + local_hidden.sum() * 0.0 + lm_head_weight.sum() * 0.0
        if lm_head_bias is not None:
            loss_sum = loss_sum + lm_head_bias.sum() * 0.0

    stats = torch.stack([loss_sum.detach(), valid_count.detach()])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
    if stats[1].item() == 0:
        return loss_sum * 0.0
    differentiable_loss = loss_sum / stats[1]
    reported_loss = stats[0] / stats[1]
    return differentiable_loss + (reported_loss - differentiable_loss).detach()



def _p2p_isend(tensor: torch.Tensor, *, group: Any, group_dst: int, tag: int) -> Any:
    try:
        return dist.isend(tensor, group=group, group_dst=int(group_dst), tag=int(tag))
    except TypeError:
        return dist.isend(tensor, dst=_global_rank_from_group_rank(group, group_dst), group=group, tag=int(tag))


def _p2p_irecv(tensor: torch.Tensor, *, group: Any, group_src: int, tag: int) -> Any:
    try:
        return dist.irecv(tensor, group=group, group_src=int(group_src), tag=int(tag))
    except TypeError:
        return dist.irecv(tensor, src=_global_rank_from_group_rank(group, group_src), group=group, tag=int(tag))


def _tensor_metadata(tensor: torch.Tensor) -> tuple[int, tuple[int, ...]]:
    dtype_code = _DTYPE_TO_CODE.get(tensor.dtype)
    if dtype_code is None:
        raise RuntimeError(f"unsupported recurrent handoff dtype for metadata validation: {tensor.dtype}")
    if tensor.dim() > _MAX_METADATA_DIMS:
        raise RuntimeError(f"tensor rank {tensor.dim()} exceeds metadata limit {_MAX_METADATA_DIMS}")
    return dtype_code, tuple(int(size) for size in tensor.shape)


def _metadata_to_tensor(metadata: tuple[int, tuple[int, ...]], *, device: torch.device | None = None) -> torch.Tensor:
    dtype_code, shape = metadata
    values = [int(dtype_code), len(shape), *[int(size) for size in shape]]
    values.extend([0] * (_MAX_METADATA_DIMS + 2 - len(values)))
    return torch.tensor(values, dtype=torch.long, device=device)


def _tensor_to_metadata(tensor: torch.Tensor) -> tuple[int, tuple[int, ...]]:
    values = [int(value) for value in tensor.cpu().tolist()]
    dtype_code = values[0]
    ndim = values[1]
    if dtype_code not in _CODE_TO_DTYPE:
        raise RuntimeError(f"received unsupported dtype code in recurrent handoff metadata: {dtype_code}")
    if ndim < 0 or ndim > _MAX_METADATA_DIMS:
        raise RuntimeError(f"received invalid tensor rank in recurrent handoff metadata: {ndim}")
    return dtype_code, tuple(values[2 : 2 + ndim])


def _send_tensor_metadata(tensor: torch.Tensor, group_dst: int, group: Any, tag: int) -> None:
    _p2p_isend(_metadata_to_tensor(_tensor_metadata(tensor)), group=group, group_dst=group_dst, tag=tag).wait()


def _recv_tensor_metadata(group_src: int, group: Any, tag: int) -> tuple[int, tuple[int, ...]]:
    metadata_tensor = torch.empty(_MAX_METADATA_DIMS + 2, dtype=torch.long)
    _p2p_irecv(metadata_tensor, group=group, group_src=group_src, tag=tag).wait()
    return _tensor_to_metadata(metadata_tensor)


def _send_ack(ok: bool, *, group_dst: int, group: Any, tag: int) -> None:
    _p2p_isend(torch.tensor([1 if ok else 0], dtype=torch.long), group=group, group_dst=group_dst, tag=tag).wait()


def _recv_ack(*, group_src: int, group: Any, tag: int) -> None:
    ack = torch.empty(1, dtype=torch.long)
    _p2p_irecv(ack, group=group, group_src=group_src, tag=tag).wait()
    if int(ack.item()) != 1:
        raise RuntimeError("peer rejected recurrent handoff metadata")


class _ChainEdgeCollectiveRecurrentHandoff(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        state_or_placeholder: torch.Tensor,
        src_rank: int,
        dst_rank: int,
        rank: int,
        world_size: int,
        group: Any,
        handoff_id: int,
    ) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before previous_rank_collective_chain_handoff")
        actual_rank = int(dist.get_rank(group=group))
        actual_world_size = int(dist.get_world_size(group=group))
        src_rank = int(src_rank)
        dst_rank = int(dst_rank)
        rank = int(rank)
        world_size = int(world_size)
        if actual_rank != rank or actual_world_size != world_size:
            raise RuntimeError(
                "previous-rank collective chain handoff rank/world_size mismatch: "
                f"supplied ({rank}, {world_size}) but torch.distributed returned ({actual_rank}, {actual_world_size})"
            )
        if world_size < 2:
            raise RuntimeError(f"previous-rank collective chain handoff requires at least two ranks, got {world_size}")
        if src_rank == dst_rank:
            raise ValueError("collective recurrent chain handoff: src_rank and dst_rank must differ")
        if not 0 <= src_rank < world_size:
            raise ValueError(f"collective recurrent chain handoff: src_rank must be in [0, {world_size}), got {src_rank}")
        if not 0 <= dst_rank < world_size:
            raise ValueError(f"collective recurrent chain handoff: dst_rank must be in [0, {world_size}), got {dst_rank}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        if not state_or_placeholder.requires_grad:
            raise RuntimeError(
                "state/placeholder must require grad on every rank so backward enters the collective chain handoff edge"
            )
        backend = str(dist.get_backend(group=group)).lower()
        if "nccl" in backend and not state_or_placeholder.is_cuda:
            raise RuntimeError("previous_rank_collective_chain_handoff requires CUDA tensors when the backend is NCCL")

        _collective_validate_metadata(
            state_or_placeholder,
            rank=rank,
            world_size=world_size,
            src_rank=src_rank,
            dst_rank=dst_rank,
            handoff_id=int(handoff_id),
            group=group,
            label="collective recurrent chain handoff forward",
        )
        send_tensor = state_or_placeholder.detach().contiguous() if rank == src_rank else torch.zeros_like(state_or_placeholder)
        gathered = [torch.empty_like(send_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, send_tensor, group=group)

        ctx.src_rank = src_rank
        ctx.dst_rank = dst_rank
        ctx.rank = rank
        ctx.world_size = world_size
        ctx.group = group
        ctx.handoff_id = int(handoff_id)
        if rank == dst_rank:
            return gathered[src_rank]
        return torch.zeros_like(state_or_placeholder)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None]:  # type: ignore[override]
        _collective_validate_metadata(
            grad_output,
            rank=ctx.rank,
            world_size=ctx.world_size,
            src_rank=ctx.src_rank,
            dst_rank=ctx.dst_rank,
            handoff_id=ctx.handoff_id,
            group=ctx.group,
            label="collective recurrent chain handoff backward",
        )
        contribution = grad_output.detach().contiguous() if ctx.rank == ctx.dst_rank else torch.zeros_like(grad_output)
        dist.all_reduce(contribution, op=dist.ReduceOp.SUM, group=ctx.group)
        if ctx.rank == ctx.src_rank:
            return contribution, None, None, None, None, None, None, None
        return torch.zeros_like(grad_output), None, None, None, None, None, None, None


class _ChainCollectiveRecurrentHandoff(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        local_final_state: torch.Tensor,
        receive_placeholder: torch.Tensor,
        rank: int,
        world_size: int,
        group: Any,
        handoff_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before previous_rank_collective_chain_handoff")
        actual_rank = int(dist.get_rank(group=group))
        actual_world_size = int(dist.get_world_size(group=group))
        rank = int(rank)
        world_size = int(world_size)
        if actual_rank != rank or actual_world_size != world_size:
            raise RuntimeError(
                "previous-rank collective chain handoff rank/world_size mismatch: "
                f"supplied ({rank}, {world_size}) but torch.distributed returned ({actual_rank}, {actual_world_size})"
            )
        if world_size < 2:
            raise RuntimeError(f"previous-rank collective chain handoff requires at least two ranks, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        if not local_final_state.requires_grad:
            raise RuntimeError(
                "local_final_state must require grad on every rank so backward enters the collective chain handoff"
            )
        if rank > 0 and not receive_placeholder.requires_grad:
            raise RuntimeError(
                "receive_placeholder must require grad on destination ranks so staged backward can traverse the chain handoff"
            )
        backend = str(dist.get_backend(group=group)).lower()
        if "nccl" in backend:
            if not local_final_state.is_cuda:
                raise RuntimeError("previous_rank_collective_chain_handoff requires CUDA tensors when the backend is NCCL")
            if rank > 0 and not receive_placeholder.is_cuda:
                raise RuntimeError("previous_rank_collective_chain_handoff requires CUDA placeholders when the backend is NCCL")

        received_state = torch.zeros_like(local_final_state)
        for edge_src in range(world_size - 1):
            edge_dst = edge_src + 1
            if rank == edge_src:
                edge_tensor = local_final_state
            elif rank == edge_dst:
                edge_tensor = receive_placeholder
            else:
                edge_tensor = local_final_state
            _collective_validate_metadata(
                edge_tensor,
                rank=rank,
                world_size=world_size,
                src_rank=edge_src,
                dst_rank=edge_dst,
                handoff_id=int(handoff_id),
                group=group,
                label="collective recurrent chain handoff forward",
            )
            send_tensor = edge_tensor.detach().contiguous() if rank == edge_src else torch.zeros_like(edge_tensor)
            gathered = [torch.empty_like(send_tensor) for _ in range(world_size)]
            dist.all_gather(gathered, send_tensor, group=group)
            if rank == edge_dst:
                received_state = gathered[edge_src]

        ctx.rank = rank
        ctx.world_size = world_size
        ctx.group = group
        ctx.handoff_id = int(handoff_id)
        ctx.save_for_backward(local_final_state.detach())
        send_trigger = torch.zeros_like(local_final_state)
        return received_state, send_trigger

    @staticmethod
    def backward(
        ctx: Any,
        grad_received_state: torch.Tensor | None,
        grad_send_trigger: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:  # type: ignore[override]
        (template,) = ctx.saved_tensors
        grad_local_final_state = torch.zeros_like(template)
        grad_receive_placeholder = torch.zeros_like(template)
        for edge_src in range(ctx.world_size - 2, -1, -1):
            edge_dst = edge_src + 1
            if ctx.rank == edge_dst and grad_received_state is not None:
                contribution = grad_received_state.detach().contiguous()
            else:
                contribution = torch.zeros_like(template)
            _collective_validate_metadata(
                contribution,
                rank=ctx.rank,
                world_size=ctx.world_size,
                src_rank=edge_src,
                dst_rank=edge_dst,
                handoff_id=ctx.handoff_id,
                group=ctx.group,
                label="collective recurrent chain handoff backward",
            )
            dist.all_reduce(contribution, op=dist.ReduceOp.SUM, group=ctx.group)
            if ctx.rank == edge_src:
                grad_local_final_state = grad_local_final_state + contribution
        return grad_local_final_state, grad_receive_placeholder, None, None, None, None


class _TwoRankCollectiveRecurrentHandoff(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        state_or_placeholder: torch.Tensor,
        src_rank: int,
        dst_rank: int,
        group: Any,
        handoff_id: int,
    ) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before collective_recurrent_state_handoff")
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        if world_size != 2:
            raise RuntimeError(f"collective_recurrent_state_handoff currently supports exactly two ranks, got {world_size}")
        if not state_or_placeholder.requires_grad:
            raise RuntimeError(
                "state/placeholder must require grad on both ranks so backward enters the collective handoff primitive"
            )
        backend = str(dist.get_backend(group=group)).lower()
        if "nccl" in backend and not state_or_placeholder.is_cuda:
            raise RuntimeError("collective_recurrent_state_handoff requires CUDA tensors when the backend is NCCL")

        # Validate the logical call metadata with a collective before local
        # endpoint checks.  This lets mismatched endpoint/id arguments fail on all
        # ranks together instead of one rank raising while its peer waits in the
        # next collective.
        _collective_validate_metadata(
            state_or_placeholder,
            rank=rank,
            world_size=world_size,
            src_rank=int(src_rank),
            dst_rank=int(dst_rank),
            handoff_id=int(handoff_id),
            group=group,
            label="collective recurrent handoff forward",
        )
        _validate_collective_handoff_endpoints(
            rank=rank,
            world_size=world_size,
            src_rank=int(src_rank),
            dst_rank=int(dst_rank),
            label="collective recurrent handoff forward",
        )
        send_tensor = state_or_placeholder.detach().contiguous() if rank == src_rank else torch.zeros_like(state_or_placeholder)
        gathered = [torch.empty_like(send_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, send_tensor, group=group)

        ctx.src_rank = int(src_rank)
        ctx.dst_rank = int(dst_rank)
        ctx.group = group
        ctx.rank = int(rank)
        ctx.world_size = int(world_size)
        ctx.handoff_id = int(handoff_id)
        ctx.backend = backend

        if rank == src_rank:
            return torch.zeros_like(state_or_placeholder)
        return gathered[int(src_rank)]

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None]:  # type: ignore[override]
        _collective_validate_metadata(
            grad_output,
            rank=ctx.rank,
            world_size=ctx.world_size,
            src_rank=ctx.src_rank,
            dst_rank=ctx.dst_rank,
            handoff_id=ctx.handoff_id,
            group=ctx.group,
            label="collective recurrent handoff backward",
        )
        contribution = grad_output.detach().contiguous() if ctx.rank == ctx.dst_rank else torch.zeros_like(grad_output)
        dist.all_reduce(contribution, op=dist.ReduceOp.SUM, group=ctx.group)
        if ctx.rank == ctx.src_rank:
            return contribution, None, None, None, None
        return torch.zeros_like(grad_output), None, None, None, None


class _TwoRankRecurrentHandoff(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        state_or_placeholder: torch.Tensor,
        src_rank: int,
        dst_rank: int,
        group: Any,
        tag: int,
    ) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before recurrent_state_handoff")
        if src_rank == dst_rank:
            raise ValueError("src_rank and dst_rank must differ")
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        if world_size < 2:
            raise RuntimeError(f"recurrent_state_handoff requires at least two ranks, got {world_size}")
        if rank not in (src_rank, dst_rank):
            raise RuntimeError(f"rank {rank} is not a participant in handoff {src_rank}->{dst_rank}")
        if not state_or_placeholder.requires_grad:
            raise RuntimeError(
                "state/placeholder must require grad on both ranks so backward enters the handoff primitive"
            )
        backend = str(dist.get_backend(group=group)).lower()
        if "nccl" in backend:
            raise RuntimeError(
                "recurrent_state_handoff currently requires a tag-aware CPU/Gloo-style backend; NCCL tags are unsupported"
            )

        ctx.src_rank = src_rank
        ctx.dst_rank = dst_rank
        ctx.group = group
        ctx.rank = rank
        ctx.tag = int(tag)

        if rank == src_rank:
            send_tensor = state_or_placeholder.detach().contiguous()
            _send_tensor_metadata(send_tensor, dst_rank, group, ctx.tag + _META_TAG_OFFSET)
            _recv_ack(group_src=dst_rank, group=group, tag=ctx.tag + _ACK_TAG_OFFSET)
            _p2p_isend(send_tensor, group=group, group_dst=dst_rank, tag=ctx.tag).wait()
            # The source output is a zero trigger. The source loss must include it
            # (for example ``loss = loss + trigger.sum() * 0``) so autograd enters
            # backward and can receive the remote gradient from dst_rank.
            return torch.zeros_like(state_or_placeholder)

        expected_metadata = _recv_tensor_metadata(src_rank, group, ctx.tag + _META_TAG_OFFSET)
        actual_metadata = _tensor_metadata(state_or_placeholder)
        if expected_metadata != actual_metadata:
            _send_ack(False, group_dst=src_rank, group=group, tag=ctx.tag + _ACK_TAG_OFFSET)
            raise RuntimeError(
                f"destination placeholder metadata {actual_metadata} does not match source state metadata {expected_metadata}"
            )
        _send_ack(True, group_dst=src_rank, group=group, tag=ctx.tag + _ACK_TAG_OFFSET)
        recv_tensor = torch.empty_like(state_or_placeholder)
        _p2p_irecv(recv_tensor, group=group, group_src=src_rank, tag=ctx.tag).wait()
        return recv_tensor

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None]:  # type: ignore[override]
        backward_tag = int(ctx.tag) + _BACKWARD_TAG_OFFSET
        if ctx.rank == ctx.src_rank:
            expected_metadata = _recv_tensor_metadata(ctx.dst_rank, ctx.group, backward_tag + _META_TAG_OFFSET)
            actual_metadata = _tensor_metadata(grad_output)
            if expected_metadata != actual_metadata:
                _send_ack(False, group_dst=ctx.dst_rank, group=ctx.group, tag=backward_tag + _ACK_TAG_OFFSET)
                raise RuntimeError(
                    f"source gradient buffer metadata {actual_metadata} does not match remote gradient metadata {expected_metadata}"
                )
            _send_ack(True, group_dst=ctx.dst_rank, group=ctx.group, tag=backward_tag + _ACK_TAG_OFFSET)
            grad_input = torch.empty_like(grad_output)
            _p2p_irecv(grad_input, group=ctx.group, group_src=ctx.dst_rank, tag=backward_tag).wait()
            return grad_input, None, None, None, None

        send_grad = grad_output.detach().contiguous()
        _send_tensor_metadata(send_grad, ctx.src_rank, ctx.group, backward_tag + _META_TAG_OFFSET)
        _recv_ack(group_src=ctx.src_rank, group=ctx.group, tag=backward_tag + _ACK_TAG_OFFSET)
        _p2p_isend(send_grad, group=ctx.group, group_dst=ctx.src_rank, tag=backward_tag).wait()
        return torch.zeros_like(grad_output), None, None, None, None


def _validate_collective_handoff_endpoints(
    *,
    rank: int,
    world_size: int,
    src_rank: int,
    dst_rank: int,
    label: str,
) -> None:
    if src_rank == dst_rank:
        raise ValueError(f"{label}: src_rank and dst_rank must differ")
    if not 0 <= src_rank < world_size:
        raise ValueError(f"{label}: src_rank must be in [0, {world_size}), got {src_rank}")
    if not 0 <= dst_rank < world_size:
        raise ValueError(f"{label}: dst_rank must be in [0, {world_size}), got {dst_rank}")
    if rank not in (src_rank, dst_rank):
        raise RuntimeError(f"{label}: rank {rank} is not a participant in collective handoff {src_rank}->{dst_rank}")


def _collective_metadata_values(
    tensor: torch.Tensor,
    *,
    world_size: int,
    src_rank: int,
    dst_rank: int,
    handoff_id: int,
) -> list[int]:
    dtype_code, shape = _tensor_metadata(tensor)
    values = [
        int(dtype_code),
        len(shape),
        int(world_size),
        int(src_rank),
        int(dst_rank),
        int(handoff_id),
        *[int(size) for size in shape],
    ]
    values.extend([0] * (_MAX_METADATA_DIMS + 6 - len(values)))
    return values


def _collective_validate_metadata(
    tensor: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    src_rank: int,
    dst_rank: int,
    handoff_id: int,
    group: Any,
    label: str,
) -> None:
    values = _collective_metadata_values(
        tensor,
        world_size=world_size,
        src_rank=src_rank,
        dst_rank=dst_rank,
        handoff_id=handoff_id,
    )
    local_meta = torch.tensor(values, dtype=torch.long, device=tensor.device)
    gathered_meta = [torch.empty_like(local_meta) for _ in range(world_size)]
    dist.all_gather(gathered_meta, local_meta, group=group)
    local = tuple(int(value) for value in local_meta.cpu().tolist())
    mismatched = []
    for peer_rank, peer_meta_tensor in enumerate(gathered_meta):
        peer = tuple(int(value) for value in peer_meta_tensor.cpu().tolist())
        if peer != local:
            mismatched.append((peer_rank, peer))
    if mismatched:
        raise RuntimeError(f"{label}: metadata mismatch on rank {rank}; local={local} mismatched={mismatched}")


def collective_recurrent_state_handoff(
    state_or_placeholder: torch.Tensor,
    *,
    src_rank: int = 0,
    dst_rank: int = 1,
    group: Any = None,
    handoff_id: int,
) -> torch.Tensor:
    """Differentiably hand a recurrent state using collectives only.

    This NCCL-compatible correctness slice supports exactly two ranks and avoids
    tag-aware point-to-point operations.  Both ranks must call it in the same
    logical order with same-shaped, same-dtype tensors requiring grad and the same
    ``handoff_id``.  The source rank passes the real recurrent state and receives a
    zero-valued trigger; the destination rank passes a placeholder and receives the
    source state.  During backward, the destination contribution is delivered to the
    source via an ``all_reduce``.

    The source trigger still must be included in the appropriate backward stage
    (for example as a zero-gradient root), and the destination placeholder still
    must be included when a staged backward schedule is used.  Multiple handoffs or
    mixed collective edges require an explicit globally consistent stage order.
    """

    return _TwoRankCollectiveRecurrentHandoff.apply(state_or_placeholder, src_rank, dst_rank, group, int(handoff_id))


def previous_rank_collective_handoff(
    state_or_placeholder: torch.Tensor,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
    handoff_id: int,
) -> torch.Tensor:
    """Two-rank previous-rank handoff using collective-only communication."""

    if rank is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when rank is not provided")
        rank = dist.get_rank(group=group)
    if world_size is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when world_size is not provided")
        world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return state_or_placeholder
    if world_size != 2:
        raise RuntimeError(f"previous_rank_collective_handoff currently supports world_size 1 or 2, got {world_size}")
    if rank not in (0, 1):
        raise ValueError(f"rank must be 0 or 1 for world_size=2, got {rank}")
    return collective_recurrent_state_handoff(state_or_placeholder, src_rank=0, dst_rank=1, group=group, handoff_id=handoff_id)


def previous_rank_collective_chain_handoff(
    local_final_state: torch.Tensor,
    *,
    receive_placeholder: torch.Tensor | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
    handoff_id: int,
) -> PreviousRankChainHandoff:
    """Collectively exchange every previous-rank recurrent boundary in an N-rank chain.

    All ranks in ``group`` call this helper once for a logical chain and enter the
    same edge collectives in forward order: ``0->1``, ``1->2``, ..., ``N-2->N-1``.
    Rank 0 only sends, the final rank only receives, and middle ranks both receive
    from their previous rank and send ``local_final_state`` to their next rank.

    The implementation is intentionally a collective-only correctness slice: each
    edge uses all-rank metadata validation and data movement, making it safe for
    NCCL-style backends at the cost of ``O(world_size)`` collectives per chain.
    """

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
        return PreviousRankChainHandoff(received_state=local_final_state)
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized for multi-rank collective chain handoff")

    placeholder = receive_placeholder
    if placeholder is None:
        placeholder = torch.empty_like(local_final_state, requires_grad=True) if rank > 0 else local_final_state.detach()
    elif rank == 0:
        raise ValueError("receive_placeholder is only valid on ranks greater than 0")

    received_state, send_trigger = _ChainCollectiveRecurrentHandoff.apply(
        local_final_state,
        placeholder,
        rank,
        world_size,
        group,
        int(handoff_id),
    )
    return PreviousRankChainHandoff(
        received_state=received_state if rank > 0 else None,
        receive_placeholder=placeholder if rank > 0 else None,
        send_trigger=send_trigger if rank < world_size - 1 else None,
    )


def recurrent_state_handoff(
    state_or_placeholder: torch.Tensor,
    *,
    src_rank: int = 0,
    dst_rank: int = 1,
    group: Any = None,
    tag: int = _DEFAULT_HANDOFF_TAG,
) -> torch.Tensor:
    """Differentiably hand a recurrent state from ``src_rank`` to ``dst_rank``.

    This first safe slice is CPU/Gloo oriented and supports exactly two ranks.
    On ``src_rank`` the returned tensor is a zero-valued trigger with the same
    shape as the input state; include it in the local loss with zero weight so
    backward runs on the source rank. On ``dst_rank`` pass a same-shaped
    placeholder tensor with ``requires_grad=True``; the returned tensor contains
    the received source state and sends its gradient back to ``src_rank`` during
    backward.

    ``tag`` distinguishes the forward and backward point-to-point messages for
    one handoff edge. This primitive is still a single-edge correctness proof;
    multiple handoffs in one autograd graph need an explicit communication
    schedule before they are production-safe.
    """

    return _TwoRankRecurrentHandoff.apply(state_or_placeholder, src_rank, dst_rank, group, int(tag))


def previous_rank_handoff(
    state_or_placeholder: torch.Tensor,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    group: Any = None,
    tag: int = _DEFAULT_HANDOFF_TAG,
) -> torch.Tensor:
    """Convenience wrapper for the current two-rank previous-rank handoff slice."""

    if rank is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when rank is not provided")
        rank = dist.get_rank(group=group)
    if world_size is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized when world_size is not provided")
        world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return state_or_placeholder
    if world_size != 2:
        raise RuntimeError(f"previous_rank_handoff currently supports world_size 1 or 2, got {world_size}")
    if rank not in (0, 1):
        raise ValueError(f"rank must be 0 or 1 for world_size=2, got {rank}")
    return recurrent_state_handoff(
        state_or_placeholder,
        src_rank=0,
        dst_rank=1,
        group=group,
        tag=tag,
    )


def _normalize_dim(dim: int, ndim: int) -> int:
    if ndim <= 0:
        raise ValueError("tensor must have at least one dimension")
    if dim < 0:
        dim += ndim
    if not 0 <= dim < ndim:
        raise IndexError(f"dimension out of range for tensor with {ndim} dims: {dim}")
    return dim
