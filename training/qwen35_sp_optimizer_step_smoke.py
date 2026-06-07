from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from training.qwen35_sequence_parallel import (
    Qwen35BackwardHandoff,
    Qwen35LayerPlanEntry,
    ensure_qwen35_linear_shard_alignment,
    pack_qwen35_linear_boundary_state,
    qwen35_linear_boundary_numel,
    run_qwen35_decoder_layer_segment,
    run_qwen35_full_decoder_layer_local_output,
    run_qwen35_layer_plan_staged_backward,
    unpack_qwen35_linear_boundary_state,
)
from training.qwen35_sp_smoke import (
    BATCH,
    DEFAULT_GRAD_ATOL,
    DEFAULT_GRAD_RTOL,
    DEFAULT_LOSS_ATOL,
    DEFAULT_LOSS_RTOL,
    DEFAULT_SEED,
    FULL_LAYER_IDX,
    HIDDEN,
    LABEL_HALO_TAG,
    LINEAR_HANDOFF_TAG,
    LINEAR_LAYER_IDX,
    SEQ_LEN,
    VOCAB_SIZE,
    WORLD_SIZE,
    build_hybrid_model,
    causal_attention_mask,
    check_runtime_requirements,
    full_position_embeddings_for_local_run,
    import_qwen35_modules,
    position_embeddings,
    seed_module,
    token_ids,
)
from training.sequence_parallel_primitives import (
    exchange_right_label_halo,
    recurrent_state_handoff,
    sequence_shard_for_rank,
    sequence_sharded_shifted_lm_loss,
)

OPTIMIZER_LABEL_HALO_TAG = LABEL_HALO_TAG + 5000
OPTIMIZER_LINEAR_HANDOFF_TAG = LINEAR_HANDOFF_TAG + 5000
DEFAULT_LEARNING_RATE = 1e-2
DEFAULT_PARAM_ATOL = DEFAULT_GRAD_ATOL


def _first_output(result: Any) -> torch.Tensor:
    return result[0] if isinstance(result, tuple) else result


def _clone_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}


def _clone_param_grads(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"expected gradient for parameter {name}, but it was None")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"gradient for parameter {name} contains non-finite values")
        grads[name] = param.grad.detach().clone()
    return grads


def _tensor_tree_norm(tensors: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors.values():
        total += float(tensor.detach().double().square().sum().item())
    return total**0.5


def _state_update_norm(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    if set(before) != set(after):
        raise RuntimeError("state-dict key mismatch while computing update norm")
    total = 0.0
    for name in before:
        delta = after[name].detach().double() - before[name].detach().double()
        total += float(delta.square().sum().item())
    return total**0.5


def reference_optimizer_step_result(
    *,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> dict[str, Any]:
    """Run a single-process full-sequence SGD step for the tiny hybrid stack."""

    model = build_hybrid_model()
    lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32)
    model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
    seed_module(model_parts, seed=seed)
    model_parts.zero_grad(set_to_none=True)
    optimizer = torch.optim.SGD(model_parts.parameters(), lr=float(learning_rate), momentum=0.0, weight_decay=0.0)

    ids = token_ids()
    embedding_output = model.embed_tokens(ids)
    pos = position_embeddings(model, embedding_output)
    full_mask = causal_attention_mask(dtype=embedding_output.dtype, device=embedding_output.device)

    hidden = _first_output(
        model.layers[FULL_LAYER_IDX](
            embedding_output,
            position_embeddings=pos,
            attention_mask=full_mask,
            past_key_values=None,
        )
    )
    hidden = _first_output(
        model.layers[LINEAR_LAYER_IDX](
            hidden,
            position_embeddings=pos,
            attention_mask=None,
            past_key_values=None,
        )
    )
    output = model.norm(hidden)
    loss = F.cross_entropy(
        lm_head(output[:, :-1, :]).reshape(-1, VOCAB_SIZE),
        ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    loss.backward()

    pre_step_state = _clone_state_dict(model_parts)
    param_grads = _clone_param_grads(model_parts)
    grad_norm = _tensor_tree_norm(param_grads)
    if grad_norm == 0.0:
        raise RuntimeError("reference optimizer-step gradient norm was zero")
    optimizer.step()
    post_step_state = _clone_state_dict(model_parts)
    update_norm = _state_update_norm(pre_step_state, post_step_state)
    if update_norm == 0.0:
        raise RuntimeError("reference optimizer step did not change any state tensors")

    return {
        "loss": loss.detach(),
        "param_grads": param_grads,
        "pre_step_state_dict": pre_step_state,
        "post_step_state_dict": post_step_state,
        "grad_norm": grad_norm,
        "update_norm": update_norm,
    }


def optimizer_step_worker(
    rank: int,
    init_method: str,
    result_prefix: str,
    seed: int,
    learning_rate: float,
    process_group_timeout_seconds: float,
) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=int(rank),
            world_size=WORLD_SIZE,
            timeout=dt.timedelta(seconds=float(process_group_timeout_seconds)),
        )
        qwen35, _ = import_qwen35_modules()
        model = build_hybrid_model()
        lm_head = torch.nn.Linear(HIDDEN, VOCAB_SIZE, bias=False, dtype=torch.float32)
        model_parts = torch.nn.ModuleDict({"model": model, "lm_head": lm_head})
        seed_module(model_parts, seed=seed)
        model_parts.zero_grad(set_to_none=True)
        optimizer = torch.optim.SGD(model_parts.parameters(), lr=float(learning_rate), momentum=0.0, weight_decay=0.0)

        upstream_params = tuple(model.embed_tokens.parameters()) + tuple(model.layers[FULL_LAYER_IDX].parameters())
        downstream_params = tuple(model.layers[LINEAR_LAYER_IDX].parameters()) + tuple(model.norm.parameters()) + tuple(lm_head.parameters())

        ids = token_ids()
        shard = sequence_shard_for_rank(SEQ_LEN, WORLD_SIZE, int(rank))
        local_ids = ids[:, shard.start : shard.end].contiguous()
        local_hidden = model.embed_tokens(local_ids)
        local_hidden.retain_grad()
        pos = full_position_embeddings_for_local_run(model, dtype=local_hidden.dtype, device=local_hidden.device)
        full_mask = causal_attention_mask(dtype=local_hidden.dtype, device=local_hidden.device)
        right_label_halo = exchange_right_label_halo(
            local_ids,
            rank=int(rank),
            world_size=WORLD_SIZE,
            tag=OPTIMIZER_LABEL_HALO_TAG,
        )

        hidden_after_full = run_qwen35_full_decoder_layer_local_output(
            model.layers[FULL_LAYER_IDX],
            local_hidden,
            rank=int(rank),
            world_size=WORLD_SIZE,
            qwen35=qwen35,
            position_embeddings=pos,
            attention_mask=full_mask,
            group=dist.group.WORLD,
        )
        ensure_qwen35_linear_shard_alignment(hidden_after_full)

        boundary_grad_norm = 0.0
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
            packed_boundary = pack_qwen35_linear_boundary_state(conv_context, recurrent_state)
            packed_boundary.retain_grad()
            trigger = recurrent_state_handoff(
                packed_boundary,
                src_rank=0,
                dst_rank=1,
                tag=OPTIMIZER_LINEAR_HANDOFF_TAG,
            )
            placeholder = None
        else:
            placeholder = torch.empty(
                qwen35_linear_boundary_numel(model.layers[LINEAR_LAYER_IDX].linear_attn, batch_size=BATCH),
                dtype=local_hidden.dtype,
                requires_grad=True,
            )
            packed_state = recurrent_state_handoff(
                placeholder,
                src_rank=0,
                dst_rank=1,
                tag=OPTIMIZER_LINEAR_HANDOFF_TAG,
            )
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
        loss = sequence_sharded_shifted_lm_loss(
            output,
            local_ids,
            lm_head.weight,
            shard=shard,
            right_label_halo=right_label_halo,
            chunk_tokens=17,
        )
        local_hidden_grad = run_qwen35_layer_plan_staged_backward(
            [
                Qwen35LayerPlanEntry(
                    name="full-attention-prefix",
                    layer_idx=FULL_LAYER_IDX,
                    kind="full_attention",
                    input=local_hidden,
                    output=hidden_after_full,
                    params=upstream_params,
                ),
                Qwen35LayerPlanEntry(
                    name="linear-loss-handoff",
                    layer_idx=LINEAR_LAYER_IDX,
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
        if local_hidden_grad is None:
            raise RuntimeError("staged backward did not return local hidden grad")
        if rank == 0:
            if packed_boundary.grad is None:
                raise RuntimeError("rank0 packed boundary gradient was not produced")
            boundary_grad_norm = float(packed_boundary.grad.detach().double().norm().item())
            if boundary_grad_norm == 0.0:
                raise RuntimeError("rank0 packed boundary gradient was zero")

        pre_step_state = _clone_state_dict(model_parts)
        all_reduced_grads: dict[str, torch.Tensor] = {}
        for name, param in model_parts.named_parameters():
            if param.grad is None:
                raise RuntimeError(f"rank {rank}: expected gradient for parameter {name}, but it was None")
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"rank {rank}: gradient for parameter {name} contains non-finite values")
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            all_reduced_grads[name] = param.grad.detach().clone()

        grad_norm = _tensor_tree_norm(all_reduced_grads)
        if grad_norm == 0.0:
            raise RuntimeError(f"rank {rank}: all-reduced gradient norm was zero")
        optimizer.step()
        post_step_state = _clone_state_dict(model_parts)
        update_norm = _state_update_norm(pre_step_state, post_step_state)
        if update_norm == 0.0:
            raise RuntimeError(f"rank {rank}: optimizer step did not change any state tensors")

        dist.barrier()
        torch.save(
            {
                "rank": int(rank),
                "loss": loss.detach().cpu(),
                "param_grads": {name: grad.detach().cpu() for name, grad in all_reduced_grads.items()},
                "post_step_state_dict": {name: tensor.detach().cpu() for name, tensor in post_step_state.items()},
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "local_hidden_grad_norm": float(local_hidden_grad.detach().double().norm().item()),
                "boundary_grad_norm": boundary_grad_norm,
            },
            f"{result_prefix}.rank{rank}.pt",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def run_distributed_case(
    *,
    tmp_dir: Path,
    timeout_seconds: float,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> list[dict[str, Any]]:
    run_id = f"{int(time.time_ns())}"
    rendezvous_path = tmp_dir / f"rdzv_qwen35_sp_optimizer_step_{run_id}"
    init_method = f"file://{rendezvous_path}"
    result_prefix = str(tmp_dir / f"qwen35_sp_optimizer_step_{run_id}")
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=optimizer_step_worker,
            args=(rank, init_method, result_prefix, int(seed), float(learning_rate), float(timeout_seconds)),
        )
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
            raise RuntimeError(f"Qwen3.5 SP optimizer-step smoke timed out after {timeout_seconds}s")
        bad = [(idx, process.exitcode) for idx, process in enumerate(processes) if process.exitcode != 0]
        if bad:
            raise RuntimeError(f"Qwen3.5 SP optimizer-step smoke failed with worker exit codes {bad}")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(5)

    results = []
    for rank in range(WORLD_SIZE):
        path = Path(f"{result_prefix}.rank{rank}.pt")
        if not path.exists():
            raise RuntimeError(f"missing Qwen3.5 SP optimizer-step worker result: {path}")
        results.append(torch.load(path, weights_only=False))
    return sorted(results, key=lambda item: item["rank"])


def compare_results(
    reference: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    rtol: float = DEFAULT_GRAD_RTOL,
    atol: float = DEFAULT_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
    param_atol: float = DEFAULT_PARAM_ATOL,
) -> dict[str, Any]:
    if len(results) != WORLD_SIZE:
        raise RuntimeError(f"expected {WORLD_SIZE} rank results, got {len(results)}")
    reference_grads: dict[str, torch.Tensor] = reference["param_grads"]
    reference_post: dict[str, torch.Tensor] = reference["post_step_state_dict"]
    reference_grad_norm = float(reference["grad_norm"])
    reference_update_norm = float(reference["update_norm"])
    if reference_grad_norm == 0.0 or reference_update_norm == 0.0:
        raise RuntimeError("reference optimizer-step diagnostics were zero")

    for rank, result in enumerate(results):
        if result["rank"] != rank:
            raise RuntimeError(f"result order mismatch at index {rank}: got rank {result['rank']}")
        torch.testing.assert_close(result["loss"], reference["loss"], rtol=loss_rtol, atol=loss_atol)
        if set(result["param_grads"]) != set(reference_grads):
            raise RuntimeError(f"rank {rank}: param grad key mismatch")
        if set(result["post_step_state_dict"]) != set(reference_post):
            raise RuntimeError(f"rank {rank}: post-step state-dict key mismatch")
        if float(result["grad_norm"]) == 0.0:
            raise RuntimeError(f"rank {rank}: all-reduced grad norm was zero")
        if float(result["update_norm"]) == 0.0:
            raise RuntimeError(f"rank {rank}: update norm was zero")
        if float(result["local_hidden_grad_norm"]) == 0.0:
            raise RuntimeError(f"rank {rank}: local hidden grad norm was zero")
        if rank == 0 and float(result["boundary_grad_norm"]) == 0.0:
            raise RuntimeError("rank 0: boundary grad norm was zero")
        for name, reference_grad in reference_grads.items():
            try:
                torch.testing.assert_close(result["param_grads"][name], reference_grad, rtol=rtol, atol=atol)
            except AssertionError as exc:
                raise AssertionError(f"rank {rank}: all-reduced param grad mismatch for {name}") from exc
        for name, reference_tensor in reference_post.items():
            try:
                torch.testing.assert_close(result["post_step_state_dict"][name], reference_tensor, rtol=rtol, atol=param_atol)
            except AssertionError as exc:
                raise AssertionError(f"rank {rank}: post-step state mismatch for {name}") from exc

    for name in reference_post:
        torch.testing.assert_close(
            results[0]["post_step_state_dict"][name],
            results[1]["post_step_state_dict"][name],
            rtol=rtol,
            atol=param_atol,
        )

    return {
        "case": "hybrid_optimizer_step_layer_plan_staged_backward",
        "status": "passed",
        "loss": float(reference["loss"].item()),
        "grad_norm": reference_grad_norm,
        "update_norm": reference_update_norm,
    }


def run_smoke(
    *,
    tmp_dir: Path | None = None,
    timeout_seconds: float = 300.0,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    rtol: float = DEFAULT_GRAD_RTOL,
    atol: float = DEFAULT_GRAD_ATOL,
    loss_rtol: float = DEFAULT_LOSS_RTOL,
    loss_atol: float = DEFAULT_LOSS_ATOL,
    param_atol: float = DEFAULT_PARAM_ATOL,
) -> dict[str, Any]:
    if tmp_dir is None:
        with tempfile.TemporaryDirectory(prefix="qwen35_sp_optimizer_step_") as tmp:
            return run_smoke(
                tmp_dir=Path(tmp),
                timeout_seconds=timeout_seconds,
                seed=seed,
                learning_rate=learning_rate,
                rtol=rtol,
                atol=atol,
                loss_rtol=loss_rtol,
                loss_atol=loss_atol,
                param_atol=param_atol,
            )

    check_runtime_requirements()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    reference = reference_optimizer_step_result(seed=seed, learning_rate=learning_rate)
    results = run_distributed_case(
        tmp_dir=tmp_dir,
        timeout_seconds=timeout_seconds,
        seed=seed,
        learning_rate=learning_rate,
    )
    case = compare_results(
        reference,
        results,
        rtol=rtol,
        atol=atol,
        loss_rtol=loss_rtol,
        loss_atol=loss_atol,
        param_atol=param_atol,
    )
    return {
        "status": "passed",
        "backend": "gloo",
        "world_size": WORLD_SIZE,
        "seq_len": SEQ_LEN,
        "shard_len": SEQ_LEN // WORLD_SIZE,
        "batch": BATCH,
        "hidden": HIDDEN,
        "optimizer": "sgd",
        "learning_rate": float(learning_rate),
        "seed": int(seed),
        "case": case,
        "note": "CPU/Gloo two-rank Qwen3.5 sequence-sharded optimizer-step smoke; not FSDP or 128k training.",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny Qwen3.5 sequence-sharded CPU/Gloo optimizer-step smoke.")
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--rtol", type=float, default=DEFAULT_GRAD_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_GRAD_ATOL)
    parser.add_argument("--loss-rtol", type=float, default=DEFAULT_LOSS_RTOL)
    parser.add_argument("--loss-atol", type=float, default=DEFAULT_LOSS_ATOL)
    parser.add_argument("--param-atol", type=float, default=DEFAULT_PARAM_ATOL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_smoke(
        tmp_dir=args.tmp_dir,
        timeout_seconds=args.timeout_seconds,
        seed=args.seed,
        learning_rate=args.learning_rate,
        rtol=args.rtol,
        atol=args.atol,
        loss_rtol=args.loss_rtol,
        loss_atol=args.loss_atol,
        param_atol=args.param_atol,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
