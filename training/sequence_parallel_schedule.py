from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch


@dataclass(frozen=True)
class SequenceParallelBackwardStage:
    """One reverse-order stage in a sequence-sharded backward schedule.

    A stage represents one contiguous graph segment to traverse with
    ``torch.autograd.grad``.  The caller supplies stages in the exact order they
    must run during backward: downstream-to-upstream, i.e. reverse communication
    order.

    Parameters
    ----------
    output:
        Tensor whose gradient should be propagated through this stage.  For the
        downstream loss stage this is usually the stage input activation (the
        boundary tensor needed by the next upstream stage).  For later stages it
        is the tensor produced by the upstream segment, e.g. ``h1`` then ``h0``.
    input:
        Optional activation tensor for which this stage should return a gradient
        to feed to the next stage.  The first element of ``inputs`` passed to
        ``torch.autograd.grad`` is this tensor when present.
    params:
        Parameters used only by this stage.  Their gradients are accumulated into
        ``param.grad``.  A parameter must not appear in more than one stage unless
        the caller intentionally wants multiple partial contributions summed.
    root:
        Scalar or tensor root for the first/downstream stage, usually the loss.
        Later stages normally leave this as ``None`` and use ``output`` with the
        previous stage gradient as ``grad_outputs``.
    zero_grad_roots:
        Additional roots that must enter autograd but should receive zero
        external gradient.  This is the source-rank hook for differentiable
        recurrent-state handoffs: pass the handoff trigger here so its backward
        runs without changing the mathematical root.
    auxiliary_inputs:
        Extra inputs to ``torch.autograd.grad`` whose gradients are needed only
        for communication side effects.  This is the destination-rank hook for
        differentiable handoffs: pass placeholders here so their backward sends
        gradients to the source rank.  Returned auxiliary gradients are discarded.
    use_previous_grad:
        Whether to use the previous stage's ``input`` gradient as ``grad_outputs``
        for this stage's ``output``.  Set to ``False`` for a first stage rooted by
        ``root``; keep ``True`` for upstream stages.
    retain_graph:
        Forwarded to ``torch.autograd.grad``.  If omitted, the scheduler keeps the
        graph for every stage except the final one.
    name:
        Optional label used only in validation error messages.
    """

    output: torch.Tensor | None = None
    input: torch.Tensor | None = None
    params: Sequence[torch.nn.Parameter] = field(default_factory=tuple)
    root: torch.Tensor | Sequence[torch.Tensor] | None = None
    zero_grad_roots: Sequence[torch.Tensor] = field(default_factory=tuple)
    auxiliary_inputs: Sequence[torch.Tensor] = field(default_factory=tuple)
    use_previous_grad: bool = True
    retain_graph: bool | None = None
    name: str = ""


def run_sequence_sharded_staged_backward(
    stages: Sequence[SequenceParallelBackwardStage],
    *,
    allow_unused: bool = False,
    accumulate_param_grads: bool = True,
) -> torch.Tensor | None:
    """Run an explicitly ordered sequence-sharded backward schedule.

    This helper is intentionally small and model-agnostic.  It exists because
    sequence-sharded models can have multiple distributed autograd edges in one
    graph (for example recurrent-state handoffs plus differentiable K/V gathers).
    A naive ``loss.backward()`` can enter those edges in an order that differs
    across ranks and deadlock.  Instead, callers split the graph into stages and
    run them in reverse communication order.

    Each stage calls ``torch.autograd.grad`` once.  The gradient of ``stage.input``
    becomes the ``grad_outputs`` for the next upstream stage.  Gradients for
    ``stage.params`` are accumulated into each parameter's ``.grad`` so callers can
    compare/use parameters as after a normal backward pass.  Gradients for
    ``stage.auxiliary_inputs`` are computed only to trigger communication-side
    autograd functions and are discarded.

    Source/destination recurrent handoff pattern
    --------------------------------------------
    * On the source rank, include the handoff trigger in ``zero_grad_roots`` for
      the stage whose graph must traverse that handoff.  This is equivalent to
      adding ``trigger.sum() * 0`` to a scalar loss root but also works when the
      main root is a non-scalar activation tensor.
    * On the destination rank, include the handoff placeholder in
      ``auxiliary_inputs`` for that same stage so autograd enters the placeholder
      path and sends the remote gradient back.

    The caller is responsible for giving all ranks the same logical stage order.
    The scheduler validates local graph shape but cannot prove global rank order.

    Returns
    -------
    Tensor | None
        The final gradient for the most-upstream ``stage.input``.  With the
        default ``allow_unused=False``, miswired stage inputs and auxiliary
        communication placeholders fail fast.  If a caller explicitly opts into
        ``allow_unused=True``, an unused stage input is materialized as a detached
        zeros-like tensor so upstream stages can still run deterministically.
    """

    if not stages:
        raise ValueError("at least one backward stage is required")

    previous_grad: torch.Tensor | None = None
    final_input_grad: torch.Tensor | None = None
    seen_params: set[int] = set()

    for index, stage in enumerate(stages):
        name = stage.name or f"stage[{index}]"
        is_last = index == len(stages) - 1
        retain_graph = (not is_last) if stage.retain_graph is None else bool(stage.retain_graph)

        roots, grad_outputs = _stage_roots_and_grad_outputs(stage, previous_grad, name=name)
        unique_params = _unique_stage_params(stage.params)
        inputs = _stage_inputs(stage, params=unique_params, name=name)
        grads = torch.autograd.grad(
            roots,
            inputs,
            grad_outputs=grad_outputs,
            retain_graph=retain_graph,
            allow_unused=allow_unused,
        )

        cursor = 0
        input_grad: torch.Tensor | None = None
        if stage.input is not None:
            input_grad = _zero_or_detached_grad(grads[cursor], stage.input)
            cursor += 1

        auxiliary_grads = grads[cursor : cursor + len(stage.auxiliary_inputs)]
        for auxiliary_index, auxiliary_grad in enumerate(auxiliary_grads):
            if auxiliary_grad is None:
                raise RuntimeError(
                    f"{name}: auxiliary input {auxiliary_index} was unused; this would skip its communication-side backward"
                )
        cursor += len(stage.auxiliary_inputs)

        param_grads = grads[cursor:]
        if len(param_grads) != len(unique_params):
            raise RuntimeError(f"{name}: internal grad slicing error")
        if accumulate_param_grads:
            for param, grad in zip(unique_params, param_grads, strict=True):
                if id(param) in seen_params:
                    # This is legal when a tied/shared parameter receives partial
                    # gradients from multiple explicitly separated stages.
                    pass
                seen_params.add(id(param))
                if grad is None:
                    continue
                _accumulate_leaf_grad(param, grad)

        previous_grad = input_grad
        final_input_grad = input_grad

    return final_input_grad


def _stage_roots_and_grad_outputs(
    stage: SequenceParallelBackwardStage,
    previous_grad: torch.Tensor | None,
    *,
    name: str,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None]:
    roots: list[torch.Tensor] = []
    grad_outputs: list[torch.Tensor] = []

    explicit_roots = _as_tensor_tuple(stage.root)
    roots.extend(explicit_roots)
    if explicit_roots:
        grad_outputs.extend(_ones_like_for_roots(explicit_roots))

    for root in stage.zero_grad_roots:
        _validate_tensor(root, f"{name}.zero_grad_roots")
        roots.append(root)
        grad_outputs.append(torch.zeros_like(root))

    if stage.use_previous_grad:
        if stage.output is None:
            raise ValueError(f"{name}: output is required when use_previous_grad=True")
        _validate_tensor(stage.output, f"{name}.output")
        if previous_grad is None:
            raise ValueError(f"{name}: previous stage did not produce an input gradient")
        if tuple(previous_grad.shape) != tuple(stage.output.shape):
            raise ValueError(
                f"{name}: previous grad shape {tuple(previous_grad.shape)} does not match output shape {tuple(stage.output.shape)}"
            )
        if previous_grad.dtype != stage.output.dtype:
            raise ValueError(f"{name}: previous grad dtype {previous_grad.dtype} does not match output dtype {stage.output.dtype}")
        if previous_grad.device != stage.output.device:
            raise ValueError(f"{name}: previous grad device {previous_grad.device} does not match output device {stage.output.device}")
        roots.append(stage.output)
        grad_outputs.append(previous_grad)
    elif stage.output is not None and not explicit_roots:
        # Permit activation-root first stages by using output with implicit ones.
        _validate_tensor(stage.output, f"{name}.output")
        roots.append(stage.output)
        grad_outputs.append(torch.ones_like(stage.output))

    if not roots:
        raise ValueError(f"{name}: stage must define root or output")

    return tuple(roots), tuple(grad_outputs)


def _stage_inputs(
    stage: SequenceParallelBackwardStage,
    *,
    params: Sequence[torch.nn.Parameter],
    name: str,
) -> tuple[torch.Tensor, ...]:
    inputs: list[torch.Tensor] = []
    if stage.input is not None:
        _validate_tensor(stage.input, f"{name}.input")
        inputs.append(stage.input)
    for tensor in stage.auxiliary_inputs:
        _validate_tensor(tensor, f"{name}.auxiliary_inputs")
        inputs.append(tensor)
    for param in params:
        if not isinstance(param, torch.Tensor):
            raise TypeError(f"{name}.params must contain tensors/parameters, got {type(param)!r}")
        inputs.append(param)
    if not inputs:
        raise ValueError(f"{name}: stage must request at least one input or parameter gradient")
    return tuple(inputs)


def _unique_stage_params(params: Sequence[torch.nn.Parameter]) -> tuple[torch.nn.Parameter, ...]:
    unique: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for param in params:
        if not isinstance(param, torch.Tensor):
            raise TypeError(f"params must contain tensors/parameters, got {type(param)!r}")
        key = id(param)
        if key in seen:
            continue
        seen.add(key)
        unique.append(param)
    return tuple(unique)


def _as_tensor_tuple(value: torch.Tensor | Sequence[torch.Tensor] | None) -> tuple[torch.Tensor, ...]:
    if value is None:
        return ()
    if isinstance(value, torch.Tensor):
        return (value,)
    tensors = tuple(value)
    for tensor in tensors:
        _validate_tensor(tensor, "root")
    return tensors


def _ones_like_for_roots(roots: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.ones_like(root) for root in roots]


def _validate_tensor(value: torch.Tensor, label: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(value)!r}")
    if not value.requires_grad:
        raise ValueError(f"{label} must require grad")


def _zero_or_detached_grad(grad: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    return grad.detach() if grad is not None else torch.zeros_like(like.detach())


def _accumulate_leaf_grad(param: torch.Tensor, grad: torch.Tensor) -> None:
    grad = grad.detach()
    if param.grad is None:
        param.grad = grad.clone()
    else:
        param.grad.add_(grad)


__all__ = ["SequenceParallelBackwardStage", "run_sequence_sharded_staged_backward"]
