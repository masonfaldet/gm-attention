"""Exact evaluation of an aggregation one range of target nodes at a time.

Every aggregating layer of this package sums, for each target node, over
that node's incoming edges, and an :class:`~gm_attention.discretization.edge_geometry.EdgeGeometry`
stores its edges sorted by target with ``row_ptr`` marking each target's
segment. Slicing the edge set at segment boundaries therefore yields chunks
that each hold the whole neighbourhood of a contiguous run of targets: a
chunk computes exactly the terms the whole forward computes for its targets
(an attention's softmax is complete within the chunk), the chunks are
disjoint in their targets, and their sum is the whole result. Agreement with
the whole forward is to floating-point summation order rather than bitwise,
since a segment sum's accumulation order is implementation-defined.

This module is the scheduling and nothing else:

- :func:`target_chunks` cuts an edge set into such chunks.
- :func:`sum_over_chunks` runs a layer's computation on each and adds the
  results up, under a checkpoint when the layer trains, so that the backward
  rematerializes one chunk at a time and peak memory is one chunk's per-edge
  intermediates (:func:`checkpointed`).

What a chunk's computation is, and what a backend needs prepared for it, is
the layer's business. The layer hands :func:`sum_over_chunks` a ``bind``
function with this contract:

- ``bind(chunk)`` is called once per chunk, in order, outside any
  checkpoint. It does whatever that chunk needs done once (choosing the
  chunk's route, registering the chunk with a fused backend's geometry
  cache, grouping its edges) and returns ``compute``.
- ``compute()`` takes no arguments and returns the chunk's contribution as
  per-frequency tensors sized for the **full** node set, zero outside the
  chunk's targets (what a segment sum against the chunk's ``row_ptr``
  produces). It may run twice, once in the forward and once when the
  backward rematerializes the chunk, after the loop has moved on, so it must
  hold everything it reads: a ``functools.partial`` over the chunk, not a
  closure over a loop variable.

``tests/nn/test_chunking.py`` checks the partition, the contract and the
checkpointing; the layers' chunked forwards are checked against their whole
forwards in ``tests/nn/test_attention_chunked.py`` and
``tests/nn/test_convolution_chunked.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch
import torch.utils.checkpoint
from torch import Tensor, nn

from gm_attention.discretization.edge_geometry import EdgeGeometry


class EdgeChunk(NamedTuple):
    """The whole neighbourhoods of a contiguous run of target nodes, cut from a larger edge set."""

    #: The chunk: ``parent.select(arange(first, last))``. Its ``row_ptr`` spans the parent's full node set.
    edges: EdgeGeometry
    #: The half-open range of the parent's edges the chunk holds.
    first: int
    last: int


def target_chunks(edges: EdgeGeometry, chunk_size: int) -> Iterator[EdgeChunk]:
    """Cut ``edges`` into chunks of ``chunk_size`` target nodes each, in order.

    Chunks are node ranges and are cut at ``row_ptr``'s segment boundaries,
    so each holds whole neighbourhoods. A range of targets without any edge
    yields nothing: every target in it is isolated and contributes zero.

    Parameters
    ----------
    edges
        The edge set, sorted by target.
    chunk_size
        Target nodes per chunk; the last chunk may hold fewer.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}.")
    n_nodes = edges.row_ptr.shape[0] - 1
    for start in range(0, n_nodes, chunk_size):
        stop = min(start + chunk_size, n_nodes)
        # Segment boundaries, so the slice holds whole neighbourhoods.
        first, last = int(edges.row_ptr[start]), int(edges.row_ptr[stop])
        if first == last:  # every target in this range is isolated
            continue
        span = torch.arange(first, last, device=edges.row_ptr.device)
        yield EdgeChunk(edges.select(span), first, last)


def checkpointed(
    module: nn.Module, compute: Callable[[], dict[int, Tensor]], rematerialize: bool = True
) -> dict[int, Tensor]:
    """Run one chunk's computation, rematerialized in the backward when ``module`` trains.

    In training mode with gradients enabled the call runs under
    non-reentrant ``torch.utils.checkpoint``: the chunk's saved tensors are
    dropped and its forward is recomputed in the backward. Non-reentrant
    checkpointing takes closures and arbitrary returns, and preserves the
    RNG state across the recompute, so dropout draws identically. Outside
    training, with gradients disabled, or with ``rematerialize`` off, the
    computation simply runs and keeps what it saves.
    """
    if module.training and torch.is_grad_enabled() and rematerialize:
        return torch.utils.checkpoint.checkpoint(compute, use_reentrant=False)
    return compute()


def sum_over_chunks(
    bind: Callable[[EdgeChunk], Callable[[], dict[int, Tensor]]],
    edges: EdgeGeometry,
    chunk_size: int,
    *,
    module: nn.Module,
    rematerialize: bool = True,
) -> dict[int, Tensor] | None:
    """Evaluate a per-target aggregation over ``edges`` chunk by chunk and add the chunks up.

    Parameters
    ----------
    bind
        The layer's side: ``bind(chunk)`` prepares one chunk and returns
        its computation; see the module docstring for the contract.
    edges
        The whole edge set.
    chunk_size
        Target nodes per chunk.
    module
        The layer, for its training mode (:func:`checkpointed`).
    rematerialize
        Whether a training layer recomputes each chunk in the backward
        instead of keeping the chunk's saved tensors.

    Returns
    -------
    dict[int, Tensor] | None
        The chunks' contributions summed per frequency, each sized for the
        full node set; ``None`` when ``edges`` holds no edge at all, which
        the caller evaluates as a whole.
    """
    totals: dict[int, Tensor] = {}
    for chunk in target_chunks(edges, chunk_size):
        partial = checkpointed(module, bind(chunk), rematerialize)
        for frequency, value in partial.items():
            totals[frequency] = value if frequency not in totals else totals[frequency] + value
    return totals or None
