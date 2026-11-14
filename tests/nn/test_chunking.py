"""Tests for gm_attention.nn.chunking: the scheduling of a chunked aggregation.

The oracle is the whole segment sum. A chunked aggregation is correct when
the chunks partition the edges into whole neighbourhoods and their
contributions, each sized for the full node set, add up to what one segment
sum over every edge gives; both are demanded here on an icosphere's edge
set and on one with isolated targets, in float64 and float32, for chunk
sizes from one target to more than the grid holds. The contract of
``sum_over_chunks`` with a layer is checked by counting: ``bind`` runs once
per chunk, in order and outside the checkpoint; ``compute`` runs once, and a
second time in the backward exactly when the layer trains with gradients
and rematerialization on; the gradients are the whole computation's either
way, and a rematerialized chunk redraws the dropout mask its forward drew.
The layers' own chunked forwards are compared with their whole forwards in
``test_attention_chunked.py`` and ``test_convolution_chunked.py``.
"""

from __future__ import annotations

import functools
import math

import pytest
import torch
from torch import Tensor, nn

from gm_attention.discretization.edge_geometry import EdgeGeometry, compute_edge_geometry
from gm_attention.discretization.frames import build_tangent_frames
from gm_attention.discretization.grids.icosphere import build_icosphere_grid
from gm_attention.nn._scatter import scatter_add_to_nodes
from gm_attention.nn.chunking import EdgeChunk, checkpointed, sum_over_chunks, target_chunks

CUTOFF = 0.6
CHUNK_SIZES = [1, 7, 37, 162, 1000]
ATOL = {torch.float64: 1e-12, torch.float32: 2e-5}


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


@functools.cache
def _edges(dtype: torch.dtype = torch.float64) -> EdgeGeometry:
    grid = build_icosphere_grid(subdivisions=2, dtype=dtype)  # 162 nodes
    return compute_edge_geometry(grid, build_tangent_frames(grid.nodes), CUTOFF, max_frequency=2)


def _with_isolated_targets(edges: EdgeGeometry) -> EdgeGeometry:
    """The same node set with the edges of targets 10..49 and of the last 5 targets removed."""
    isolated = ((edges.target_index >= 10) & (edges.target_index < 50)) | (edges.target_index >= edges.row_ptr.shape[0] - 6)
    return edges.select(~isolated)


def _values(edges: EdgeGeometry, dtype: torch.dtype, seed: int) -> Tensor:
    return torch.randn(edges.n_edges, 3, dtype=dtype, generator=torch.Generator().manual_seed(seed))


class _Scale(nn.Module):
    """A layer with one parameter: its chunk computation scales per-edge values and sums them per target."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.5, -1.5, 2.0], dtype=dtype))
        self.binds: list[tuple[int, int]] = []
        self.computes: list[tuple[int, int]] = []

    def compute(self, values: Tensor, chunk: EdgeChunk, dropout: float = 0.0) -> dict[int, Tensor]:
        self.computes.append((chunk.first, chunk.last))
        scaled = values[chunk.first:chunk.last] * self.weight
        if dropout:
            scaled = torch.nn.functional.dropout(scaled, dropout, training=True)
        return {0: scatter_add_to_nodes(scaled, chunk.edges.row_ptr)}

    def bind(self, values: Tensor, dropout: float = 0.0):
        def bind(chunk: EdgeChunk):
            self.binds.append((chunk.first, chunk.last))
            return functools.partial(self.compute, values, chunk, dropout)

        return bind


# ---- The partition. ----


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
@pytest.mark.parametrize("isolated", [False, True])
def test_the_chunks_partition_the_edges_into_whole_neighbourhoods(chunk_size: int, isolated: bool) -> None:
    edges = _with_isolated_targets(_edges()) if isolated else _edges()
    n_nodes = edges.row_ptr.shape[0] - 1
    chunks = list(target_chunks(edges, chunk_size))

    covered = 0
    for chunk in chunks:
        assert chunk.first == covered or isolated, "the chunks' edge ranges run on from one another"
        assert chunk.first < chunk.last, "a chunk holds at least one edge"
        # Cut at segment boundaries: both ends are entries of row_ptr, a whole number of chunk_size targets apart.
        starts = (edges.row_ptr == chunk.first).nonzero().reshape(-1)
        stops = (edges.row_ptr == chunk.last).nonzero().reshape(-1)
        assert starts.numel() and stops.numel()
        targets = edges.target_index[chunk.first:chunk.last]
        assert int(targets.max()) // chunk_size == int(targets.min()) // chunk_size, "one run of chunk_size targets"
        # The chunk is the parent's edges first..last in order, with a row_ptr over the full node set.
        assert torch.equal(chunk.edges.edge_index, edges.edge_index[..., chunk.first:chunk.last])
        assert torch.equal(chunk.edges.distances, edges.distances[chunk.first:chunk.last])
        assert chunk.edges.row_ptr.shape == edges.row_ptr.shape and chunk.edges.n_edges == chunk.last - chunk.first
        covered = chunk.last
    assert sum(chunk.last - chunk.first for chunk in chunks) == edges.n_edges, "every edge is in exactly one chunk"
    if not isolated:
        assert len(chunks) == math.ceil(n_nodes / chunk_size)
    # No target is split: the targets of different chunks are disjoint.
    seen = torch.zeros(n_nodes, dtype=torch.long)
    for chunk in chunks:
        seen[edges.target_index[chunk.first:chunk.last].unique()] += 1
    assert int(seen.max()) <= 1


def test_ranges_of_isolated_targets_yield_no_chunk() -> None:
    edges = _with_isolated_targets(_edges())
    # Targets 10..49 and 157..161 have no edge: with ten targets per chunk the ranges 10..19, 20..29, 30..39 and
    # 40..49 are empty, and so is the last one, 160..161.
    assert len(list(target_chunks(edges, 10))) == math.ceil(162 / 10) - 5
    assert [(chunk.first, chunk.last) for chunk in target_chunks(edges, 1000)] == [(0, edges.n_edges)]

    empty = edges.select(torch.zeros(edges.n_edges, dtype=torch.bool))
    assert list(target_chunks(empty, 10)) == []
    module = _Scale(torch.float64)
    assert sum_over_chunks(module.bind(_values(empty, torch.float64, 0)), empty, 10, module=module) is None
    assert module.binds == [] and module.computes == []


@pytest.mark.parametrize("chunk_size", [0, -3])
def test_a_chunk_size_below_one_is_refused(chunk_size: int) -> None:
    edges = _edges()
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        list(target_chunks(edges, chunk_size))
    module = _Scale(torch.float64)
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        sum_over_chunks(module.bind(_values(edges, torch.float64, 0)), edges, chunk_size, module=module)


# ---- The sum of the chunks is the whole segment sum. ----


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
@pytest.mark.parametrize("isolated", [False, True])
def test_the_sum_over_chunks_is_the_whole_segment_sum(chunk_size: int, isolated: bool, dtype: torch.dtype) -> None:
    edges = _with_isolated_targets(_edges(dtype)) if isolated else _edges(dtype)
    values = _values(edges, dtype, seed=1)
    module = _Scale(dtype).eval()

    whole = scatter_add_to_nodes(values * module.weight, edges.row_ptr)
    chunked = sum_over_chunks(module.bind(values), edges, chunk_size, module=module)

    assert chunked is not None and set(chunked) == {0}
    assert chunked[0].shape == whole.shape, "every contribution is sized for the full node set"
    assert torch.allclose(chunked[0], whole, atol=ATOL[dtype], rtol=0.0), f"max |diff| {float((chunked[0] - whole).abs().max()):.3e}"


# ---- The contract with the layer: bind once per chunk, compute once, and again in a rematerialized backward. ----


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("rematerialize", [True, False])
@pytest.mark.parametrize("with_gradients", [True, False])
def test_bind_runs_once_per_chunk_and_compute_again_only_in_a_rematerialized_backward(
    training: bool, rematerialize: bool, with_gradients: bool
) -> None:
    edges = _edges()
    values = _values(edges, torch.float64, seed=2)
    module = _Scale(torch.float64).train(training)
    expected = [(chunk.first, chunk.last) for chunk in target_chunks(edges, 37)]

    with torch.set_grad_enabled(with_gradients):
        total = sum_over_chunks(module.bind(values), edges, 37, module=module, rematerialize=rematerialize)
    assert total is not None
    assert module.binds == expected, "bind runs once per chunk, in order"
    assert module.computes == expected, "the forward computes each chunk once"

    if with_gradients:
        total[0].sum().backward()
        recomputed = training and rematerialize
        assert module.binds == expected, "the backward binds nothing"
        assert sorted(module.computes) == sorted(expected * (2 if recomputed else 1)), (
            "the backward recomputes every chunk exactly when the layer trains with rematerialization on"
        )


@pytest.mark.parametrize("chunk_size", [1, 37, 1000])
@pytest.mark.parametrize("rematerialize", [True, False])
def test_gradients_through_the_chunks_are_the_whole_computations(chunk_size: int, rematerialize: bool) -> None:
    edges = _edges()
    generator = torch.Generator().manual_seed(3)
    values = _values(edges, torch.float64, seed=4).requires_grad_(True)
    probe = torch.randn(edges.row_ptr.shape[0] - 1, 3, dtype=torch.float64, generator=generator)
    module = _Scale(torch.float64).train()

    whole = scatter_add_to_nodes(values * module.weight, edges.row_ptr)
    expected = torch.autograd.grad((whole * probe).sum(), [values, module.weight])
    chunked = sum_over_chunks(module.bind(values), edges, chunk_size, module=module, rematerialize=rematerialize)
    assert chunked is not None
    actual = torch.autograd.grad((chunked[0] * probe).sum(), [values, module.weight])

    for name, a, b in zip(("values", "weight"), actual, expected, strict=True):
        assert torch.allclose(a, b, atol=1e-12, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_a_rematerialized_chunk_redraws_the_dropout_its_forward_drew() -> None:
    """Non-reentrant checkpointing restores the RNG state for the recompute: the gradient with respect to the
    values is the forward's own mask (times the weight), not a fresh draw."""
    edges = _edges()
    values = torch.ones(edges.n_edges, 3, dtype=torch.float64, requires_grad=True)
    module = _Scale(torch.float64).train()
    drop = 0.5

    torch.manual_seed(5)
    chunked = sum_over_chunks(module.bind(values, drop), edges, 37, module=module)
    assert chunked is not None
    (gradient,) = torch.autograd.grad(chunked[0].sum(), [values])

    # The same seed without checkpointing: the masks the forward drew, chunk by chunk.
    reference = _Scale(torch.float64).train()
    torch.manual_seed(5)
    kept = sum_over_chunks(reference.bind(values, drop), edges, 37, module=reference, rematerialize=False)
    assert kept is not None
    (expected,) = torch.autograd.grad(kept[0].sum(), [values])

    assert torch.equal(chunked[0], kept[0]), "the checkpointed forward draws what the plain one draws"
    assert torch.equal(gradient, expected), f"max |diff| {float((gradient - expected).abs().max()):.3e}"
    assert 0.2 < float((gradient == 0).double().mean()) < 0.8, "the mask is a real one"


def test_checkpointed_runs_the_computation_plainly_outside_training() -> None:
    module = _Scale(torch.float64)
    calls: list[int] = []

    def compute() -> dict[int, Tensor]:
        calls.append(1)
        return {0: module.weight * 2.0}

    for training, rematerialize, with_gradients in ((False, True, True), (True, False, True), (True, True, False)):
        module.train(training)
        calls.clear()
        with torch.set_grad_enabled(with_gradients):
            out = checkpointed(module, compute, rematerialize)
        assert calls == [1]
        if with_gradients:
            out[0].sum().backward()
            assert calls == [1], "nothing is recomputed"
