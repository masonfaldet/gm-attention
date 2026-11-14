"""Tests for the steerable kernel's evaluations as a layer uses them, and the layout other modules read.

The oracle is the kernel's own ``forward``, one message per edge, which
``test_kernels.py`` checks against the dense references of
``tests/support``. Everything here is a different way to reach the same
numbers and is demanded to agree with it:

- :func:`evaluate_stacked`, several kernels on the same edges in one pass,
  against each kernel's ``forward`` in turn: values in float64 and float32,
  gradients with respect to the input and every kernel's parameters, type
  pairs with and without a frequency-0 block, radial trunks with and
  without hidden layers and biases.
- :func:`aggregate_messages`, each target's weighted sum of the messages,
  against that sum accumulated edge by edge from ``forward``'s messages: the
  ``"direct"``, ``"factored"`` and ``"fused-factored"`` implementations,
  with the node products passed in or computed, and gradients with respect
  to the input, the weights and the parameters.
- the kernel's own ``forward_factored`` and ``forward_factored_aggregated``,
  which choose their implementation themselves: the eager one with the
  fused kernel off and the fused one with it on.
- :class:`KernelLayout`: the blocks, column ranges, widths and radial
  powers a module outside the kernel reads, against the heads' widths and
  the rule ``|k| = |m - n|`` or ``m + n``.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from torch import Tensor

from gm_attention.discretization.edge_geometry import EdgeGeometry, compute_edge_geometry
from gm_attention.discretization.frames import build_tangent_frames
from gm_attention.discretization.grids.icosphere import build_icosphere_grid
from gm_attention.nn import fused_factored
from gm_attention.nn._scatter import gather_to_edges
from gm_attention.nn.depthwise import SO2DepthwiseKernel
from gm_attention.nn.kernels import KernelLayout, SO2SteerableKernel, aggregate_messages, evaluate_stacked
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType

CUTOFF = 0.6
#: (field_type_in, field_type_out): every shape of block set.
TYPES = {
    "all-blocks": (SO2FieldType({0: 3, 1: 2, 2: 1}), SO2FieldType({0: 2, 1: 2, 2: 1})),
    "scalars-only": (SO2FieldType({0: 4}), SO2FieldType({0: 3})),
    "no-frequency-0": (SO2FieldType({1: 2, 2: 1}), SO2FieldType({1: 1, 2: 2})),
    "one-sided": (SO2FieldType({0: 2, 1: 1}), SO2FieldType({1: 1, 2: 1})),
}
#: (radial hidden features, bias)
RADIAL = {"one-hidden-layer": ((8,), True), "affine-no-bias": ((), False), "two-hidden-layers": ((6, 5), True)}
ATOL = {torch.float64: 1e-10, torch.float32: 2e-4}


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


def _edges(dtype: torch.dtype) -> EdgeGeometry:
    grid = build_icosphere_grid(subdivisions=1, dtype=dtype)  # 42 nodes
    return compute_edge_geometry(grid, build_tangent_frames(grid.nodes), CUTOFF, max_frequency=4)


def _kernels(count: int, types: str, radial: str, dtype: torch.dtype, seed: int) -> list[SO2SteerableKernel]:
    type_in, type_out = TYPES[types]
    hidden, bias = RADIAL[radial]
    torch.manual_seed(seed)
    return [
        SO2SteerableKernel(type_in, type_out, cutoff=CUTOFF, n_radial_basis=5, radial_hidden_features=hidden, bias=bias, dtype=dtype)
        for _ in range(count)
    ]


def _leaf(field_type: SO2FieldType, n_nodes: int, dtype: torch.dtype, seed: int) -> Tensor:
    return torch.randn(n_nodes, field_type.dimension, dtype=dtype, generator=torch.Generator().manual_seed(seed)).requires_grad_(True)


def _sum_edge_by_edge(messages: Tensor, weights: Tensor, edges: EdgeGeometry) -> Tensor:
    """``sum_{e -> i} weights_e messages_e`` on flat messages, one edge at a time."""
    total = torch.zeros(edges.row_ptr.shape[0] - 1, messages.shape[1], dtype=messages.dtype)
    for edge in range(edges.n_edges):
        target = int(edges.target_index[edge])
        total[target] = total[target] + weights[edge] * messages[edge]
    return total


@pytest.fixture(scope="module")
def _built_extension() -> None:
    try:
        fused_factored.extension(cuda=False)
    except Exception as error:  # noqa: BLE001 - any build failure means "not here"
        pytest.skip(f"the fused factored extension did not build here: {error}")


# ---- Several kernels in one pass. ----


@pytest.mark.parametrize(("types", "radial"), list(itertools.product(TYPES, RADIAL)))
@pytest.mark.parametrize("count", [1, 3])
def test_the_stacked_evaluation_matches_one_kernel_after_another(types: str, radial: str, count: int, dtype: torch.dtype) -> None:
    edges = _edges(dtype)
    kernels = _kernels(count, types, radial, dtype, seed=1)
    type_in, type_out = TYPES[types]
    x = gather_to_edges(SO2FeatureField.from_flat(type_in, _leaf(type_in, edges.row_ptr.shape[0] - 1, dtype, 2).detach()), edges.source_index)

    stacked = evaluate_stacked(kernels, x, edges)

    assert set(stacked) == set(type_out.frequencies)
    for index, kernel in enumerate(kernels):
        expected = kernel(x, edges)
        for frequency in type_out.frequencies:
            assert stacked[frequency].shape == (count, *expected[frequency].shape)
            assert torch.allclose(stacked[frequency][index], expected[frequency], atol=ATOL[dtype], rtol=0.0), (
                f"kernel {index}, frequency {frequency}: max |diff| {float((stacked[frequency][index] - expected[frequency]).abs().max()):.3e}"
            )


@pytest.mark.parametrize("types", list(TYPES))
def test_the_stacked_evaluations_gradients_match_one_kernel_after_another(types: str) -> None:
    dtype = torch.float64
    edges = _edges(dtype)
    kernels = _kernels(2, types, "one-hidden-layer", dtype, seed=3)
    type_in, type_out = TYPES[types]
    leaf = _leaf(type_in, edges.row_ptr.shape[0] - 1, dtype, 4)
    probe = torch.randn(2, edges.n_edges, type_out.dimension, dtype=dtype, generator=torch.Generator().manual_seed(5))
    parameters = [parameter for kernel in kernels for parameter in kernel.parameters()]
    names = ["input", *(f"kernel {index}: {name}" for index, kernel in enumerate(kernels) for name, _ in kernel.named_parameters())]

    def loss(stacked: bool) -> Tensor:
        x = gather_to_edges(SO2FeatureField.from_flat(type_in, leaf), edges.source_index)
        if stacked:
            outputs = evaluate_stacked(kernels, x, edges)
            flat = torch.stack([SO2FeatureField(type_out, {f: t[index] for f, t in outputs.items()}).to_flat() for index in range(2)])
        else:
            flat = torch.stack([kernel(x, edges).to_flat() for kernel in kernels])
        return (flat * probe).sum()

    for name, a, b in zip(names, torch.autograd.grad(loss(True), [leaf, *parameters]), torch.autograd.grad(loss(False), [leaf, *parameters]), strict=True):
        assert torch.allclose(a, b, atol=1e-9, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_the_stacked_evaluation_makes_the_kernels_entry_checks() -> None:
    edges = _edges(torch.float64)
    kernels = _kernels(2, "all-blocks", "one-hidden-layer", torch.float64, seed=6)
    wrong_type = SO2FieldType({0: 1})
    x = SO2FeatureField.from_flat(wrong_type, torch.zeros(edges.n_edges, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="Expected a field of type"):
        evaluate_stacked(kernels, x, edges)
    type_in = TYPES["all-blocks"][0]
    on_nodes = SO2FeatureField.from_flat(type_in, torch.zeros(edges.row_ptr.shape[0] - 1, type_in.dimension, dtype=torch.float64))
    with pytest.raises(ValueError, match=r"x\.batch_shape must equal \(edges\.n_edges,\)"):
        evaluate_stacked(kernels, on_nodes, edges)


# ---- Each target's weighted sum of the messages, by the named implementation. ----


@pytest.mark.parametrize("implementation", ["direct", "factored", "fused-factored"])
@pytest.mark.parametrize(("types", "radial"), [("all-blocks", "one-hidden-layer"), ("scalars-only", "affine-no-bias"), ("no-frequency-0", "two-hidden-layers"), ("one-sided", "one-hidden-layer")])
def test_aggregate_messages_is_the_weighted_sum_of_forwards_messages(
    implementation: str, types: str, radial: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    if implementation == "fused-factored":
        request.getfixturevalue("_built_extension")
        monkeypatch.setattr(fused_factored, "MODE", "cpu")
    edges = _edges(dtype)
    (kernel,) = _kernels(1, types, radial, dtype, seed=7)
    type_in, type_out = TYPES[types]
    x = SO2FeatureField.from_flat(type_in, _leaf(type_in, edges.row_ptr.shape[0] - 1, dtype, 8).detach())
    weights = torch.rand(edges.n_edges, dtype=dtype, generator=torch.Generator().manual_seed(9))

    with torch.no_grad():
        expected = _sum_edge_by_edge(kernel(gather_to_edges(x, edges.source_index), edges).to_flat(), weights, edges)
        actual = SO2FeatureField(type_out, aggregate_messages(kernel, x, edges, weights, implementation)).to_flat()  # type: ignore[arg-type]
        with_products = SO2FeatureField(
            type_out, aggregate_messages(kernel, x, edges, weights, implementation, kernel.node_products(x))  # type: ignore[arg-type]
        ).to_flat()

    assert torch.allclose(actual, expected, atol=ATOL[dtype], rtol=0.0), f"max |diff| {float((actual - expected).abs().max()):.3e}"
    assert torch.allclose(with_products, actual, atol=ATOL[dtype], rtol=0.0), "the node products passed in are the ones computed"


@pytest.mark.parametrize("implementation", ["factored", "fused-factored"])
def test_the_implementations_gradients_match_the_direct_ones(
    implementation: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    if implementation == "fused-factored":
        request.getfixturevalue("_built_extension")
        monkeypatch.setattr(fused_factored, "MODE", "cpu")
    dtype = torch.float64
    edges = _edges(dtype)
    (kernel,) = _kernels(1, "all-blocks", "one-hidden-layer", dtype, seed=10)
    type_in, type_out = TYPES["all-blocks"]
    n_nodes = edges.row_ptr.shape[0] - 1
    leaf = _leaf(type_in, n_nodes, dtype, 11)
    weights = torch.rand(edges.n_edges, dtype=dtype, generator=torch.Generator().manual_seed(12)).requires_grad_(True)
    probe = torch.randn(n_nodes, type_out.dimension, dtype=dtype, generator=torch.Generator().manual_seed(13))
    inputs = [leaf, weights, *kernel.parameters()]
    names = ["input", "weights", *(name for name, _ in kernel.named_parameters())]

    def gradients(which: str) -> tuple[Tensor, ...]:
        outputs = aggregate_messages(kernel, SO2FeatureField.from_flat(type_in, leaf), edges, weights, which)  # type: ignore[arg-type]
        return torch.autograd.grad((SO2FeatureField(type_out, outputs).to_flat() * probe).sum(), inputs)

    for name, a, b in zip(names, gradients(implementation), gradients("direct"), strict=True):
        assert torch.allclose(a, b, atol=1e-9, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_the_direct_implementation_takes_a_depthwise_kernel(dtype: torch.dtype) -> None:
    edges = _edges(dtype)
    field_type = SO2FieldType({0: 2, 1: 2, 2: 1})
    torch.manual_seed(14)
    kernel = SO2DepthwiseKernel(field_type, cutoff=CUTOFF, n_radial_basis=5, radial_hidden_features=(8,), dtype=dtype)
    x = SO2FeatureField.from_flat(field_type, _leaf(field_type, edges.row_ptr.shape[0] - 1, dtype, 15).detach())
    weights = torch.rand(edges.n_edges, dtype=dtype, generator=torch.Generator().manual_seed(16))
    with torch.no_grad():
        expected = _sum_edge_by_edge(kernel(gather_to_edges(x, edges.source_index), edges).to_flat(), weights, edges)
        actual = SO2FeatureField(field_type, aggregate_messages(kernel, x, edges, weights, "direct")).to_flat()
    assert torch.allclose(actual, expected, atol=ATOL[dtype], rtol=0.0), f"max |diff| {float((actual - expected).abs().max()):.3e}"


def test_an_unknown_implementation_is_refused() -> None:
    edges = _edges(torch.float64)
    (kernel,) = _kernels(1, "all-blocks", "one-hidden-layer", torch.float64, seed=17)
    type_in = TYPES["all-blocks"][0]
    x = SO2FeatureField.from_flat(type_in, torch.zeros(edges.row_ptr.shape[0] - 1, type_in.dimension, dtype=torch.float64))
    with pytest.raises(ValueError, match="implementation must be 'direct', 'factored' or 'fused-factored', got 'fused'"):
        aggregate_messages(kernel, x, edges, torch.ones(edges.n_edges, dtype=torch.float64), "fused")  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", ["0", "cpu"])
def test_the_kernels_own_factored_entry_points_choose_by_the_fused_switch(
    mode: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """``forward_factored`` and ``forward_factored_aggregated`` called directly: the eager factored order with the
    fused kernel off, the fused op with it on, the same values either way."""
    if mode == "cpu":
        request.getfixturevalue("_built_extension")
    monkeypatch.setattr(fused_factored, "MODE", mode)
    dtype = torch.float64
    edges = _edges(dtype)
    (kernel,) = _kernels(1, "all-blocks", "one-hidden-layer", dtype, seed=18)
    type_in = TYPES["all-blocks"][0]
    x = SO2FeatureField.from_flat(type_in, _leaf(type_in, edges.row_ptr.shape[0] - 1, dtype, 19).detach())
    weights = torch.rand(edges.n_edges, dtype=dtype, generator=torch.Generator().manual_seed(20))
    calls: list[str] = []
    for name in ("forward", "forward_aggregated"):
        original = getattr(fused_factored, name)
        monkeypatch.setattr(fused_factored, name, lambda *a, _original=original, _name=name, **k: (calls.append(_name), _original(*a, **k))[1])

    with torch.no_grad():
        messages = kernel.forward_factored(x, edges).to_flat()
        aggregated = kernel.forward_factored_aggregated(x, edges, weights).to_flat()
        eager_messages = kernel.factored_messages(x, edges).to_flat()
        direct = kernel(gather_to_edges(x, edges.source_index), edges).to_flat()

    assert calls == (["forward", "forward_aggregated"] if mode == "cpu" else [])
    assert torch.allclose(eager_messages, direct, atol=1e-10, rtol=0.0), f"max |diff| {float((eager_messages - direct).abs().max()):.3e}"
    assert torch.allclose(messages, direct, atol=1e-10, rtol=0.0), f"max |diff| {float((messages - direct).abs().max()):.3e}"
    expected = _sum_edge_by_edge(direct, weights, edges)
    assert torch.allclose(aggregated, expected, atol=1e-10, rtol=0.0), f"max |diff| {float((aggregated - expected).abs().max()):.3e}"


# ---- The layout other modules read. ----


@pytest.mark.parametrize("types", list(TYPES))
def test_the_layout_partitions_the_heads_outputs_into_blocks(types: str) -> None:
    (kernel,) = _kernels(1, types, "one-hidden-layer", torch.float64, seed=21)
    type_in, type_out = TYPES[types]
    layout = kernel.layout
    assert isinstance(layout, KernelLayout)

    # The phase-carrying blocks tile the complex head's columns in order, 2 b_m a_n reals each.
    offset = 0
    for block, width in zip(layout.order, layout.widths, strict=True):
        frequency_n, frequency_m, role = block
        assert (frequency_n, frequency_m) != (0, 0) and role in ("linear", "antilinear")
        assert role == "linear" or (frequency_n >= 1 and frequency_m >= 1), "an antilinear block needs both frequencies nonzero"
        assert width == 2 * type_out.multiplicity(frequency_m) * type_in.multiplicity(frequency_n)
        assert layout.ranges[block] == slice(offset, offset + width)
        # |k| of the harmonic e^{ik phi} the block multiplies.
        assert layout.powers[block] == (abs(frequency_m - frequency_n) if role == "linear" else frequency_m + frequency_n)
        offset += width
    assert offset == (kernel.complex_head.out_features if kernel.complex_head is not None else 0)
    assert set(layout.ranges) == set(layout.powers) == set(layout.order)
    assert layout.max_power == max(layout.powers.values(), default=0)

    # Every pair of an input with an output frequency has its linear block; the (0, 0) pair is the real head's.
    pairs = {(n, m) for n in type_in.frequencies for m in type_out.frequencies}
    assert {(n, m) for n, m, role in layout.order if role == "linear"} == pairs - {(0, 0)}
    has_real = (0, 0) in pairs
    assert (kernel.real_head is not None) == has_real
    assert layout.blocks == ((((0, 0, "real"),) if has_real else ()) + layout.order)
    if has_real:
        assert kernel.real_head.out_features == type_out.multiplicity(0) * type_in.multiplicity(0)


def test_the_layout_is_what_the_kernels_own_evaluations_read() -> None:
    (kernel,) = _kernels(1, "all-blocks", "one-hidden-layer", torch.float64, seed=22)
    assert list(kernel.layout.order) == kernel._coefficient_order
    assert list(kernel.layout.widths) == kernel._coefficient_widths
    assert kernel.layout.ranges is kernel._pair_ranges and kernel.layout.powers is kernel._pair_powers
    assert list(kernel.layout.blocks) == kernel._blocks()
    # The node products of the factored order are keyed by the layout's blocks.
    type_in = TYPES["all-blocks"][0]
    products = kernel.node_products(SO2FeatureField.from_flat(type_in, torch.zeros(5, type_in.dimension, dtype=torch.float64)))
    assert set(products) == set(kernel.layout.blocks)
