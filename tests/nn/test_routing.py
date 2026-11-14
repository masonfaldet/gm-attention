"""Tests for gm_attention.nn.routing: the route a layer reports is the implementation that runs.

The oracle is the forward itself. Every implementation a route can name is
counted where the layers call it (the fused ops through their module
functions, the eager factored order and the direct readout through the
kernel's methods, the eager softmax through the attention's), a layer is
run under every combination of the switches, and the counts are demanded to
be exactly what the route announced: the named implementation ran, as often
as the head strategy and the chunking say, and no other one did. The routes
themselves are checked against the table the switches define, each declined
fast path against the reason it must give (the switch, the device, each
bound of a kernel), and the chunking policy against the layer's mode. The
values under the routes are the business of the paths' own test files; here
a route is only demanded not to change them by being asked for.
"""

from __future__ import annotations

import itertools
import math
import types

import pytest
import torch

from gm_attention.discretization.edge_geometry import compute_edge_geometry
from gm_attention.discretization.frames import build_tangent_frames
from gm_attention.discretization.grid import median_nearest_neighbor_distance
from gm_attention.discretization.grids.icosphere import (
    build_icosphere_downsample_edges,
    build_icosphere_grid,
    build_icosphere_refinement,
)
from gm_attention.discretization.stencil import build_tensor_grid_discretization, build_tensor_grid_stencil
from gm_attention.nn import attention, fused_attention, fused_factored, fused_stencil, graph_attention, kernels, routing
from gm_attention.nn.attention import SO2MHSA, SO2Attention
from gm_attention.nn.blocks import IcoEncode
from gm_attention.nn.convolution import SO2Convolution
from gm_attention.nn.kernels import SO2SteerableKernel
from gm_attention.nn.routing import AttentionRoute, ConvolutionRoute
from gm_attention.nn.stencil_plan import build_stencil_plan
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType

CUTOFF = 0.55
FIELD_TYPE = SO2FieldType({0: 4, 1: 4, 2: 2})
TYPE_ATTN = SO2FieldType({0: 2, 1: 1, 2: 1})
HEADS = 2
#: Every implementation a graph route can name, by the counter that records it.
COUNTED = ("fused softmax", "fused softmax head", "eager softmax", "fused depthwise", "fused factored", "eager factored",
           "direct steerable", "stacked direct")
#: ``(GM_FACTORED_KERNEL, GM_FUSED_FACTORED, GM_FUSED_ATTENTION)`` as the module constants hold them.
SWITCHES = list(itertools.product((False, True), ("0", "1", "cpu"), ("0", "1", "cpu")))


def _edges(dtype: torch.dtype = torch.float64):
    grid = build_icosphere_grid(subdivisions=2, dtype=dtype)  # 162 nodes
    return compute_edge_geometry(grid, build_tangent_frames(grid.nodes), CUTOFF, max_frequency=2 * FIELD_TYPE.max_frequency)


def _field(n_nodes: int, field_type: SO2FieldType = FIELD_TYPE, dtype: torch.dtype = torch.float64, seed: int = 1) -> SO2FeatureField:
    generator = torch.Generator().manual_seed(seed)
    return SO2FeatureField.from_flat(field_type, torch.randn(n_nodes, field_type.dimension, dtype=dtype, generator=generator))


def _attention(seed: int = 0, **kwargs) -> SO2Attention:
    torch.manual_seed(seed)
    return SO2Attention(FIELD_TYPE, TYPE_ATTN, TYPE_ATTN, cutoff=CUTOFF, dtype=torch.float64, **kwargs)


def _mhsa(batched: bool, seed: int = 0, **kwargs) -> SO2MHSA:
    torch.manual_seed(seed)
    return SO2MHSA(FIELD_TYPE, HEADS, cutoff=CUTOFF, batched=batched, dtype=torch.float64, **kwargs)


def _convolution(depthwise: bool, seed: int = 0, **kwargs) -> SO2Convolution:
    torch.manual_seed(seed)
    return SO2Convolution(FIELD_TYPE, FIELD_TYPE, cutoff=CUTOFF, depthwise=depthwise, dtype=torch.float64, **kwargs)


def _set(monkeypatch: pytest.MonkeyPatch, factored: bool, fused_factored_mode: str, fused_attention_mode: str) -> None:
    monkeypatch.setattr(kernels, "FACTORED", factored)
    monkeypatch.setattr(fused_factored, "MODE", fused_factored_mode)
    monkeypatch.setattr(fused_attention, "MODE", fused_attention_mode)


def _expected_values(factored: bool, fused_factored_mode: str) -> str:
    """The value implementation the switches define on CPU tensors: ``"1"`` is the CUDA kernels only."""
    if not factored:
        return "direct"
    return "fused-factored" if fused_factored_mode == "cpu" else "factored"


@pytest.fixture(scope="module")
def _built_extensions() -> None:
    """The CPU drivers of the fused ops, built on first use; skip if no compiler is at hand."""
    try:
        fused_attention.extension(cuda=False)
        fused_factored.extension(cuda=False)
    except Exception as error:  # noqa: BLE001 - any build failure means "not here"
        pytest.skip(f"the fused extensions did not build here: {error}")


@pytest.fixture
def counts(monkeypatch: pytest.MonkeyPatch, _built_extensions: None) -> dict[str, int]:
    """How often each implementation ran, counted where the layers call it."""
    seen = dict.fromkeys(COUNTED, 0)

    def counting(owner: object, name: str, label: str) -> None:
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            seen[label] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)

    counting(fused_attention, "softmax", "fused softmax")
    counting(fused_attention, "softmax_head", "fused softmax head")
    counting(fused_attention, "forward_depthwise", "fused depthwise")
    counting(fused_factored, "forward_aggregated", "fused factored")
    counting(graph_attention, "softmax_weights", "eager softmax")  # one head or the stacked heads: the same function
    counting(SO2SteerableKernel, "factored_messages", "eager factored")
    counting(SO2SteerableKernel, "_forward_general", "direct steerable")
    counting(graph_attention, "evaluate_stacked", "stacked direct")
    return seen


def _ran(counts: dict[str, int]) -> dict[str, int]:
    return {name: count for name, count in counts.items() if count}


# ---- The route is what runs: SO2Attention, SO2MHSA, SO2Convolution and IcoEncode under every switch setting. ----


@pytest.mark.parametrize(("factored", "fused_factored_mode", "fused_attention_mode"), SWITCHES)
def test_an_attention_runs_the_implementations_its_route_names(
    factored: bool, fused_factored_mode: str, fused_attention_mode: str, counts: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set(monkeypatch, factored, fused_factored_mode, fused_attention_mode)
    edges = _edges()
    module, x = _attention(), _field(edges.row_ptr.shape[0] - 1)
    route = module.route(x, edges)
    softmax = "fused" if fused_attention_mode == "cpu" else "eager"
    values = _expected_values(factored, fused_factored_mode)
    assert (route.geometry, route.heads, route.softmax, route.values) == ("graph", "single", softmax, values)
    assert route.chunk_size is None and not route.rematerialize

    module(x, edges)
    expected = {
        "fused softmax head" if softmax == "fused" else "eager softmax": 1,
        {"direct": "direct steerable", "factored": "eager factored", "fused-factored": "fused factored"}[values]: 1,
    }
    assert _ran(counts) == expected, f"route {route} ran {_ran(counts)}"


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(("factored", "fused_factored_mode", "fused_attention_mode"), SWITCHES)
def test_a_multi_head_layer_runs_the_implementations_its_route_names(
    factored: bool, fused_factored_mode: str, fused_attention_mode: str, batched: bool, counts: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, factored, fused_factored_mode, fused_attention_mode)
    edges = _edges()
    module, x = _mhsa(batched), _field(edges.row_ptr.shape[0] - 1)
    route = module.route(x, edges)
    softmax = "fused" if fused_attention_mode == "cpu" else "eager"
    values = _expected_values(factored, fused_factored_mode)
    assert (route.geometry, route.heads, route.softmax, route.values) == ("graph", "stacked" if batched else "sequential", softmax, values)

    module(x, edges)
    if batched:
        # One softmax over the stacked heads; the stacked direct kernels in one pass, the factored orders head by head.
        expected = {"fused softmax" if softmax == "fused" else "eager softmax": 1}
        expected[{"direct": "stacked direct", "factored": "eager factored", "fused-factored": "fused factored"}[values]] = (
            1 if values == "direct" else HEADS
        )
    else:
        expected = {
            "fused softmax head" if softmax == "fused" else "eager softmax": HEADS,
            {"direct": "direct steerable", "factored": "eager factored", "fused-factored": "fused factored"}[values]: HEADS,
        }
    assert _ran(counts) == expected, f"route {route} ran {_ran(counts)}"


@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize(("factored", "fused_factored_mode", "fused_attention_mode"), SWITCHES)
def test_a_convolution_runs_the_implementation_its_route_names(
    factored: bool, fused_factored_mode: str, fused_attention_mode: str, depthwise: bool, counts: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, factored, fused_factored_mode, fused_attention_mode)
    edges = _edges()
    module, x = _convolution(depthwise), _field(edges.row_ptr.shape[0] - 1)
    route = module.route(x, edges)
    if depthwise:
        # A depthwise kernel has no factored order: the fused walk under GM_FUSED_ATTENTION, its own forward otherwise.
        values = "fused-depthwise" if fused_attention_mode == "cpu" else "direct"
    else:
        values = _expected_values(factored, fused_factored_mode)
    assert (route.geometry, route.values) == ("graph", values)

    module(x, edges)
    expected = {
        "direct": {} if depthwise else {"direct steerable": 1}, "factored": {"eager factored": 1},
        "fused-factored": {"fused factored": 1}, "fused-depthwise": {"fused depthwise": 1},
    }[values]
    assert _ran(counts) == expected, f"route {route} ran {_ran(counts)}"


@pytest.mark.parametrize(("factored", "fused_factored_mode"), [(False, "cpu"), (True, "0"), (True, "1"), (True, "cpu")])
def test_the_icosphere_encoder_runs_the_implementation_its_route_names(
    factored: bool, fused_factored_mode: str, counts: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set(monkeypatch, factored, fused_factored_mode, "0")
    coarse, fine, refinement = build_icosphere_refinement(2, dtype=torch.float64)
    cutoff = median_nearest_neighbor_distance(coarse)
    edges = build_icosphere_downsample_edges(fine, build_tangent_frames(fine.nodes), refinement.n_coarse_nodes, cutoff=cutoff)
    torch.manual_seed(3)
    encode = IcoEncode(FIELD_TYPE, TYPE_ATTN, cutoff=cutoff, dtype=torch.float64)
    x = _field(fine.n_nodes)
    route = encode.route(x, edges)
    values = _expected_values(factored, fused_factored_mode)
    assert isinstance(route, ConvolutionRoute) and (route.geometry, route.values) == ("graph", values)

    encode(x, edges)
    assert _ran(counts) == {{"direct": "direct steerable", "factored": "eager factored", "fused-factored": "fused factored"}[values]: 1}


# ---- Chunked evaluation: the policy the route reports, the heads one after another, a route per chunk. ----


@pytest.mark.parametrize("batched", [False, True])
def test_a_chunked_multi_head_layer_runs_head_by_head_and_its_route_says_so(
    batched: bool, counts: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set(monkeypatch, True, "cpu", "cpu")
    edges = _edges()
    n_nodes = edges.row_ptr.shape[0] - 1
    module, x = _mhsa(batched).eval(), _field(n_nodes)
    chunk_size = 37
    route = module.route(x, edges, chunk_size=chunk_size)
    assert (route.heads, route.softmax, route.values, route.chunk_size) == ("sequential", "fused", "fused-factored", chunk_size)
    declined = dict(route.declined)
    assert (routing.BATCHED in declined) == batched
    if batched:
        assert "one after another" in declined[routing.BATCHED]
        assert module.route(x, edges).heads == "stacked"  # the whole forward of the same layer

    with torch.no_grad():
        module.forward_chunked(x, edges, chunk_size=chunk_size)
    chunks = math.ceil(n_nodes / chunk_size)
    assert _ran(counts) == {"fused softmax head": HEADS * chunks, "fused factored": HEADS * chunks}


@pytest.mark.parametrize("rematerialize", [True, False])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("with_gradients", [True, False])
def test_the_route_reports_whether_a_chunked_attention_is_rematerialized(
    rematerialize: bool, training: bool, with_gradients: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Training mode, gradients enabled and ``GM_CHUNK_REMATERIALIZE``: all three, or each chunk keeps its tensors."""
    monkeypatch.setattr(attention, "REMATERIALIZE_CHUNKS", rematerialize)
    edges = _edges()
    x = _field(edges.row_ptr.shape[0] - 1)
    with torch.set_grad_enabled(with_gradients):
        for module in (_attention().train(training), _mhsa(False).train(training)):
            route = module.route(x, edges, chunk_size=16)
            assert route.chunk_size == 16 and route.rematerialize == (rematerialize and training and with_gradients)
        # The convolution has no such switch: it rematerializes whenever it trains with gradients.
        route = _convolution(False).train(training).route(x, edges, chunk_size=16)
        assert route.chunk_size == 16 and route.rematerialize == (training and with_gradients)


def test_a_chunk_is_routed_on_its_own_edges(counts: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """A bound the whole edge set breaks and a chunk's neighbourhoods fit: the whole forward runs eager, the
    chunks the fused op, and the route of the call describes the whole edge set."""
    _set(monkeypatch, False, "0", "cpu")
    edges = _edges()
    n_nodes = edges.row_ptr.shape[0] - 1
    module, x = _attention().eval(), _field(n_nodes)
    degrees = edges.row_ptr[1:] - edges.row_ptr[:-1]
    largest = int(degrees.max())
    assert int(degrees.min()) < largest, "the test needs neighbourhoods of different sizes"
    monkeypatch.setattr(fused_attention, "MAX_SLOTS", largest - 1)

    route = module.route(x, edges, chunk_size=1)
    assert route.softmax == "eager" and "slots" in dict(route.declined)[routing.FUSED_ATTENTION]
    with torch.no_grad():
        module.forward_chunked(x, edges, chunk_size=1)
    fitting = int((degrees < largest).sum())
    assert counts["fused softmax head"] == fitting and counts["eager softmax"] == n_nodes - fitting


def test_asking_for_a_route_changes_nothing() -> None:
    edges = _edges()
    module, x = _mhsa(True), _field(edges.row_ptr.shape[0] - 1)
    before = module(x, edges).to_flat()
    state = {name: value.clone() for name, value in module.state_dict().items()}
    for chunk_size in (None, 8):
        module.route(x, edges, chunk_size=chunk_size)
    after = module(x, edges).to_flat()
    assert torch.equal(before, after), f"max |diff| {float((before - after).abs().max()):.3e}"
    assert all(torch.equal(value, state[name]) for name, value in module.state_dict().items())


# ---- Why a fast path was declined: the switch, the device, the dtype, each bound. ----


def test_every_fast_path_passed_over_is_recorded_with_its_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    edges = _edges()
    module, x = _mhsa(True), _field(edges.row_ptr.shape[0] - 1)

    _set(monkeypatch, False, "0", "0")
    declined = dict(module.route(x, edges).declined)
    assert declined == {routing.FUSED_ATTENTION: "the switch is off.", routing.FACTORED_KERNEL: "the switch is off."}

    _set(monkeypatch, True, "1", "1")  # the CUDA kernels, CPU tensors
    declined = dict(module.route(x, edges).declined)
    assert set(declined) == {routing.FUSED_ATTENTION, routing.FUSED_FACTORED}
    assert all("CUDA" in reason and "cpu" in reason for reason in declined.values())

    _set(monkeypatch, True, "cpu", "cpu")
    assert module.route(x, edges).declined == ()


def test_a_depthwise_kernel_declines_the_factored_order_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, True, "cpu", "0")
    edges = _edges()
    route = _convolution(True).route(_field(edges.row_ptr.shape[0] - 1), edges)
    assert route.values == "direct"
    assert "SO2DepthwiseKernel has no factored order" in dict(route.declined)[routing.FACTORED_KERNEL]


@pytest.mark.parametrize(
    ("bound", "value", "match"),
    [("MAX_SLOTS", 1, "slots"), ("MAX_SMEM", 8, "shared memory"), ("MAX_D", 4, "wide"), ("MAX_F", 1, "frequencies"), ("MAX_H", 1, "heads")],
)
def test_the_fused_softmax_names_the_bound_it_declines_on(bound: str, value: int, match: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fused_attention, "MODE", "cpu")
    edges = _edges()
    module, x = _mhsa(True), _field(edges.row_ptr.shape[0] - 1)
    assert fused_attention.declined_softmax(module, x, edges) is None and fused_attention.softmax_enabled(module, x, edges)
    monkeypatch.setattr(fused_attention, bound, value)
    reason = fused_attention.declined_softmax(module, x, edges)
    assert reason is not None and match in reason, reason
    assert not fused_attention.softmax_enabled(module, x, edges)
    if bound != "MAX_H":  # one head is never too many
        head_reason = fused_attention.declined_softmax_head(module.heads[0], x, edges)
        assert head_reason is not None and match in head_reason, head_reason


@pytest.mark.parametrize(("bound", "value", "match"), [("MAX_K", 2, "trunk"), ("MAX_OUT", 4, "output type"), ("MAX_BM", 1, "multiplicity"), ("MAX_C", 4, "mixes")])
def test_the_fused_factored_kernel_names_the_bound_it_declines_on(bound: str, value: int, match: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fused_factored, "MODE", "cpu")
    edges = _edges()
    kernel, x = _attention().value, _field(edges.row_ptr.shape[0] - 1)
    assert fused_factored.declined(kernel, x, edges) is None and fused_factored.enabled(kernel, x, edges)
    monkeypatch.setattr(fused_factored, bound, value)
    reason = fused_factored.declined(kernel, x, edges)
    assert reason is not None and match in reason, reason
    assert not fused_factored.enabled(kernel, x, edges)


def test_the_fused_ops_decline_an_unsupported_dtype_and_an_empty_edge_set(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, True, "cpu", "cpu")
    edges = _edges()
    n_nodes = edges.row_ptr.shape[0] - 1
    module, conv = _mhsa(True), _convolution(True)
    # A field holds float32 or float64 only; the ops read a field's device and dtype and nothing else before deciding.
    half = types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float16)
    for reason in (fused_attention.declined_softmax(module, half, edges), fused_attention.declined_depthwise(conv, half, edges),
                   fused_factored.declined(module.heads[0].value, half, edges)):
        assert reason is not None and "float16" in reason, reason

    empty = edges.select(torch.arange(0))
    x = _field(n_nodes)
    for reason in (fused_attention.declined_softmax(module, x, empty), fused_attention.declined_softmax_head(module.heads[0], x, empty),
                   fused_attention.declined_depthwise(conv, x, empty), fused_factored.declined(module.heads[0].value, x, empty)):
        assert reason == "the edge set is empty."


# ---- The stencil path. ----


def _stencil(dtype: torch.dtype = torch.float64):
    discretization = build_tensor_grid_discretization("legendre-gauss", 8, 16, coverage_radius=CUTOFF, dtype=dtype)
    stencil = build_tensor_grid_stencil(discretization, CUTOFF, n_latitude=8, n_longitude=16)
    return discretization, build_stencil_plan(stencil)


@pytest.mark.parametrize("mode", ["0", "1", "cpu"])
def test_the_stencil_routes_follow_the_fused_stencil_switch(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if mode == "cpu":
        try:
            fused_stencil.extension(cuda=False)
        except Exception as error:  # noqa: BLE001
            pytest.skip(f"the fused stencil extension did not build here: {error}")
    monkeypatch.setattr(fused_stencil, "MODE", mode)
    discretization, plan = _stencil()
    x = _field(discretization.n_nodes)
    fused = mode == "cpu"

    for module, heads in ((_attention(), "single"), (_mhsa(False), "stacked"), (_mhsa(True), "stacked")):
        route = module.route(x, plan=plan)
        assert isinstance(route, AttentionRoute)
        assert (route.geometry, route.heads) == ("stencil", heads)  # the stencil path stacks the heads of any SO2MHSA
        assert (route.softmax, route.values) == (("fused-stencil", "fused-stencil") if fused else ("dense", "slot-table"))
        assert module.route(x, plan) == route  # a plan in the edges position counts as the plan
        assert (routing.FUSED_STENCIL in dict(route.declined)) == (not fused)

    for depthwise, values in ((False, "fused-stencil"), (True, "fused-stencil-depthwise")):
        route = _convolution(depthwise).route(x, plan=plan)
        assert (route.geometry, route.values) == ("stencil", values if fused else "slot-table")

    reasons = {"0": "the switch is off.", "1": "CUDA"}
    if not fused:
        assert reasons[mode] in dict(_attention().route(x, plan=plan).declined)[routing.FUSED_STENCIL]


def test_a_plan_has_no_chunked_route() -> None:
    discretization, plan = _stencil()
    x = _field(discretization.n_nodes)
    for module in (_attention(), _mhsa(True), _convolution(False)):
        with pytest.raises(TypeError, match="chunked evaluation runs on the graph path"):
            module.route(x, plan=plan, chunk_size=4)


# ---- The route as text. ----


def test_a_route_prints_its_implementations_and_one_line_per_declined_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, True, "0", "0")
    edges = _edges()
    module, x = _mhsa(True).train(), _field(edges.row_ptr.shape[0] - 1)
    whole = str(module.route(x, edges)).splitlines()
    assert whole[0] == "geometry=graph, heads=stacked, softmax=eager, values=factored, whole"
    assert whole[1:] == ["  not GM_FUSED_ATTENTION: the switch is off.", "  not GM_FUSED_FACTORED: the switch is off."]

    chunked = str(module.route(x, edges, chunk_size=64)).splitlines()
    assert chunked[0] == "geometry=graph, heads=sequential, softmax=eager, values=factored, chunks of 64 targets (rematerialized in the backward)"
    assert chunked[1].startswith("  not batched: a chunked forward runs the heads one after another")

    convolution = str(_convolution(False).eval().route(x, edges, chunk_size=64)).splitlines()
    assert convolution[0] == "geometry=graph, values=factored, chunks of 64 targets (saved tensors kept)"
