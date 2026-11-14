"""Tests for gm_attention.nn.graph_attention: the eager softmax and the graph path's two pipelines.

The oracle for :func:`softmax_weights` is the definition, written out one
target at a time: ``alpha_ij = c(v_ij) w_ij exp(s_ij) / sum_k c(v_ik) w_ik
exp(s_ik)`` with ``s_ij = <q_i, rho_attn(g_{i<-j}) k_j> / sqrt(dim rho_attn)``
in complex arithmetic and the windows as their formulas, no log domain, no
segment reduction and none of the package's gather, transport or window
code. The function is demanded to match it in float64 and float32, under
both windows, for one head and for several, with its gradients; to give a
partition of unity over every neighbourhood; to give exactly zero to an
edge outside the window however large its score; and to give each head of a
stacked call the weights of that head alone. The pipelines are checked
against the layers that run them: :func:`attend` and :func:`attend_stacked`
return what ``forward`` returns before its last pointwise step, to the bit,
and the stacked projection is the heads' own intertwiners side by side.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from gm_attention.discretization.edge_geometry import EdgeGeometry, compute_edge_geometry
from gm_attention.discretization.frames import build_tangent_frames
from gm_attention.discretization.grids.icosphere import build_icosphere_grid
from gm_attention.nn.attention import SO2MHSA, SO2Attention
from gm_attention.nn.graph_attention import attend, attend_stacked, concatenate_heads, softmax_weights, stacked_projection
from gm_attention.representations import so2
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType

CUTOFF = 0.6
#: One head's attention type; a field of ``n_heads`` heads has ``n_heads`` times every multiplicity.
HEAD_TYPE = SO2FieldType({0: 2, 1: 1, 2: 1})
ATOL = {torch.float64: 1e-10, torch.float32: 2e-5}


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


def _edges(dtype: torch.dtype, radius: float = CUTOFF) -> EdgeGeometry:
    grid = build_icosphere_grid(subdivisions=1, dtype=dtype)  # 42 nodes
    return compute_edge_geometry(grid, build_tangent_frames(grid.nodes), radius, max_frequency=4)


def _stacked_type(n_heads: int) -> SO2FieldType:
    return SO2FieldType({frequency: n_heads * multiplicity for frequency, multiplicity in HEAD_TYPE.items()})


def _field(field_type: SO2FieldType, n_nodes: int, dtype: torch.dtype, seed: int, scale: float = 1.0) -> SO2FeatureField:
    generator = torch.Generator().manual_seed(seed)
    return SO2FeatureField.from_flat(field_type, scale * torch.randn(n_nodes, field_type.dimension, dtype=dtype, generator=generator))


def _window(distances: Tensor, cutoff: float, kind: str) -> Tensor:
    """The two windows as their formulas (the edge sets here hold no edge on the hard window's boundary)."""
    if kind == "hard":
        return (distances <= cutoff).to(distances.dtype)
    return torch.clamp(1.0 - (distances / cutoff) ** 2, min=0.0) ** 2

# DEFINITION REFERENCE
def _weights_from_the_definition(
    queries: SO2FeatureField, keys: SO2FeatureField, edges: EdgeGeometry, n_heads: int, scale: float, cutoff: float, window: str
) -> Tensor:
    """``(n_edges, n_heads)``, one target and one head at a time."""
    n_edges = edges.n_edges
    weights = torch.zeros(n_edges, n_heads, dtype=queries.dtype)
    c = _window(edges.distances, cutoff, window) * edges.tangent_quadrature_weights  # (n_edges,)
    for head in range(n_heads):
        score = torch.zeros(n_edges, dtype=queries.dtype)
        for frequency, multiplicity in HEAD_TYPE.items():
            copies = slice(head * multiplicity, (head + 1) * multiplicity)  # head-major within the multiplicity axis
            if frequency == 0:
                q, k = queries[0][:, copies], keys[0][:, copies]
                score = score + (q[edges.target_index] * k[edges.source_index]).sum(-1)
            else:
                q, k = so2.as_complex(queries[frequency][:, copies]), so2.as_complex(keys[frequency][:, copies])
                transported = edges.transport_harmonic(frequency).unsqueeze(-1) * k[edges.source_index]  # e^{i n gamma} k_j
                score = score + (q[edges.target_index].conj() * transported).real.sum(-1)  # the real dot product
        unnormalized = c * torch.exp(score * scale)
        for target in range(edges.row_ptr.shape[0] - 1):
            neighbourhood = slice(int(edges.row_ptr[target]), int(edges.row_ptr[target + 1]))
            weights[neighbourhood, head] = unnormalized[neighbourhood] / unnormalized[neighbourhood].sum()
    return weights


# ---- The eager softmax against the definition. ----


@pytest.mark.parametrize("window", ["hard", "quartic"])
@pytest.mark.parametrize("n_heads", [1, 3])
def test_softmax_weights_match_the_definition(window: str, n_heads: int, dtype: torch.dtype) -> None:
    edges = _edges(dtype)
    n_nodes = edges.row_ptr.shape[0] - 1
    field_type = _stacked_type(n_heads)
    queries, keys = _field(field_type, n_nodes, dtype, seed=1), _field(field_type, n_nodes, dtype, seed=2)
    scale = HEAD_TYPE.dimension ** -0.5

    actual = softmax_weights(queries, keys, edges, n_heads=n_heads, scale=scale, cutoff=CUTOFF, window=window)  # type: ignore[arg-type]
    expected = _weights_from_the_definition(queries, keys, edges, n_heads, scale, CUTOFF, window)

    assert actual.shape == (edges.n_edges, n_heads) and actual.dtype == dtype
    assert torch.allclose(actual, expected, atol=ATOL[dtype], rtol=0.0), f"max |diff| {float((actual - expected).abs().max()):.3e}"


@pytest.mark.parametrize("window", ["hard", "quartic"])
def test_the_weights_are_a_partition_of_unity_over_each_neighbourhood(window: str, dtype: torch.dtype) -> None:
    edges = _edges(dtype)
    n_nodes = edges.row_ptr.shape[0] - 1
    field_type = _stacked_type(2)
    weights = softmax_weights(_field(field_type, n_nodes, dtype, 3), _field(field_type, n_nodes, dtype, 4), edges,
                              n_heads=2, scale=0.5, cutoff=CUTOFF, window=window)  # type: ignore[arg-type]
    totals = torch.zeros(n_nodes, 2, dtype=dtype).index_add_(0, edges.target_index, weights)
    assert bool((weights >= 0).all())
    assert torch.allclose(totals, torch.ones_like(totals), atol=ATOL[dtype], rtol=0.0), f"max |diff| {float((totals - 1).abs().max()):.3e}"


def test_an_edge_outside_the_window_weighs_exactly_zero_however_large_its_score(dtype: torch.dtype) -> None:
    """Edges out to 0.9 under a quartic window of radius 0.5, with scores in the hundreds: the clamped logarithm
    of a zero window is only about -87 in float32, so without the mask such an edge would win its neighbourhood's
    maximum and underflow every weight inside the window."""
    cutoff = 0.5
    edges = _edges(dtype, radius=0.9)
    n_nodes = edges.row_ptr.shape[0] - 1
    outside = edges.distances >= cutoff
    assert bool(outside.any()) and bool((~outside).any())
    field_type = _stacked_type(1)
    queries = _field(field_type, n_nodes, dtype, 5, scale=20.0).coefficients
    keys = _field(field_type, n_nodes, dtype, 6, scale=20.0).coefficients
    leaf = {frequency: tensor.clone().requires_grad_(True) for frequency, tensor in queries.items()}

    weights = softmax_weights(SO2FeatureField(field_type, leaf), SO2FeatureField(field_type, keys), edges, n_heads=1,
                              scale=1.0, cutoff=cutoff, window="quartic")
    gradients = torch.autograd.grad(weights.square().sum(), list(leaf.values()))

    assert bool(torch.isfinite(weights).all()), "no 0/0"
    assert bool((weights[outside] == 0).all()), "outside the support the weight is exactly zero"
    totals = torch.zeros(n_nodes, 1, dtype=dtype).index_add_(0, edges.target_index, weights)
    assert torch.allclose(totals, torch.ones_like(totals), atol=ATOL[dtype], rtol=0.0)
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients), "the backward holds no 0 * inf"


@pytest.mark.parametrize("window", ["hard", "quartic"])
def test_each_head_of_a_stacked_softmax_is_that_heads_softmax_alone(window: str) -> None:
    dtype = torch.float64
    edges = _edges(dtype)
    n_nodes = edges.row_ptr.shape[0] - 1
    n_heads = 3
    field_type = _stacked_type(n_heads)
    queries, keys = _field(field_type, n_nodes, dtype, 7), _field(field_type, n_nodes, dtype, 8)
    stacked = softmax_weights(queries, keys, edges, n_heads=n_heads, scale=0.5, cutoff=CUTOFF, window=window)  # type: ignore[arg-type]

    for head in range(n_heads):
        def one(field: SO2FeatureField) -> SO2FeatureField:
            return SO2FeatureField(HEAD_TYPE, {
                frequency: field[frequency][:, head * multiplicity:(head + 1) * multiplicity]
                for frequency, multiplicity in HEAD_TYPE.items()
            })

        alone = softmax_weights(one(queries), one(keys), edges, n_heads=1, scale=0.5, cutoff=CUTOFF, window=window)  # type: ignore[arg-type]
        assert alone.shape == (edges.n_edges, 1)
        assert torch.allclose(stacked[:, head], alone[:, 0], atol=1e-12, rtol=0.0), (
            f"head {head}: max |diff| {float((stacked[:, head] - alone[:, 0]).abs().max()):.3e}"
        )


@pytest.mark.parametrize("window", ["hard", "quartic"])
def test_softmax_gradients_match_the_definitions(window: str) -> None:
    dtype = torch.float64
    edges = _edges(dtype)
    n_nodes = edges.row_ptr.shape[0] - 1
    n_heads = 2
    field_type = _stacked_type(n_heads)
    flat_q = torch.randn(n_nodes, field_type.dimension, dtype=dtype, generator=torch.Generator().manual_seed(9)).requires_grad_(True)
    flat_k = torch.randn(n_nodes, field_type.dimension, dtype=dtype, generator=torch.Generator().manual_seed(10)).requires_grad_(True)
    probe = torch.randn(edges.n_edges, n_heads, dtype=dtype, generator=torch.Generator().manual_seed(11))
    queries, keys = SO2FeatureField.from_flat(field_type, flat_q), SO2FeatureField.from_flat(field_type, flat_k)

    actual = softmax_weights(queries, keys, edges, n_heads=n_heads, scale=0.5, cutoff=CUTOFF, window=window)  # type: ignore[arg-type]
    expected = _weights_from_the_definition(queries, keys, edges, n_heads, 0.5, CUTOFF, window)
    for name, a, b in zip(
        ("queries", "keys"),
        torch.autograd.grad((actual * probe).sum(), [flat_q, flat_k]),
        torch.autograd.grad((expected * probe).sum(), [flat_q, flat_k]),
        strict=True,
    ):
        assert torch.allclose(a, b, atol=1e-9, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


# ---- The pipelines are what the layers run. ----


@pytest.mark.parametrize("self_interaction", ["none", "linear"])
def test_attend_is_what_an_attention_forward_runs(self_interaction: str, dtype: torch.dtype) -> None:
    edges = _edges(dtype)
    type_in = SO2FieldType({0: 3, 1: 2, 2: 1})
    torch.manual_seed(12)
    layer = SO2Attention(type_in, HEAD_TYPE, SO2FieldType({0: 2, 1: 2}), cutoff=CUTOFF, self_interaction=self_interaction, dtype=dtype)  # type: ignore[arg-type]
    x = _field(type_in, edges.row_ptr.shape[0] - 1, dtype, 13)

    attended = attend(layer, x, edges, layer.route(x, edges))
    assert set(attended) == set(layer.field_type_out.frequencies)
    by_hand, forward = layer.add_self_interaction(x, attended), layer(x, edges)
    for frequency in layer.field_type_out.frequencies:
        assert torch.equal(by_hand[frequency], forward[frequency]), f"frequency {frequency} differs"


def test_attend_stacked_is_what_a_batched_multi_head_forward_runs(dtype: torch.dtype) -> None:
    edges = _edges(dtype)
    field_type = SO2FieldType({0: 4, 1: 4, 2: 2})
    torch.manual_seed(14)
    layer = SO2MHSA(field_type, 2, cutoff=CUTOFF, batched=True, dtype=dtype)
    x = _field(field_type, edges.row_ptr.shape[0] - 1, dtype, 15)

    attended = attend_stacked(layer, x, edges, layer.route(x, edges))
    by_hand, forward = layer.output_projection(SO2FeatureField(field_type, attended)), layer(x, edges)
    for frequency in field_type.frequencies:
        assert torch.equal(by_hand[frequency], forward[frequency]), f"frequency {frequency} differs"


def test_the_stacked_projection_is_the_heads_intertwiners_side_by_side(dtype: torch.dtype) -> None:
    field_type = SO2FieldType({0: 4, 1: 4, 2: 2})
    torch.manual_seed(16)
    layer = SO2MHSA(field_type, 2, cutoff=CUTOFF, dtype=dtype)
    x = _field(field_type, 17, dtype, 17)
    linears = [head.query for head in layer.heads]

    stacked = stacked_projection(linears, x)
    separate = concatenate_heads([linear(x) for linear in linears], field_type)  # head-major within each frequency

    assert stacked.field_type == field_type
    for frequency in field_type.frequencies:
        assert torch.allclose(stacked[frequency], separate[frequency], atol=ATOL[dtype], rtol=0.0), (
            f"frequency {frequency}: max |diff| {float((stacked[frequency] - separate[frequency]).abs().max()):.3e}"
        )
        # Head-major: the first half of the multiplicity axis is the first head's output.
        half = layer.field_type_attn.multiplicity(frequency)
        assert torch.allclose(stacked[frequency][:, :half], linears[0](x)[frequency], atol=ATOL[dtype], rtol=0.0)
