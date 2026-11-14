"""The depth-1 architecture on a Gauss-Legendre pair with the bipartite decoder.

Oracles: the graph path on the pair's discretizations against the stencil path on its plans (the same function
to summation order; values in both dtypes, gradients in float64), two samples through the tiled geometry against
the two single calls (the union's sample-major field, and a ``(2, n)`` batch), the geometry's structure (both
levels' plans, the two bipartite hops, tiling), and the constructor's checks on the decode mode.
"""

from __future__ import annotations

import pytest
import torch

from experiments.shallow_water.models import BipartiteDecode, GmAttentionDepth1
from experiments.shallow_water.tensor_multiresolution import TensorGridMultiresolution, build_tensor_grid_multiresolution
from gm_attention.discretization.discretization import SphericalDiscretization
from gm_attention.nn.stencil_plan import StencilPlans
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType

FINE, COARSE = (8, 16), (4, 8)
DEEP, REFINE, ENCODE, INTERPOLATE = 1.2, 0.6, 0.6, 0.8
INPUT_TYPE, OUTPUT_TYPE = SO2FieldType({0: 4}), SO2FieldType({0: 3})
ATOL = {torch.float64: 1e-10, torch.float32: 2e-4}


def _geometry(dtype: torch.dtype) -> tuple[TensorGridMultiresolution, TensorGridMultiresolution]:
    return build_tensor_grid_multiresolution(
        FINE, COARSE, encode_cutoff=ENCODE, interpolate_cutoff=INTERPOLATE, deep_cutoff=DEEP, decode_refine_cutoff=REFINE,
        dtype=dtype,
    )


def _model(dtype: torch.dtype, **overrides) -> GmAttentionDepth1:
    torch.manual_seed(71)
    kwargs: dict = {
        "base_field_type": {0: 1, 1: 1, 2: 1}, "multiplicity": 2, "num_layers": 1, "num_heads": 1,
        "encode_cutoff": ENCODE, "deep_cutoff": DEEP, "decode_refine_cutoff": REFINE,
        "decode_mode": "bipartite", "decode_interpolate_cutoff": INTERPOLATE, "window": "hard",
        "nonlinearity": "scalar_gate_double_sigmoid", "decode_self_interaction": "linear",
        "input_field_type": {0: 4}, "output_field_type": {0: 3}, "dtype": dtype,
    }
    kwargs.update(overrides)
    return GmAttentionDepth1(**kwargs).eval()


def _input(n: int, dtype: torch.dtype, seed: int = 72, batch: int | None = None) -> SO2FeatureField:
    generator = torch.Generator().manual_seed(seed)
    shape = (n, 4) if batch is None else (batch, n, 4)
    return SO2FeatureField(INPUT_TYPE, {0: torch.randn(*shape, dtype=dtype, generator=generator)})


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


# ---------------------------------------------------------------- the geometry


def test_the_pair_carries_plans_on_both_levels_and_two_bipartite_hops() -> None:
    graph, plans = _geometry(torch.float64)
    assert graph.depth == plans.depth == 1 and graph.shapes == plans.shapes == (FINE, COARSE)
    assert all(isinstance(level, SphericalDiscretization) for level in graph.levels)
    assert all(isinstance(level, StencilPlans) for level in plans.levels)
    assert plans.levels[0].cutoffs == pytest.approx((REFINE,), abs=1e-12) and plans.levels[1].cutoffs == pytest.approx((DEEP,), abs=1e-12)
    assert graph.nodes_per_copy(0) == 128 and graph.nodes_per_copy(1) == 32
    hop = graph.hops[0]
    assert hop is plans.hops[0]
    assert hop.down_edges.row_ptr.shape == (33,) and hop.up_edges.row_ptr.shape == (129,)  # targets: coarse, then fine
    assert int(hop.down_edges.source_index.max()) < 128 and int(hop.up_edges.source_index.max()) < 32
    assert bool((hop.up_edges.row_ptr[1:] > hop.up_edges.row_ptr[:-1]).all()), "a fine node sees no coarse node"
    with pytest.raises(ValueError, match="positive"):
        build_tensor_grid_multiresolution(FINE, COARSE, encode_cutoff=0.0, interpolate_cutoff=INTERPOLATE, deep_cutoff=DEEP, decode_refine_cutoff=REFINE)
    with pytest.raises(ValueError, match="coarser"):
        build_tensor_grid_multiresolution(FINE, FINE, encode_cutoff=ENCODE, interpolate_cutoff=INTERPOLATE, deep_cutoff=DEEP, decode_refine_cutoff=REFINE)


def test_tiling_tiles_the_transfers_and_keeps_the_plans_with_the_copy_count() -> None:
    graph, plans = _geometry(torch.float64)
    tiled = plans.tile(3)
    assert tiled.copies == 3 and tiled.levels == plans.levels and tiled.n_nodes(0) == 3 * 128 and tiled.nodes_per_copy(0) == 128
    assert tiled.hops[0].down_edges.n_edges == 3 * plans.hops[0].down_edges.n_edges
    assert tiled.hops[0].up_edges.row_ptr.shape == (3 * 128 + 1,)
    assert plans.tile(1) is plans and tiled.tile(2).copies == 6
    tiled_graph = graph.tile(2)
    assert all(isinstance(level, SphericalDiscretization) and level.n_nodes == 2 * single.n_nodes
               for level, single in zip(tiled_graph.levels, graph.levels, strict=True))
    with pytest.raises(ValueError):
        plans.tile(0)


# ---------------------------------------------------------------- the model


def test_the_bipartite_model_agrees_between_the_graph_path_and_the_plans(dtype: torch.dtype) -> None:
    graph, plans = _geometry(dtype)
    model = _model(dtype)
    x = _input(128, dtype)
    with torch.no_grad():
        expected = model(x, graph)[0]
        actual = model(x, plans)[0]
    assert actual.shape == expected.shape == (128, 3)
    assert torch.allclose(actual, expected, atol=ATOL[dtype] * float(expected.abs().max()), rtol=0.0), (
        f"max |diff| {float((actual - expected).abs().max()):.3e}"
    )


def test_the_bipartite_models_gradients_agree_between_the_two_paths() -> None:
    graph, plans = _geometry(torch.float64)
    model = _model(torch.float64)
    flat = _input(128, torch.float64)[0]
    probe = torch.randn(128, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(73))
    parameters = list(model.parameters())

    def run(geometry: TensorGridMultiresolution) -> list[torch.Tensor]:
        leaf = flat.clone().requires_grad_(True)
        out = model(SO2FeatureField(INPUT_TYPE, {0: leaf}), geometry)[0]
        return list(torch.autograd.grad((out * probe).sum(), [leaf, *parameters], allow_unused=True))

    for name, a, b in zip(["input", *(n for n, _ in model.named_parameters())], run(plans), run(graph), strict=True):
        if a is None or b is None:
            assert a is None and b is None, name
            continue
        scale = max(1.0, float(b.abs().max()))
        assert torch.allclose(a, b, atol=1e-9 * scale, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_a_tiled_geometry_runs_two_samples_as_one_call(dtype: torch.dtype) -> None:
    """The union's sample-major field and a ``(2, n)`` batch both give the two single calls' outputs, on the plans
    (the stencil layers see a leading batch axis) and on the tiled discretizations (the graph path on the union)."""
    graph, plans = _geometry(dtype)
    model = _model(dtype)
    singles = [_input(128, dtype, seed=80 + b) for b in range(2)]
    torch.set_grad_enabled(False)
    expected = torch.cat([model(x, plans)[0] for x in singles])
    for geometry in (plans, graph):
        union = geometry.tile(2)
        stacked = torch.stack([x[0] for x in singles])  # (2, 128, 4)
        folded = model(SO2FeatureField(INPUT_TYPE, {0: stacked.reshape(256, 4)}), union)[0]
        batched = model(SO2FeatureField(INPUT_TYPE, {0: stacked}), union)[0]
        assert folded.shape == (256, 3) and batched.shape == (2, 128, 3)
        for label, actual in (("the union's field", folded), ("the batch", batched.reshape(256, 3))):
            assert torch.allclose(actual, expected, atol=ATOL[dtype] * float(expected.abs().max()), rtol=0.0), (
                f"{type(geometry.levels[0]).__name__}, {label}: max |diff| {float((actual - expected).abs().max()):.3e}"
            )
    torch.set_grad_enabled(True)


def test_the_decode_mode_is_checked() -> None:
    with pytest.raises(ValueError, match="decode_interpolate_cutoff"):
        _model(torch.float64, decode_interpolate_cutoff=None)
    with pytest.raises(ValueError, match="icosphere decoder has no interpolation radius"):
        _model(torch.float64, decode_mode="icosphere")
    with pytest.raises(ValueError, match="decode_mode"):
        _model(torch.float64, decode_mode="midpoint")
    icosphere = _model(torch.float64, decode_mode="icosphere", decode_interpolate_cutoff=None)
    assert not isinstance(icosphere.decode, BipartiteDecode) and "decode_mode='icosphere'" in icosphere.extra_repr()
    _, plans = _geometry(torch.float64)
    with pytest.raises(ValueError, match="one sample per call"):
        icosphere(_input(128, torch.float64), plans.tile(2))
