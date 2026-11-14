"""Tests for gm_attention.nn.window: the aggregation window's log-space form for a softmax.

The oracle is the definition: ``bias = log c(r) + log w`` where the window
``c`` is positive, with the window from its formula. ``softmax_bias`` is
demanded to return that in float64 and float32 for both windows, the mask
of the window's support, and the window itself; a finite bias where the
window is zero (the clamp, which is why the callers mask); and the masked
bias of the stencil path and the fused kernels' geometry table are checked
to be this function's, so that the three softmaxes read one definition.
The window itself, ``evaluate_aggregation_window``, is tested in
``test_convolution.py`` and ``tests/discretization/test_cutoff_tolerance.py``.
"""

from __future__ import annotations

import math

import pytest
import torch

from gm_attention.discretization.edge_geometry import compute_edge_geometry
from gm_attention.discretization.frames import build_tangent_frames
from gm_attention.discretization.grids.icosphere import build_icosphere_grid
from gm_attention.discretization.stencil import build_tensor_grid_discretization, build_tensor_grid_stencil
from gm_attention.nn import convolution, fused_attention, window
from gm_attention.nn.attention import SO2Attention
from gm_attention.nn.stencil_attention import attention_phases
from gm_attention.nn.stencil_plan import build_stencil_plan
from gm_attention.nn.window import SoftmaxBias, evaluate_aggregation_window, softmax_bias
from gm_attention.representations.field_type import SO2FieldType

RADIUS = 0.7
ATOL = {torch.float64: 1e-12, torch.float32: 1e-5}


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


@pytest.mark.parametrize("kind", ["hard", "quartic"])
def test_the_bias_is_the_log_of_the_window_times_the_quadrature_weight(kind: str, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(0)
    distances = 1.2 * RADIUS * torch.rand(200, dtype=dtype, generator=generator)  # some beyond the radius
    distances[0] = 0.0
    weights = 0.01 + torch.rand(200, dtype=dtype, generator=generator)

    result = softmax_bias(distances, weights, RADIUS, kind)  # type: ignore[arg-type]

    assert isinstance(result, SoftmaxBias)
    inside = distances < RADIUS if kind == "quartic" else distances <= RADIUS
    expected_window = torch.where(inside, (1.0 - (distances / RADIUS) ** 2) ** 2 if kind == "quartic" else torch.ones_like(distances),
                                  torch.zeros_like(distances))
    assert torch.equal(result.inside, inside), "the support of the window"
    assert torch.allclose(result.window, expected_window, atol=ATOL[dtype], rtol=0.0)
    assert torch.equal(result.window, evaluate_aggregation_window(distances, RADIUS, kind))  # type: ignore[arg-type]
    expected = torch.log(expected_window[inside]) + torch.log(weights[inside])
    scale = float(expected.abs().max())
    assert torch.allclose(result.bias[inside], expected, atol=ATOL[dtype] * scale, rtol=0.0), (
        f"max |diff| {float((result.bias[inside] - expected).abs().max()):.3e}"
    )
    # Outside the support the logarithm is of the clamped zero: finite, and no weight; hence the mask.
    assert bool(torch.isfinite(result.bias).all())
    if bool((~inside).any()):
        assert float(result.bias[~inside].max()) < math.log(torch.finfo(dtype).tiny) + 1.0


def test_the_window_is_one_object_under_both_of_its_names() -> None:
    assert convolution.evaluate_aggregation_window is window.evaluate_aggregation_window
    assert convolution.WindowKind is window.WindowKind


@pytest.mark.parametrize("kind", ["hard", "quartic"])
def test_the_fused_geometry_table_and_the_stencil_phases_read_this_bias(kind: str, dtype: torch.dtype) -> None:
    """The three softmaxes share one definition: the fused kernels' per-edge table and the stencil path's per-slot
    table are ``softmax_bias`` of their geometry, to the bit."""
    cutoff = 0.6
    grid = build_icosphere_grid(subdivisions=1, dtype=dtype)
    edges = compute_edge_geometry(grid, build_tangent_frames(grid.nodes), cutoff, max_frequency=2)
    expected = softmax_bias(edges.distances, edges.tangent_quadrature_weights, cutoff, kind)  # type: ignore[arg-type]
    table = fused_attention.geometry(edges, cutoff, kind, dtype)
    assert torch.equal(table.bias, expected.bias)
    assert torch.equal(table.inside.bool(), expected.inside)
    assert torch.equal(table.weights, expected.window * edges.tangent_quadrature_weights)

    discretization = build_tensor_grid_discretization("legendre-gauss", 6, 12, coverage_radius=cutoff, dtype=dtype)
    plan = build_stencil_plan(build_tensor_grid_stencil(discretization, cutoff, n_latitude=6, n_longitude=12))
    field_type = SO2FieldType({0: 1, 1: 1})
    head = SO2Attention(field_type, field_type, field_type, cutoff=cutoff, window=kind, dtype=dtype)  # type: ignore[arg-type]
    slots = plan.stencil.geometry
    expected = softmax_bias(slots.distances, slots.tangent_quadrature_weights, cutoff, kind)  # type: ignore[arg-type]
    phases = attention_phases(head, plan)
    assert torch.equal(phases.bias[:-1], expected.bias.masked_fill(~expected.inside, -math.inf))
    assert float(phases.bias[-1]) == -math.inf, "the phantom slot carries no weight"
