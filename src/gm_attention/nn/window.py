"""The aggregation window of a GM-aggregation, and its log-space form for an attention's softmax.

A GM-aggregation weights each neighbor ``j`` of a target ``i`` by a window
``c(v_ij)`` of the neighbor's tangent coordinates and by the tangent
quadrature weight ``w_ij``. A convolution multiplies its messages by
``c(v_ij) w_ij`` (:class:`~gm_attention.nn.convolution.SO2Convolution`); an
attention adds ``log c(v_ij) + log w_ij`` to each edge's score before the
softmax over the neighbourhood, so that its weights are

    alpha_ij = c(v_ij) w_ij exp(s_ij) / sum_k c(v_ik) w_ik exp(s_ik)

(:class:`~gm_attention.nn.attention.SO2Attention`). Both forms are defined
here once, for the eager layers, the fused kernels' geometry tables and the
stencil path alike.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import torch
from torch import Tensor

from gm_attention.discretization.edge_geometry import within_cutoff

WindowKind = Literal["hard", "quartic"]


def evaluate_aggregation_window(
    distances: Tensor,  # (...,)
    radius: float,
    kind: WindowKind,
) -> Tensor:  # (...,)
    """Evaluate a GM-aggregation window at the given geodesic distances.

    Coordinate independence requires the aggregation-window template
    ``c : R^d -> R_{>=0}`` to be gauge-invariant, ``c(gu) = c(u)`` for every
    ``g`` in the structure group. For ``G = SO(2)`` this forces ``c`` to
    depend on ``v`` only through ``r = ||v||``, so both windows are
    functions of the geodesic distance ``r`` alone.

    Parameters
    ----------
    distances
        Geodesic distances ``r``, arbitrary shape.
    radius
        The support radius: both windows are exactly zero for ``r > radius``.
    kind
        - ``"hard"``: ``c(r) = 1[r <= radius]``, the indicator that
          restricting to the edges within ``radius`` already computes.
        - ``"quartic"``: ``c(r) = (1 - (r/radius)^2)^2`` for ``r <= radius``,
          else ``0``. Continuously differentiable, with ``c(radius) = 0``
          and ``c'(radius) = 0``, so a neighbor crossing the boundary of
          the window enters or leaves without a jump.

    Returns
    -------
    Tensor
        Same shape as ``distances``.
    """
    if not (math.isfinite(radius) and radius > 0.0):
        raise ValueError(f"radius must be finite and positive, got {radius}.")

    if kind == "hard":
        # The same tolerant comparison that selected the edges (within_cutoff),
        # so the window never re-decides a boundary shell.
        return within_cutoff(distances, radius).to(distances.dtype)

    if kind == "quartic":
        ratio_squared = (distances / radius) ** 2  # (...,)
        return torch.relu(1.0 - ratio_squared) ** 2  # (...,)

    raise ValueError(f"window must be 'hard' or 'quartic', got {kind!r}.")


class SoftmaxBias(NamedTuple):
    """The window and quadrature weight of a set of edges as an attention's softmax reads them (:func:`softmax_bias`)."""

    #: ``log c(v) + log w`` per edge, each factor clamped at the dtype's smallest positive normal before the logarithm.
    bias: Tensor
    #: Whether the edge lies inside the window's support, ``c(v) > 0``.
    inside: Tensor
    #: The window ``c(v)`` itself.
    window: Tensor


def softmax_bias(
    distances: Tensor,  # (...,)
    quadrature_weights: Tensor,  # (...,)
    radius: float,
    kind: WindowKind,
) -> SoftmaxBias:
    """The log-space weight every edge adds to its attention score, and the window's support.

    The attention's softmax runs over ``ell_ij = scale * s_ij + bias_ij``
    with ``bias_ij = log c(v_ij) + log w_ij``. An edge outside the window's
    support carries no weight at all, which the logarithm cannot express:
    ``log`` of the clamped zero is finite (about ``-87`` in float32), and
    such an edge with a large score could win its neighbourhood's maximum.
    The callers therefore mask on ``inside``: the eager softmax and the
    stencil path set ``ell = -inf`` outside it before the maximum and the
    exponential, and the fused kernels skip the edge. Every target's
    self-loop lies inside the window (``c(0) = 1``) with a positive
    quadrature weight, so each neighbourhood keeps a finite maximum and a
    positive normalizer.

    Parameters
    ----------
    distances
        Geodesic distances of the edges.
    quadrature_weights
        Their tangent quadrature weights, same shape and dtype.
    radius, kind
        The window; see :func:`evaluate_aggregation_window`.

    Returns
    -------
    SoftmaxBias
        ``bias``, ``inside`` and the window values, each of ``distances``' shape.
    """
    window = evaluate_aggregation_window(distances, radius, kind)
    tiny = torch.finfo(distances.dtype).tiny
    bias = torch.log(window.clamp_min(tiny)) + torch.log(quadrature_weights.clamp_min(tiny))
    return SoftmaxBias(bias=bias, inside=window > 0.0, window=window)
