"""Gather and scatter primitives shared by the edge-aggregating layers.

Private module: plumbing for ``convolution.py``, ``attention.py`` and
``kernels.py``, operating on ``SO2FeatureField``'s per-frequency dict layout
only.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from gm_attention.discretization.edge_geometry import EdgeGeometry
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType


def validate_node_field(
    x: SO2FeatureField,
    field_type: SO2FieldType,
    edges: EdgeGeometry,
) -> None:
    """The entry check of a graph-path forward: ``x`` has the layer's input
    type and one feature per node of ``edges`` (``n_nodes`` from
    ``edges.row_ptr``)."""
    if x.field_type != field_type:
        raise ValueError(f"Expected a field of type {field_type!r}, got {x.field_type!r}.")

    n_nodes = edges.row_ptr.shape[0] - 1

    if x.batch_shape != (n_nodes,):
        raise ValueError(
            f"x.batch_shape must equal (n_nodes,) = ({n_nodes},), inferred "
            f"from edges.row_ptr, got {tuple(x.batch_shape)}."
        )


def gather_to_edges(
    field: SO2FeatureField,
    index: Tensor,  # (n_edges,)
) -> SO2FeatureField:
    """Node-level field -> edge-level field along ``index``
    (``edges.source_index`` or ``edges.target_index``).

    ``index_select`` rather than advanced indexing: its backward is
    ``index_add_``, a plain scatter-add (atomics by default; the sorted
    implementation under ``torch.use_deterministic_algorithms``).
    """
    with torch.profiler.record_function("gm::gather"):
        return SO2FeatureField(
            field.field_type,
            {
                frequency: tensor.index_select(0, index)
                for frequency, tensor in field.coefficients.items()
            },
        )


def scatter_add_to_nodes(
    values: Tensor,  # (n_edges, ...)
    row_ptr: Tensor,  # (n_nodes + 1,)
) -> Tensor:  # (n_nodes, ...)
    """Edge-level values -> node-level sum.

    ``values`` must be in the target-major edge order of ``EdgeGeometry``
    that ``row_ptr`` indexes. A node with no incident edges sums to ``0``.
    """
    with torch.profiler.record_function("gm::scatter_add"):
        return torch.segment_reduce(values, "sum", offsets=row_ptr, axis=0)


def scatter_max_to_nodes(
    values: Tensor,  # (n_edges,)
    row_ptr: Tensor,  # (n_nodes + 1,)
) -> Tensor:  # (n_nodes,)
    """Edge-level scalars -> node-level max, for a numerically stable softmax.

    Same ordering requirement as :func:`scatter_add_to_nodes`. A node with
    no incident edges reduces to ``-inf``.
    """
    return torch.segment_reduce(values, "max", offsets=row_ptr, axis=0)


def weighted_segment_sum(
    messages: SO2FeatureField | Mapping[int, Tensor],  # batch (n_edges,)
    weights: Tensor,  # (n_edges,)
    row_ptr: Tensor,  # (n_nodes + 1,)
) -> dict[int, Tensor]:  # per frequency, (n_nodes, b_n[, 2])
    """Each target's weighted sum of its incoming messages, ``sum_{e -> i} weights_e message_e``.

    What every aggregating layer does with per-edge messages: the attention
    under its attention weights, a convolution under its window times
    quadrature weight. One scalar per edge is broadcast over a frequency's
    multiplicity and coordinate axes (a scalar commutes with every
    ``rho_n``), and the products are summed over each target's incident
    edges by :func:`scatter_add_to_nodes`. ``messages`` is a field, or the
    per-frequency tensors of one.
    """
    coefficients = messages.coefficients if isinstance(messages, SO2FeatureField) else messages
    n_edges = weights.shape[0]
    outputs: dict[int, Tensor] = {}
    for frequency in sorted(coefficients):
        # (n_edges, b_n) at frequency 0, (n_edges, b_n, 2) above it.
        message = coefficients[frequency]
        per_edge_weight = weights.reshape(n_edges, *([1] * (message.ndim - 1)))  # (n_edges, 1[, 1])
        outputs[frequency] = scatter_add_to_nodes(per_edge_weight * message, row_ptr)
    return outputs
