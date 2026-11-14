"""The attention's graph path, in the order it runs.

An attention forward over an edge list is three steps, each per target node:

1. **Project.** The queries ``W_Q f_i`` and the keys ``W_K f_j``, one per
   node. Keys are projected on the nodes and transported on the edges,
   which is exact because ``W_K`` intertwines.
2. **Weigh.** The scores ``s_ij = <q_i, rho_attn(g_{i<-j}) k_j> / sqrt(dim rho_attn)``
   and the softmax over each target's neighbourhood under the window and
   quadrature bias: the attention weights ``alpha_ij``.
3. **Aggregate.** ``y_i = sum_j alpha_ij V(v_ij) rho_in(g_{i<-j}) f_j``: the
   value kernel's messages, weighted and summed per target.

:func:`attend` runs them for one :class:`~gm_attention.nn.attention.SO2Attention`;
:func:`attend_stacked` for every head of an
:class:`~gm_attention.nn.attention.SO2MHSA` in one pass over the heads'
stacked parameters. Which implementation steps 2 and 3 use is not decided
here: the caller passes the route it selected
(:mod:`gm_attention.nn.routing`), and each function reads top to bottom as
the three steps with one branch per step.

- **project** (``route.heads``): an :class:`~gm_attention.nn.linear.SO2Linear`
  per head in :func:`attend`; :func:`stacked_projection` in
  :func:`attend_stacked`.
- **weigh** (``route.softmax``): ``"eager"`` is :func:`softmax_weights`, for
  one head and for stacked heads alike; ``"fused"`` is
  :func:`~gm_attention.nn.fused_attention.softmax_head` and
  :func:`~gm_attention.nn.fused_attention.softmax`.
- **aggregate** (``route.values``):
  :func:`~gm_attention.nn.kernels.aggregate_messages` by name. For the
  stacked heads ``"direct"`` is one pass of
  :func:`~gm_attention.nn.kernels.evaluate_stacked`, and the factored
  orders run head by head.

The stencil path's counterpart is :mod:`gm_attention.nn.stencil_attention`.
The paths agree to summation order: ``tests/nn/test_attention.py`` checks
the definition, ``tests/nn/test_attention_batched.py`` the stacked heads
against the sequential ones, ``tests/nn/test_fused_attention.py`` and
``tests/nn/test_fused_factored.py`` the fused implementations against the
eager ones, and ``tests/nn/test_routing.py`` that each route runs what it
names.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from gm_attention.discretization.edge_geometry import EdgeGeometry
from gm_attention.nn import fused_attention, fused_factored
from gm_attention.nn._scatter import (
    gather_to_edges,
    scatter_add_to_nodes,
    scatter_max_to_nodes,
)
from gm_attention.nn.kernels import (
    SO2SteerableKernel,
    ValueImplementation,
    aggregate_messages,
    evaluate_stacked,
    transport_field,
)
from gm_attention.nn.linear import SO2Linear
from gm_attention.nn.routing import AttentionRoute
from gm_attention.nn.window import WindowKind, softmax_bias
from gm_attention.representations import so2
from gm_attention.representations.field_type import (
    SO2FeatureField,
    SO2FieldType,
)

if TYPE_CHECKING:
    from gm_attention.nn.attention import SO2MHSA, SO2Attention


def attend(
    head: SO2Attention,
    x: SO2FeatureField,
    edges: EdgeGeometry,
    route: AttentionRoute,
    products: dict[tuple[int, int, str], Tensor] | None = None,
    groups: tuple[Tensor, Tensor, Tensor] | None = None,
) -> dict[int, Tensor]:
    """One head's attention over ``edges``: score, normalize and aggregate by the implementations ``route`` names.

    What :meth:`SO2Attention.forward` and each chunk of
    :meth:`SO2Attention.forward_chunked` run. Every step is per target (the
    softmax maximum, its normalizer and the value scatter key on
    ``row_ptr``), so restricting ``edges`` to a contiguous run of targets
    gives those targets the full result.

    Parameters
    ----------
    head
        The layer; its parameters are used, nothing is owned here.
    x
        The node field, of ``head.field_type_in``.
    edges
        Whole neighbourhoods in target-major order: the layer's edge set, or
        one chunk of it.
    route
        From :func:`~gm_attention.nn.routing.attention_route` on the same
        ``edges``.
    products, groups
        For the factored value implementations, what a chunked forward
        holds across its chunks; see
        :func:`~gm_attention.nn.kernels.aggregate_messages`.

    Returns
    -------
    dict[int, Tensor]
        The attended values per frequency of ``head.field_type_out``, before
        the layer's self-interaction.
    """
    # 1. Project. Queries: one projection per node, evaluated at the target's own feature.
    query_nodes = head.query(x)  # SO2FeatureField[attn], (n_nodes,)

    # Keys: project per node, then transport per edge (exact: W_K intertwines).
    key_nodes = head.key(x)  # type rho_attn, batch=(n_nodes,)

    # 2. Weigh: alpha_ij, (n_edges,).
    if route.softmax == "fused":
        # The scores, the window and quadrature bias and the per-target
        # softmax in one op per direction (fused_attention.softmax_head).
        attention_weight = fused_attention.softmax_head(head, query_nodes.to_flat(), key_nodes.to_flat(), edges)
    else:
        attention_weight = softmax_weights(
            query_nodes, key_nodes, edges, n_heads=1, scale=head.score_scale, cutoff=head.cutoff, window=head.window
        ).reshape(-1)

    # 3. Aggregate: y_i = sum_j alpha_ij V(v_ij) rho(g_{i<-j}) x_j; the kernel transports internally.
    # route.values: one message per edge and a weighted segment sum ("direct"), the
    # same from the kernel's factored order ("factored"), or the factored order and
    # the sum as one op per direction ("fused-factored": no weighted per-edge tensor).
    return aggregate_messages(head.value, x, edges, attention_weight, cast(ValueImplementation, route.values), products, groups)


def attend_stacked(mhsa: SO2MHSA, x: SO2FeatureField, edges: EdgeGeometry, route: AttentionRoute) -> dict[int, Tensor]:
    """Score, normalize and aggregate every head at once, by the implementations ``route`` names.

    The heads' query (key) intertwiners stacked along the output
    multiplicity form one intertwiner of the full type whose output copies,
    split within each frequency's multiplicity axis, are the heads' queries
    (keys); the value kernels stack the same way with per-head radial trunks
    and readouts, so the function and parameters are exactly the sequential
    path's. Scores form an ``(n_edges, n_heads)`` tensor whose per-target
    maxima and normalizers are taken per head, with the window and
    quadrature weight broadcast across heads; a contiguous target range is
    self-contained as in :func:`attend`. What is stacked is
    the projections, the softmax and the direct value kernels: under the
    factored switch the values are weighted and summed head by head
    (:func:`_aggregate_head_by_head`). No parameter is owned here.
    """
    heads = [cast("SO2Attention", head) for head in mhsa.heads]
    n_heads = len(heads)

    with torch.profiler.record_function("gm::attention/attend"):
        # 1. Project: every head's queries and keys from one stacked intertwiner each.
        queries = stacked_projection([head.query for head in heads], x)
        keys = stacked_projection([head.key for head in heads], x)

        # 2. Weigh: alpha_ij per head, (n_edges, n_heads).
        if route.softmax == "fused":
            # The scores, the window and quadrature bias and the per-target
            # softmax in one op per direction; the messages below come from
            # the value kernels as before.
            attention_weight = fused_attention.softmax(mhsa, queries.to_flat(), keys.to_flat(), edges)  # (n_edges, n_heads)
        else:
            attention_weight = softmax_weights(
                queries, keys, edges, n_heads=n_heads, scale=heads[0].score_scale, cutoff=heads[0].cutoff, window=heads[0].window
            )

        # 3. Aggregate.
        if route.values == "direct":
            # Every head's value kernel in one pass, the stacked messages weighted and summed per target.
            return _aggregate_stacked(mhsa, x, edges, attention_weight)
        # The factored order: weighted and summed per target head by
        # head, no stacked per-edge messages.
        return _aggregate_head_by_head(mhsa, x, edges, attention_weight, cast(ValueImplementation, route.values))


# ---------------------------------------------------------------------------
# The steps.


def stacked_projection(linears: Sequence[SO2Linear], x: SO2FeatureField) -> SO2FeatureField:
    """The heads' intertwiners applied at once: ``x`` projected onto the
    direct sum of their output types, head-major within each frequency."""
    outputs: dict[int, Tensor] = {}
    for frequency in x.field_type.frequencies:
        key = str(frequency)
        weight = torch.cat([linear.weight[key] for linear in linears], dim=0)  # (a, a[, 2])
        if frequency == 0:
            output = x[0] @ weight.transpose(-1, -2)  # (n_nodes, a)
            if linears[0].has_bias:
                output = output + torch.cat([linear.bias for linear in linears])
            outputs[0] = output
        else:
            outputs[frequency] = so2.as_real(
                so2.as_complex(x[frequency]) @ so2.as_complex(weight).transpose(-1, -2)
            )  # (n_nodes, a, 2)
    return SO2FeatureField(x.field_type, outputs)


def softmax_weights(
    queries: SO2FeatureField,
    keys: SO2FeatureField,
    edges: EdgeGeometry,
    *,
    n_heads: int,
    scale: float,
    cutoff: float,
    window: WindowKind,
) -> Tensor:
    """The attention weights ``(n_edges, n_heads)`` in eager PyTorch.

    ``alpha_ij = c(v_ij) w_ij exp(s_ij) / sum_k c(v_ik) w_ik exp(s_ik)`` per
    head, a partition of unity over each target's neighbourhood: the gathered
    queries, the gathered and transported keys, the scores, the window and
    quadrature bias (:func:`~gm_attention.nn.window.softmax_bias`) and the
    per-target softmax. This is the one eager softmax of the graph path, for
    a single head (``n_heads=1``) and for the stacked heads of an
    :class:`SO2MHSA` alike; the fused op
    (:func:`~gm_attention.nn.fused_attention.softmax`) and the stencil path
    compute the same weights from the same bias.

    Parameters
    ----------
    queries, keys
        The projected node fields, ``(n_nodes,)``, of the direct sum of the
        heads' attention types: each head's copies a contiguous run of every
        frequency's multiplicity axis.
    edges
        The edges to normalize over, whole neighbourhoods in target-major
        order.
    n_heads
        The number of heads the multiplicity axes split into.
    scale
        ``1 / sqrt(dim rho_attn)`` of one head.
    cutoff, window
        The aggregation window.
    """
    field_type = queries.field_type
    n_edges = edges.n_edges
    query_edges = gather_to_edges(queries, edges.target_index)
    key_edges = transport_field(  # type rho_attn, batch=(n_edges,)
        gather_to_edges(keys, edges.source_index), edges
    )

    # s_ij^(h) = <q_i^(h), rho(g_{i<-j}) k_j^(h)> / sqrt(dim rho_attn), summed
    # over frequencies in the packed real layout (rho_n orthogonal, so
    # invariant); each head's copies are a contiguous run of the frequency's
    # multiplicity axis.
    score = torch.zeros(n_edges, n_heads, dtype=query_edges[field_type.frequencies[0]].dtype, device=edges.row_ptr.device)
    for frequency in field_type.frequencies:
        product = query_edges[frequency] * key_edges[frequency]  # (n_edges, a[, 2])
        score = score + product.reshape(n_edges, n_heads, -1).sum(-1)
    score = score * scale  # (n_edges, n_heads)

    # Log-space weight ell_ij = s_ij + (log c(v_ij) + log w_ij), shifted by
    # each target's maximum before exponentiating (window included, so a
    # near-zero window on the largest score cannot underflow the rest).
    bias, inside_window, _ = softmax_bias(edges.distances, edges.tangent_quadrature_weights, cutoff, window)
    log_weight = score + bias.unsqueeze(-1)  # (n_edges, n_heads)

    # Compact support: an edge outside the window is -inf before the max
    # and the exp. log(tiny) alone is only ~-87 in float32, so such an edge
    # with a large score could win the max and underflow every in-window
    # weight to 0/0; masking before the exp (not a `where` after it) keeps
    # the backward free of 0 * inf. The max is finite: every target has its
    # self-loop inside the window. The shift is detached: the softmax is
    # invariant to it, so its gradient is exactly zero.
    log_weight = log_weight.masked_fill(~inside_window.unsqueeze(-1), float("-inf"))
    node_max = scatter_max_to_nodes(log_weight, edges.row_ptr).detach()  # (n_nodes, n_heads)
    unnormalized_weight = torch.exp(log_weight - node_max.index_select(0, edges.target_index))

    # Every node carries its own self-loop with strictly positive weight
    # (window(0) = 1, positive quadrature weight), so the sum is > 0.
    normalization = scatter_add_to_nodes(unnormalized_weight, edges.row_ptr)  # (n_nodes, n_heads)
    # alpha_ij: a partition of unity over each target's neighborhood.
    return unnormalized_weight / normalization.index_select(0, edges.target_index)  # (n_edges, n_heads)


def _aggregate_stacked(mhsa: SO2MHSA, x: SO2FeatureField, edges: EdgeGeometry, attention_weight: Tensor) -> dict[int, Tensor]:
    """Every head's steerable value kernel in the direct order in one pass
    (:func:`~gm_attention.nn.kernels.evaluate_stacked`), each head's messages
    weighted by its attention weights ``attention_weight[:, h]``, the heads
    merged head-major within each frequency's multiplicity axis and summed
    per target in one segment sum per frequency."""
    heads = [cast("SO2Attention", head) for head in mhsa.heads]
    n_heads = len(heads)
    n_edges = edges.n_edges
    field_type = mhsa.field_type_in

    source = gather_to_edges(x, edges.source_index)
    messages = evaluate_stacked(
        [cast(SO2SteerableKernel, head.value) for head in heads], source, edges
    )

    outputs: dict[int, Tensor] = {}
    for frequency in field_type.frequencies:
        message = messages[frequency]  # (n_heads, n_edges, b[, 2])
        weight = attention_weight.transpose(0, 1).reshape(
            n_heads, n_edges, *([1] * (message.ndim - 2))
        )
        weighted = (weight * message).transpose(0, 1)  # (n_edges, n_heads, b[, 2])
        # Head-major within the frequency's multiplicity axis: the order
        # concatenate_heads produces.
        merged = weighted.reshape(n_edges, field_type.multiplicity(frequency), *message.shape[3:])
        outputs[frequency] = scatter_add_to_nodes(merged, edges.row_ptr)
    return outputs


def _aggregate_head_by_head(mhsa: SO2MHSA, x: SO2FeatureField, edges: EdgeGeometry, attention_weight: Tensor,
                            implementation: ValueImplementation) -> dict[int, Tensor]:
    """Every head's steerable value kernel in the factored order, each head's
    messages weighted by its attention weights ``attention_weight[:, h]``
    and summed per target (one op per direction through the fused kernel
    under ``"fused-factored"``), the heads' node fields then
    concatenated head-major within each frequency: what
    :func:`_aggregate_stacked` forms from stacked per-edge messages,
    without the per-edge weighted tensor. Each head
    reads the node field and its own node-side mixes; the source grouping
    of the edges is one computation for every head, cached against the
    persistent geometry."""
    heads = [cast("SO2Attention", head) for head in mhsa.heads]
    fields: list[SO2FeatureField] = []
    groups = fused_factored.groups_for(edges, edges.source_index) if implementation == "fused-factored" else None
    for head, weights in zip(heads, attention_weight.unbind(1), strict=True):
        kernel = cast(SO2SteerableKernel, head.value)
        fields.append(SO2FeatureField(
            kernel.field_type_out,
            aggregate_messages(kernel, x, edges, weights.contiguous(), implementation, kernel.node_products(x), groups),
        ))
    return concatenate_heads(fields, mhsa.field_type_in).coefficients


def concatenate_heads(
    fields: Sequence[SO2FeatureField],
    field_type: SO2FieldType,
) -> SO2FeatureField:
    """Direct-sum same-typed fields along the multiplicity axis.

    Each field in ``fields`` must share the same field type, with every
    frequency's multiplicity exactly ``field_type.multiplicity(n) /
    len(fields)``, e.g. one head's worth of ``rho_attn``.
    """
    coefficients: dict[int, Tensor] = {}

    for frequency in field_type.frequencies:
        multiplicity_axis = -1 if frequency == 0 else -2
        coefficients[frequency] = torch.cat(
            [field[frequency] for field in fields], dim=multiplicity_axis
        )

    return SO2FeatureField(field_type, coefficients)
