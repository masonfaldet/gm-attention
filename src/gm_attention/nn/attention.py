"""Gauge-equivariant self-attention over geodesic neighborhoods on the sphere.

:class:`SO2Attention` is single-head GM-self-attention specialized to
``SO(2)``: intertwiner query and key maps, a steerable value kernel, and a
softmax over each node's neighborhood weighted by the aggregation window and
the tangent quadrature weights. :class:`SO2MHSA` splits a field type across
heads, evaluated head by head or in one batched pass over the heads' stacked
parameters. Both support exact chunked evaluation over ranges of target nodes.

This module holds the two layers: their parameters, their entry checks and
what ``forward`` does with its arguments. A forward chooses its
implementation once (:meth:`SO2Attention.route`, from
:mod:`gm_attention.nn.routing`) and then runs it:

- over an edge list, :func:`~gm_attention.nn.graph_attention.attend` (one
  head) or :func:`~gm_attention.nn.graph_attention.attend_stacked` (the
  stacked heads of a batched :class:`SO2MHSA`), in
  :mod:`gm_attention.nn.graph_attention`: project, weigh, aggregate;
- over a :class:`~gm_attention.nn.stencil_plan.StencilPlan`,
  :func:`~gm_attention.nn.stencil_attention.stencil_attention` or
  :func:`~gm_attention.nn.stencil_attention.stencil_mhsa`;
- chunked, the graph path on one range of target nodes at a time, scheduled
  by :func:`~gm_attention.nn.chunking.sum_over_chunks`.

Every path computes the function stated in :class:`SO2Attention`'s
docstring, to summation order.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable, Sequence
from typing import Literal, cast

import torch
from torch import Tensor, nn

from gm_attention.discretization.discretization import SphericalDiscretization
from gm_attention.discretization.edge_geometry import EdgeGeometry
from gm_attention.nn import fused_attention, fused_factored, routing
from gm_attention.nn._scatter import validate_node_field
from gm_attention.nn.chunking import EdgeChunk, sum_over_chunks
from gm_attention.nn.convolution import SelfInteractionKind
from gm_attention.nn.graph_attention import attend, attend_stacked, concatenate_heads
from gm_attention.nn.kernels import SO2SteerableKernel
from gm_attention.nn.linear import SO2Linear
from gm_attention.nn.radial import RadialBasisKind
from gm_attention.nn.routing import AttentionRoute
from gm_attention.nn.stencil_plan import StencilPlan, StencilPlans, resolve_edges, split_edges_and_plan
from gm_attention.nn.window import WindowKind
from gm_attention.representations.field_type import (
    SO2FeatureField,
    SO2FieldType,
)

#: ``GM_CHUNK_REMATERIALIZE=0`` makes the attention's ``forward_chunked`` keep every chunk's saved tensors instead of
#: recomputing its forward in the backward (:func:`~gm_attention.nn.chunking.checkpointed`).
REMATERIALIZE_CHUNKS = os.environ.get("GM_CHUNK_REMATERIALIZE", "1") != "0"


#: How a neighbor's features become a message; ``"steerable"``: one steerable kernel ``rho_in -> rho_out`` per edge.
ValueKind = Literal["steerable"]


class SO2Attention(nn.Module):
    """Gauge-equivariant scaled dot-product attention over a geodesic neighborhood.

    With ``W_Q, W_K`` intertwiners ``rho_in -> rho_attn``
    (:class:`~gm_attention.nn.linear.SO2Linear`, ``W rho_in(g) = rho_attn(g) W``)
    and ``V`` a steerable kernel ``rho_in -> rho_out``
    (:class:`~gm_attention.nn.kernels.SO2SteerableKernel`), the output at
    node ``i`` is

        s_ij     = <W_Q f_i, rho_attn(g_{i<-j}) W_K f_j> / sqrt(dim rho_attn)
        alpha_ij = c(v_ij) w_ij exp(s_ij) / sum_k c(v_ik) w_ik exp(s_ik)
        y_i      = sum_j alpha_ij V(v_ij) rho_in(g_{i<-j}) f_j

    over the neighbors ``j`` within ``cutoff``, with ``c`` the aggregation
    window, ``w_ij`` the tangent quadrature weight and ``g_{i<-j}`` the
    transport along the edge. ``rho_attn`` is a direct sum of real ``SO(2)``
    irreps, hence orthogonal, so the Euclidean dot product is gauge
    invariant and the layer is gauge equivariant. Keys are projected per
    node and transported per edge, which is exact because ``W_K``
    intertwines: ``W_K(rho_in(g) v) = rho_attn(g) (W_K v)``.

    Parameters
    ----------
    field_type_in
        Input field type.
    field_type_attn
        The type queries and keys are projected into (``rho_attn``).
    field_type_out
        Output field type, the value kernel's output type.
    cutoff
        Support radius, shared between the value kernel's radial basis and
        the aggregation window.
    window
        The aggregation window weighting neighbors before the softmax
        normalization; see
        :func:`gm_attention.nn.window.evaluate_aggregation_window`.
    self_interaction
        ``"linear"`` adds a learned pointwise intertwiner of each node's own
        input to its output, outside the attention normalization; ``"none"``
        (default) adds nothing. Inside a
        :class:`~gm_attention.nn.blocks.SO2TransformerBlock` the residual
        update already provides the pointwise path.
    n_radial_basis, radial_hidden_features, radial_basis
        Passed to the value kernel (:class:`SO2SteerableKernel`).
    value_kind
        See :data:`ValueKind`.
    bias
        Whether the query, key and value maps carry a bias on their
        frequency-``0`` channels, the only place equivariance permits one
        (see :class:`SO2Linear`); also controls the value kernel's
        radial-MLP biases (see :class:`SO2SteerableKernel`).
    dtype, device
        Floating-point dtype and device of the parameters.
    """

    def __init__(
        self,
        field_type_in: SO2FieldType,
        field_type_attn: SO2FieldType,
        field_type_out: SO2FieldType,
        *,
        cutoff: float,
        window: WindowKind = "hard",
        self_interaction: SelfInteractionKind = "none",
        n_radial_basis: int = 8,
        radial_hidden_features: Sequence[int] = (16,),
        radial_basis: RadialBasisKind = "gaussian",
        bias: bool = True,
        value_kind: ValueKind = "steerable",
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if window not in ("hard", "quartic"):
            raise ValueError(f"window must be 'hard' or 'quartic', got {window!r}.")

        if self_interaction not in ("none", "linear"):
            raise ValueError(
                f"self_interaction must be 'none' or 'linear', got {self_interaction!r}."
            )

        if value_kind != "steerable":
            raise ValueError(f"value_kind must be 'steerable', got {value_kind!r}.")
        self.value_kind: ValueKind = value_kind

        self.field_type_in = field_type_in
        self.field_type_attn = field_type_attn
        self.field_type_out = field_type_out
        self.cutoff = float(cutoff)
        self.window: WindowKind = window
        self.self_interaction: SelfInteractionKind = self_interaction

        self.query = SO2Linear(
            field_type_in, field_type_attn, bias=bias, dtype=dtype, device=device
        )
        self.key = SO2Linear(
            field_type_in, field_type_attn, bias=bias, dtype=dtype, device=device
        )
        self.value = SO2SteerableKernel(
            field_type_in,
            field_type_out,
            cutoff=cutoff,
            n_radial_basis=n_radial_basis,
            radial_hidden_features=radial_hidden_features,
            radial_basis=radial_basis,
            bias=bias,
            dtype=dtype,
            device=device,
        )

        self.self_linear = (
            SO2Linear(
                field_type_in, field_type_out, bias=False, dtype=dtype, device=device
            )
            if self_interaction == "linear"
            else None
        )

        # S(q, k) = <q, k> / sqrt(dim(rho_attn)).
        self._score_scale = 1.0 / math.sqrt(field_type_attn.dimension)

    @property
    def score_scale(self) -> float:
        """``1 / sqrt(dim rho_attn)``: the factor on the query-key dot product, as every path of this layer applies it."""
        return self._score_scale

    def forward(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization | StencilPlan | StencilPlans | None = None,
        *,
        plan: StencilPlan | StencilPlans | None = None,
    ) -> SO2FeatureField:
        """Attend over each node's incoming neighborhood.

        Parameters
        ----------
        x
            Node-level feature field of type ``field_type_in``.
        edges
            Either an ``EdgeGeometry``, or a ``SphericalDiscretization``,
            from which ``edges_within(self.cutoff)`` is taken. A
            :class:`~gm_attention.nn.stencil_plan.StencilPlan` or
            :class:`~gm_attention.nn.stencil_plan.StencilPlans` in this
            position counts as ``plan``, as a block forwards it to its mixer.
        plan
            Instead of ``edges``: a plan over a stencil built at
            ``self.cutoff``, or a ``StencilPlans`` holding one, on which the
            layer is evaluated by
            :func:`~gm_attention.nn.stencil_attention.stencil_attention` on
            the dense fixed-grid layout, the same values to summation order;
            ``x`` may then carry leading batch axes.

        Returns
        -------
        SO2FeatureField
            Node-level feature field of type ``field_type_out``.
        """
        edges, plan = split_edges_and_plan(edges, plan, self.cutoff)
        if plan is not None:
            from gm_attention.nn.stencil_attention import stencil_attention
            return stencil_attention(self, x, plan)

        edges = resolve_edges(edges, self.cutoff)
        validate_node_field(x, self.field_type_in, edges)
        # The one place this call's softmax and value implementations are chosen; attend runs what it names.
        route = routing.attention_route(self, x, edges)
        with torch.profiler.record_function("gm::attention/attend"):
            attended = attend(self, x, edges, route)
        with torch.profiler.record_function("gm::attention/finish"):
            return self.add_self_interaction(x, attended)

    def route(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization | StencilPlan | StencilPlans | None = None,
        *,
        plan: StencilPlan | StencilPlans | None = None,
        chunk_size: int | None = None,
    ) -> AttentionRoute:
        """The implementations :meth:`forward` runs for these arguments
        (:meth:`forward_chunked` when ``chunk_size`` is given), and why each
        fast path it passes over was declined; see
        :mod:`gm_attention.nn.routing`. Nothing of the forward is computed.
        A chunked forward resolves the softmax and the values again for each
        chunk on that chunk's own edges; the route returned describes the
        whole edge set.
        """
        edges, plan = split_edges_and_plan(edges, plan, self.cutoff)
        if plan is not None:
            if chunk_size is not None:
                raise TypeError("A StencilPlan evaluates the layer through forward only; chunked evaluation runs on the graph path.")
            return routing.stencil_attention_route([self], x, plan, single=True)
        edges = resolve_edges(edges, self.cutoff)
        return routing.chunked(routing.attention_route(self, x, edges), self, chunk_size, REMATERIALIZE_CHUNKS)

    def forward_chunked(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization,
        *,
        chunk_size: int,
    ) -> SO2FeatureField:
        """:meth:`forward`, evaluating the edge set one range of target nodes at a time.

        Chunks are node ranges: every step of the attention keys on
        ``row_ptr``, so a contiguous run of targets carries its whole
        neighborhood and its softmax is complete within the chunk, and the
        chunked result equals :meth:`forward` up to floating-point summation
        order. In training mode with gradients enabled each chunk runs under
        non-reentrant ``torch.utils.checkpoint``, so the backward
        rematerializes one chunk at a time and peak memory is one chunk's
        per-edge intermediates (unless ``GM_CHUNK_REMATERIALIZE=0``). The
        scheduling is :func:`~gm_attention.nn.chunking.sum_over_chunks`;
        this method supplies what one chunk needs prepared and its
        computation. The softmax and the value implementation are resolved
        per chunk on the chunk's own edges
        (:func:`~gm_attention.nn.routing.attention_route`).

        Parameters
        ----------
        chunk_size
            Target nodes per chunk.
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {chunk_size}.")

        edges = resolve_edges(edges, self.cutoff)
        validate_node_field(x, self.field_type_in, edges)

        # The factored kernel's node-side mixes, shared by every chunk.
        products = self.value.node_products(x) if routing.factored(self.value) else None

        def bind(chunk: EdgeChunk) -> Callable[[], dict[int, Tensor]]:
            """One chunk's preparation, then its attention as a call that holds what it reads."""
            # The fused ops serve a registered chunk from its parent's tables instead of rebuilding them.
            fused_attention.register_chunk(chunk.edges, edges, chunk.first, chunk.last)
            route = routing.attention_route(self, x, chunk.edges)
            groups = (
                fused_factored.chunk_groups(chunk.edges, edges, chunk.first, chunk.last)
                if route.values == "fused-factored" else None
            )
            return functools.partial(attend, self, x, chunk.edges, route, products, groups)

        totals = sum_over_chunks(bind, edges, chunk_size, module=self, rematerialize=REMATERIALIZE_CHUNKS)
        if totals is None:  # no edges at all
            totals = attend(self, x, edges, routing.attention_route(self, x, edges))
        return self.add_self_interaction(x, totals)

    def add_self_interaction(
        self, x: SO2FeatureField, outputs: dict[int, Tensor]
    ) -> SO2FeatureField:
        """The layer's output from its attended values ``outputs``: their
        field, plus the pointwise self-interaction of ``x`` if this layer
        has one. The last step of every path (graph, chunked, stencil)."""
        attended = SO2FeatureField(self.field_type_out, outputs)

        if self.self_linear is None:
            return attended

        # Outside the attention normalization, as SO2Convolution adds its own
        # outside the quadrature sum: a pointwise map, not a softmax term.
        pointwise = self.self_linear(x)
        return SO2FeatureField(
            self.field_type_out,
            {
                frequency: attended[frequency] + pointwise[frequency]
                for frequency in self.field_type_out.frequencies
            },
        )

    def extra_repr(self) -> str:
        return (
            f"field_type_in={self.field_type_in!r}, "
            f"field_type_attn={self.field_type_attn!r}, "
            f"field_type_out={self.field_type_out!r}, "
            f"cutoff={self.cutoff:.6g}, window={self.window!r}, "
            f"self_interaction={self.self_interaction!r}, value_kind={self.value_kind!r}"
        )


class SO2MHSA(nn.Module):
    """Multi-head gauge-equivariant self-attention.

    Splits ``field_type_in`` evenly across ``num_heads`` heads, each an
    :class:`SO2Attention` with
    ``rho_attn = rho_out = (+)_n (a_n / num_heads) rho_n``, concatenates the
    heads' outputs along each frequency's multiplicity axis (head-major) and
    applies a learned intertwiner ``field_type_in -> field_type_in``.

    Parameters
    ----------
    field_type_in
        Input and output field type. Every present frequency's multiplicity
        ``a_n`` must be divisible by ``num_heads``; the check is per
        frequency rather than on the total dimension, so that no head splits
        the two real coordinates of one ``rho_n`` copy or receives different
        representation content from another.
    num_heads
        Number of attention heads.
    cutoff, window
        Shared across every head; see :class:`SO2Attention`.
    n_radial_basis, radial_hidden_features, radial_basis, bias, dtype, device
        Passed to every head's :class:`SO2SteerableKernel` and to the output
        intertwiner.
    batched
        On a whole :meth:`forward` over an edge list, evaluate every head in
        one pass over the heads' stacked parameters
        (:func:`~gm_attention.nn.graph_attention.attend_stacked`) instead of
        head after head: the same function and parameters, differing only
        in summation order. Off by default. What is stacked is the
        projections, the softmax and the direct value kernels; under
        ``GM_FACTORED_KERNEL`` the values are weighted and summed head by
        head. The flag does not reach the other paths:
        :meth:`forward_chunked` runs the heads one after another whatever it
        says, and a stencil plan always evaluates them stacked.
        :meth:`route` reports which applies to a call.
    """

    def __init__(
        self,
        field_type_in: SO2FieldType,
        num_heads: int,
        *,
        cutoff: float,
        window: WindowKind = "hard",
        n_radial_basis: int = 8,
        radial_hidden_features: Sequence[int] = (16,),
        radial_basis: RadialBasisKind = "gaussian",
        bias: bool = True,
        batched: bool = False,
        value_kind: ValueKind = "steerable",
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if num_heads < 1:
            raise ValueError(f"num_heads must be at least 1, got {num_heads}.")

        self.batched = bool(batched)
        self.value_kind: ValueKind = value_kind

        offending = {
            frequency: multiplicity
            for frequency, multiplicity in field_type_in.items()
            if multiplicity % num_heads != 0
        }

        if offending:
            raise ValueError(
                f"num_heads ({num_heads}) must divide the multiplicity of "
                f"every present frequency; offending frequencies (as "
                f"frequency: multiplicity): {offending}."
            )

        self.field_type_in = field_type_in
        self.num_heads = num_heads
        self.cutoff = float(cutoff)

        # Per-frequency integer division: each head keeps the full spectrum
        # at 1/num_heads of each frequency's own width.
        self.field_type_attn = SO2FieldType(
            {
                frequency: multiplicity // num_heads
                for frequency, multiplicity in field_type_in.items()
            }
        )

        self.heads = nn.ModuleList(
            [
                SO2Attention(
                    field_type_in,
                    self.field_type_attn,
                    self.field_type_attn,
                    cutoff=cutoff,
                    window=window,
                    n_radial_basis=n_radial_basis,
                    radial_hidden_features=radial_hidden_features,
                    radial_basis=radial_basis,
                    bias=bias,
                    value_kind=value_kind,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(num_heads)
            ]
        )

        self.output_projection = SO2Linear(
            field_type_in, field_type_in, bias=bias, dtype=dtype, device=device
        )

    def forward(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization | StencilPlan | StencilPlans | None = None,
        *,
        plan: StencilPlan | StencilPlans | None = None,
    ) -> SO2FeatureField:
        """Apply every head and fuse the results.

        Parameters
        ----------
        x
            Node-level feature field of type ``field_type_in``.
        edges
            As in :meth:`SO2Attention.forward`, resolved once and passed as
            an ``EdgeGeometry`` to every head; a ``StencilPlan`` or
            ``StencilPlans`` here counts as ``plan``.
        plan
            Instead of ``edges``: the layer is evaluated by
            :func:`~gm_attention.nn.stencil_attention.stencil_mhsa`, every
            head in one pass on the dense fixed-grid layout; see
            :meth:`SO2Attention.forward`.

        Returns
        -------
        SO2FeatureField
            Node-level feature field of type ``field_type_in``.
        """
        edges, plan = split_edges_and_plan(edges, plan, self.cutoff)
        if plan is not None:
            from gm_attention.nn.stencil_attention import stencil_mhsa

            return stencil_mhsa(self, x, plan)
        edges = resolve_edges(edges, self.cutoff)

        if self.batched:
            validate_node_field(x, self.field_type_in, edges)
            # The one place this call's softmax and value implementations are chosen, for every head at once.
            route = routing.mhsa_route(self, x, edges)
            return self.output_projection(
                SO2FeatureField(self.field_type_in, attend_stacked(self, x, edges, route))
            )

        # Head by head: each head validates the field and resolves its own route.
        head_outputs = [head(x, edges) for head in self.heads]
        fused = concatenate_heads(head_outputs, self.field_type_in)

        return self.output_projection(fused)

    def route(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization | StencilPlan | StencilPlans | None = None,
        *,
        plan: StencilPlan | StencilPlans | None = None,
        chunk_size: int | None = None,
    ) -> AttentionRoute:
        """The implementations :meth:`forward` runs for these arguments
        (:meth:`forward_chunked` when ``chunk_size`` is given), and why each
        fast path it passes over was declined; see
        :meth:`SO2Attention.route` and :mod:`gm_attention.nn.routing`. A
        chunked forward runs the heads one after another whatever ``batched``
        says, and the route says so.
        """
        edges, plan = split_edges_and_plan(edges, plan, self.cutoff)
        if plan is not None:
            if chunk_size is not None:
                raise TypeError("A StencilPlan evaluates the layer through forward only; chunked evaluation runs on the graph path.")
            return routing.stencil_attention_route([cast(SO2Attention, head) for head in self.heads], x, plan)
        edges = resolve_edges(edges, self.cutoff)
        route = routing.mhsa_route(self, x, edges, chunked=chunk_size is not None)
        return routing.chunked(route, self, chunk_size, REMATERIALIZE_CHUNKS)

    def forward_chunked(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization,
        *,
        chunk_size: int,
    ) -> SO2FeatureField:
        """:meth:`forward` with each head chunked; see :meth:`SO2Attention.forward_chunked`.

        The heads run one after another, each over its own chunks, whether
        or not the layer is ``batched``: there is no stacked chunk path
        (``route(x, edges, chunk_size=...)`` says so). The concatenation
        and output projection are pointwise and hold nothing per edge.
        """
        edges = resolve_edges(edges, self.cutoff)

        head_outputs = [
            cast(SO2Attention, head).forward_chunked(
                x, edges, chunk_size=chunk_size
            )
            for head in self.heads
        ]
        fused = concatenate_heads(head_outputs, self.field_type_in)

        return self.output_projection(fused)

    def extra_repr(self) -> str:
        return (
            f"field_type_in={self.field_type_in!r}, "
            f"num_heads={self.num_heads}, "
            f"field_type_attn={self.field_type_attn!r}, "
            f"cutoff={self.cutoff:.6g}, batched={self.batched}, value_kind={self.value_kind!r}"
        )
