"""GM-convolution: gauge-equivariant, unnormalized neighborhood aggregation.

``SO2Convolution`` evaluates the discretized trivial-affinity GM-aggregation

    (A^c_V f)_i := sum_{j in N_i} c(v_ij) w_ij  V(v_ij) rho_in(g_{i<-j}) f_j,

the GM-convolution specialized to ``SO(2)``. The per-edge value transform
``V(v_ij) rho_in(g_{i<-j}) f_j``, transport included, is
:class:`gm_attention.nn.kernels.SO2SteerableKernel`; this layer supplies the
gather of node features to edges (``edges.source_index``), the aggregation
window ``c``, the tangent-space quadrature weight ``w_ij``
(``edges.tangent_quadrature_weights``, the discrete measure approximating
``dv`` in the continuum integral over ``T_pM``) and the segment sum of the
weighted messages over each target's incident edges (``edges.row_ptr``). No
affinity and no normalization: every neighbor's weight is independent of
the feature values on either side of the edge.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Literal, cast

import torch
from torch import Tensor, nn

from gm_attention.discretization.discretization import SphericalDiscretization
from gm_attention.discretization.edge_geometry import EdgeGeometry
from gm_attention.nn import fused_attention, fused_factored, routing
from gm_attention.nn.chunking import EdgeChunk, sum_over_chunks
from gm_attention.nn._scatter import scatter_add_to_nodes, validate_node_field
from gm_attention.nn.depthwise import SO2DepthwiseKernel, stacked_coefficients
from gm_attention.nn.kernels import SO2SteerableKernel, ValueImplementation, aggregate_messages
from gm_attention.nn.linear import SO2Linear
from gm_attention.nn.radial import RadialBasisKind
from gm_attention.nn.routing import ConvolutionRoute
from gm_attention.nn.stencil_plan import StencilPlan, StencilPlans, resolve_edges, split_edges_and_plan
from gm_attention.nn.window import WindowKind, evaluate_aggregation_window
from gm_attention.representations.field_type import (
    SO2FeatureField,
    SO2FieldType,
)

# The integral alone ("none") or its sum with a pointwise intertwiner ("linear").
SelfInteractionKind = Literal["none", "linear"]


class SO2Convolution(nn.Module):
    r"""A gauge-equivariant convolution over a node's geodesic neighborhood.

    Parameters
    ----------
    field_type_in, field_type_out
        Passed to the internal :class:`SO2SteerableKernel`.
    cutoff
        Support radius, shared between the kernel's radial basis and the
        aggregation window.
    window
        The aggregation window weighting the neighbors; see
        :func:`evaluate_aggregation_window`. ``"hard"`` is a plain
        restriction to the edges within ``cutoff``.
    self_interaction
        ``"linear"`` adds a learned pointwise intertwiner ``W_self x_i`` to
        each node's output, on top of the integral:

        .. math::

            y_i = \underbrace{\sum_j q_{ij} c(v_{ij}) V(v_{ij})
                  T_{i \leftarrow j} x_j}_{\text{discretized integral}}
                  + \underbrace{W_{\text{self}} x_i}_{\text{pointwise}}

        The pointwise term is added after aggregation and is never
        multiplied by the quadrature weight, the window or the
        normalization: it is not a sample of the integrand, so it does not
        shrink under mesh refinement as the integral's terms do. ``"none"``
        leaves the layer a pure discretized integral operator.
    normalize
        ``True`` divides the integral term by each target's window mass
        ``sum_j c(v_ij) w_ij`` over its incident edges (the denominator of
        :class:`~gm_attention.nn.blocks.IcoLowPassRestriction`), a weighted
        mean of kernel-transformed neighbors instead of a Riemann sum. One
        invariant scalar per target, shared by every frequency and
        coordinate, so equivariance is preserved. The self-interaction is
        not divided.
    depthwise
        ``True`` replaces the general kernel by
        :class:`~gm_attention.nn.depthwise.SO2DepthwiseKernel`: one steerable
        kernel per irrep copy and no mixing between copies. Requires
        ``field_type_in == field_type_out``. Window, quadrature weight,
        scatter, chunking and self-interaction are unchanged.
    eps
        Floor on the per-target window mass when ``normalize`` is set.
    n_radial_basis, radial_hidden_features, radial_basis, bias, dtype, device
        Passed to the internal kernel.
    """

    def __init__(
        self,
        field_type_in: SO2FieldType,
        field_type_out: SO2FieldType,
        *,
        cutoff: float,
        window: WindowKind = "hard",
        self_interaction: SelfInteractionKind = "none",
        depthwise: bool = False,
        normalize: bool = False,
        n_radial_basis: int = 8,
        radial_hidden_features: Sequence[int] = (16,),
        radial_basis: RadialBasisKind = "gaussian",
        bias: bool = True,
        eps: float = 1e-12,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if window not in ("hard", "quartic"):
            raise ValueError(f"window must be 'hard' or 'quartic', got {window!r}.")
        if not eps > 0:
            raise ValueError(f"eps must be positive, got {eps}.")

        if depthwise and field_type_in != field_type_out:
            raise ValueError(
                "a depthwise convolution maps every irrep copy to itself, so its "
                f"input and output types must agree; got {field_type_in!r} -> "
                f"{field_type_out!r}."
            )

        if self_interaction not in ("none", "linear"):
            raise ValueError(
                f"self_interaction must be 'none' or 'linear', got {self_interaction!r}."
            )

        self.field_type_in = field_type_in
        self.field_type_out = field_type_out
        self.cutoff = float(cutoff)
        self.window: WindowKind = window
        self.self_interaction: SelfInteractionKind = self_interaction
        self.depthwise = bool(depthwise)
        self.normalize = bool(normalize)
        self.eps = float(eps)

        self.kernel: SO2SteerableKernel | SO2DepthwiseKernel
        if depthwise:
            self.kernel = SO2DepthwiseKernel(
                field_type_in,
                cutoff=cutoff,
                n_radial_basis=n_radial_basis,
                radial_hidden_features=radial_hidden_features,
                radial_basis=radial_basis,
                bias=bias,
                dtype=dtype,
                device=device,
            )
        else:
            self.kernel = SO2SteerableKernel(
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

        # bias=False: the self-intertwiner is a linear map, as the layer is.
        self.self_linear = (
            SO2Linear(
                field_type_in,
                field_type_out,
                bias=False,
                dtype=dtype,
                device=device,
            )
            if self_interaction == "linear"
            else None
        )

    def forward(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization | StencilPlan | StencilPlans | None = None,
        *,
        plan: StencilPlan | StencilPlans | None = None,
    ) -> SO2FeatureField:
        """Aggregate node features over each node's incoming neighborhood.

        Parameters
        ----------
        x
            Node-level feature field of type ``field_type_in``, i.e.
            ``x.batch_shape == (n_nodes,)`` with ``n_nodes`` inferred from
            the edge geometry's ``row_ptr``.
        edges
            Either the neighborhood geometry directly (an ``EdgeGeometry``)
            or a ``SphericalDiscretization``, from which the layer takes
            ``edges_within(self.cutoff)``, served from the discretization's
            radius cache (``prepare_windows`` populates it ahead of the
            first forward). A :class:`~gm_attention.nn.stencil_plan.StencilPlan`
            or :class:`~gm_attention.nn.stencil_plan.StencilPlans` in this
            position counts as ``plan``, as a block forwards it to its mixer.
        plan
            Instead of ``edges``: a plan over a stencil built at
            ``self.cutoff``, or a ``StencilPlans`` holding one, on which the
            layer is evaluated by
            :func:`~gm_attention.nn.stencil_convolution.stencil_convolution`
            on the dense fixed-grid layout, the same values to summation
            order; ``x`` may then carry leading batch axes.

        Returns
        -------
        SO2FeatureField
            Node-level feature field of type ``field_type_out``, batch shape
            ``(n_nodes,)``.
        """
        edges, plan = split_edges_and_plan(edges, plan, self.cutoff)
        if plan is not None:
            from gm_attention.nn.stencil_convolution import stencil_convolution

            return stencil_convolution(self, x, plan)
        edges = resolve_edges(edges, self.cutoff)
        validate_node_field(x, self.field_type_in, edges)

        # y_i = sum_{j in N(i)} c(v_ij) w_ij K(v_ij) rho(g_{i<-j}) x_j:
        # gather x_j to edges, kernel (transport included), weighted scatter.
        # The route is the one place this call's implementation is chosen; _aggregate runs what it names.
        route = routing.convolution_route(self, x, edges)
        return self.add_self_interaction(x, self._aggregate(x, edges, route))

    def route(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization | StencilPlan | StencilPlans | None = None,
        *,
        plan: StencilPlan | StencilPlans | None = None,
        chunk_size: int | None = None,
    ) -> ConvolutionRoute:
        """The implementation :meth:`forward` runs for these arguments
        (:meth:`forward_chunked` when ``chunk_size`` is given), and why each
        fast path it passes over was declined; see
        :mod:`gm_attention.nn.routing`. Nothing of the forward is computed.
        A chunked forward resolves the implementation again for each chunk
        on that chunk's own edges; the route returned describes the whole
        edge set.
        """
        edges, plan = split_edges_and_plan(edges, plan, self.cutoff)
        if plan is not None:
            if chunk_size is not None:
                raise TypeError("A StencilPlan evaluates the layer through forward only; chunked evaluation runs on the graph path.")
            return routing.stencil_convolution_route(self, x.to_flat(), plan)
        edges = resolve_edges(edges, self.cutoff)
        return routing.chunked(routing.convolution_route(self, x, edges), self, chunk_size)

    def _aggregate(
        self, x: SO2FeatureField, edges: EdgeGeometry, route: ConvolutionRoute,
        products: dict[tuple[int, int, str], Tensor] | None = None,
        groups: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> dict[int, Tensor]:
        """Gather, apply the kernel, scatter, by the implementation ``route``
        names. Shared by both forward paths. Under the factored switch the
        kernel reads the node field and its node-side mixes (``products``,
        shared across chunks when given); a depthwise layer under
        ``GM_FUSED_ATTENTION`` runs the whole aggregation as one fused op
        per direction."""
        if route.values == "fused-depthwise":
            return self._aggregate_fused(x, edges)

        # c(v_ij) w_ij: aggregation window times tangent-space quadrature
        # weight, shared by every output frequency.
        weight = evaluate_aggregation_window(
            edges.distances, self.cutoff, self.window
        ) * edges.tangent_quadrature_weights  # (n_edges,)

        # Window mass per target, an invariant scalar; exact per chunk too,
        # since chunks hold whole neighborhoods.
        denominator = (
            scatter_add_to_nodes(weight, edges.row_ptr).clamp_min(self.eps)  # (n_nodes,)
            if self.normalize
            else None
        )

        # route.values: one message per edge and a weighted segment sum over
        # each target's incident edges ("direct"), the same from the kernel's
        # factored order ("factored"), or the factored order and the sum as
        # one op per direction ("fused-factored": no weighted per-edge tensor).
        summed_by_frequency = aggregate_messages(
            self.kernel, x, edges, weight, cast(ValueImplementation, route.values), products, groups
        )  # (n_nodes, b_n) at frequency 0, (n_nodes, b_n, 2) above it

        outputs: dict[int, Tensor] = {}
        for frequency in self.field_type_out.frequencies:
            summed = summed_by_frequency[frequency]
            if denominator is not None:
                summed = summed / denominator.reshape(-1, *([1] * (summed.ndim - 1)))
            outputs[frequency] = summed

        return outputs

    def forward_chunked(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry | SphericalDiscretization,
        *,
        chunk_size: int,
    ) -> SO2FeatureField:
        """:meth:`forward`, evaluating the edge set a slice at a time.

        Chunks are node ranges. Edges are sorted by target with ``row_ptr``
        marking each target's segment, so slicing at segment boundaries
        keeps every target's whole neighborhood inside one chunk, and each
        chunk sums exactly the terms :meth:`forward` sums for its targets;
        the chunks are disjoint in their targets, so their sum is the full
        result. Agreement with :meth:`forward` is to floating-point
        precision rather than bitwise, since the segment sum's accumulation
        order is implementation-defined. In training mode with gradients
        enabled each chunk runs under a non-reentrant checkpoint, so
        backward rematerializes one chunk at a time. The scheduling is
        :func:`~gm_attention.nn.chunking.sum_over_chunks`; this method
        supplies what one chunk needs prepared and its computation, and
        resolves the implementation per chunk on the chunk's own edges
        (:func:`~gm_attention.nn.routing.convolution_route`).

        Parameters
        ----------
        chunk_size
            Target nodes per chunk.
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {chunk_size}.")

        edges = resolve_edges(edges, self.cutoff)
        validate_node_field(x, self.field_type_in, edges)

        # The factored kernel's node-side mixes, once for every chunk.
        products = self.kernel.node_products(x) if routing.factored(self.kernel) else None

        def bind(chunk: EdgeChunk) -> Callable[[], dict[int, Tensor]]:
            """One chunk's preparation, then its aggregation as a call that holds what it reads."""
            # The fused ops serve a registered chunk from its parent's tables instead of rebuilding them.
            fused_attention.register_chunk(chunk.edges, edges, chunk.first, chunk.last)
            route = routing.convolution_route(self, x, chunk.edges)
            groups = (
                fused_factored.chunk_groups(chunk.edges, edges, chunk.first, chunk.last)
                if route.values == "fused-factored" else None
            )
            # Sized for the full node set: each chunk scatters into the same
            # shape and contributes zero outside its own range.
            return functools.partial(self._aggregate, x, chunk.edges, route, products, groups)

        totals = sum_over_chunks(bind, edges, chunk_size, module=self)
        if totals is None:  # no edges at all; forward would scatter into zeros
            totals = self._aggregate(x, edges, routing.convolution_route(self, x, edges))
        return self.add_self_interaction(x, totals)

    def _aggregate_fused(self, x: SO2FeatureField, edges: EdgeGeometry) -> dict[int, Tensor]:
        """:meth:`_aggregate` for a depthwise kernel through the fused walk
        (``fused_attention.Depthwise``): the radial coefficients in PyTorch,
        then transport, coefficient products, weighting and the segment sum
        in one op; the same values to summation order."""
        kernel = self.kernel
        assert isinstance(kernel, SO2DepthwiseKernel)
        real_coefficients, complex_coefficients = stacked_coefficients([kernel], edges)
        flat = fused_attention.forward_depthwise(self, x.to_flat(), real_coefficients, complex_coefficients, edges)
        return SO2FeatureField.from_flat(self.field_type_out, flat).coefficients

    def add_self_interaction(
        self, x: SO2FeatureField, outputs: dict[int, Tensor]
    ) -> SO2FeatureField:
        """The layer's output from its aggregated values ``outputs``: their
        field, plus the pointwise self-interaction of ``x`` if this layer
        has one. The last step of every path (graph, chunked, stencil)."""
        aggregated = SO2FeatureField(self.field_type_out, outputs)

        if self.self_linear is None:
            return aggregated

        # Added after the scatter, untouched by `weight`: a pointwise map,
        # not a quadrature sample.
        pointwise = self.self_linear(x)
        return SO2FeatureField(
            self.field_type_out,
            {
                frequency: aggregated[frequency] + pointwise[frequency]
                for frequency in self.field_type_out.frequencies
            },
        )

    def extra_repr(self) -> str:
        return (
            f"field_type_in={self.field_type_in!r}, "
            f"field_type_out={self.field_type_out!r}, "
            f"cutoff={self.cutoff:.6g}, window={self.window!r}, "
            f"self_interaction={self.self_interaction!r}, depthwise={self.depthwise}, "
            f"normalize={self.normalize}"
        )
