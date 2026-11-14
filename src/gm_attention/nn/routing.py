"""Which implementation a layer's forward runs, chosen in one place.

Every aggregating layer of this package computes one function and has
several ways to evaluate it: the plain PyTorch path the definitions are
written in, and the faster orders and fused kernels the experiments needed.
A forward is a choice along a few independent axes:

- **geometry**. ``"graph"``: an edge list
  (:class:`~gm_attention.discretization.edge_geometry.EdgeGeometry`), any
  grid. ``"stencil"``: a :class:`~gm_attention.nn.stencil_plan.StencilPlan`
  over a tensor-product grid, every output row at once on the dense layout.
- **heads**. ``"single"``: one
  :class:`~gm_attention.nn.attention.SO2Attention`. ``"sequential"``: the
  heads of an :class:`~gm_attention.nn.attention.SO2MHSA` one after another.
  ``"stacked"``: every head in one pass over the heads' stacked parameters
  (``SO2MHSA(batched=True)``, and always on the stencil path).
- **softmax**. ``"eager"``: gathers, scores and segment reductions in
  PyTorch. ``"fused"``: the scores and the neighbourhood softmax as one op
  per direction (:mod:`gm_attention.nn.fused_attention`). On the stencil
  path ``"dense"`` (a ``torch.softmax`` over each row's slots) or
  ``"fused-stencil"``.
- **values**. ``"direct"``: one coefficient block per edge, then a weighted
  segment sum. ``"factored"``: channel mixing on the nodes, combination on
  the edges. ``"fused-factored"``: the factored order and the segment sum
  as one op (:mod:`gm_attention.nn.fused_factored`). ``"fused-depthwise"``:
  a depthwise convolution's walk as one op. On the stencil path
  ``"slot-table"`` (one GEMM against the per-slot matrices),
  ``"fused-stencil"`` or ``"fused-stencil-depthwise"``
  (:mod:`gm_attention.nn.fused_stencil`).
- **chunking**. Whole, or one range of target nodes at a time
  (``forward_chunked``), each chunk rematerialized in the backward or kept.

The geometry is the caller's choice (what it passes to ``forward``) and the
head strategy the layer's (``batched``). The rest follows from the
``GM_*`` switches (``docs/api/nn.md``, "Fast-path switches") and from
whether a fused kernel's bounds admit the layer on this device and dtype.
The functions here make that choice and return it as a route; the layers
consult them once at the top of ``forward`` and then run the named
implementations, which do not choose again. A route also records why each
fast path it did not take was declined, so
``print(layer.route(x, edges))`` answers "what will this call run, and why
not the faster thing". ``tests/nn/test_routing.py`` checks the routes
against the operators that actually ran.

The routes are plain data: selecting one computes nothing of the forward
(a fused softmax's eligibility does read the edge set's largest
neighbourhood, cached per edge set). On a chunked forward the
implementations are resolved for each chunk on that chunk's own edges, as a
chunk's neighbourhoods can fit a kernel's bounds where the whole edge set's
largest does not; the route of the call describes the whole edge set.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Literal

import torch

from gm_attention.nn import fused_attention, fused_factored, fused_stencil, kernels
from gm_attention.nn.kernels import SO2SteerableKernel, ValueImplementation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gm_attention.discretization.edge_geometry import EdgeGeometry
    from gm_attention.nn.stencil_plan import StencilPlan
    from gm_attention.representations.field_type import SO2FeatureField

GeometryKind = Literal["graph", "stencil"]
HeadStrategy = Literal["single", "sequential", "stacked"]
SoftmaxImplementation = Literal["eager", "fused", "dense", "fused-stencil"]
#: :data:`~gm_attention.nn.kernels.ValueImplementation` and the implementations only a whole layer has.
AggregationImplementation = Literal[
    "direct", "factored", "fused-factored", "fused-depthwise", "slot-table", "fused-stencil", "fused-stencil-depthwise"
]

#: Each fast path by the switch that enables it, as the keys of a route's ``declined``.
FACTORED_KERNEL = "GM_FACTORED_KERNEL"
FUSED_FACTORED = "GM_FUSED_FACTORED"
FUSED_ATTENTION = "GM_FUSED_ATTENTION"
FUSED_STENCIL = "GM_FUSED_STENCIL"
#: The key under which a route records that ``SO2MHSA(batched=True)`` did not apply.
BATCHED = "batched"


@dataclasses.dataclass(frozen=True)
class AttentionRoute:
    """The implementations one attention forward runs; see the module docstring for the axes."""

    geometry: GeometryKind
    heads: HeadStrategy
    softmax: SoftmaxImplementation
    values: AggregationImplementation
    #: Target nodes per chunk for a ``forward_chunked`` call, ``None`` for a whole forward.
    chunk_size: int | None = None
    #: Whether each chunk's forward is recomputed in the backward instead of keeping its saved tensors.
    rematerialize: bool = False
    #: ``(fast path, why it was not taken)`` for every fast path this route passes over.
    declined: tuple[tuple[str, str], ...] = ()

    def __str__(self) -> str:
        return _describe(self, f"heads={self.heads}, softmax={self.softmax}, values={self.values}")


@dataclasses.dataclass(frozen=True)
class ConvolutionRoute:
    """The implementation one convolution forward runs; see the module docstring for the axes."""

    geometry: GeometryKind
    values: AggregationImplementation
    #: Target nodes per chunk for a ``forward_chunked`` call, ``None`` for a whole forward.
    chunk_size: int | None = None
    #: Whether each chunk's forward is recomputed in the backward instead of keeping its saved tensors.
    rematerialize: bool = False
    #: ``(fast path, why it was not taken)`` for every fast path this route passes over.
    declined: tuple[tuple[str, str], ...] = ()

    def __str__(self) -> str:
        return _describe(self, f"values={self.values}")


def _describe(route: AttentionRoute | ConvolutionRoute, implementations: str) -> str:
    """One line for the route, then one per declined fast path."""
    if route.chunk_size is None:
        chunking = "whole"
    else:
        kept = "rematerialized in the backward" if route.rematerialize else "saved tensors kept"
        chunking = f"chunks of {route.chunk_size} targets ({kept})"
    lines = [f"geometry={route.geometry}, {implementations}, {chunking}"]
    lines += [f"  not {name}: {reason}" for name, reason in route.declined]
    return "\n".join(lines)


def chunked(route: Any, module: torch.nn.Module, chunk_size: int | None, rematerialize: bool = True) -> Any:
    """``route`` as the policy of a ``forward_chunked`` call of ``module``: the chunk size, and whether each
    chunk is rematerialized in the backward (training mode with gradients enabled, unless the layer's switch
    ``rematerialize`` is off). ``chunk_size=None`` returns the route unchanged."""
    if chunk_size is None:
        return route
    return dataclasses.replace(
        route, chunk_size=int(chunk_size), rematerialize=bool(module.training and torch.is_grad_enabled() and rematerialize)
    )


# ---------------------------------------------------------------------------
# The graph path


def factored(kernel: torch.nn.Module) -> bool:
    """Whether a layer evaluates ``kernel`` in the factored order: ``GM_FACTORED_KERNEL``
    (:func:`~gm_attention.nn.kernels.factored_enabled`) on a steerable kernel. What a chunked forward asks
    before its chunks, to compute the kernel's node-side mixes once for all of them."""
    return kernels.factored_enabled() and isinstance(kernel, SO2SteerableKernel)


def value_implementation(
    kernel: torch.nn.Module, x: SO2FeatureField, edges: EdgeGeometry
) -> tuple[ValueImplementation, tuple[tuple[str, str], ...]]:
    """How a layer forms the weighted per-target sums of ``kernel``'s messages over ``edges``
    (:func:`~gm_attention.nn.kernels.aggregate_messages`), and the fast paths passed over with their reasons."""
    if not kernels.factored_enabled():
        return "direct", ((FACTORED_KERNEL, "the switch is off."),)
    if not isinstance(kernel, SO2SteerableKernel):
        return "direct", ((FACTORED_KERNEL, f"a {type(kernel).__name__} has no factored order."),)
    reason = fused_factored.declined(kernel, x, edges)
    if reason is None:
        return "fused-factored", ()
    return "factored", ((FUSED_FACTORED, reason),)


def attention_route(head: Any, x: SO2FeatureField, edges: EdgeGeometry) -> AttentionRoute:
    """The route of one :class:`~gm_attention.nn.attention.SO2Attention` over graph edges."""
    reason = fused_attention.declined_softmax_head(head, x, edges)
    values, declined = value_implementation(head.value, x, edges)
    if reason is not None:
        declined = ((FUSED_ATTENTION, reason), *declined)
    return AttentionRoute("graph", "single", "eager" if reason is not None else "fused", values, declined=declined)


def mhsa_route(mhsa: Any, x: SO2FeatureField, edges: EdgeGeometry, *, chunked: bool = False) -> AttentionRoute:
    """The route of an :class:`~gm_attention.nn.attention.SO2MHSA` over graph edges.

    ``batched`` evaluates every head in one pass over the heads' stacked
    parameters, on a whole forward only: a chunked forward (``chunked``)
    runs the heads one after another, each over its own chunks, whatever
    ``batched`` says. A sequential route reports the implementations of the
    first head; the heads share their types, cutoff and window, so every
    head resolves to the same ones.
    """
    if chunked or not mhsa.batched:
        route = dataclasses.replace(attention_route(mhsa.heads[0], x, edges), heads="sequential")
        if chunked and mhsa.batched:
            reason = "a chunked forward runs the heads one after another; batched applies to forward only."
            route = dataclasses.replace(route, declined=((BATCHED, reason), *route.declined))
        return route
    reason = fused_attention.declined_softmax(mhsa, x, edges)
    # Under the factored switch the stacked path weights and sums head by head (no stacked per-edge messages).
    values, declined = value_implementation(mhsa.heads[0].value, x, edges)
    if reason is not None:
        declined = ((FUSED_ATTENTION, reason), *declined)
    return AttentionRoute("graph", "stacked", "eager" if reason is not None else "fused", values, declined=declined)


def convolution_route(conv: Any, x: SO2FeatureField, edges: EdgeGeometry) -> ConvolutionRoute:
    """The route of an :class:`~gm_attention.nn.convolution.SO2Convolution` over graph edges: a depthwise
    layer's fused walk under ``GM_FUSED_ATTENTION``, otherwise :func:`value_implementation` of its kernel."""
    declined: tuple[tuple[str, str], ...] = ()
    if conv.depthwise:
        reason = fused_attention.declined_depthwise(conv, x, edges)
        if reason is None:
            return ConvolutionRoute("graph", "fused-depthwise")
        declined = ((FUSED_ATTENTION, reason),)
    values, more = value_implementation(conv.kernel, x, edges)
    return ConvolutionRoute("graph", values, declined=(*declined, *more))


def kernel_route(kernel: torch.nn.Module, x: SO2FeatureField, edges: EdgeGeometry) -> ConvolutionRoute:
    """The route of a layer that is one kernel aggregated over graph edges under fixed weights (the bipartite
    transfers of :mod:`gm_attention.nn.blocks`)."""
    values, declined = value_implementation(kernel, x, edges)
    return ConvolutionRoute("graph", values, declined=declined)


# ---------------------------------------------------------------------------
# The stencil path


def flat_probe(x: SO2FeatureField) -> torch.Tensor:
    """An empty ``(0, d)`` tensor with the flat field's device, dtype and width: what
    :func:`~gm_attention.nn.fused_stencil.declined` reads of a field, before the flat field exists."""
    return x[x.field_type.frequencies[0]].new_empty(0, x.field_type.dimension)


def stencil_attention_route(heads: Sequence[Any], x: SO2FeatureField, plan: StencilPlan, *, single: bool = False) -> AttentionRoute:
    """The route of an attention over a stencil plan: ``heads`` the layer itself (``single``) or the heads of
    an :class:`~gm_attention.nn.attention.SO2MHSA`, which the stencil path always evaluates stacked. The fused
    op (:func:`~gm_attention.nn.fused_stencil.attend`) is the scores, the softmax and the values together."""
    strategy: HeadStrategy = "single" if single else "stacked"
    reason = fused_stencil.declined(plan, flat_probe(x), heads[0].field_type_attn, heads[0].value)
    if reason is None:
        return AttentionRoute("stencil", strategy, "fused-stencil", "fused-stencil")
    return AttentionRoute("stencil", strategy, "dense", "slot-table", declined=((FUSED_STENCIL, reason),))


def stencil_convolution_route(conv: Any, source: torch.Tensor, plan: StencilPlan) -> ConvolutionRoute:
    """The route of a convolution over a stencil plan, from its flat source field ``(..., d_in)``: the fused
    aggregation for a steerable kernel, the fused depthwise mix for a depthwise one, the slot tables otherwise."""
    if isinstance(conv.kernel, SO2SteerableKernel):
        reason = fused_stencil.declined(plan, source, kernel=conv.kernel)
        if reason is None:
            return ConvolutionRoute("stencil", "fused-stencil")
    else:
        reason = fused_stencil.declined_depthwise(plan, source)
        if reason is None:
            return ConvolutionRoute("stencil", "fused-stencil-depthwise")
    return ConvolutionRoute("stencil", "slot-table", declined=((FUSED_STENCIL, reason),))
