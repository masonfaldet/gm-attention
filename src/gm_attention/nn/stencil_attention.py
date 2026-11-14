"""Gauge-equivariant attention on a fixed tensor-product grid, every output row at once.

:func:`stencil_attention` and :func:`stencil_mhsa` evaluate
:class:`~gm_attention.nn.attention.SO2Attention` and
:class:`~gm_attention.nn.attention.SO2MHSA` on the dense
``(..., n_latitude, n_longitude, channels)`` layout from a
:class:`~gm_attention.nn.stencil_plan.StencilPlan`, the same arithmetic as
the per-row reference :func:`~gm_attention.nn.fixed_grid.attention_fixed_grid`
without its Python loop over rows. A forward has two stages:

1. :func:`attention_tables` evaluates everything that depends on the
   parameters but not on the field, once per slot: the value kernel's
   ``(d_out, d_in)`` matrix (:func:`~gm_attention.nn.stencil_kernel.steerable_slot_matrices`,
   the values of the reference's ``steerable_kernel_matrices`` assembled by
   two gathers, stored transposed, with a zero row for the plan's phantom
   slot), the
   softmax bias ``log c(v_s) + log w_s`` (``-inf`` outside the window and
   at the phantom), and the cosine and sine of every attention frequency's
   transport angle. These are ``n_slots`` rows, ``n_longitude`` times fewer
   than the graph path's edges, and the only complex arithmetic.
2. :func:`attend` is the dense part, in real arithmetic with static shapes:
   per bucket of the plan, one ``index_select`` gathers every row's whole
   neighbourhood as ``(batch, heads, rows, n_longitude, width, d)``, the
   scores are a batched matmul of the gathered keys against the queries (the
   transport ``<q, rho(g_s) k>`` is ``cos(f gamma_s) <q, k> + sin(f gamma_s)
   <q_perp, k>`` per frequency, so the keys are never rotated), a softmax
   over the slot axis, and the aggregation is one matmul of the
   attention-weighted gathered sources, ``(rows, n_longitude, width * d_in)``,
   against the stacked slot matrices ``(rows, width * d_in, d_out)``: the
   contraction over slots and input channels is a single GEMM with
   ``width * d_in`` inner dimension, and no per-edge message tensor exists.

Both functions agree with the graph path and the reference to summation
order, gradients included (``tests/nn/test_stencil_attention.py``), and are
exactly equivariant to longitude shifts. :func:`attend` compiles with
``torch.compile(fullgraph=True)``: the plan's tables are inputs and every
shape is fixed at trace time. The per-edge arithmetic of the steerable value
kernel remains what it is; what this path removes is the per-edge geometry,
radial MLP, gather and scatter of the graph path and the per-row launches
of the reference.
"""

from __future__ import annotations

import math
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, NamedTuple, cast

import torch
from torch import Tensor

from gm_attention.nn import fused_stencil, routing
from gm_attention.nn.attention import SO2MHSA, SO2Attention
from gm_attention.nn.window import softmax_bias
from gm_attention.nn.stencil_kernel import steerable_slot_matrices
from gm_attention.nn.kernels import SO2SteerableKernel
from gm_attention.nn.linear import SO2Linear
from gm_attention.nn.stencil_plan import StencilPlan
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType


class AttentionPhases(NamedTuple):
    """The geometry-only part of :class:`AttentionTables` (:func:`attention_phases`), phantom slot included."""

    #: ``(n_slots + 1,)``: ``log c(v_s) + log w_s`` inside the window, ``-inf`` outside it and at the phantom.
    bias: Tensor
    #: ``(n_phases, n_slots + 1)``: ``cos(f gamma_s)`` for each nonzero attention frequency ``f``, ascending.
    cosines: Tensor
    #: ``(n_phases, n_slots + 1)``: ``sin(f gamma_s)`` likewise.
    sines: Tensor


class AttentionTables(NamedTuple):
    """The per-slot tables of :func:`attention_tables`, phantom slot included."""

    #: ``(n_heads, n_slots + 1, d_in, d_out)``: the transpose of the value kernel's matrix at each slot, zero at the phantom.
    matrices: Tensor
    #: ``(n_slots + 1,)``: ``log c(v_s) + log w_s`` inside the window, ``-inf`` outside it and at the phantom.
    bias: Tensor
    #: ``(n_phases, n_slots + 1)``: ``cos(f gamma_s)`` for each nonzero attention frequency ``f``, ascending.
    cosines: Tensor
    #: ``(n_phases, n_slots + 1)``: ``sin(f gamma_s)`` likewise.
    sines: Tensor


def _validate_field(x: SO2FeatureField, field_type: SO2FieldType, plan: StencilPlan, cutoff: float) -> int:
    """Shared entry checks; returns the number of leading batch axes."""
    if x.field_type != field_type:
        raise ValueError(f"Expected a field of type {field_type!r}, got {x.field_type!r}.")
    if x.batch_shape[-1:] != (plan.n_nodes,):
        raise ValueError(
            f"x.batch_shape must end in (n_nodes,) = ({plan.n_nodes},) for the "
            f"{plan.n_latitude} x {plan.n_longitude} grid, got {tuple(x.batch_shape)}."
        )
    if plan.dtype != x.dtype:
        raise ValueError(f"The plan's stencil is {plan.dtype} and x is {x.dtype}; move one with .to().")
    if not math.isclose(cutoff, plan.cutoff, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"The stencil was built at cutoff {plan.cutoff:.12g}, the layer has {cutoff:.12g}.")
    return len(x.batch_shape) - 1


def attention_tables(heads: Sequence[SO2Attention], plan: StencilPlan) -> AttentionTables:
    """The per-slot tables of one or more attention layers sharing a neighbourhood.

    Parameters
    ----------
    heads
        The layers, one for :func:`stencil_attention` or the heads of an
        :class:`~gm_attention.nn.attention.SO2MHSA`; they must share the
        cutoff, the window and the attention and input types, as the heads
        of an MHSA do.
    plan
        Over a stencil built at the layers' cutoff.

    Returns
    -------
    AttentionTables
        Differentiable with respect to every head's parameters.
    """
    if not heads:
        raise ValueError("heads must hold at least one layer.")
    first = heads[0]
    for head in heads[1:]:
        if (head.cutoff, head.window, head.field_type_in, head.field_type_attn, head.field_type_out) != (
            first.cutoff, first.window, first.field_type_in, first.field_type_attn, first.field_type_out
        ):
            raise ValueError("Every head must share the cutoff, window and field types.")
    if not math.isclose(first.cutoff, plan.cutoff, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"The stencil was built at cutoff {plan.cutoff:.12g}, the layer has {first.cutoff:.12g}.")

    matrices = torch.stack(
        [steerable_slot_matrices(cast(SO2SteerableKernel, head.value), plan.stencil, transpose=True, pad=True) for head in heads]
    )  # (n_heads, n_slots + 1, d_in, d_out), zero at the phantom
    phases = attention_phases(first, plan)
    return AttentionTables(matrices=matrices, bias=phases.bias, cosines=phases.cosines, sines=phases.sines)


def attention_phases(head: SO2Attention, plan: StencilPlan) -> AttentionPhases:
    """The window bias and the transport phases of one attention layer's slots: the geometry-only part
    of :func:`attention_tables`, which no parameter enters."""
    stencil = plan.stencil
    geometry = stencil.geometry
    real_dtype = geometry.distances.dtype

    bias, inside, _ = softmax_bias(geometry.distances, geometry.tangent_quadrature_weights, head.cutoff, head.window)  # (n_slots,)
    bias = bias.masked_fill(~inside, -math.inf)

    frequencies = [f for f in head.field_type_attn.frequencies if f != 0]
    if frequencies:
        phases = torch.stack([geometry.transport_harmonic(f) for f in frequencies])  # (n_phases, n_slots) complex
        cosines, sines = phases.real.contiguous(), phases.imag.contiguous()
    else:
        cosines = torch.zeros(0, stencil.n_slots, dtype=real_dtype, device=stencil.device)
        sines = torch.zeros_like(cosines)

    return AttentionPhases(
        bias=plan.pad(bias, -math.inf),
        cosines=plan.pad(cosines, 1.0, dim=1),
        sines=plan.pad(sines, 0.0, dim=1),
    )


def _perpendicular(vectors: Tensor) -> Tensor:
    """``(x, y) -> (y, -x)`` on the packed ``(..., a, 2)`` pairs of a flat
    ``(..., 2a)`` slice: ``<q_perp, k>`` is the ``sin`` coefficient of
    ``<q, rho_f(gamma) k> = cos(f gamma) <q, k> + sin(f gamma) <q_perp, k>``."""
    pairs = vectors.reshape(*vectors.shape[:-1], -1, 2)
    return torch.stack((pairs[..., 1], -pairs[..., 0]), dim=-1).reshape(vectors.shape)


def attend(
    plan: StencilPlan,
    queries: Tensor,  # (batch, n_heads, n_nodes, d_attn)
    keys: Tensor,  # (batch, n_heads, n_nodes, d_attn)
    source: Tensor,  # (batch, n_nodes, d_in)
    tables: AttentionTables,
    field_type_attn: SO2FieldType,
    scale: float,
) -> Tensor:  # (batch, n_heads, n_nodes, d_out)
    """Score, normalize and aggregate every head on every output row at once.

    Parameters
    ----------
    plan
        The bucketed stencil.
    queries, keys
        The projected fields in the packed layout of ``field_type_attn``,
        one per head, nodes in the grid's row-major order.
    source
        The input field in its packed layout, shared by the heads.
    tables
        From :func:`attention_tables`, over the same plan.
    field_type_attn
        The type of the queries and keys: its frequencies and slices.
    scale
        ``1 / sqrt(dim rho_attn)``.

    Returns
    -------
    Tensor
        The attended values ``sum_j alpha_ij V(v_ij) rho_in(g_ij) x_j`` per
        head in the packed layout of the value kernel's output type.
    """
    batch, n_heads, n_nodes, d_attn = queries.shape
    d_in = source.shape[-1]
    d_out = tables.matrices.shape[-1]
    n_latitude, n_longitude = plan.n_latitude, plan.n_longitude
    slices = field_type_attn.slices()
    phase_index = {f: i for i, f in enumerate(f for f in field_type_attn.frequencies if f != 0)}

    dense_queries = queries.reshape(batch, n_heads, n_latitude, n_longitude, d_attn)
    outputs: list[Tensor] = []
    for bucket in plan.buckets:
        n_rows, width = bucket.n_rows, bucket.width
        flat_slots = bucket.slots.reshape(-1)  # (n_rows * width,)
        flat_source = bucket.source.reshape(-1)  # (n_rows * n_longitude * width,)

        query_rows = dense_queries.index_select(2, bucket.rows)  # (batch, n_heads, n_rows, n_longitude, d_attn)
        gathered_keys = keys.index_select(2, flat_source).reshape(
            batch, n_heads, n_rows, n_longitude, width, d_attn
        )

        # s = <q, rho(g_s) k> per frequency: cos(f gamma_s) <q, k> + sin(f gamma_s) <q_perp, k>. A
        # broadcast product and a reduction rather than a matmul: the contraction is over d_f alone
        # with one query per (row, longitude), a batch of tiny GEMMs on which CPU BLAS loops.
        score: Tensor | None = None
        for frequency in field_type_attn.frequencies:
            channels = slices[frequency]
            key_part = gathered_keys[..., channels]  # (batch, n_heads, n_rows, n_longitude, width, d_f)
            query_part = query_rows[..., channels].unsqueeze(-2)  # (batch, n_heads, n_rows, n_longitude, 1, d_f)
            dot = (key_part * query_part).sum(-1)  # (batch, n_heads, n_rows, n_longitude, width)
            if frequency == 0:
                term = dot
            else:
                cross = (key_part * _perpendicular(query_part)).sum(-1)
                cosine = tables.cosines[phase_index[frequency]].index_select(0, flat_slots).reshape(1, 1, n_rows, 1, width)
                sine = tables.sines[phase_index[frequency]].index_select(0, flat_slots).reshape(1, 1, n_rows, 1, width)
                term = dot * cosine + cross * sine
            score = term if score is None else score + term
        assert score is not None
        del gathered_keys

        bias = tables.bias.index_select(0, flat_slots).reshape(1, 1, n_rows, 1, width)
        # -inf outside the window and at the padding; every row holds its self-loop inside, so the softmax is finite.
        attention = torch.softmax(score * scale + bias, dim=-1)  # (batch, n_heads, n_rows, n_longitude, width)

        gathered_source = source.index_select(1, flat_source).reshape(batch, 1, n_rows, n_longitude, width, d_in)
        weighted = (attention.unsqueeze(-1) * gathered_source).reshape(
            batch, n_heads, n_rows, n_longitude, width * d_in
        )
        matrices = tables.matrices.index_select(1, flat_slots).reshape(n_heads, n_rows, width * d_in, d_out)
        outputs.append(torch.matmul(weighted, matrices))  # (batch, n_heads, n_rows, n_longitude, d_out)

    attended = torch.cat(outputs, dim=2).index_select(2, plan.inverse_order)  # rows back in grid order
    return attended.reshape(batch, n_heads, n_nodes, d_out)


# ---------------------------------------------------------------- the fused path's glue
#
# The fused op takes one launch per direction and a few around it; what the stencil entry points do around it is
# Python glue, and on the small grids of the segmentation model that glue is most of a layer's time. Three parts
# of it are cut here, for the fused branch alone (the eager stencil path keeps its form): the layer's phases are
# geometry and are cached per plan; the heads' query and key projections run as one real GEMM against a
# block-diagonal matrix assembled from every head's intertwiner weights (the complex ``(b, a)`` blocks as their real
# ``2 x 2`` form), so their count no longer scales with heads and frequencies and their backward has no complex
# conjugations to materialize; the output intertwiner runs the same way on the heads' concatenated output.

_PHASES: OrderedDict[tuple, tuple[Any, AttentionPhases]] = OrderedDict()


def cached_attention_phases(head: SO2Attention, plan: StencilPlan) -> AttentionPhases:
    """:func:`attention_phases`, built once per plan, cutoff, window and attention type (geometry only)."""
    stencil = plan.stencil
    key = (float(head.cutoff), head.window, head.field_type_attn, stencil.dtype, str(stencil.device))
    return cast(AttentionPhases, fused_stencil.cached_geometry(_PHASES, stencil, key, lambda: attention_phases(head, plan)))


def flat_channels(field_type: SO2FieldType) -> list[tuple[int, int, int]]:
    """Every channel of a field's flat layout as ``(frequency, copy, component)``: the scalar copies (component 0),
    then every pair copy's ``(re, im)``, frequencies ascending, as :meth:`SO2FeatureField.to_flat` lays them out."""
    channels: list[tuple[int, int, int]] = []
    for frequency, multiplicity in field_type.items():
        for copy in range(multiplicity):
            if frequency == 0:
                channels.append((0, copy, 0))
            else:
                channels.extend(((frequency, copy, 0), (frequency, copy, 1)))
    return channels


#: Matrix entries that read one parameter: a complex block's ``M`` sits on both diagonal positions of its real
#: ``2 x 2`` form and ``N`` on both off-diagonal ones (with opposite signs), a real weight or a bias in one place.
LINEAR_READS = 2


class LinearAssembly(NamedTuple):
    """How a set of intertwiners becomes one real matrix: ``index`` and ``sign`` give every entry of the assembled
    ``(rows, cols)`` matrix as a signed entry of the parameter vector of :func:`_parameters` (whose last entry is
    zero, for the entries no weight reaches), ``bias_index`` every column's bias entry likewise; ``reads_entry`` and
    ``reads_sign`` are the transposed map, which parameter is read where, for the adjoint of
    :class:`AssembledLinear`."""

    #: ``(rows, cols)`` int64: the parameter-vector entry of every matrix entry.
    index: Tensor
    #: ``(rows, cols)``: ``+1``, ``-1`` (the antisymmetric part of a complex block) or ``0``.
    sign: Tensor
    #: ``(cols,)`` int64: the parameter-vector entry of every column's bias.
    bias_index: Tensor
    #: ``(n_params + 1, LINEAR_READS)`` int64: the entries of ``[W.flatten(), b, 0]`` that read each parameter-vector
    #: entry (the matrix row-major, then the bias), the trailing zero entry where there are fewer.
    reads_entry: Tensor
    #: ``(n_params + 1, LINEAR_READS)``: the sign of each read, ``0`` for the padding.
    reads_sign: Tensor


_ASSEMBLIES: OrderedDict[tuple, tuple[tuple, LinearAssembly]] = OrderedDict()


def _parameters(linears: Sequence[SO2Linear], like: Tensor) -> Tensor:
    """The parameter vector of :class:`LinearAssembly`: every linear's weights (its common frequencies, ascending,
    each flattened) then its bias when it has one, every linear in turn, and a trailing zero."""
    pieces = [linear.weight[str(frequency)].reshape(-1) for linear in linears for frequency in linear.common_frequencies]
    pieces += [linear.bias for linear in linears if linear.has_bias]
    pieces.append(like.new_zeros(1))
    return torch.cat(pieces)


def linear_assembly(linears: Sequence[SO2Linear], row_channels: Sequence[tuple[int, int, int]], tag: tuple,
                    device: torch.device, dtype: torch.dtype) -> LinearAssembly:
    """The :class:`LinearAssembly` of ``linears`` (sharing their output type) applied to an input whose flat channels
    are ``row_channels`` (``(frequency, copy, component)``, the copy indexing the linears' input type), the outputs
    side by side in the linears' order, each in its output type's flat layout. Built once per set of linears and
    ``tag`` (a hashable description of the rows), on ``device`` in ``dtype``.

    A frequency-zero block is the real ``(b_0, a_0)`` weight. A block of frequency ``n >= 1`` is the complex
    ``W = M + i N`` acting as ``y = W z``: ``y_re = M x_re - N x_im`` and ``y_im = N x_re + M x_im``, so the entry
    from input ``(a, s)`` to output ``(b, t)`` is ``M_ba`` when ``s == t``, ``-N_ba`` from the imaginary to the real
    part and ``+N_ba`` from the real to the imaginary part; the weight ``(b, a, 2)`` holds ``M`` at component 0 and
    ``N`` at component 1."""
    for key in [k for k, (refs, _) in _ASSEMBLIES.items() if any(ref() is None for ref in refs)]:
        del _ASSEMBLIES[key]
    key = (tuple(id(linear) for linear in linears), tag, str(device), dtype)
    held = _ASSEMBLIES.get(key)
    if held is not None and all(ref() is linear for ref, linear in zip(held[0], linears, strict=True)):
        _ASSEMBLIES.move_to_end(key)
        return held[1]

    offsets: dict[tuple, int] = {}
    total = 0
    for position, linear in enumerate(linears):
        for frequency in linear.common_frequencies:
            offsets[(position, frequency)] = total
            total += linear.weight[str(frequency)].numel()
    for position, linear in enumerate(linears):
        if linear.has_bias:
            offsets[(position, "bias")] = total
            total += linear.bias.numel()
    zero = total
    columns = flat_channels(linears[0].field_type_out)
    d_out = len(columns)
    rows, cols = len(row_channels), len(linears) * d_out
    index = torch.full((rows, cols), zero, dtype=torch.int64)
    sign = torch.zeros(rows, cols, dtype=dtype)
    bias_index = torch.full((cols,), zero, dtype=torch.int64)
    rows_of: dict[int, list[tuple[int, int, int]]] = {}
    for row, (frequency, copy, component) in enumerate(row_channels):
        rows_of.setdefault(frequency, []).append((copy, component, row))
    for position, linear in enumerate(linears):
        for j, (frequency, b, t) in enumerate(columns):
            col = position * d_out + j
            if frequency == 0 and linear.has_bias:
                bias_index[col] = offsets[(position, "bias")] + b
            if frequency not in linear.common_frequencies:
                continue
            base = offsets[(position, frequency)]
            width = linear.field_type_in.multiplicity(frequency)
            for a, s, row in rows_of.get(frequency, []):
                if frequency == 0:
                    index[row, col], sign[row, col] = base + b * width + a, 1.0
                elif s == t:
                    index[row, col], sign[row, col] = base + (b * width + a) * 2, 1.0  # M
                else:
                    index[row, col], sign[row, col] = base + (b * width + a) * 2 + 1, (-1.0 if s == 1 else 1.0)  # -+ N
    # The transposed map for the adjoint: every parameter's reads, as the slot table's _reads lays them out.
    flat_index, flat_sign = index.reshape(-1), sign.reshape(-1)
    live = flat_index != zero
    entries = torch.cat([torch.arange(rows * cols)[live], rows * cols + torch.arange(cols)[bias_index != zero]])
    targets = torch.cat([flat_index[live], bias_index[bias_index != zero]])
    read_signs = torch.cat([flat_sign[live], torch.ones(int((bias_index != zero).sum()), dtype=dtype)])
    order = torch.argsort(targets, stable=True)
    entries, targets, read_signs = entries[order], targets[order], read_signs[order]
    counts = torch.bincount(targets, minlength=zero + 1)
    if targets.numel() and int(counts.max()) > LINEAR_READS:
        raise ValueError(f"A parameter is read by {int(counts.max())} entries of the assembled matrix; the adjoint allows {LINEAR_READS}.")
    position = torch.arange(targets.numel()) - (counts.cumsum(0) - counts)[targets]
    reads_entry = torch.full((zero + 1, LINEAR_READS), rows * cols + cols, dtype=torch.int64)  # the zero entry
    reads_sign = torch.zeros(zero + 1, LINEAR_READS, dtype=dtype)
    reads_entry[targets, position] = entries
    reads_sign[targets, position] = read_signs
    result = LinearAssembly(index.to(device), sign.to(device), bias_index.to(device), reads_entry.to(device), reads_sign.to(device))
    _ASSEMBLIES[key] = (tuple(weakref.ref(linear) for linear in linears), result)
    while len(_ASSEMBLIES) > 64:
        _ASSEMBLIES.popitem(last=False)
    return result


class AssembledLinear(torch.autograd.Function):
    """``x @ W + b`` with ``W = take(params, index) * sign`` and ``b = take(params, bias_index)``, as one op whose
    backward forms the parameter gradient through the assembly's reads table, ``(cat([dW.flatten(), db, 0])
    [reads_entry] * reads_sign).sum(-1)``: a gather, a product and a sum, deterministic, where autograd's gather
    backward scatters with a sort (0.3 ms a call on the GPU, and more on the CPU side)."""

    @staticmethod
    def forward(ctx: Any, params: Tensor, x: Tensor, index: Tensor, sign: Tensor, bias_index: Tensor, reads_entry: Tensor,
                reads_sign: Tensor) -> Tensor:
        weight = torch.take(params, index) * sign
        out = torch.addmm(torch.take(params, bias_index), x, weight)
        ctx.save_for_backward(x, weight, reads_entry, reads_sign)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: Tensor) -> tuple:  # type: ignore[override]
        x, weight, reads_entry, reads_sign = ctx.saved_tensors
        needs_params, needs_x = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_out = grad_out.contiguous()
        grad_x = torch.mm(grad_out, weight.t()) if needs_x else None
        grad_params = None
        if needs_params:
            grad_weight = torch.mm(x.t(), grad_out)  # (rows, cols)
            grad_bias = grad_out.sum(0)
            entries = torch.cat([grad_weight.reshape(-1), grad_bias, grad_bias.new_zeros(1)])
            grad_params = (torch.take(entries, reads_entry) * reads_sign).sum(-1)
        return grad_params, grad_x, None, None, None, None, None


def assembled_linear(linears: Sequence[SO2Linear], x: Tensor, assembly: LinearAssembly) -> Tensor:
    """``(n, cols)``: the linears applied to ``x`` ``(n, rows)`` through the assembled matrix, in four launches (the
    parameter vector, the gather, the signs, the GEMM with the bias) and seven in the backward
    (:class:`AssembledLinear`). Differentiable with respect to the parameters and ``x``."""
    return AssembledLinear.apply(  # type: ignore[no-any-return]
        _parameters(linears, x), x, assembly.index, assembly.sign, assembly.bias_index, assembly.reads_entry, assembly.reads_sign
    )


def project_heads(heads: Sequence[SO2Attention], x: Tensor, batch: int, n_nodes: int) -> tuple[Tensor, Tensor]:
    """The heads' queries and keys, each ``(batch, n_heads, n_nodes, d_attn)``, from the flat input
    ``(batch * n_nodes, d_in)`` by one assembled GEMM over every head's query and key intertwiner."""
    linears = [head.query for head in heads] + [head.key for head in heads]
    field_type_in, field_type_attn = heads[0].field_type_in, heads[0].field_type_attn
    assembly = linear_assembly(linears, flat_channels(field_type_in), ("input", field_type_in), x.device, x.dtype)
    both = assembled_linear(linears, x, assembly)  # (batch * n_nodes, 2 * n_heads * d_attn)
    both = both.reshape(batch, n_nodes, 2, len(heads), field_type_attn.dimension).permute(2, 0, 3, 1, 4).contiguous()
    return both[0], both[1]


def output_heads(module: SO2MHSA, attended: Tensor, batch_shape: tuple[int, ...]) -> SO2FeatureField:
    """The output intertwiner on the heads' attended values ``(batch, n_heads, n_nodes, d_out)``, concatenated
    head-major within each frequency as :func:`~gm_attention.nn.graph_attention.concatenate_heads` lays them out, by one
    assembled GEMM; the field has ``batch_shape``."""
    n_heads, field_type_attn = len(module.heads), module.field_type_attn
    rows = [(frequency, head * field_type_attn.multiplicity(frequency) + copy, component)
            for head in range(n_heads) for frequency, copy, component in flat_channels(field_type_attn)]
    assembly = linear_assembly([module.output_projection], rows, ("heads", n_heads, field_type_attn), attended.device, attended.dtype)
    batch, _, n_nodes, d_out = attended.shape
    flat = attended.permute(0, 2, 1, 3).reshape(batch * n_nodes, n_heads * d_out)
    out = assembled_linear([module.output_projection], flat, assembly)
    return SO2FeatureField.from_flat(module.output_projection.field_type_out, out.reshape(*batch_shape, -1))


def stencil_attention(module: SO2Attention, x: SO2FeatureField, plan: StencilPlan) -> SO2FeatureField:
    """:meth:`SO2Attention.forward` from a stencil plan on the dense layout, all rows at once.

    Parameters
    ----------
    module
        The layer; its parameters are used, nothing is owned here.
    x
        A field of ``module.field_type_in`` with ``batch_shape``
        ``(*lead, n_latitude * n_longitude)``, nodes in the grid's row-major
        order; the leading axes are independent samples.
    plan
        Over a stencil built at ``module.cutoff`` over the discretization the
        graph path would receive, in ``x``'s dtype.

    Returns
    -------
    SO2FeatureField
        Of ``module.field_type_out`` with ``x``'s batch shape; equal to the
        graph path's output, sample by sample, to summation order.
    """
    lead = _validate_field(x, module.field_type_in, plan, module.cutoff)
    batch = math.prod(x.batch_shape[:lead])
    n_nodes = plan.n_nodes

    # Chosen from the field's device, dtype and width before the flat field exists: the eager branch forms it
    # after the projections, and its autograd order must stay as it is.
    route = routing.stencil_attention_route([module], x, plan, single=True)
    if route.values == "fused-stencil":
        source = x.to_flat().reshape(batch, n_nodes, -1)
        queries, keys = project_heads([module], source.reshape(batch * n_nodes, -1), batch, n_nodes)
        attended = fused_stencil.attend(
            [module], plan, queries, keys, source, cached_attention_phases(module, plan), module.field_type_attn, module.score_scale
        )
    else:
        queries = module.query(x).to_flat().reshape(batch, 1, n_nodes, -1)
        keys = module.key(x).to_flat().reshape(batch, 1, n_nodes, -1)
        source = x.to_flat().reshape(batch, n_nodes, -1)
        tables = attention_tables([module], plan)
        attended = attend(plan, queries, keys, source, tables, module.field_type_attn, module.score_scale)
    flat = attended.reshape(*x.batch_shape, -1)  # (*lead, n_nodes, d_out)
    return module.add_self_interaction(x, SO2FeatureField.from_flat(module.field_type_out, flat).coefficients)


def stencil_mhsa(module: SO2MHSA, x: SO2FeatureField, plan: StencilPlan) -> SO2FeatureField:
    """:meth:`SO2MHSA.forward` from a stencil plan: every head in one pass of
    :func:`attend` over the heads' stacked queries, keys and slot matrices,
    the heads' outputs concatenated head-major within each frequency and
    passed through the output intertwiner, as the graph path."""
    lead = _validate_field(x, module.field_type_in, plan, module.cutoff)
    batch = math.prod(x.batch_shape[:lead])
    n_nodes = plan.n_nodes
    heads = [cast(SO2Attention, head) for head in module.heads]
    n_heads = len(heads)
    field_type_attn = module.field_type_attn

    route = routing.stencil_attention_route(heads, x, plan)  # before the flat field exists; see stencil_attention
    if route.values == "fused-stencil":
        source = x.to_flat().reshape(batch, n_nodes, -1)
        queries, keys = project_heads(heads, source.reshape(batch * n_nodes, -1), batch, n_nodes)
        attended = fused_stencil.attend(
            heads, plan, queries, keys, source, cached_attention_phases(heads[0], plan), field_type_attn, heads[0].score_scale
        )
        return output_heads(module, attended, x.batch_shape)

    queries = torch.stack([head.query(x).to_flat() for head in heads], dim=-3).reshape(batch, n_heads, n_nodes, -1)
    keys = torch.stack([head.key(x).to_flat() for head in heads], dim=-3).reshape(batch, n_heads, n_nodes, -1)
    source = x.to_flat().reshape(batch, n_nodes, -1)
    tables = attention_tables(heads, plan)
    attended = attend(plan, queries, keys, source, tables, field_type_attn, heads[0].score_scale)

    # Head-major within each frequency: the layout of concatenate_heads.
    slices = field_type_attn.slices()
    coefficients: dict[int, Tensor] = {}
    for frequency, multiplicity in field_type_attn.items():
        piece = attended[..., slices[frequency]]  # (batch, n_heads, n_nodes, a_f * d_f)
        if frequency == 0:
            coefficients[0] = piece.permute(0, 2, 1, 3).reshape(*x.batch_shape, n_heads * multiplicity)
        else:
            coefficients[frequency] = (
                piece.reshape(batch, n_heads, n_nodes, multiplicity, 2)
                .permute(0, 2, 1, 3, 4)
                .reshape(*x.batch_shape, n_heads * multiplicity, 2)
            )
    return module.output_projection(SO2FeatureField(module.field_type_in, coefficients))
