"""Gauge-equivariant steerable kernels: the value transformation template.

``SO2SteerableKernel`` is a position-dependent linear map ``W_V(v)`` between ``SO2FeatureField``s,
evaluated per edge, satisfying

    W_V(gv) = rho_out(g) W_V(v) rho_in(g)^{-1}  for all g in SO(2).

Between the frequencies ``n`` of the input and ``m`` of the output the constraint leaves, in complex
coordinates ``z`` of a ``rho_n`` copy and polar coordinates ``(r, phi)`` of the offset ``v``,

    (n, m) = (0, 0):    C(r) x                                              (real)
    n = 0, m >= 1:      e^{i m phi} A(r) x
    n >= 1, m = 0:      Re[ conj(A(r)) e^{-i n phi} z ]
    n, m >= 1:          A(r) e^{i (m - n) phi} z + B(r) e^{i (m + n) phi} conj(z)

with free radial coefficient functions ``A, B`` (complex) and ``C`` (real), one per pair of copies. A mode
``e^{ik phi}`` carries the factor ``(r / cutoff)^|k|``, which makes the kernel smooth through the origin, where
it reduces to an intertwiner. The radial functions are the MLP of :mod:`gm_attention.nn.radial`; the input is
transported into the target's gauge before the kernel acts (:func:`transport_field`).

The module is the kernel and every way a layer evaluates it:

- the coefficient **layout**: which columns of the radial heads' outputs belong to which block
  (:class:`KernelLayout`, :attr:`SO2SteerableKernel.layout`), the contract for modules that assemble the kernel
  their own way;
- the **direct** order, :meth:`SO2SteerableKernel.forward`: one coefficient block per edge, applied to the
  edge's transported input (:meth:`~SO2SteerableKernel._contract_pairs`); and :func:`evaluate_stacked`, the same
  for several kernels on the same edges in one pass, as a batched multi-head attention needs;
- the **factored** order, :meth:`SO2SteerableKernel.factored_messages`: the readout is linear in the radial
  features ``h``, so ``(sum_t h_t W_t) v = sum_t h_t (W_t v)`` and the channel mixing ``W_t v_j`` is paid once
  per node (:meth:`~SO2SteerableKernel.node_products`) and only combined on the edges;
- :func:`aggregate_messages`: each target's weighted sum of the messages by a named implementation, the value
  half of an attention and the whole of a convolution. Which implementation runs is chosen in
  :mod:`gm_attention.nn.routing`, not here.

``tests/nn/test_kernels.py`` checks the kernel against the dense real-arithmetic references of
``tests/support``, ``tests/nn/test_factored_kernel.py`` the factored order against the direct one, and
``tests/nn/test_kernel_evaluations.py`` the stacked evaluation, the aggregation and the layout.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn

from gm_attention.discretization.edge_geometry import EdgeGeometry, cutoff_tolerance
from gm_attention.nn import fused_factored
from gm_attention.nn._scatter import gather_to_edges, weighted_segment_sum
from gm_attention.nn.radial import (
    RadialBasisKind,
    RadialReadout,
    _GaussianRadialBasis,
    radial_power_table,
    stacked_radial_coefficients,
    stacked_radial_features,
)
from gm_attention.representations import so2
from gm_attention.representations.field_type import (
    SO2FeatureField,
    SO2FieldType,
)

#: How a layer forms each target's weighted sum of a kernel's messages (:func:`aggregate_messages`):
#: ``"direct"`` reads out one coefficient block per edge (:meth:`SO2SteerableKernel.forward`); ``"factored"``
#: mixes channels on the nodes and combines on the edges (:meth:`SO2SteerableKernel.factored_messages`);
#: ``"fused-factored"`` is the factored order and the weighted segment sum as one op per direction
#: (:mod:`gm_attention.nn.fused_factored`).
ValueImplementation = Literal["direct", "factored", "fused-factored"]

#: ``GM_APPLY_BACKWARD=0`` gives the block contraction :func:`_apply` autograd's backward instead of :class:`_BlockApply`'s (same gradients to summation order).
APPLY_BACKWARD = os.environ.get("GM_APPLY_BACKWARD", "1") != "0"

#: ``GM_FACTORED_KERNEL=1`` evaluates the layers' kernels through :meth:`SO2SteerableKernel.forward_factored`; the layers consult :func:`factored_enabled` at call time.
FACTORED = os.environ.get("GM_FACTORED_KERNEL", "0") != "0"


def factored_enabled() -> bool:
    """Whether :class:`SO2Attention` and :class:`SO2Convolution` evaluate
    their steerable kernels through :meth:`SO2SteerableKernel.forward_factored`."""
    return FACTORED


class KernelLayout(NamedTuple):
    """Where each coefficient block sits in a steerable kernel's readout.

    The kernel's own evaluations read this layout from its private tables;
    the modules that evaluate the kernel their own way (the fused factored
    kernel, the stencil path's slot matrices, the fixed-grid reference) read
    it here, through :attr:`SO2SteerableKernel.layout`. A block is a triple
    ``(n, m, role)``: the input frequency, the output frequency and
    ``"linear"`` (the coefficient ``A = C_1 + i C_2``), ``"antilinear"``
    (``B = C_3 + i C_4``, for ``n, m >= 1``) or ``"real"`` (the ``(0, 0)``
    block, the real head's whole output, rows ordered ``(b_0, a_0)``).
    """

    #: The phase-carrying blocks in the complex head's column order.
    order: tuple[tuple[int, int, str], ...]
    #: The width of each block of ``order``: ``2 b_m a_n`` reals, rows ordered ``(b_m, a_n, re/im)``.
    widths: tuple[int, ...]
    #: Each phase-carrying block's column range in the complex head's output.
    ranges: Mapping[tuple[int, int, str], slice]
    #: Each phase-carrying block's radial power: ``|k|`` of the harmonic ``e^{ik phi}`` it multiplies.
    powers: Mapping[tuple[int, int, str], int]
    #: The largest radial power: :func:`radial_power_table` needs ``max_power + 1`` columns.
    max_power: int
    #: Every block in readout order, the real ``(0, 0)`` block (when the types have it) first.
    blocks: tuple[tuple[int, int, str], ...]


class _BlockApply(torch.autograd.Function):
    """``(matrices * vectors.unsqueeze(-2)).sum(-1)`` with a backward that
    never conjugates the block.

    For ``y_b = sum_a M_ba v_a`` and an upstream ``g``, PyTorch's complex
    convention gives ``grad_M = g conj(v)^T`` and
    ``grad_v = M^H g = conj(M^T conj(g))``; the latter is evaluated with the
    vector conjugated rather than the block.
    """

    @staticmethod
    def forward(ctx: object, matrices: Tensor, vectors: Tensor) -> Tensor:  # type: ignore[override]
        ctx.save_for_backward(matrices, vectors)  # type: ignore[attr-defined]
        return (matrices * vectors.unsqueeze(-2)).sum(-1)

    @staticmethod
    def backward(ctx: object, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:  # type: ignore[override]
        matrices, vectors = ctx.saved_tensors  # type: ignore[attr-defined]
        needs_m, needs_v = ctx.needs_input_grad  # type: ignore[attr-defined]
        grad_m = grad_out.unsqueeze(-1) * vectors.conj().unsqueeze(-2) if needs_m else None
        grad_v = (matrices * grad_out.conj().unsqueeze(-1)).sum(-2).conj() if needs_v else None
        return grad_m, grad_v


def _apply(matrices: Tensor, vectors: Tensor) -> Tensor:
    """One small matrix per edge applied to one vector per edge.

    ``matrices`` is ``(n_edges, b, a)``, ``vectors`` ``(n_edges, a)``; the
    result is ``(n_edges, b)``, as a broadcast multiply and a reduction, with
    the backward of :class:`_BlockApply` when :data:`APPLY_BACKWARD` is set.
    """
    if APPLY_BACKWARD:
        return _BlockApply.apply(matrices, vectors)  # type: ignore[no-any-return]
    return (matrices * vectors.unsqueeze(-2)).sum(-1)


def _apply_stacked(matrices: Tensor, vectors: Tensor) -> Tensor:
    """:func:`_apply` for several kernels' blocks on one vector per edge:
    ``matrices`` is ``(n_kernels, n_edges, b, a)``, ``vectors``
    ``(n_edges, a)``, the result ``(n_kernels, n_edges, b)``, with autograd's
    backward."""
    return (matrices * vectors.unsqueeze(0).unsqueeze(-2)).sum(-1)


def transport_field(
    field: SO2FeatureField,
    edges: EdgeGeometry,
) -> SO2FeatureField:
    """Parallel-transport an edge-level field from its source gauge to its target gauge.

    ``z -> e^{i n gamma} z`` at frequency ``n``, the identity at frequency
    ``0`` since ``rho_0 = 1``; ``e^{i n gamma}`` is read from
    ``edges.transport_harmonic``.

    Parameters
    ----------
    field
        A field gathered to edge shape, ``field.batch_shape == (edges.n_edges,)``
        (typically ``node_features[edges.source_index]``).
    edges
        Geometry for the same edges.

    Returns
    -------
    SO2FeatureField
        Same field type and batch shape as ``field``.
    """
    with torch.profiler.record_function("gm::transport"):
        transported: dict[int, Tensor] = {}

        for frequency, tensor in field.coefficients.items():
            if frequency == 0:
                transported[0] = tensor  # rho_0 = 1: transport is the identity
            else:
                phase = edges.transport_harmonic(frequency).unsqueeze(-1)
                transported[frequency] = so2.as_real(phase * so2.as_complex(tensor))

        return SO2FeatureField(field.field_type, transported)

class SO2SteerableKernel(RadialReadout, nn.Module):
    """A gauge-equivariant, geometric offset-dependent value transformation.

    Parameters
    ----------
    field_type_in, field_type_out
        Input and output field types. Every pair ``(n, m)`` with ``n`` in
        ``field_type_in.frequencies`` and ``m`` in
        ``field_type_out.frequencies`` contributes; the steerability
        constraint does not forbid connecting inequivalent types.
    cutoff
        The maximum geodesic distance the kernel is evaluated at, the span
        of the radial basis; equal to the ``cutoff`` of the
        :class:`SO2Convolution` or :class:`SO2Attention` layer and the radius
        of the ``EdgeGeometry`` passed to :meth:`forward`.
    n_radial_basis
        Number of Gaussian radial-basis functions.
    radial_hidden_features
        Widths of the hidden layers of the radial MLP that turns the radial
        basis into the ``C_i^{m<-n}(r)`` coefficients. May be empty, in
        which case the coefficients are an affine function of the radial
        basis.
    radial_basis
        The radial embedding; only ``"gaussian"`` is accepted.
    bias
        Whether the radial MLP's layers (trunk and both coefficient heads)
        carry biases. A radial bias is compatible with steerability: the
        coefficients multiply the constrained angular basis, so an offset
        in ``C_i(r)`` is another admissible kernel.
    dtype, device
        Floating-point dtype and device of the parameters.

    Notes
    -----
    The kernel is the whole value transformation, evaluated uniformly on
    every edge including coincident points; no branch is selected by
    ``target_index == source_index``. A learned pointwise self map is added
    by the aggregation layer outside the quadrature sum
    (``SO2Convolution``'s ``self_interaction``).
    """

    _column_powers: Tensor

    def __init__(
        self,
        field_type_in: SO2FieldType,
        field_type_out: SO2FieldType,
        *,
        cutoff: float,
        n_radial_basis: int = 8,
        radial_hidden_features: Sequence[int] = (16,),
        radial_basis: RadialBasisKind = "gaussian",
        bias: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        # Edge geometries are immutable; validate_call checks each object
        # once, keyed by id (EdgeGeometry has no __weakref__ slot).
        self._validated_edge_geometry_ids: set[int] = set()

        if not isinstance(field_type_in, SO2FieldType):
            raise TypeError(
                "field_type_in must be an SO2FieldType, "
                f"got {type(field_type_in).__name__}."
            )

        if not isinstance(field_type_out, SO2FieldType):
            raise TypeError(
                "field_type_out must be an SO2FieldType, "
                f"got {type(field_type_out).__name__}."
            )

        self.field_type_in = field_type_in
        self.field_type_out = field_type_out
        self.pairs = tuple(
            (n, m)
            for n in field_type_in.frequencies
            for m in field_type_out.frequencies
        )

        if radial_basis != "gaussian":
            raise ValueError(
                f"radial_basis must be 'gaussian', got {radial_basis!r}."
            )
        self.radial_basis_kind: RadialBasisKind = radial_basis
        self.radial_basis = _GaussianRadialBasis(
            n_radial_basis,
            cutoff,
            dtype=dtype,
            device=device,
        )

        widths = [n_radial_basis, *radial_hidden_features]

        if any(width < 1 for width in widths[1:]):
            raise ValueError(
                "radial_hidden_features must contain only positive widths, "
                f"got {tuple(radial_hidden_features)}."
            )

        layers: list[nn.Module] = []

        for in_features, out_features in itertools.pairwise(widths):
            layers.append(
                nn.Linear(in_features, out_features, bias=bias, dtype=dtype, device=device)
            )
            layers.append(nn.SiLU())

        self.radial_trunk = nn.Sequential(*layers)
        trunk_width = widths[-1]

        # The complex head's output is laid out as consecutive (n, m, role)
        # ranges of 2 b_m a_n reals, rows ordered (b_m, a_n, re/im): the
        # "linear" coefficient A = C_1 + i C_2 and, for n, m >= 1, the
        # "antilinear" coefficient B = C_3 + i C_4. The (0, 0) block has no
        # phase and is a separate real head of b_0 a_0 rows ordered (b_0, a_0).
        self._pair_ranges: dict[tuple[int, int, str], slice] = {}
        # The same layout as an ordered partition, for torch.split.
        self._coefficient_order: list[tuple[int, int, str]] = []
        self._coefficient_widths: list[int] = []
        # |k| of the harmonic e^{ik phi} each range multiplies, the power of
        # (r/cutoff) its coefficient carries: per role and per column.
        self._pair_powers: dict[tuple[int, int, str], int] = {}
        column_powers: list[int] = []
        real_width = 0
        offset = 0

        for frequency_n, frequency_m in self.pairs:
            multiplicity_in = field_type_in.multiplicity(frequency_n)
            multiplicity_out = field_type_out.multiplicity(frequency_m)

            if frequency_n == 0 and frequency_m == 0:
                # k = 0: no angular dependence, no radial power.
                real_width = multiplicity_out * multiplicity_in
                continue

            width = 2 * multiplicity_out * multiplicity_in
            self._pair_ranges[(frequency_n, frequency_m, "linear")] = slice(
                offset, offset + width
            )
            self._coefficient_order.append((frequency_n, frequency_m, "linear"))
            self._coefficient_widths.append(width)
            # k = m for (0 -> m), -n for (n -> 0), m - n otherwise: |k| = |m - n|
            # in every case.
            column_powers.extend([abs(frequency_m - frequency_n)] * width)
            self._pair_powers[(frequency_n, frequency_m, "linear")] = abs(
                frequency_m - frequency_n
            )
            offset += width

            if frequency_n >= 1 and frequency_m >= 1:
                self._pair_ranges[(frequency_n, frequency_m, "antilinear")] = slice(
                    offset, offset + width
                )
                self._coefficient_order.append(
                    (frequency_n, frequency_m, "antilinear")
                )
                self._coefficient_widths.append(width)
                # k = m + n >= 2: the antilinear term vanishes at the origin.
                column_powers.extend([frequency_m + frequency_n] * width)
                self._pair_powers[(frequency_n, frequency_m, "antilinear")] = (
                    frequency_m + frequency_n
                )
                offset += width

        complex_width = offset

        self.register_buffer(
            "_column_powers",
            torch.tensor(column_powers, dtype=torch.long, device=device),
            persistent=False,
        )
        self._max_column_power = max(column_powers, default=0)

        self.complex_head = (
            nn.Linear(trunk_width, complex_width, bias=bias, dtype=dtype, device=device)
            if complex_width > 0
            else None
        )
        self.real_head = (
            nn.Linear(trunk_width, real_width, bias=bias, dtype=dtype, device=device)
            if real_width > 0
            else None
        )

        #: The coefficient layout as other modules read it; see :class:`KernelLayout`.
        self.layout = KernelLayout(
            order=tuple(self._coefficient_order),
            widths=tuple(self._coefficient_widths),
            ranges=self._pair_ranges,
            powers=self._pair_powers,
            max_power=self._max_column_power,
            blocks=tuple(self._blocks()),
        )

    def forward(self, x: SO2FeatureField, edges: EdgeGeometry) -> SO2FeatureField:
        """Apply the kernel to source features, producing one message per edge.

        Parameters
        ----------
        x
            Feature field of type ``field_type_in`` gathered to edge shape,
            ``x.batch_shape == (edges.n_edges,)``, with ``x[frequency][e]``
            the source node's feature for edge ``e`` (typically
            ``node_features[edges.source_index]``).
        edges
            Geometry for the same edges, supplying ``distances``,
            ``angular_harmonic`` and ``transport_harmonic``.

        Returns
        -------
        SO2FeatureField
            Feature field of type ``field_type_out``, batch shape
            ``(edges.n_edges,)``: one message per edge, not yet aggregated.
        """
        self.validate_call(x, edges)
        return self._forward_general(x, edges)

    def validate_call(self, x: SO2FeatureField, edges: EdgeGeometry) -> None:
        """The checks :meth:`forward` makes before computing, for callers that
        evaluate this kernel through another path (the batched multi-head
        attention evaluates several kernels' parameters at once)."""
        if x.field_type != self.field_type_in:
            raise ValueError(
                f"Expected a field of type {self.field_type_in!r}, got "
                f"{x.field_type!r}."
            )

        if x.batch_shape != (edges.n_edges,):
            raise ValueError(
                "x.batch_shape must equal (edges.n_edges,) = "
                f"({edges.n_edges},), got {tuple(x.batch_shape)}. Gather node "
                "features to edge shape (e.g. via edges.source_index) before "
                "calling this kernel."
            )

        required_frequency = (
            self.field_type_in.max_frequency + self.field_type_out.max_frequency
        )

        if edges.max_frequency < required_frequency:
            raise ValueError(
                f"edges tabulates harmonics up to order {edges.max_frequency}, "
                f"but connecting frequency {self.field_type_in.max_frequency} "
                f"input to frequency {self.field_type_out.max_frequency} "
                f"output needs order {required_frequency}. Rebuild the "
                f"discretization with max_frequency >= {required_frequency}."
            )

        if edges.distances.numel() > 0 and id(edges) not in self._validated_edge_geometry_ids:
            maximum_distance = float(edges.distances.max())
            # The tolerance edge_geometry uses against a declared radius, so
            # an edge set built at exactly this cutoff is not rejected on noise.
            tolerance = cutoff_tolerance(edges.distances.dtype)

            if maximum_distance > self.radial_basis.cutoff + tolerance:
                raise ValueError(
                    "edges contains a distance "
                    f"({maximum_distance:.6g}) beyond this kernel's cutoff "
                    f"({self.radial_basis.cutoff:.6g}); pass edges restricted "
                    "to this kernel's support radius (e.g. via "
                    "discretization.edges_within(cutoff))."
                )

            self._validated_edge_geometry_ids.add(id(edges))

    # ------------------------------------------------------------------
    # The direct evaluation: one coefficient block per edge
    # ------------------------------------------------------------------

    def _forward_general(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry,
    ) -> SO2FeatureField:
        """The steerable block formula of the module docstring, in complex
        form, on every edge: uniform over the support including ``r = 0``,
        where the ``r^|k|`` scaling leaves an intertwiner. The radial MLP
        gives each edge its coefficients; :meth:`_contract_pairs` applies
        them."""
        with torch.profiler.record_function("gm::kernel/radial"):
            hidden = self.radial_features(edges.distances)  # (n_edges, trunk_width)
        real_coefficients, complex_coefficients = self.radial_coefficients(hidden)
        return SO2FeatureField(
            self.field_type_out, self._contract_pairs(real_coefficients, complex_coefficients, x, edges, _apply)
        )

    def _contract_pairs(
        self,
        real_coefficients: Tensor | None,
        complex_coefficients: Tensor | None,
        x: SO2FeatureField,
        edges: EdgeGeometry,
        apply: Callable[[Tensor, Tensor], Tensor],
    ) -> dict[int, Tensor]:
        """Apply per-edge radial coefficients to the edge-gathered input,
        frequency pair by frequency pair: the steerable block formula.

        The coefficients are ``(*lead, n_edges, width)`` in this kernel's
        layout, with ``lead`` empty for one kernel (:meth:`_forward_general`,
        ``apply`` = :func:`_apply`) or ``(n_kernels,)`` for several kernels
        of this layout on the same edges (:func:`evaluate_stacked`, ``apply``
        = :func:`_apply_stacked`); the input is transported once and shared.
        Returns, per output frequency, ``(*lead, n_edges, b_m)`` at frequency
        ``0`` and ``(*lead, n_edges, b_m, 2)`` above it.
        """
        reference = real_coefficients if real_coefficients is not None else complex_coefficients
        assert reference is not None
        lead = tuple(reference.shape[:-2])
        n_edges = edges.n_edges
        real_dtype = x.dtype
        complex_dtype = so2.complex_dtype(real_dtype)

        coefficient_chunks = (
            dict(
                zip(
                    self._coefficient_order,
                    torch.split(complex_coefficients, self._coefficient_widths, dim=-1),
                    strict=True,
                )
            )
            if complex_coefficients is not None
            else None
        )
        # The regularity condition: an e^{ik phi} mode's coefficient vanishes
        # like r^|k|, applied to each role's contracted output (_radial_powers).
        # The real head is the k = 0 block and needs no such factor.
        radial_powers = (
            self._radial_powers(edges.distances)
            if complex_coefficients is not None
            else None
        )

        # Transport every input frequency into the target gauge once, up front.
        transported_field = transport_field(x, edges)

        transported: dict[int, Tensor] = {
            frequency_n: (
                transported_field[0]  # (n_edges, a_0) real
                if frequency_n == 0
                else so2.as_complex(transported_field[frequency_n])  # (n_edges, a_n) complex
            )
            for frequency_n in self.field_type_in.frequencies
        }

        def role_scale(frequency_n: int, frequency_m: int, role: str) -> Tensor:
            """``(r/cutoff)^p`` for one role, shaped to broadcast over ``b_m``."""
            assert radial_powers is not None
            power = self._pair_powers[(frequency_n, frequency_m, role)]
            return radial_powers[:, power].unsqueeze(-1)  # (n_edges, 1)

        outputs: dict[int, Tensor] = {}

        with torch.profiler.record_function("gm::kernel/pairs"):
            for frequency_m in self.field_type_out.frequencies:
                multiplicity_out = self.field_type_out.multiplicity(frequency_m)
                accumulator = torch.zeros(
                    *lead,
                    n_edges,
                    multiplicity_out,
                    dtype=real_dtype if frequency_m == 0 else complex_dtype,
                    device=x.device,
                )

                for frequency_n in self.field_type_in.frequencies:
                    multiplicity_in = self.field_type_in.multiplicity(frequency_n)

                    if frequency_n == 0 and frequency_m == 0:
                        assert real_coefficients is not None
                        matrix = real_coefficients.reshape(
                            *lead, n_edges, multiplicity_out, multiplicity_in
                        )
                        contribution = apply(
                            matrix, transported[0]
                        )  # (*lead, n_edges, b_0) real
                        accumulator = accumulator + contribution
                        continue

                    assert coefficient_chunks is not None
                    linear_matrix = so2.as_complex(
                        coefficient_chunks[(frequency_n, frequency_m, "linear")].reshape(
                            *lead, n_edges, multiplicity_out, multiplicity_in, 2
                        )
                    )  # (*lead, n_edges, b_m, a_n) complex

                    if frequency_n == 0:  # frequency_m >= 1
                        # (n = 0, m >= 1): V(phi) x0 = e^{i m phi} (A x0), A = C_1 + i C_2;
                        # x0 is real (rho_0 trivial) and is promoted to complex.
                        source = transported[0].to(complex_dtype)  # (n_edges, a_0)
                        phase = edges.angular_harmonic(frequency_m).unsqueeze(-1)
                        contribution = phase * apply(
                            linear_matrix, source
                        )  # (*lead, n_edges, b_m) complex
                        contribution = contribution * role_scale(
                            frequency_n, frequency_m, "linear"
                        )
                    elif frequency_m == 0:  # frequency_n >= 1
                        # (n >= 1, m = 0): V(phi) z = Re[ conj(A) e^{-i n phi} z ], the real
                        # pairing against the row basis {e_1^T rho_n(r_phi)^{-1}, e_2^T rho_n(r_phi)^{-1}}.
                        phase = edges.angular_harmonic(-frequency_n).unsqueeze(-1)
                        rotated = phase * transported[frequency_n]  # (n_edges, a_n)
                        # Re[conj(A) r] = Re[A conj(r)]: the narrow input is
                        # conjugated, not the block.
                        contribution = apply(
                            linear_matrix, rotated.conj()
                        ).real  # (*lead, n_edges, b_0) real
                        # A real scalar commutes with taking the real part.
                        contribution = contribution * role_scale(
                            frequency_n, frequency_m, "linear"
                        )
                    else:  # frequency_n, frequency_m >= 1
                        # V_{m<-n}(r,phi) z = A(r) e^{i(m-n)phi} z + B(r) e^{i(m+n)phi} conj(z):
                        # a real linear map C -> C is a z + b conj(z) for some a, b in C.
                        antilinear_matrix = so2.as_complex(
                            coefficient_chunks[
                                (frequency_n, frequency_m, "antilinear")
                            ].reshape(*lead, n_edges, multiplicity_out, multiplicity_in, 2)
                        )  # (*lead, n_edges, b_m, a_n) complex

                        linear_phase = edges.angular_harmonic(
                            frequency_m - frequency_n
                        ).unsqueeze(-1)
                        antilinear_phase = edges.angular_harmonic(
                            frequency_m + frequency_n
                        ).unsqueeze(-1)

                        # |m - n| and m + n differ: each term takes its own radial scalar.
                        linear_term = apply(
                            linear_matrix, linear_phase * transported[frequency_n]
                        ) * role_scale(frequency_n, frequency_m, "linear")
                        antilinear_term = apply(
                            antilinear_matrix,
                            antilinear_phase * transported[frequency_n].conj(),
                        ) * role_scale(frequency_n, frequency_m, "antilinear")

                        contribution = linear_term + antilinear_term  # (*lead, n_edges, b_m)

                    accumulator = accumulator + contribution

                outputs[frequency_m] = (
                    accumulator if frequency_m == 0 else so2.as_real(accumulator)
                )

        return outputs

    def _radial_powers(self, distances: Tensor) -> Tensor:
        """``(r/cutoff)^p`` for every ``p`` this kernel needs, ``(n_edges, max_power + 1)``
        (:func:`radial_power_table`).

        One column per distinct power: each role's slice carries a single
        power (``|m - n|`` for a linear block, ``m + n`` for an antilinear
        one), applied to that role's contracted ``(n_edges, b_m)`` output,
        since a per-edge scalar commutes with the contraction,
        ``(s A) v = s (A v)``.
        """
        return radial_power_table(distances, self.radial_basis.cutoff, self._max_column_power)

    # ------------------------------------------------------------------
    # The factored evaluation: channel mixing on nodes, combination on edges
    # ------------------------------------------------------------------

    def _blocks(self) -> list[tuple[int, int, str]]:
        """Every coefficient block in readout order, the real ``(0, 0)`` block
        (when the types have it) first under the role ``"real"``."""
        blocks: list[tuple[int, int, str]] = []
        if self.real_head is not None:
            blocks.append((0, 0, "real"))
        blocks.extend(self._coefficient_order)
        return blocks

    def _block_weights(self, block: tuple[int, int, str]) -> Tensor:
        """``W_0, W_1, ..., W_T`` of one block as ``(b_m, a_n, T + 1)``: the
        readout's weight columns for that block's coefficients, the bias
        (or zeros without one) first, so that the block's coefficient
        matrix on an edge is ``sum_t h~_t(e) W_t`` with ``h~ = (1, h)``.
        Complex for the phase-carrying blocks, real for ``(0, 0)``."""
        frequency_n, frequency_m, role = block
        multiplicity_in = self.field_type_in.multiplicity(frequency_n)
        multiplicity_out = self.field_type_out.multiplicity(frequency_m)
        if role == "real":
            assert self.real_head is not None
            weight = self.real_head.weight  # (b_0 a_0, T), rows ordered (b_0, a_0)
            trunk_width = weight.shape[1]
            columns = weight.reshape(multiplicity_out, multiplicity_in, trunk_width)
            bias = (
                self.real_head.bias.reshape(multiplicity_out, multiplicity_in)
                if self.real_head.bias is not None
                else torch.zeros(multiplicity_out, multiplicity_in, dtype=weight.dtype, device=weight.device)
            )
            return torch.cat([bias.unsqueeze(-1), columns], dim=-1)
        assert self.complex_head is not None
        rows = self._pair_ranges[block]
        weight = self.complex_head.weight[rows]  # (2 b_m a_n, T), rows ordered (b_m, a_n, re/im)
        trunk_width = weight.shape[1]
        columns = so2.as_complex(
            weight.reshape(multiplicity_out, multiplicity_in, 2, trunk_width).permute(0, 1, 3, 2).contiguous()
        )  # (b_m, a_n, T) complex
        if self.complex_head.bias is not None:
            bias = so2.as_complex(self.complex_head.bias[rows].reshape(multiplicity_out, multiplicity_in, 2).contiguous())
        else:
            bias = torch.zeros(multiplicity_out, multiplicity_in, dtype=columns.dtype, device=columns.device)
        return torch.cat([bias.unsqueeze(-1), columns], dim=-1)

    @staticmethod
    def _input_vector_key(block: tuple[int, int, str]) -> tuple[int, str]:
        """Which node vector a block reads: ``(n, "real" | "plain" | "conj")``."""
        frequency_n, frequency_m, role = block
        if role == "real":
            return (0, "real")
        if frequency_n == 0:
            return (0, "plain")
        return (frequency_n, "conj" if (frequency_m == 0 or role == "antilinear") else "plain")

    def _stacked_block_weights(self, device: torch.device) -> list[tuple[tuple[int, str], list[tuple[int, int, str]], Tensor]]:
        """The blocks grouped by the node vector they read, each group's
        ``W_t`` stacked along the output side as ``(sum b_m, a_n, T + 1)``.
        Under gradients the stack is rebuilt every call as part of the
        forward's graph; without gradients it is cached against the heads'
        parameter versions."""
        groups: dict[tuple[int, str], list[tuple[int, int, str]]] = {}
        for block in self._blocks():
            groups.setdefault(self._input_vector_key(block), []).append(block)

        def build() -> list[tuple[tuple[int, str], list[tuple[int, int, str]], Tensor]]:
            return [(vector_key, blocks, torch.cat([self._block_weights(b) for b in blocks], dim=0).to(device))
                    for vector_key, blocks in groups.items()]

        if torch.is_grad_enabled():
            return build()
        heads = [h for h in (self.complex_head, self.real_head) if h is not None]
        version = tuple((p._version, p.data_ptr()) for h in heads for p in (h.weight, h.bias) if p is not None)
        cache = self.__dict__.setdefault("_stacked_weights", {})
        key = (str(device), version)
        if key in cache:
            return cache[key]  # type: ignore[no-any-return]
        stacked = build()
        cache.clear()  # one version at a time
        cache[key] = stacked
        return stacked

    def node_products(self, x: SO2FeatureField) -> dict[tuple[int, int, str], Tensor]:
        """``W_t v_j`` for every block and every ``t``, on the nodes:
        ``(n_nodes, T + 1, b_m)`` per block, complex except the real ``(0, 0)``
        block. ``v_j`` is the block's input vector before any per-edge
        factor: ``x_0`` for the scalar rows, ``x_n`` for a linear block onto
        ``m >= 1``, ``conj(x_n)`` for the antilinear blocks and for the
        ``(n >= 1, 0)`` rows, whose contraction conjugates the transported
        input. Computed once per forward and reused by every chunk of edges;
        the blocks that read one vector are one product."""
        if x.field_type != self.field_type_in:
            raise ValueError(f"Expected a field of type {self.field_type_in!r}, got {x.field_type!r}.")
        complex_dtype = so2.complex_dtype(x.dtype)
        products: dict[tuple[int, int, str], Tensor] = {}
        with torch.profiler.record_function("gm::kernel/node_products"):
            for (frequency_n, kind), blocks, weights in self._stacked_block_weights(x.device):
                if kind == "real":
                    vector = x[0]  # (n_nodes, a_0) real
                elif frequency_n == 0:
                    vector = x[0].to(complex_dtype)
                else:
                    vector = so2.as_complex(x[frequency_n])  # (n_nodes, a_n)
                    if kind == "conj":
                        vector = vector.conj()
                # (n_nodes, a_n) x (sum b_m, a_n, T + 1) -> (n_nodes, T + 1, sum b_m)
                stacked = torch.einsum("ja,bat->jtb", vector, weights.to(vector.dtype))
                widths = [self.field_type_out.multiplicity(m) for _, m, _ in blocks]
                for block, piece in zip(blocks, torch.split(stacked, widths, dim=-1), strict=True):
                    products[block] = piece
        return products

    def _trunk_features(self, edges: EdgeGeometry) -> tuple[Tensor, Tensor | None]:
        """The per-edge ``h~ = (1, h)`` of the radial trunk, ``(n_edges, T + 1)``
        (the bias rides on the constant feature), and the radial powers
        ``(n_edges, max_power + 1)`` (``None`` without complex blocks)."""
        hidden = self.radial_features(edges.distances)  # (n_edges, T)
        ones = torch.ones(hidden.shape[0], 1, dtype=hidden.dtype, device=hidden.device)
        h = torch.cat([ones, hidden], dim=-1)
        radial_powers = self._radial_powers(edges.distances) if self.complex_head is not None else None
        return h, radial_powers

    def _edge_factors(self, edges: EdgeGeometry) -> tuple[Tensor, dict[tuple[int, int, str], Tensor | None]]:
        """The per-edge ``h~`` and every phase-carrying block's scalar
        ``e^{ik phi} e^{+-i n gamma} (r / cutoff)^p`` (``None`` for the real
        block): exactly the factors :meth:`_forward_general` applies to that
        block's input and output."""
        h, radial_powers = self._trunk_features(edges)
        factors: dict[tuple[int, int, str], Tensor | None] = {}
        for block in self._blocks():
            frequency_n, frequency_m, role = block
            if role == "real":
                factors[block] = None
                continue
            assert radial_powers is not None
            scale = radial_powers[:, self._pair_powers[block]]  # (n_edges,) real
            if frequency_n == 0:  # (0 -> m >= 1): e^{i m phi} (A x_0)
                phase = edges.angular_harmonic(frequency_m)
            elif frequency_m == 0:  # (n >= 1 -> 0): Re[ e^{i n phi} e^{-i n gamma} (A conj(x_n)) ]
                phase = edges.angular_harmonic(frequency_n) * edges.transport_harmonic(-frequency_n)
            elif role == "linear":  # A e^{i (m - n) phi} e^{i n gamma} x_n
                phase = edges.angular_harmonic(frequency_m - frequency_n) * edges.transport_harmonic(frequency_n)
            else:  # B e^{i (m + n) phi} e^{-i n gamma} conj(x_n)
                phase = edges.angular_harmonic(frequency_m + frequency_n) * edges.transport_harmonic(-frequency_n)
            factors[block] = phase * scale
        return h, factors

    def forward_factored(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry,
        products: dict[tuple[int, int, str], Tensor] | None = None,
        groups: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> SO2FeatureField:
        """:meth:`forward` on ``x[edges.source_index]``, evaluated the other
        way round: the node-side mixes :meth:`node_products` (given, or
        computed here) gathered to the edges and combined with the edge's
        ``(1, h)`` under its phases and radial powers.

        Same terms as :meth:`_forward_general` regrouped by associativity,
        ``(sum_t h_t W_t) v = sum_t h_t (W_t v)``, so the two agree to
        summation order; per edge the readout of ``2 b_m a_n`` coefficients
        from ``T`` features is replaced by a ``T + 1``-term combination of
        ``b_m``-vectors, and the mixing ``W_t v_j`` is paid once per node.
        ``x`` is the node field (``batch_shape == (n_nodes,)``), unlike
        :meth:`forward`'s edge-gathered input. This entry point chooses the
        implementation itself: under ``GM_FUSED_FACTORED``, where
        :func:`~gm_attention.nn.fused_factored.enabled`, the call is one
        fused kernel, forward and backward
        (:mod:`gm_attention.nn.fused_factored`), the edges grouped by source
        (``groups``, cached per chunk by the callers); otherwise it is
        :meth:`factored_messages`.
        """
        self._validate_node_field_type(x)
        if fused_factored.enabled(self, x, edges):
            return fused_factored.forward(self, x, edges, products, groups)
        return self.factored_messages(x, edges, products)

    def _validate_node_field_type(self, x: SO2FeatureField) -> None:
        if x.field_type != self.field_type_in:
            raise ValueError(f"Expected a field of type {self.field_type_in!r}, got {x.field_type!r}.")

    def factored_messages(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry,
        products: dict[tuple[int, int, str], Tensor] | None = None,
    ) -> SO2FeatureField:
        """The messages of :meth:`forward_factored` in eager PyTorch: the
        node-side mixes gathered along ``edges.source_index``, each block's
        ``sum_t h~_t (W_t v_j)`` under its phase and radial power, summed
        into its output frequency. One message per edge, ``(n_edges,)`` of
        the output type."""
        self._validate_node_field_type(x)
        if products is None:
            products = self.node_products(x)
        n_edges = edges.n_edges
        real_dtype = x.dtype
        complex_dtype = so2.complex_dtype(real_dtype)
        source = edges.source_index
        with torch.profiler.record_function("gm::kernel/radial"):
            h, factors = self._edge_factors(edges)
        outputs: dict[int, Tensor] = {}
        with torch.profiler.record_function("gm::kernel/pairs"):
            for frequency_m in self.field_type_out.frequencies:
                multiplicity_out = self.field_type_out.multiplicity(frequency_m)
                accumulator = torch.zeros(
                    n_edges, multiplicity_out,
                    dtype=real_dtype if frequency_m == 0 else complex_dtype, device=x.device,
                )
                for block in self._blocks():
                    if block[1] != frequency_m:
                        continue
                    mixed = products[block][source]  # (n_edges, T + 1, b_m)
                    combined = (h.unsqueeze(-1) * mixed).sum(dim=1)  # (n_edges, b_m): sum_t h~_t (W_t v_j)
                    factor = factors[block]
                    if factor is None:  # the real (0, 0) block: no phase, no radial power
                        accumulator = accumulator + combined
                        continue
                    term = factor.unsqueeze(-1) * combined
                    accumulator = accumulator + (term.real if frequency_m == 0 else term)
                outputs[frequency_m] = accumulator if frequency_m == 0 else so2.as_real(accumulator)
        return SO2FeatureField(self.field_type_out, outputs)

    def forward_factored_aggregated(
        self,
        x: SO2FeatureField,
        edges: EdgeGeometry,
        weights: Tensor,
        products: dict[tuple[int, int, str], Tensor] | None = None,
        groups: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> SO2FeatureField:
        """Each target's weighted sum of :meth:`forward_factored`'s messages,
        ``sum_{e -> i} weights_e message_e``: the node field ``(n_targets,)``
        of the output type (``n_targets`` from ``edges.row_ptr``), what a
        layer forms from the messages under its attention weights or its
        window times quadrature weight. Like :meth:`forward_factored`, this
        entry point chooses the implementation itself
        (:func:`~gm_attention.nn.fused_factored.enabled`) and hands it to
        :func:`aggregate_messages`: under ``GM_FUSED_FACTORED`` the rows, the
        weighted segment sum and the backward through the target index are
        one op (:class:`~gm_attention.nn.fused_factored.FactoredAggregate`:
        no weighted per-edge tensor exists in either direction); otherwise
        the messages are weighted and summed per frequency. The layers, which
        have chosen already, call :func:`aggregate_messages` directly.
        """
        implementation: ValueImplementation = "fused-factored" if fused_factored.enabled(self, x, edges) else "factored"
        return SO2FeatureField(
            self.field_type_out, aggregate_messages(self, x, edges, weights, implementation, products, groups)
        )

    def extra_repr(self) -> str:
        return (
            f"field_type_in={self.field_type_in!r}, "
            f"field_type_out={self.field_type_out!r}, "
            f"cutoff={self.radial_basis.cutoff:.6g}, "
            f"radial_basis={self.radial_basis_kind}"
        )



def evaluate_stacked(
    kernels: Sequence[SO2SteerableKernel],
    x: SO2FeatureField,
    edges: EdgeGeometry,
) -> dict[int, Tensor]:
    """Several kernels' messages on the same edges, with a leading kernel axis.

    The kernels must share their field types and radial structure, as the
    value kernels of one multi-head layer's heads do. ``x`` is the input
    field gathered to edge shape. Returns, per output frequency,
    ``(n_kernels, n_edges, b_m)`` (frequency 0) or
    ``(n_kernels, n_edges, b_m, 2)``: the arithmetic of
    :meth:`SO2SteerableKernel.forward` with a kernel axis, one radial
    embedding shared by every kernel, one transport of the input, per-kernel
    trunks and readouts as grouped matmuls over the stacked parameters
    (:func:`stacked_radial_features`, :func:`stacked_radial_coefficients`),
    and the pair arithmetic of :meth:`SO2SteerableKernel._contract_pairs`.
    The same function of the same parameters as one kernel after another,
    to summation order.
    """
    first = kernels[0]
    first.validate_call(x, edges)
    with torch.profiler.record_function("gm::kernel/radial"):
        hidden = stacked_radial_features(kernels, edges.distances)  # (n_kernels, n_edges, trunk_width)
    real_coefficients, complex_coefficients = stacked_radial_coefficients(kernels, hidden)
    return first._contract_pairs(real_coefficients, complex_coefficients, x, edges, _apply_stacked)


def aggregate_messages(
    kernel: nn.Module,
    x: SO2FeatureField,
    edges: EdgeGeometry,
    weights: Tensor,
    implementation: ValueImplementation = "direct",
    products: dict[tuple[int, int, str], Tensor] | None = None,
    groups: tuple[Tensor, Tensor, Tensor] | None = None,
) -> dict[int, Tensor]:
    """Each target's weighted sum of a kernel's messages, by the named implementation.

    ``y_i = sum_{e -> i} weights_e V(v_e) rho_in(g_e) x_{source(e)}``: the
    value half of an attention (``weights`` the attention weights) and the
    whole of a convolution (``weights`` the window times the quadrature
    weight). The three implementations compute the same sums to summation
    order; which one runs is the caller's choice, made once in
    :mod:`gm_attention.nn.routing`.

    Parameters
    ----------
    kernel
        The value kernel; ``"direct"`` takes any kernel that maps an
        edge-gathered field to messages (also
        :class:`~gm_attention.nn.depthwise.SO2DepthwiseKernel`), the factored
        implementations an :class:`SO2SteerableKernel`.
    x
        The node field, ``batch_shape == (n_nodes,)``, of the kernel's input
        type.
    edges
        The edges to aggregate over, in the target-major order
        ``edges.row_ptr`` indexes.
    weights
        One scalar per edge, ``(n_edges,)``.
    implementation
        See :data:`ValueImplementation`.
    products
        The kernel's :meth:`~SO2SteerableKernel.node_products` of ``x``, for
        the factored implementations, when the caller holds them (a chunked
        forward computes them once for every chunk); computed here otherwise.
    groups
        The edges grouped by source for ``"fused-factored"``
        (:func:`~gm_attention.nn.fused_factored.source_groups`), when the
        caller holds them; taken from that module's cache otherwise.

    Returns
    -------
    dict[int, Tensor]
        Per output frequency, ``(n_targets, b_m)`` at frequency ``0`` and
        ``(n_targets, b_m, 2)`` above it, ``n_targets`` from ``edges.row_ptr``.
    """
    if implementation == "direct":
        # Gather x_j to the edges, one message per edge (the kernel transports), weighted segment sum.
        messages = kernel(gather_to_edges(x, edges.source_index), edges)  # type_out, (n_edges,)
        return weighted_segment_sum(messages, weights, edges.row_ptr)
    if implementation == "factored":
        messages = kernel.factored_messages(x, edges, products)  # type_out, (n_edges,)
        return weighted_segment_sum(messages, weights, edges.row_ptr)
    if implementation == "fused-factored":
        # The rows, the weighted segment sum and their backward in one op: no weighted per-edge tensor.
        return fused_factored.forward_aggregated(kernel, x, edges, weights, products, groups).coefficients
    raise ValueError(f"implementation must be 'direct', 'factored' or 'fused-factored', got {implementation!r}.")
