"""The radial half of a steerable kernel: the functions of the geodesic distance its coefficients are.

A steerable kernel factors into a constrained angular part, fixed by the
field types, and free radial coefficient functions ``C(r)``
(:mod:`gm_attention.nn.kernels`). This module is the radial part, shared by
:class:`~gm_attention.nn.kernels.SO2SteerableKernel` and
:class:`~gm_attention.nn.depthwise.SO2DepthwiseKernel`:

- :class:`_GaussianRadialBasis` embeds ``s = (r / cutoff)^2`` in fixed
  Gaussians; a trunk of ``Linear``/``SiLU`` pairs turns the embedding into
  features (:func:`apply_radial_trunk`), and two linear heads read the
  features out as the kernel's real and complex coefficients.
  :class:`RadialReadout` is that evaluation as the kernels and every module
  that assembles a kernel its own way call it: ``radial_features`` at given
  distances (the edges of a graph, or the slots of a stencil), then
  ``radial_coefficients``.
- :func:`stacked_radial_features` and :func:`stacked_radial_coefficients`
  evaluate several kernels' radial MLPs at once over their stacked
  parameters: the heads of a multi-head attention share the radial basis
  and the trunk's structure, so one batched product per layer replaces one
  product per head.
- :func:`split_k_linear` is the linear map every layer of the MLP runs
  through. Its forward is the ordinary one; its weight gradient
  ``grad_out^T x`` is summed in blocks of :data:`SPLIT_K_ROWS` rows
  (:class:`_SplitKLinear`), one batched product per block, because the
  product over all the edges at once, with its tiny output and very long
  inner dimension, is the slowest shape a GEMM can take.
  ``GM_SPLIT_K_BACKWARD=0`` restores autograd's.
- :func:`radial_power_table` is the regularity factor: the coefficient of a
  harmonic ``e^{ik phi}`` carries ``(r / cutoff)^|k|``, which keeps the
  kernel smooth through the origin.

``tests/nn/test_kernels.py`` checks the kernel's values against the dense
references of ``tests/support``, ``tests/nn/test_split_k.py`` the blocked
gradient against autograd's, and ``tests/nn/test_attention_batched.py`` the
stacked evaluation against one kernel after another.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Literal, cast

import torch
from torch import Tensor, nn

#: Parameterization of the radial coefficient functions; ``"gaussian"`` is a Gaussian basis followed by an MLP.
RadialBasisKind = Literal["gaussian"]

#: Rows per block of the blocked weight gradient (see :class:`_SplitKLinear`).
SPLIT_K_ROWS = 16384
#: ``GM_SPLIT_K_BACKWARD=0`` routes :func:`split_k_linear` through the plain autograd linear map instead of the blocked weight gradient.
SPLIT_K_BACKWARD = os.environ.get("GM_SPLIT_K_BACKWARD", "1") != "0"


def _blocked_weight_gradient(grad_out: Tensor, x: Tensor, rows: int) -> Tensor:
    """``grad_out^T @ x`` over the row axis, as one batched product per block of
    ``rows`` rows plus a remainder, summed: ``(..., n, w) x (..., n, k) -> (..., w, k)``.
    Row blocks are views of the operands."""
    n = x.shape[-2]
    blocks = n // rows
    if blocks < 2:
        return torch.matmul(grad_out.transpose(-1, -2), x)
    lead = x.shape[:-2]
    full = blocks * rows
    go = grad_out[..., :full, :].reshape(*lead, blocks, rows, grad_out.shape[-1])
    xb = x[..., :full, :].reshape(*lead, blocks, rows, x.shape[-1])
    grad_w = torch.matmul(go.transpose(-1, -2), xb).sum(dim=-3)  # (..., w, k)
    if full < n:
        grad_w = grad_w + torch.matmul(grad_out[..., full:, :].transpose(-1, -2), x[..., full:, :])
    return grad_w


class _SplitKLinear(torch.autograd.Function):
    """``x @ weight^T + bias`` with a blocked weight gradient.

    Forward is the ordinary linear map (``F.linear`` for a 2-D weight, so
    values are bitwise those of ``nn.Linear``; a matmul plus bias for a
    weight with leading axes). Backward differs from autograd's only in
    the weight gradient's summation order, see :func:`_blocked_weight_gradient`.
    """

    @staticmethod
    def forward(ctx: object, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:  # type: ignore[override]
        ctx.save_for_backward(x, weight)  # type: ignore[attr-defined]
        ctx.has_bias = bias is not None  # type: ignore[attr-defined]
        if weight.ndim == 2:
            return torch.nn.functional.linear(x, weight, bias)
        out = torch.matmul(x, weight.transpose(-1, -2))
        return out if bias is None else out + bias.unsqueeze(-2)

    @staticmethod
    def backward(ctx: object, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:  # type: ignore[override]
        x, weight = ctx.saved_tensors  # type: ignore[attr-defined]
        needs_x, needs_w, needs_b = ctx.needs_input_grad  # type: ignore[attr-defined]
        grad_x = torch.matmul(grad_out, weight) if needs_x else None
        grad_w = _blocked_weight_gradient(grad_out, x, SPLIT_K_ROWS) if needs_w else None
        grad_b = grad_out.sum(dim=-2) if (needs_b and ctx.has_bias) else None  # type: ignore[attr-defined]
        return grad_x, grad_w, grad_b


def split_k_linear(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """``x @ weight^T + bias`` on ``(..., n, k)`` with the blocked weight gradient
    of :class:`_SplitKLinear` when :data:`SPLIT_K_BACKWARD` is set, the plain
    autograd map otherwise. A weight with leading axes applies per leading
    index (the batched attention's stacked per-head weights)."""
    if SPLIT_K_BACKWARD:
        return _SplitKLinear.apply(x, weight, bias)  # type: ignore[no-any-return]
    if weight.ndim == 2:
        return torch.nn.functional.linear(x, weight, bias)
    out = torch.matmul(x, weight.transpose(-1, -2))
    return out if bias is None else out + bias.unsqueeze(-2)


def apply_radial_trunk(trunk: nn.Sequential, embedding: Tensor) -> Tensor:
    """A radial trunk (``Linear``/``SiLU`` pairs) on ``(..., n_edges, n_basis)``,
    every linear layer through :func:`split_k_linear`."""
    hidden = embedding
    for layer in trunk:
        if isinstance(layer, nn.Linear):
            hidden = split_k_linear(hidden, layer.weight, layer.bias)
        else:
            hidden = layer(hidden)
    return hidden


class RadialReadout:
    """The radial MLP a kernel reads its coefficients from, as the kernels and their consumers evaluate it.

    A mixin for a module with ``radial_basis`` (a fixed embedding of the
    distance), ``radial_trunk`` (``Linear``/``SiLU`` pairs) and the linear
    heads ``real_head`` and ``complex_head`` over the trunk's features
    (either may be ``None``): :class:`SO2SteerableKernel` and
    :class:`~gm_attention.nn.depthwise.SO2DepthwiseKernel`. Every evaluation
    of a kernel starts here, on the edges of a graph or on the slots of a
    stencil, so the modules that assemble a kernel their own way call these
    two methods rather than walking its layers.
    """

    radial_basis: nn.Module
    radial_trunk: nn.Sequential
    real_head: nn.Linear | None
    complex_head: nn.Linear | None

    def radial_features(self, distances: Tensor) -> Tensor:
        """The trunk's features at the given distances, ``(n,) -> (n, T)``:
        the radial basis through the trunk, every linear layer through
        :func:`split_k_linear`."""
        return apply_radial_trunk(self.radial_trunk, self.radial_basis(distances))

    def radial_coefficients(self, hidden: Tensor) -> tuple[Tensor | None, Tensor | None]:
        """The two readouts of the features ``hidden`` ``(n, T)``: the real
        head's ``(n, R)`` and the complex head's ``(n, W)`` coefficients,
        ``None`` for a head the kernel's types do not have. What the columns
        mean is the kernel's layout (:class:`KernelLayout` for the steerable
        kernel)."""
        real = None if self.real_head is None else split_k_linear(hidden, self.real_head.weight, self.real_head.bias)
        complex_ = (
            None if self.complex_head is None else split_k_linear(hidden, self.complex_head.weight, self.complex_head.bias)
        )
        return real, complex_


def _stacked(parameters: Sequence[Tensor | None]) -> Tensor | None:
    """``torch.stack`` over kernels, or ``None`` when the kernels have no such parameter."""
    if parameters[0] is None:
        return None
    return torch.stack([cast(Tensor, p) for p in parameters])


def stacked_radial_features(kernels: Sequence[RadialReadout], distances: Tensor) -> Tensor:
    """:meth:`RadialReadout.radial_features` of several kernels at once, ``(n_kernels, n, T)``.

    The kernels must share the radial basis and the trunk's structure, as
    the heads of one multi-head layer do: the basis is evaluated once and
    each trunk layer runs as one batched product over the kernels' stacked
    weights (:func:`split_k_linear` applies a weight with a leading axis per
    leading index). The same function of the same parameters as one kernel
    after another, to summation order.
    """
    embedding = kernels[0].radial_basis(distances)  # (n, n_basis)
    hidden = embedding.unsqueeze(0).expand(len(kernels), -1, -1)  # (n_kernels, n, n_basis)
    trunks = [[module for module in kernel.radial_trunk if isinstance(module, nn.Linear)] for kernel in kernels]
    for layer_index in range(len(trunks[0])):
        weight = torch.stack([layers[layer_index].weight for layers in trunks])  # (n_kernels, out, in)
        bias = _stacked([layers[layer_index].bias for layers in trunks])
        hidden = torch.nn.functional.silu(split_k_linear(hidden, weight, bias))  # (n_kernels, n, out)
    return hidden


def stacked_radial_coefficients(kernels: Sequence[RadialReadout], hidden: Tensor) -> tuple[Tensor | None, Tensor | None]:
    """:meth:`RadialReadout.radial_coefficients` of several kernels on their
    stacked features ``(n_kernels, n, T)``: the real ``(n_kernels, n, R)``
    and the complex ``(n_kernels, n, W)`` readouts as grouped products over
    the kernels' stacked heads (``None`` for a head the type does not have)."""

    def readout(heads: Sequence[nn.Linear | None]) -> Tensor | None:
        if heads[0] is None:
            return None
        weight = torch.stack([cast(nn.Linear, head).weight for head in heads])  # (n_kernels, width, T)
        bias = _stacked([cast(nn.Linear, head).bias for head in heads])
        return split_k_linear(hidden, weight, bias)  # (n_kernels, n, width)

    return readout([kernel.real_head for kernel in kernels]), readout([kernel.complex_head for kernel in kernels])


def radial_power_table(distances: Tensor, cutoff: float, max_power: int) -> Tensor:
    """``(r / cutoff)^p`` for ``p = 0, ..., max_power``, ``(n,) -> (n, max_power + 1)``.

    The regularity factors of a steerable kernel: the coefficient of a
    harmonic ``e^{ik phi}`` carries ``(r / cutoff)^|k|``. Built by repeated
    multiplication rather than ``pow``, whose backward for ``x ** 0`` is
    ``nan`` at ``r = 0``.
    """
    normalized = distances / cutoff  # (n,)

    table = [torch.ones_like(normalized)]
    for _ in range(max_power):
        table.append(table[-1] * normalized)

    return torch.stack(table, dim=-1)  # (n, max_power + 1)


class _GaussianRadialBasis(nn.Module):
    """Fixed Gaussian radial-basis embedding of ``s = (r/cutoff)^2``.

    Centers are evenly spaced over ``[0, 1]`` in ``s``; the width is the
    center spacing. The parameterization in ``r^2`` rather than ``r`` makes
    the radial functions built on it smooth in Cartesian tangent coordinates
    through the origin (module docstring).
    """

    centers: Tensor

    def __init__(
        self,
        n_basis: int,
        cutoff: float,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if n_basis < 1:
            raise ValueError(f"n_basis must be at least 1, got {n_basis}.")

        if not (math.isfinite(cutoff) and cutoff > 0.0):
            raise ValueError(f"cutoff must be finite and positive, got {cutoff}.")

        self.cutoff = float(cutoff)
        self.n_basis = n_basis
        self.width = 1.0 / max(n_basis - 1, 1)

        centers = torch.linspace(0.0, 1.0, n_basis, dtype=dtype, device=device)
        self.register_buffer("centers", centers)  # (n_basis,)

    def forward(self, r: Tensor) -> Tensor:  # (...,) -> (..., n_basis)
        # phi_k(s) = exp(-(s - mu_k)^2 / (2 sigma^2)), s = (r/cutoff)^2. The
        # product rather than .pow(2) keeps the derivative at r = 0 a finite 0.
        normalized = r / self.cutoff
        s = normalized * normalized
        difference = s.unsqueeze(-1) - self.centers  # (..., n_basis)
        return torch.exp(-0.5 * (difference / self.width) ** 2)
