"""Tests for gm_attention.nn.radial: the radial MLP as the kernels and their consumers evaluate it.

The oracle is PyTorch's own modules. A kernel's radial MLP is a fixed
basis, an ``nn.Sequential`` trunk and two ``nn.Linear`` heads, so calling
those modules directly is the definition: ``radial_features`` and
``radial_coefficients`` are demanded to return exactly that, to the bit, on
the steerable and the depthwise kernel, with ``None`` for a head a type
does not have. The stacked forms are demanded to match one kernel after
another, values in float64 and float32 and gradients with respect to every
kernel's parameters, for trunks with and without hidden layers and biases.
``radial_power_table`` is checked against ``pow`` away from the origin and
for a finite gradient at ``r = 0``, which is why it multiplies instead.
The blocked weight gradient of ``split_k_linear`` has its own file,
``test_split_k.py``.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from gm_attention.nn.depthwise import SO2DepthwiseKernel
from gm_attention.nn.kernels import SO2SteerableKernel
from gm_attention.nn.radial import (
    RadialReadout,
    radial_power_table,
    stacked_radial_coefficients,
    stacked_radial_features,
)
from gm_attention.representations.field_type import SO2FieldType

CUTOFF = 0.8
#: (radial hidden features, bias)
RADIAL = {"one-hidden-layer": ((8,), True), "affine-no-bias": ((), False), "two-hidden-layers": ((6, 5), True)}
#: A kernel of each class per shape of head set: both heads, the real head alone, the complex head alone.
KERNELS = {
    "steerable-both-heads": lambda **k: SO2SteerableKernel(SO2FieldType({0: 2, 1: 2}), SO2FieldType({0: 3, 1: 1}), **k),
    "steerable-real-head-only": lambda **k: SO2SteerableKernel(SO2FieldType({0: 3}), SO2FieldType({0: 2}), **k),
    "steerable-complex-head-only": lambda **k: SO2SteerableKernel(SO2FieldType({1: 2}), SO2FieldType({1: 1, 2: 1}), **k),
    "depthwise-both-heads": lambda **k: SO2DepthwiseKernel(SO2FieldType({0: 2, 1: 2, 2: 1}), **k),
    "depthwise-real-head-only": lambda **k: SO2DepthwiseKernel(SO2FieldType({0: 4}), **k),
    "depthwise-complex-head-only": lambda **k: SO2DepthwiseKernel(SO2FieldType({1: 2, 2: 1}), **k),
}
ATOL = {torch.float64: 1e-12, torch.float32: 2e-5}


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


def _kernel(name: str, radial: str, dtype: torch.dtype, seed: int) -> RadialReadout:
    hidden, bias = RADIAL[radial]
    torch.manual_seed(seed)
    return KERNELS[name](cutoff=CUTOFF, n_radial_basis=5, radial_hidden_features=hidden, bias=bias, dtype=dtype)


def _distances(dtype: torch.dtype, n: int = 23, seed: int = 0) -> Tensor:
    return CUTOFF * torch.rand(n, dtype=dtype, generator=torch.Generator().manual_seed(seed))


# ---- One kernel: the modules applied directly. ----


@pytest.mark.parametrize("name", list(KERNELS))
@pytest.mark.parametrize("radial", list(RADIAL))
def test_the_readout_is_the_kernels_own_modules_applied(name: str, radial: str, dtype: torch.dtype) -> None:
    kernel = _kernel(name, radial, dtype, seed=1)
    distances = _distances(dtype)

    hidden = kernel.radial_features(distances)
    expected_hidden = kernel.radial_trunk(kernel.radial_basis(distances))
    assert torch.equal(hidden, expected_hidden), f"max |diff| {float((hidden - expected_hidden).abs().max()):.3e}"

    real, complex_ = kernel.radial_coefficients(hidden)
    for label, coefficients, head in (("real", real, kernel.real_head), ("complex", complex_, kernel.complex_head)):
        if head is None:
            assert coefficients is None, f"{label}: the type has no such head"
            assert (label == "real") == ("complex-head-only" in name)
            continue
        assert coefficients is not None and coefficients.shape == (distances.shape[0], head.out_features)
        assert torch.equal(coefficients, head(expected_hidden)), f"{label}: max |diff| {float((coefficients - head(expected_hidden)).abs().max()):.3e}"


# ---- Several kernels at once. ----


@pytest.mark.parametrize("name", list(KERNELS))
@pytest.mark.parametrize("radial", list(RADIAL))
@pytest.mark.parametrize("count", [1, 3])
def test_the_stacked_readout_matches_one_kernel_after_another(name: str, radial: str, count: int, dtype: torch.dtype) -> None:
    kernels = [_kernel(name, radial, dtype, seed=10 + index) for index in range(count)]
    distances = _distances(dtype, seed=2)

    hidden = stacked_radial_features(kernels, distances)
    real, complex_ = stacked_radial_coefficients(kernels, hidden)

    assert hidden.shape[:2] == (count, distances.shape[0])
    for index, kernel in enumerate(kernels):
        expected_hidden = kernel.radial_features(distances)
        expected_real, expected_complex = kernel.radial_coefficients(expected_hidden)
        assert torch.allclose(hidden[index], expected_hidden, atol=ATOL[dtype], rtol=0.0), (
            f"kernel {index}: max |diff| {float((hidden[index] - expected_hidden).abs().max()):.3e}"
        )
        for label, stacked, expected in (("real", real, expected_real), ("complex", complex_, expected_complex)):
            assert (stacked is None) == (expected is None), label
            if stacked is not None and expected is not None:
                assert torch.allclose(stacked[index], expected, atol=ATOL[dtype], rtol=0.0), (
                    f"kernel {index}, {label}: max |diff| {float((stacked[index] - expected).abs().max()):.3e}"
                )


@pytest.mark.parametrize("radial", list(RADIAL))
def test_the_stacked_readouts_gradients_match_one_kernel_after_another(radial: str) -> None:
    dtype = torch.float64
    kernels = [_kernel("steerable-both-heads", radial, dtype, seed=20 + index) for index in range(2)]
    distances = _distances(dtype, seed=3)
    parameters = [parameter for kernel in kernels for parameter in kernel.parameters()]  # type: ignore[attr-defined]
    names = [f"kernel {index}: {name}" for index, kernel in enumerate(kernels) for name, _ in kernel.named_parameters()]  # type: ignore[attr-defined]
    generator = torch.Generator().manual_seed(4)
    widths = (kernels[0].real_head.out_features, kernels[0].complex_head.out_features)  # type: ignore[union-attr]
    probes = [torch.randn(2, distances.shape[0], width, dtype=dtype, generator=generator) for width in widths]

    def loss(stacked: bool) -> Tensor:
        if stacked:
            real, complex_ = stacked_radial_coefficients(kernels, stacked_radial_features(kernels, distances))
        else:
            pairs = [kernel.radial_coefficients(kernel.radial_features(distances)) for kernel in kernels]
            real, complex_ = torch.stack([pair[0] for pair in pairs]), torch.stack([pair[1] for pair in pairs])  # type: ignore[misc]
        return (real * probes[0]).sum() + (complex_ * probes[1]).sum()

    for name, a, b in zip(names, torch.autograd.grad(loss(True), parameters), torch.autograd.grad(loss(False), parameters), strict=True):
        assert torch.allclose(a, b, atol=1e-10, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


# ---- The regularity factors. ----


@pytest.mark.parametrize("max_power", [0, 1, 4])
def test_the_power_table_holds_successive_powers_of_the_normalized_radius(max_power: int, dtype: torch.dtype) -> None:
    distances = _distances(dtype, seed=5)
    table = radial_power_table(distances, CUTOFF, max_power)
    assert table.shape == (distances.shape[0], max_power + 1)
    assert torch.equal(table[:, 0], torch.ones_like(distances))
    for power in range(max_power + 1):
        expected = (distances / CUTOFF) ** power
        assert torch.allclose(table[:, power], expected, atol=ATOL[dtype], rtol=0.0), (
            f"power {power}: max |diff| {float((table[:, power] - expected).abs().max()):.3e}"
        )


def test_the_power_table_differentiates_at_the_origin() -> None:
    """``d/dr (r/c)^p`` at ``r = 0`` is ``1/c`` for ``p = 1`` and ``0`` otherwise; ``pow`` gives ``nan`` for ``p = 0``."""
    distances = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    table = radial_power_table(distances, CUTOFF, 3)
    for power in range(4):
        (gradient,) = torch.autograd.grad(table[:, power].sum(), [distances], retain_graph=True)
        expected = torch.full_like(gradient, 1.0 / CUTOFF if power == 1 else 0.0)
        assert torch.equal(gradient, expected), f"power {power}: {gradient.tolist()}"
