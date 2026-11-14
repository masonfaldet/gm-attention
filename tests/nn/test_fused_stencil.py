"""Tests for gm_attention.nn.fused_stencil: the stencil path's attention and convolution as fused ops.

The eager stencil path (``stencil_attention``, ``stencil_mhsa``, ``stencil_convolution`` with the switch off) is the
oracle, itself checked against the graph path in ``test_stencil_attention.py`` and ``test_stencil_convolution.py``.
Every test runs through the CPU driver with both providers (the slot table built inside the Function, the
matrices generated in the kernel) and, when a CUDA device is present, through the CUDA kernels with both as well.
Demanded: the same
values in float64 at ``1e-10`` and float32 at ``2e-4`` over frequency sets that differ per side, one and several
heads, leading batch axes and degenerate grids; the same gradients with respect to the input and every parameter
(float64, ``1e-9``), the value kernels' radial trunk and readouts included; equivariance to longitude shifts exact
to the bit in the forward and in the per-node gradients; the generated matrices and the Function's table equal to the
eager slot table and the table's adjoint equal to its autograd, the CUDA table kernels equal to the tensor ops; the
reverse slot lists and the transposed gather plan consistent with the stencil and the assembly; the switch
dispatching only when on and naming why not, the depthwise mix (its own warp-per-node kernels) against the eager path in
values, gradients and bitwise shift equivariance, its per-channel table by the table kernel against the tensor-op assembly
and its adjoint by the inner-product identity, the packed layout's descriptor, the fused path's glue (the assembled
block-diagonal projection and output GEMMs against the heads' own intertwiners in values and gradients, the assembled
GEMM's reads-table adjoint against autograd, the batched
generation against the per-head one, the cached phases and window weights), the eager
validation still rejecting mismatches, the shared-memory and register bounds admitting the paper's single-level
attention layer on a V100 with two blocks per SM, a capped coefficient-gradient workspace (the target pass in row
groups) agreeing with eager, the backward agreeing with eager both from the forward's saved scores and recomputing
them, and the CUDA translation unit type-checking as C++17 with the CUDA vocabulary stubbed
(``tests/support/cuda_stubs.h``), since nvcc is absent on the CPU hosts and the kernels are otherwise compiled
blind. A build failure of the extension fails the tests wherever the toolchain exists.
"""

from __future__ import annotations

import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest
from typing import cast

import torch
from torch import Tensor

from gm_attention.discretization.stencil import build_tensor_grid_discretization, build_tensor_grid_stencil
from gm_attention.nn import fused_stencil
from gm_attention.nn.attention import SO2MHSA, SO2Attention
from gm_attention.nn.convolution import SO2Convolution
from gm_attention.nn.kernels import SO2SteerableKernel
from gm_attention.nn import stencil_attention as stencil_attention_module
from gm_attention.nn.stencil_attention import (
    attention_phases, attention_tables, cached_attention_phases, flat_channels, linear_assembly, output_heads, project_heads,
    stencil_attention, stencil_mhsa,
)
from gm_attention.nn.stencil_convolution import convolution_tables, convolution_weights, depthwise_head_outputs, stencil_convolution
from gm_attention.nn.stencil_kernel import slot_assembly, steerable_slot_matrices
from gm_attention.nn.stencil_plan import StencilPlan, build_stencil_plan
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType

SHAPE = (10, 20)
CUTOFF = 0.6
TYPE_IN = SO2FieldType({0: 3, 1: 2, 2: 1})
TYPE_ATTN = SO2FieldType({0: 2, 1: 1, 2: 1})
TYPE_OUT = SO2FieldType({0: 2, 1: 2, 2: 1})
#: (field_type_in, field_type_attn, field_type_out): the frequency sets differ per side.
TRIPLES = {
    "all-frequencies": (TYPE_IN, TYPE_ATTN, TYPE_OUT),
    "no-frequency-0-on-attn-and-out": (TYPE_IN, SO2FieldType({1: 1, 2: 1}), SO2FieldType({1: 1, 2: 1})),
    "one-sided-frequencies": (SO2FieldType({0: 2, 1: 1}), SO2FieldType({0: 1, 2: 1}), SO2FieldType({1: 1, 2: 1})),
    "scalar-attention-and-output": (SO2FieldType({0: 3, 1: 1}), SO2FieldType({0: 2}), SO2FieldType({0: 3})),
}
#: (field_type_in, field_type_out) pairs for the general convolution.
PAIRS = {
    "all-frequencies": (TYPE_IN, TYPE_OUT),
    "no-frequency-0-out": (SO2FieldType({0: 2, 1: 1}), SO2FieldType({1: 2, 2: 1})),
    "no-frequency-0-in": (SO2FieldType({1: 1, 2: 1}), SO2FieldType({0: 1, 1: 1})),
    "scalars-only": (SO2FieldType({0: 3}), SO2FieldType({0: 2})),
}
MHSA_TYPE = SO2FieldType({0: 4, 1: 2, 2: 6})  # heterogeneous multiplicities
#: Types the depthwise mix is tested on: with and without scalar copies, scalars alone, an odd scalar count so a
#: pair straddles a multiple of 32 nowhere but the packed layout is exercised off an even offset.
DEPTHWISE_TYPES = {
    "all-frequencies": TYPE_IN,
    "no-frequency-0": SO2FieldType({1: 2, 2: 1}),
    "scalars-only": SO2FieldType({0: 3}),
    "odd-scalars": SO2FieldType({0: 3, 1: 2}),
}
ATOL = {torch.float64: 1e-10, torch.float32: 2e-4}
GRAD_ATOL = 1e-9

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
#: (mode, device, table cap in MiB): the CPU driver and, with a device, the CUDA kernels, each with both providers:
#: the table built in the Function (the default cap) and generation in the kernel (the cap at zero).
SETTINGS = [
    pytest.param(("cpu", "cpu", None), id="cpu-table"),
    pytest.param(("cpu", "cpu", 0), id="cpu-generate"),
    pytest.param(("1", "cuda", None), id="cuda-table", marks=_CUDA),
    pytest.param(("1", "cuda", 0), id="cuda-generate", marks=_CUDA),
]


# --------------------------------------------------------------------------
# Helpers

#: A failed build per device kind, raised again by every later test instead of rebuilding.
_BUILD_FAILURES: dict[bool, BaseException] = {}


def _extension(cuda: bool) -> None:
    """Build the extension on first use. A failed build fails the test where the toolchain exists (a broken kernel is
    red, never a skip) and skips it where there is nothing to build with; either outcome is remembered."""
    if cuda not in _BUILD_FAILURES:
        try:
            fused_stencil.extension(cuda=cuda)
            return
        except Exception as error:  # noqa: BLE001 - the build system raises its own types
            if _toolchain_present(cuda):
                _BUILD_FAILURES[cuda] = error
            else:
                _BUILD_FAILURES[cuda] = pytest.skip.Exception(f"no toolchain for the fused stencil extension here: {error}")
    raise _BUILD_FAILURES[cuda]


def _toolchain_present(cuda: bool) -> bool:
    if cuda:
        from torch.utils.cpp_extension import CUDA_HOME

        return CUDA_HOME is not None
    return shutil.which("ninja") is not None and any(shutil.which(c) is not None for c in ("c++", "g++", "clang++"))


def _geometry(dtype: torch.dtype, device: str = "cpu", shape: tuple[int, int] = SHAPE, cutoff: float = CUTOFF):
    discretization = build_tensor_grid_discretization("legendre-gauss", *shape, coverage_radius=cutoff, dtype=dtype)
    stencil = build_tensor_grid_stencil(discretization, cutoff, n_latitude=shape[0], n_longitude=shape[1])
    return build_stencil_plan(stencil, max_buckets=8).to(device)


def _field(field_type: SO2FieldType, batch_shape: tuple[int, ...], dtype: torch.dtype, seed: int, device: str = "cpu") -> SO2FeatureField:
    generator = torch.Generator().manual_seed(seed)
    flat = torch.randn(*batch_shape, field_type.dimension, dtype=dtype, generator=generator)
    return SO2FeatureField.from_flat(field_type, flat.to(device))


def _attention(dtype: torch.dtype, seed: int, device: str = "cpu", triple: str = "all-frequencies", **kwargs) -> SO2Attention:
    torch.manual_seed(seed)
    type_in, type_attn, type_out = TRIPLES[triple]
    return SO2Attention(type_in, type_attn, type_out, cutoff=CUTOFF, dtype=dtype, **kwargs).to(device)


def _mhsa(dtype: torch.dtype, seed: int, device: str = "cpu", **kwargs) -> SO2MHSA:
    torch.manual_seed(seed)
    return SO2MHSA(MHSA_TYPE, num_heads=2, cutoff=CUTOFF, dtype=dtype, **kwargs).to(device)


def _convolution(dtype: torch.dtype, seed: int, device: str = "cpu", pair: str = "all-frequencies", *, depthwise: bool = False,
                 **kwargs) -> SO2Convolution:
    torch.manual_seed(seed)
    type_in, type_out = PAIRS[pair]
    if depthwise:
        type_out = type_in
    return SO2Convolution(type_in, type_out, cutoff=CUTOFF, depthwise=depthwise, dtype=dtype, **kwargs).to(device)


def _depthwise(dtype: torch.dtype, seed: int, device: str = "cpu", name: str = "all-frequencies", **kwargs) -> SO2Convolution:
    torch.manual_seed(seed)
    field_type = DEPTHWISE_TYPES[name]
    return SO2Convolution(field_type, field_type, cutoff=CUTOFF, depthwise=True, dtype=dtype, **kwargs).to(device)


def _assert_fields_close(a: SO2FeatureField, b: SO2FeatureField, atol: float) -> None:
    assert a.field_type == b.field_type
    assert a.batch_shape == b.batch_shape
    for frequency in a.field_type.frequencies:
        assert torch.allclose(a[frequency], b[frequency], atol=atol, rtol=0.0), (
            f"frequency {frequency}: max |diff| {float((a[frequency] - b[frequency]).abs().max()):.3e}"
        )


def _assert_fields_equal(a: SO2FeatureField, b: SO2FeatureField) -> None:
    for frequency in a.field_type.frequencies:
        assert torch.equal(a[frequency], b[frequency]), f"frequency {frequency} differs"


def _roll_nodes(tensor: Tensor, shift: int, shape: tuple[int, int], node_dim: int) -> Tensor:
    """Roll the longitude of a tensor whose ``node_dim`` axis runs over the grid's nodes."""
    nlat, nlon = shape
    unfolded = tensor.reshape(*tensor.shape[:node_dim], nlat, nlon, *tensor.shape[node_dim + 1:])
    return unfolded.roll(shift, dims=node_dim + 1).reshape(tensor.shape)


def _gradients(path, flat: Tensor, field_type: SO2FieldType, probe: Tensor, parameters) -> list[Tensor]:
    leaf = flat.clone().requires_grad_(True)
    loss = (path(SO2FeatureField.from_flat(field_type, leaf)).to_flat() * probe).sum()
    return list(torch.autograd.grad(loss, [leaf, *parameters]))


def _attention_inputs(module: SO2MHSA, x: SO2FeatureField, plan: StencilPlan):
    """The stacked queries, keys and the flat source of a multi-head layer, as ``stencil_mhsa`` forms them."""
    heads = list(module.heads)
    batch = x.batch_shape[0] if len(x.batch_shape) > 1 else 1
    queries = torch.stack([head.query(x).to_flat() for head in heads], dim=-3).reshape(batch, len(heads), plan.n_nodes, -1)
    keys = torch.stack([head.key(x).to_flat() for head in heads], dim=-3).reshape(batch, len(heads), plan.n_nodes, -1)
    source = x.to_flat().reshape(batch, plan.n_nodes, -1)
    return heads, queries.detach(), keys.detach(), source.detach()


@pytest.fixture(params=[torch.float64, torch.float32])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


@pytest.fixture(params=SETTINGS)
def setting(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """The fused op on with one provider on one device, for one test; the extension built on first use."""
    mode, device, table_mb = request.param
    _extension(device == "cuda")
    monkeypatch.setattr(fused_stencil, "MODE", mode)
    if table_mb is not None:
        monkeypatch.setattr(fused_stencil, "TABLE_MB", table_mb)
    return mode, device


def _eager(monkeypatch: pytest.MonkeyPatch, call):
    """Evaluate ``call`` with the switch off, then restore the test's mode."""
    mode = fused_stencil.MODE
    monkeypatch.setattr(fused_stencil, "MODE", "0")
    try:
        return call()
    finally:
        monkeypatch.setattr(fused_stencil, "MODE", mode)


# --------------------------------------------------------------------------
# The providers and the per-stencil constants


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_generated_matrices_equal_the_eager_slot_table(dtype: torch.dtype, triple: str) -> None:
    _extension(False)
    plan = _geometry(dtype)
    heads = [_attention(dtype, seed=1 + i, triple=triple) for i in range(2)]
    kernels = [head.value for head in heads]
    gen = fused_stencil.generation(kernels, plan.stencil)
    expected = torch.stack([steerable_slot_matrices(kernel, plan.stencil, transpose=True) for kernel in kernels])
    actual = fused_stencil.generated_matrices(gen, expected.shape[-2], expected.shape[-1])
    atol = {torch.float64: 1e-12, torch.float32: 1e-5}[dtype]
    assert torch.allclose(actual, expected, atol=atol, rtol=0.0), f"max |diff| {float((actual - expected).abs().max()):.3e}"


def test_generated_matrices_carry_a_convolutions_slot_weight() -> None:
    _extension(False)
    plan = _geometry(torch.float64)
    conv = _convolution(torch.float64, seed=3, pair="all-frequencies")
    weight, _ = convolution_weights(conv, plan)
    kernel = conv.kernel
    assert isinstance(kernel, SO2SteerableKernel)
    gen = fused_stencil.generation([kernel], plan.stencil, slot_scale=weight)
    expected = steerable_slot_matrices(kernel, plan.stencil, transpose=True, scale=weight)
    actual = fused_stencil.generated_matrices(gen, expected.shape[-2], expected.shape[-1])[0]
    assert torch.allclose(actual, expected, atol=1e-12, rtol=0.0), f"max |diff| {float((actual - expected).abs().max()):.3e}"
    table = fused_stencil.table_from_generation(gen, expected.shape[-2], expected.shape[-1])
    padded = steerable_slot_matrices(kernel, plan.stencil, transpose=True, pad=True, scale=weight)
    assert torch.allclose(table[0], padded, atol=1e-12, rtol=0.0), f"max |diff| {float((table[0] - padded).abs().max()):.3e}"


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_the_functions_table_equals_the_eager_slot_table(dtype: torch.dtype, triple: str) -> None:
    """``table_from_generation`` (what the ops build inside the Function) is ``steerable_slot_matrices`` with the
    phantom row, head by head, from the generation inputs alone."""
    plan = _geometry(dtype)
    kernels = [_attention(dtype, seed=48 + i, triple=triple).value for i in range(2)]
    gen = fused_stencil.generation(kernels, plan.stencil)  # type: ignore[arg-type]
    expected = torch.stack([steerable_slot_matrices(kernel, plan.stencil, transpose=True, pad=True) for kernel in kernels])  # type: ignore[arg-type]
    table = fused_stencil.table_from_generation(gen, expected.shape[-2], expected.shape[-1])
    assert table.shape == expected.shape and table.is_contiguous()
    atol = {torch.float64: 1e-12, torch.float32: 1e-5}[dtype]
    assert torch.allclose(table, expected, atol=atol, rtol=0.0), f"max |diff| {float((table - expected).abs().max()):.3e}"


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_the_tables_adjoint_is_the_autograd_of_the_table(triple: str) -> None:
    """``table_adjoint`` (the transposed assembly through the gather plan, the conjugate factors and the two
    contractions) equals autograd through ``table_from_generation`` for the trunk output and the readout, float64."""
    plan = _geometry(torch.float64)
    kernels = [_attention(torch.float64, seed=50 + i, triple=triple).value for i in range(2)]
    gen = fused_stencil.generation(kernels, plan.stencil)  # type: ignore[arg-type]
    hidden = gen.hidden.detach().clone().requires_grad_(True)
    readout = gen.readout.detach().clone().requires_grad_(True)
    tracked = gen._replace(hidden=hidden, readout=readout)
    d_in, d_out = kernels[0].field_type_in.dimension, kernels[0].field_type_out.dimension
    table = fused_stencil.table_from_generation(tracked, d_in, d_out)
    probe = torch.randn(table.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(52))
    expected_hidden, expected_readout = torch.autograd.grad((table * probe).sum(), [hidden, readout])
    dhidden, dreadout = fused_stencil.table_adjoint(probe, gen)
    assert torch.allclose(dhidden, expected_hidden, atol=1e-12, rtol=0.0), f"d hidden: max |diff| {float((dhidden - expected_hidden).abs().max()):.3e}"
    assert torch.allclose(dreadout, expected_readout, atol=1e-12, rtol=0.0), f"d readout: max |diff| {float((dreadout - expected_readout).abs().max()):.3e}"


@_CUDA
@pytest.mark.parametrize("triple", ["all-frequencies", "scalar-attention-and-output"])
def test_the_table_kernels_match_the_tensor_ops(dtype: torch.dtype, triple: str) -> None:
    """On CUDA the table and its coefficient gradient come from one small kernel per slot; they must equal the tensor-op
    assembly (``table_with_ops``, ``coefficient_gradient_with_ops``) that the CPU path runs and the eager table pins."""
    _extension(True)
    plan = _geometry(dtype, "cuda")
    kernels = [_attention(dtype, seed=56 + i, device="cuda", triple=triple).value for i in range(2)]
    gen = fused_stencil.generation(kernels, plan.stencil)  # type: ignore[arg-type]
    d_in, d_out = kernels[0].field_type_in.dimension, kernels[0].field_type_out.dimension
    coef = fused_stencil.coefficients(gen)
    expected = fused_stencil.table_with_ops(gen, coef, d_in, d_out)
    table = fused_stencil.table_from_generation(gen, d_in, d_out)
    atol = {torch.float64: 1e-12, torch.float32: 1e-5}[dtype]
    assert torch.allclose(table, expected, atol=atol, rtol=0.0), f"table: max |diff| {float((table - expected).abs().max()):.3e}"
    dtable = torch.randn(table.shape, dtype=dtype, generator=torch.Generator().manual_seed(58)).to("cuda")
    ext = fused_stencil.extension(cuda=True)
    dcoef = ext.adjoint_table(dtable, gen.factors, gen.column_block, gen.first, gen.second, gen.signs, gen.reads_entry,
                              gen.reads_sign, gen.slot_scale, int(gen.readout.shape[-1]))
    expected_dcoef = fused_stencil.coefficient_gradient_with_ops(dtable, gen)
    assert torch.allclose(dcoef, expected_dcoef, atol=atol, rtol=0.0), f"dcoef: max |diff| {float((dcoef - expected_dcoef).abs().max()):.3e}"


def test_builds_table_follows_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fused_stencil, "TABLE_MB", 1)
    assert fused_stencil.builds_table(1, 100, 8, 8, torch.float64)  # 2 * 101 * 64 * 8 B = 103 KB
    assert not fused_stencil.builds_table(2, 15156, 80, 40, torch.float32)  # the paper layer: 776 MB
    monkeypatch.setattr(fused_stencil, "TABLE_MB", 1024)
    assert fused_stencil.builds_table(2, 15156, 80, 40, torch.float32)
    monkeypatch.setattr(fused_stencil, "TABLE_MB", 0)
    assert not fused_stencil.builds_table(1, 1, 1, 1, torch.float32)


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_the_transposed_gather_plan_reads_every_entry_back(triple: str) -> None:
    kernel = _attention(torch.float64, seed=4, triple=triple).value
    assert isinstance(kernel, SO2SteerableKernel)
    assembly = slot_assembly(kernel, transpose=True)
    reads_entry, reads_sign = fused_stencil._reads(assembly, torch.device("cpu"), torch.float64)
    columns = assembly.pool_width - 1
    assert reads_entry.shape == (columns, fused_stencil.READS) and reads_sign.shape == reads_entry.shape
    seen = [[] for _ in range(columns)]
    for e in range(assembly.first.shape[0]):
        f, s = int(assembly.first[e]), int(assembly.second[e])
        if f < columns:
            seen[f].append((e, float(assembly.signs[f])))
        if s < columns:
            seen[s].append((e, 1.0))
    for c in range(columns):
        got = sorted((int(reads_entry[c, u]), float(reads_sign[c, u])) for u in range(fused_stencil.READS) if int(reads_entry[c, u]) >= 0)
        assert got == sorted(seen[c]), f"column {c}: {got} != {sorted(seen[c])}"


def test_the_reverse_lists_sort_every_slot_once_by_source_row() -> None:
    plan = _geometry(torch.float64)
    stencil = plan.stencil
    rev = fused_stencil.reverse(stencil)
    assert torch.equal(rev.target_row, torch.repeat_interleave(torch.arange(stencil.n_latitude), stencil.degrees()))
    assert torch.equal(torch.sort(rev.reverse_slots).values, torch.arange(stencil.n_slots))
    rows = stencil.source_row[rev.reverse_slots]
    assert torch.equal(rows, torch.sort(rows).values)
    for rho in range(stencil.n_latitude):
        chunk = rev.reverse_slots[int(rev.reverse_ptr[rho]) : int(rev.reverse_ptr[rho + 1])]
        assert torch.equal(stencil.source_row[chunk], torch.full_like(chunk, rho))
        assert torch.equal(chunk, torch.sort(chunk).values)  # stable: by slot within a source row
    assert fused_stencil.reverse(stencil) is rev  # cached per stencil


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_the_descriptor_follows_the_attention_type(triple: str) -> None:
    _, type_attn, _ = TRIPLES[triple]
    desc = fused_stencil.descriptor(type_attn)
    slices = type_attn.slices()
    assert desc.dtype == torch.int64 and desc.shape == (len(type_attn.frequencies), 4)
    phase = 0
    for row, frequency in zip(desc.tolist(), type_attn.frequencies, strict=True):
        assert row[0] == frequency and row[1] == slices[frequency].start and row[2] == slices[frequency].stop - slices[frequency].start
        assert row[3] == (-1 if frequency == 0 else phase)
        phase += frequency != 0


# --------------------------------------------------------------------------
# Attention: values


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_attention_matches_the_eager_path(dtype: torch.dtype, triple: str, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(dtype, device)
    module = _attention(dtype, seed=5, device=device, triple=triple, self_interaction="linear")
    x = _field(TRIPLES[triple][0], (plan.n_nodes,), dtype, seed=6, device=device)
    expected = _eager(monkeypatch, lambda: stencil_attention(module, x, plan))
    _assert_fields_close(stencil_attention(module, x, plan), expected, ATOL[dtype])


@pytest.mark.parametrize("batched", [False, True])
def test_mhsa_matches_the_eager_path(dtype: torch.dtype, batched: bool, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(dtype, device)
    module = _mhsa(dtype, seed=7, device=device, batched=batched)
    x = _field(MHSA_TYPE, (plan.n_nodes,), dtype, seed=8, device=device)
    expected = _eager(monkeypatch, lambda: stencil_mhsa(module, x, plan))
    _assert_fields_close(stencil_mhsa(module, x, plan), expected, ATOL[dtype])


def test_mhsa_with_leading_batch_axes_matches_the_eager_path(dtype: torch.dtype, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(dtype, device)
    module = _mhsa(dtype, seed=9, device=device)
    x = _field(MHSA_TYPE, (3, plan.n_nodes), dtype, seed=10, device=device)
    expected = _eager(monkeypatch, lambda: stencil_mhsa(module, x, plan))
    actual = stencil_mhsa(module, x, plan)
    assert actual.batch_shape == (3, plan.n_nodes)
    _assert_fields_close(actual, expected, ATOL[dtype])


@pytest.mark.parametrize("shape", [(7, 13), (1, 8), (4, 2), (2, 1)])
def test_attention_matches_the_eager_path_on_odd_and_degenerate_shapes(shape: tuple[int, int], setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(torch.float64, device, shape=shape)
    module = _attention(torch.float64, seed=11, device=device)
    x = _field(TYPE_IN, (plan.n_nodes,), torch.float64, seed=12, device=device)
    expected = _eager(monkeypatch, lambda: stencil_attention(module, x, plan))
    _assert_fields_close(stencil_attention(module, x, plan), expected, ATOL[torch.float64])


def test_the_two_providers_agree(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    """The slot table built inside the Function (the default cap) and the matrices generated in the kernel (the cap
    at zero) give the same output."""
    _extension(False)
    plan = _geometry(dtype)
    module = _mhsa(dtype, seed=13)
    x = _field(MHSA_TYPE, (plan.n_nodes,), dtype, seed=14)
    monkeypatch.setattr(fused_stencil, "MODE", "cpu")
    with_table = stencil_mhsa(module, x, plan)
    monkeypatch.setattr(fused_stencil, "TABLE_MB", 0)
    _assert_fields_close(stencil_mhsa(module, x, plan), with_table, ATOL[dtype])


# --------------------------------------------------------------------------
# Attention: gradients


@pytest.mark.parametrize("triple", list(TRIPLES))
def test_attention_gradients_match_the_eager_path(triple: str, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _attention(torch.float64, seed=15, device=device, triple=triple, window="quartic", self_interaction="linear")
    type_in, _, type_out = TRIPLES[triple]
    flat = _field(type_in, (plan.n_nodes,), torch.float64, seed=16, device=device).to_flat()
    probe = torch.randn(plan.n_nodes, type_out.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(17)).to(device)
    parameters = list(module.parameters())
    expected = _eager(monkeypatch, lambda: _gradients(lambda x: stencil_attention(module, x, plan), flat, type_in, probe, parameters))
    actual = _gradients(lambda x: stencil_attention(module, x, plan), flat, type_in, probe, parameters)
    for name, a, b in zip(["input", *(n for n, _ in module.named_parameters())], actual, expected, strict=True):
        assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_mhsa_gradients_match_the_eager_path(setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _mhsa(torch.float64, seed=18, device=device)
    flat = _field(MHSA_TYPE, (2, plan.n_nodes), torch.float64, seed=19, device=device).to_flat()
    probe = torch.randn(2, plan.n_nodes, MHSA_TYPE.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(20)).to(device)
    parameters = list(module.parameters())
    expected = _eager(monkeypatch, lambda: _gradients(lambda x: stencil_mhsa(module, x, plan), flat, MHSA_TYPE, probe, parameters))
    actual = _gradients(lambda x: stencil_mhsa(module, x, plan), flat, MHSA_TYPE, probe, parameters)
    for name, a, b in zip(["input", *(n for n, _ in module.named_parameters())], actual, expected, strict=True):
        assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


# --------------------------------------------------------------------------
# Attention: equivariance to the bit


def test_the_fused_forward_and_per_node_gradients_are_exactly_equivariant_to_longitude_shifts(setting: tuple[str, str]) -> None:
    """A longitude shift permutes which addresses every longitude reads and nothing else about its arithmetic, so
    the output and the gradients of the queries, keys and source agree to the bit; the matrices' gradient sums
    over longitudes in a permuted order and is only close."""
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _mhsa(torch.float64, seed=21, device=device)
    x = _field(MHSA_TYPE, (plan.n_nodes,), torch.float64, seed=22, device=device)
    heads, queries, keys, source = _attention_inputs(module, x, plan)
    phases = attention_phases(heads[0], plan)
    scale = heads[0]._score_scale
    probe = torch.randn(1, len(heads), plan.n_nodes, heads[0].value.field_type_out.dimension, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(23)).to(device)
    shift = 7

    def run(q: Tensor, k: Tensor, s: Tensor, p: Tensor) -> tuple[Tensor, ...]:
        q, k, s = (t.clone().requires_grad_(True) for t in (q, k, s))
        out = fused_stencil.attend(heads, plan, q, k, s, phases, module.field_type_attn, scale)
        return (out.detach(), *torch.autograd.grad((out * p).sum(), [q, k, s]))

    plain = run(queries, keys, source, probe)
    rolled = run(_roll_nodes(queries, shift, SHAPE, 2), _roll_nodes(keys, shift, SHAPE, 2), _roll_nodes(source, shift, SHAPE, 1),
                 _roll_nodes(probe, shift, SHAPE, 2))
    for name, a, b, node_dim in zip(["out", "dq", "dk", "dx"], rolled, plain, [2, 2, 2, 1], strict=True):
        assert torch.equal(a, _roll_nodes(b, shift, SHAPE, node_dim)), f"{name} is not shift-equivariant to the bit"


# --------------------------------------------------------------------------
# Convolution


@pytest.mark.parametrize("pair", list(PAIRS))
@pytest.mark.parametrize("normalize", [False, True])
def test_convolution_matches_the_eager_path(dtype: torch.dtype, pair: str, normalize: bool, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(dtype, device)
    module = _convolution(dtype, seed=24, device=device, pair=pair, normalize=normalize, self_interaction="linear")
    x = _field(PAIRS[pair][0], (2, plan.n_nodes), dtype, seed=25, device=device)
    expected = _eager(monkeypatch, lambda: stencil_convolution(module, x, plan))
    _assert_fields_close(stencil_convolution(module, x, plan), expected, ATOL[dtype])


@pytest.mark.parametrize("pair", list(PAIRS))
def test_convolution_gradients_match_the_eager_path(pair: str, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _convolution(torch.float64, seed=26, device=device, pair=pair, normalize=True, window="quartic")
    type_in, type_out = PAIRS[pair]
    flat = _field(type_in, (plan.n_nodes,), torch.float64, seed=27, device=device).to_flat()
    probe = torch.randn(plan.n_nodes, type_out.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(28)).to(device)
    parameters = list(module.parameters())
    expected = _eager(monkeypatch, lambda: _gradients(lambda x: stencil_convolution(module, x, plan), flat, type_in, probe, parameters))
    actual = _gradients(lambda x: stencil_convolution(module, x, plan), flat, type_in, probe, parameters)
    for name, a, b in zip(["input", *(n for n, _ in module.named_parameters())], actual, expected, strict=True):
        assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


# --------------------------------------------------------------------------
# The fused path's glue: assembled projections, batched generation, cached geometry


def test_the_assembled_projection_equals_the_heads_own(dtype: torch.dtype) -> None:
    """One GEMM against the block-diagonal matrix of every head's query and key intertwiner gives the stacked
    per-head projections ``stencil_mhsa`` forms on the eager path, for a multi-head layer and a single one."""
    plan = _geometry(dtype, "cpu")
    for seed, module in ((71, _mhsa(dtype, seed=71)), (72, _attention(dtype, seed=72))):
        heads = [cast(SO2Attention, head) for head in module.heads] if isinstance(module, SO2MHSA) else [module]
        field_type = heads[0].field_type_in
        x = _field(field_type, (2, plan.n_nodes), dtype, seed=seed + 100)
        source = x.to_flat().reshape(2 * plan.n_nodes, -1)
        queries, keys = project_heads(heads, source, 2, plan.n_nodes)
        expected_q = torch.stack([head.query(x).to_flat() for head in heads], dim=-3)
        expected_k = torch.stack([head.key(x).to_flat() for head in heads], dim=-3)
        assert queries.shape == expected_q.shape == (2, len(heads), plan.n_nodes, heads[0].field_type_attn.dimension)
        assert queries.is_contiguous() and keys.is_contiguous()
        assert torch.allclose(queries, expected_q, atol=ATOL[dtype], rtol=0.0), f"queries: max |diff| {float((queries - expected_q).abs().max()):.3e}"
        assert torch.allclose(keys, expected_k, atol=ATOL[dtype], rtol=0.0), f"keys: max |diff| {float((keys - expected_k).abs().max()):.3e}"


def test_the_assembled_projection_gradients_equal_the_heads_own() -> None:
    """The assembled GEMM's gradients with respect to the input and every intertwiner parameter match autograd
    through the per-head projections (float64, 1e-9)."""
    plan = _geometry(torch.float64, "cpu")
    module = _mhsa(torch.float64, seed=73)
    heads = [cast(SO2Attention, head) for head in module.heads]
    parameters = [p for head in heads for linear in (head.query, head.key) for p in linear.parameters()]
    x = _field(MHSA_TYPE, (plan.n_nodes,), torch.float64, seed=74)
    probe = torch.randn(2, len(heads), plan.n_nodes, module.field_type_attn.dimension, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(75))

    def assembled(flat: Tensor) -> Tensor:
        q, k = project_heads(heads, flat, 1, plan.n_nodes)
        return torch.stack([q[0], k[0]])

    def per_head(flat: Tensor) -> Tensor:
        field = SO2FeatureField.from_flat(MHSA_TYPE, flat)
        return torch.stack([torch.stack([head.query(field).to_flat() for head in heads]), torch.stack([head.key(field).to_flat() for head in heads])])

    results = []
    for path in (assembled, per_head):
        leaf = x.to_flat().clone().requires_grad_(True)
        results.append(torch.autograd.grad((path(leaf) * probe).sum(), [leaf, *parameters]))
    for label, a, b in zip(["input", *range(len(parameters))], *results, strict=True):
        assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"{label}: max |diff| {float((a - b).abs().max()):.3e}"


def test_the_assembled_output_projection_equals_the_module(dtype: torch.dtype) -> None:
    """The output intertwiner on the heads' attended values through the assembled GEMM equals the module's own on the
    head-major concatenation ``stencil_mhsa`` builds on the eager path."""
    plan = _geometry(dtype, "cpu")
    module = _mhsa(dtype, seed=76)
    n_heads, field_type_attn = len(module.heads), module.field_type_attn
    attended = torch.randn(2, n_heads, plan.n_nodes, field_type_attn.dimension, dtype=dtype, generator=torch.Generator().manual_seed(77))
    actual = output_heads(module, attended, (2, plan.n_nodes))
    slices = field_type_attn.slices()
    coefficients: dict[int, Tensor] = {}
    for frequency, multiplicity in field_type_attn.items():
        piece = attended[..., slices[frequency]]
        if frequency == 0:
            coefficients[0] = piece.permute(0, 2, 1, 3).reshape(2, plan.n_nodes, n_heads * multiplicity)
        else:
            coefficients[frequency] = piece.reshape(2, n_heads, plan.n_nodes, multiplicity, 2).permute(0, 2, 1, 3, 4).reshape(2, plan.n_nodes, n_heads * multiplicity, 2)
    expected = module.output_projection(SO2FeatureField(module.field_type_in, coefficients))
    _assert_fields_close(actual, expected, ATOL[dtype])


def test_the_linear_assembly_describes_the_complex_blocks_and_is_cached() -> None:
    """For one complex ``(1, 1)`` block ``M + i N`` the assembled real matrix is ``[[M, N], [-N, M]]`` (rows the input's
    (re, im), columns the output's), a scalar block is the weight itself with its bias, and a frequency the input
    lacks gives a zero column; the assembly is built once per set of linears."""
    from gm_attention.nn.linear import SO2Linear
    torch.manual_seed(78)
    linear = SO2Linear(SO2FieldType({0: 1, 1: 1}), SO2FieldType({0: 1, 1: 1, 2: 1}), dtype=torch.float64)
    rows = flat_channels(linear.field_type_in)
    assert rows == [(0, 0, 0), (1, 0, 0), (1, 0, 1)]
    assembly = linear_assembly([linear], rows, ("input", linear.field_type_in), torch.device("cpu"), torch.float64)
    x = torch.randn(4, 3, dtype=torch.float64)
    out = stencil_attention_module.assembled_linear([linear], x, assembly)
    expected = linear(SO2FeatureField.from_flat(linear.field_type_in, x)).to_flat()
    assert torch.allclose(out, expected, atol=1e-12, rtol=0.0)
    parameters = stencil_attention_module._parameters([linear], x)
    weight = parameters[assembly.index] * assembly.sign
    m, n = linear.weight["1"][0, 0, 0], linear.weight["1"][0, 0, 1]
    assert torch.equal(weight[1:, 1:3], torch.stack([torch.stack([m, n]), torch.stack([-n, m])]))
    assert torch.equal(weight[0, 0], linear.weight["0"][0, 0]) and torch.equal(parameters[assembly.bias_index][0], linear.bias[0])
    assert bool((weight[:, 3:] == 0).all()) and bool((parameters[assembly.bias_index][1:] == 0).all())
    assert linear_assembly([linear], rows, ("input", linear.field_type_in), torch.device("cpu"), torch.float64) is assembly
    # The reads table is the transpose: M (parameter 1) is read at the two diagonal entries with +, N (parameter 2)
    # at the two off-diagonal ones with opposite signs, the scalar weight and the bias once, the trailing zero never.
    rows_n, cols_n = assembly.index.shape
    assert assembly.reads_entry.shape == (parameters.numel(), stencil_attention_module.LINEAR_READS)
    reads = {p: sorted((int(e), float(sg)) for e, sg in zip(assembly.reads_entry[p], assembly.reads_sign[p], strict=True) if sg != 0)
             for p in range(parameters.numel())}
    assert reads[0] == [(0 * cols_n + 0, 1.0)]  # the scalar weight: row 0 (x_re of f=0), column 0
    assert reads[1] == sorted([(1 * cols_n + 1, 1.0), (2 * cols_n + 2, 1.0)])  # M: (re->re), (im->im)
    assert reads[2] == sorted([(1 * cols_n + 2, 1.0), (2 * cols_n + 1, -1.0)])  # N: +(re->im), -(im->re)
    assert reads[3] == [(rows_n * cols_n + 0, 1.0)]  # the bias of column 0
    assert reads[4] == []  # the trailing zero


def test_the_assembled_linear_backward_equals_autograd_through_the_tensor_ops(dtype: torch.dtype) -> None:
    """The Function's gradients with respect to the parameter vector and the input equal autograd's through the
    plain expression ``addmm(params[bias_index], x, params[index] * sign)``: the reads-table adjoint is the
    sort-based scatter's transpose, entry for entry."""
    from gm_attention.nn.linear import SO2Linear
    torch.manual_seed(84)
    linears = [SO2Linear(SO2FieldType({0: 3, 1: 2, 2: 1}), SO2FieldType({0: 2, 1: 2}), dtype=dtype) for _ in range(3)]
    rows = flat_channels(linears[0].field_type_in)
    assembly = linear_assembly(linears, rows, ("input", linears[0].field_type_in), torch.device("cpu"), dtype)
    x = torch.randn(17, len(rows), dtype=dtype, generator=torch.Generator().manual_seed(85))
    params = stencil_attention_module._parameters(linears, x).detach()
    probe = torch.randn(17, assembly.index.shape[1], dtype=dtype, generator=torch.Generator().manual_seed(86))

    def through_function(p: Tensor, inp: Tensor) -> Tensor:
        return stencil_attention_module.AssembledLinear.apply(p, inp, assembly.index, assembly.sign, assembly.bias_index,
                                                              assembly.reads_entry, assembly.reads_sign)

    def through_autograd(p: Tensor, inp: Tensor) -> Tensor:
        return torch.addmm(p[assembly.bias_index], inp, p[assembly.index] * assembly.sign)

    results = []
    for path in (through_function, through_autograd):
        p_leaf, x_leaf = params.clone().requires_grad_(True), x.clone().requires_grad_(True)
        out = path(p_leaf, x_leaf)
        results.append((out.detach(), *torch.autograd.grad((out * probe).sum(), [p_leaf, x_leaf])))
    tolerance = 1e-12 if dtype == torch.float64 else 1e-5
    for label, a, b in zip(["out", "params", "x"], *results, strict=True):
        if label == "params":  # the trailing zero is no parameter: autograd sends the bias-less columns' bias gradient there, the Function nothing
            assert float(a[-1]) == 0.0
            a, b = a[:-1], b[:-1]
        assert torch.allclose(a, b, atol=tolerance, rtol=0.0), f"{label}: max |diff| {float((a - b).abs().max()):.3e}"
    # The input's gradient is skipped when it is not asked for.
    p_leaf = params.clone().requires_grad_(True)
    (grad_p,) = torch.autograd.grad((through_function(p_leaf, x) * probe).sum(), [p_leaf])
    assert torch.allclose(grad_p, results[0][1], atol=tolerance, rtol=0.0)


def test_the_batched_generation_equals_the_per_head_one(dtype: torch.dtype) -> None:
    """``generation`` over a multi-head layer's value kernels gives every head's trunk output and readout as the
    per-head computation does: the readouts to the bit (copies), the trunk to rounding (one batched product)."""
    plan = _geometry(dtype, "cpu")
    module = _mhsa(dtype, seed=79)
    kernels = [cast(SO2SteerableKernel, cast(SO2Attention, head).value) for head in module.heads]
    gen = fused_stencil.generation(kernels, plan.stencil)
    distances = plan.stencil.geometry.distances
    hidden = torch.stack([fused_stencil.apply_radial_trunk(k.radial_trunk, k.radial_basis(distances)) for k in kernels])
    readout = torch.stack([fused_stencil._readout(k) for k in kernels])
    assert gen.hidden.shape == hidden.shape and gen.readout.shape == readout.shape
    assert torch.allclose(gen.hidden, hidden, atol=ATOL[dtype] * 1e-2, rtol=0.0), f"hidden: max |diff| {float((gen.hidden - hidden).abs().max()):.3e}"
    assert torch.equal(gen.readout, readout)
    assert fused_stencil._same_trunk(kernels)
    kernels[1].radial_trunk[0].weight = torch.nn.Parameter(torch.zeros(3, kernels[1].radial_trunk[0].weight.shape[1], dtype=dtype))
    assert not fused_stencil._same_trunk(kernels)


def test_the_phases_and_the_window_weights_are_cached_per_plan() -> None:
    """The geometry-only phases and window weights are built once per plan and layer settings; another window gets
    its own, and the cutoff mismatch of ``convolution_weights`` still raises through the cache."""
    from gm_attention.nn import stencil_convolution as stencil_convolution_module
    plan = _geometry(torch.float64, "cpu")
    module = _mhsa(torch.float64, seed=80)
    head = cast(SO2Attention, module.heads[0])
    phases = cached_attention_phases(head, plan)
    assert cached_attention_phases(head, plan) is phases
    assert torch.equal(phases.bias, attention_phases(head, plan).bias)
    other = _attention(torch.float64, seed=81, window="quartic")
    assert cached_attention_phases(other, plan) is not phases
    convolution = _convolution(torch.float64, seed=82, normalize=True)
    weights = stencil_convolution_module._fused_convolution_weights(convolution, plan)
    assert stencil_convolution_module._fused_convolution_weights(convolution, plan) is weights
    assert torch.equal(weights[0], convolution_weights(convolution, plan)[0])
    with pytest.raises(ValueError, match="built at cutoff"):
        stencil_convolution_module._fused_convolution_weights(convolution, _geometry(torch.float64, "cpu", cutoff=CUTOFF * 0.5))


# --------------------------------------------------------------------------
# The depthwise mix


@pytest.mark.parametrize("name", list(DEPTHWISE_TYPES))
@pytest.mark.parametrize("normalize", [False, True])
def test_depthwise_convolution_matches_the_eager_path(dtype: torch.dtype, name: str, normalize: bool, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(dtype, device)
    module = _depthwise(dtype, seed=29, device=device, name=name, normalize=normalize, self_interaction="linear", window="quartic")
    x = _field(DEPTHWISE_TYPES[name], (2, plan.n_nodes), dtype, seed=30, device=device)
    expected = _eager(monkeypatch, lambda: stencil_convolution(module, x, plan))
    _assert_fields_close(stencil_convolution(module, x, plan), expected, ATOL[dtype])


@pytest.mark.parametrize("name", list(DEPTHWISE_TYPES))
def test_depthwise_convolution_gradients_match_the_eager_path(name: str, setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _depthwise(torch.float64, seed=59, device=device, name=name, normalize=True)
    field_type = DEPTHWISE_TYPES[name]
    flat = _field(field_type, (plan.n_nodes,), torch.float64, seed=60, device=device).to_flat()
    probe = torch.randn(plan.n_nodes, field_type.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(61)).to(device)
    parameters = list(module.parameters())
    expected = _eager(monkeypatch, lambda: _gradients(lambda f: stencil_convolution(module, f, plan), flat, field_type, probe, parameters))
    actual = _gradients(lambda f: stencil_convolution(module, f, plan), flat, field_type, probe, parameters)
    for label, a, b in zip(["input", *(n for n, _ in module.named_parameters())], actual, expected, strict=True):
        assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"{label}: max |diff| {float((a - b).abs().max()):.3e}"


def test_the_depthwise_table_follows_the_packed_layout() -> None:
    """The per-channel table holds a scalar copy's coefficient on itself and 0 on its partner, and a pair copy's real
    2 x 2 as the real channel's (D00, D01) and the imaginary channel's (D11, D10), each on itself first; the partners
    are the pair's other half (itself for a scalar)."""
    rows, n_scalar, n_pairs = 5, 3, 2
    generator = torch.Generator().manual_seed(62)
    scalar = torch.randn(rows, n_scalar, dtype=torch.float64, generator=generator)
    pairs = torch.randn(rows, n_pairs, 2, 2, dtype=torch.float64, generator=generator)
    table = fused_stencil.depthwise_table(scalar, pairs)
    assert table.shape == (rows, n_scalar + 2 * n_pairs, 2)
    assert torch.equal(table[:, :n_scalar, 0], scalar) and bool((table[:, :n_scalar, 1] == 0).all())
    for j in range(n_pairs):
        re, im = n_scalar + 2 * j, n_scalar + 2 * j + 1
        assert torch.equal(table[:, re], torch.stack([pairs[:, j, 0, 0], pairs[:, j, 0, 1]], -1))
        assert torch.equal(table[:, im], torch.stack([pairs[:, j, 1, 1], pairs[:, j, 1, 0]], -1))
    partners = fused_stencil.depthwise_partners(DEPTHWISE_TYPES["odd-scalars"])  # {0: 3, 1: 2}: three scalars, two pairs
    assert partners.tolist() == [0, 1, 2, 4, 3, 6, 5]
    assert fused_stencil.depthwise_partners(DEPTHWISE_TYPES["scalars-only"]).tolist() == [0, 1, 2]


def _depthwise_table_inputs(module: SO2Convolution, plan: StencilPlan) -> tuple[Tensor | None, Tensor | None, Tensor, fused_stencil.DepthwiseGeometry]:
    """The table kernel's inputs for a depthwise layer: the heads' outputs, the slot weights and the cached geometry."""
    kernel = module.kernel
    real, complex_ = depthwise_head_outputs(kernel, plan.stencil)  # type: ignore[arg-type]
    weight, _ = convolution_weights(module, plan)
    return real, complex_, weight, fused_stencil.depthwise_geometry(kernel.field_type, kernel.cutoff, plan.stencil)


@pytest.mark.parametrize("name", list(DEPTHWISE_TYPES))
def test_the_depthwise_table_kernel_matches_the_tensor_ops(dtype: torch.dtype, name: str, setting: tuple[str, str]) -> None:
    """The table built by the kernel from the heads' outputs equals the one assembled by tensor ops from the eager
    ``convolution_tables`` (``depthwise_kernel_matrices`` with the window and quadrature weights folded in)."""
    _, device = setting
    plan = _geometry(dtype, device)
    module = _depthwise(dtype, seed=67, device=device, name=name, normalize=True, window="quartic")
    real, complex_, weight, geometry = _depthwise_table_inputs(module, plan)
    dimension = DEPTHWISE_TYPES[name].dimension
    actual = fused_stencil.depthwise_table_from_heads(real, complex_, weight, geometry, dimension)
    tables = convolution_tables(module, plan)
    expected = fused_stencil.depthwise_table(tables.depthwise_scalar, tables.depthwise_pairs)
    assert actual.shape == expected.shape == (plan.n_slots + 1, dimension, 2)
    assert torch.allclose(actual, expected, atol=ATOL[dtype], rtol=0.0), f"max |diff| {float((actual - expected).abs().max()):.3e}"
    assert bool((actual[-1] == 0).all())


@pytest.mark.parametrize("name", list(DEPTHWISE_TYPES))
def test_the_depthwise_table_adjoint_is_the_transpose_of_the_table_kernel(name: str, setting: tuple[str, str]) -> None:
    """The table is linear in the heads' outputs, so its adjoint satisfies <W(real, complex), G> = <real, dreal> +
    <complex, dcomplex> for any G; this checks the adjoint kernel against the forward kernel without autograd, and
    that the gradients reach the heads through the Function."""
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _depthwise(torch.float64, seed=68, device=device, name=name, normalize=False)
    real, complex_, weight, geometry = _depthwise_table_inputs(module, plan)
    leaves = [t.detach().clone().requires_grad_(True) for t in (real, complex_) if t is not None]
    inputs = iter(leaves)
    real_leaf = None if real is None else next(inputs)
    complex_leaf = None if complex_ is None else next(inputs)
    dimension = DEPTHWISE_TYPES[name].dimension
    table = fused_stencil.depthwise_table_from_heads(real_leaf, complex_leaf, weight, geometry, dimension)
    probe = torch.randn(table.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(69)).to(device)
    grads = torch.autograd.grad((table * probe).sum(), leaves)
    left = float((table.detach() * probe).sum())
    right = sum(float((leaf.detach() * grad).sum()) for leaf, grad in zip(leaves, grads, strict=True))
    assert abs(left - right) <= 1e-9 * max(1.0, abs(left)), f"<W, G> = {left:.12g} but <x, W^T G> = {right:.12g}"


def test_the_depthwise_geometry_describes_the_packed_layout_and_is_cached() -> None:
    """{0: 3, 1: 2}: three scalar channels read columns 0..2 of the real head; the two pairs' channels read A at
    columns (0, 1) and (2, 3) and B at (4, 5) and (6, 7) of the complex head, frequency index 0."""
    plan = _geometry(torch.float64, "cpu")
    field_type = DEPTHWISE_TYPES["odd-scalars"]
    geometry = fused_stencil.depthwise_geometry(field_type, CUTOFF, plan.stencil)
    assert geometry.kind.tolist() == [0, 0, 0, 1, 2, 1, 2]
    assert geometry.freq.tolist() == [0, 0, 0, 0, 0, 0, 0]
    assert geometry.column.tolist() == [0, 1, 2, 0, 0, 2, 2]
    assert geometry.b_column.tolist() == [0, 0, 0, 4, 4, 6, 6]
    assert (geometry.n_real, geometry.n_complex) == (3, 8)
    assert geometry.transport.shape == geometry.phase.shape == (1, plan.n_slots, 2)
    assert fused_stencil.depthwise_geometry(field_type, CUTOFF, plan.stencil) is geometry
    assert fused_stencil.depthwise_geometry(field_type, CUTOFF * 0.5, plan.stencil) is not geometry
    scalars = fused_stencil.depthwise_geometry(DEPTHWISE_TYPES["scalars-only"], CUTOFF, plan.stencil)
    assert scalars.transport.shape == (0, plan.n_slots, 2) and scalars.kind.tolist() == [0, 0, 0]
    with pytest.raises(RuntimeError, match="followed by its imaginary half"):
        broken = geometry._replace(kind=torch.tensor([0, 0, 0, 1, 1, 2, 2]))
        module = _depthwise(torch.float64, seed=70, name="odd-scalars")
        real, complex_, weight, _ = _depthwise_table_inputs(module, plan)
        fused_stencil.depthwise_table_from_heads(real, complex_, weight, broken, field_type.dimension)


def test_the_depthwise_forward_and_source_gradient_are_exactly_equivariant_to_longitude_shifts(setting: tuple[str, str]) -> None:
    """A longitude shift permutes the addresses every node reads and nothing else, so the mixed field and the field's
    gradient agree to the bit; the table's gradient sums over longitudes in a permuted order and is only close."""
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _depthwise(torch.float64, seed=63, device=device, name="all-frequencies", normalize=True)
    tables = convolution_tables(module, plan)
    source = _field(TYPE_IN, (plan.n_nodes,), torch.float64, seed=64, device=device).to_flat().reshape(1, plan.n_nodes, -1)
    probe = torch.randn(1, plan.n_nodes, TYPE_IN.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(65)).to(device)
    shift = 7

    table = fused_stencil.depthwise_table(tables.depthwise_scalar, tables.depthwise_pairs).detach()

    def run(s: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        s = s.clone().requires_grad_(True)
        out = fused_stencil.depthwise(plan, s, table, TYPE_IN)
        return out.detach(), torch.autograd.grad((out * p).sum(), [s])[0]

    plain = run(source, probe)
    rolled = run(_roll_nodes(source, shift, SHAPE, 1), _roll_nodes(probe, shift, SHAPE, 1))
    for label, a, b in zip(["out", "dx"], rolled, plain, strict=True):
        assert torch.equal(a, _roll_nodes(b, shift, SHAPE, 1)), f"{label} is not shift-equivariant to the bit"


# --------------------------------------------------------------------------
# The switch


def test_the_switch_dispatches_only_when_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _extension(False)
    plan = _geometry(torch.float64)
    module = _mhsa(torch.float64, seed=31)
    conv = _convolution(torch.float64, seed=32)
    x = _field(MHSA_TYPE, (plan.n_nodes,), torch.float64, seed=33)
    y = _field(TYPE_IN, (plan.n_nodes,), torch.float64, seed=34)
    calls: list[str] = []
    mix = _convolution(torch.float64, seed=66, depthwise=True)
    for name in ("attend", "aggregate", "depthwise"):
        original = getattr(fused_stencil, name)

        def counting(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(fused_stencil, name, counting)
    monkeypatch.setattr(fused_stencil, "MODE", "0")
    stencil_mhsa(module, x, plan)
    stencil_convolution(conv, y, plan)
    stencil_convolution(mix, y, plan)
    assert calls == []
    monkeypatch.setattr(fused_stencil, "MODE", "cpu")
    stencil_mhsa(module, x, plan)
    stencil_convolution(conv, y, plan)
    stencil_convolution(mix, y, plan)
    assert calls == ["attend", "aggregate", "depthwise"]


def test_enabled_follows_the_mode_the_device_the_dtype_and_the_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """``declined`` names the reason and ``enabled`` is its absence."""
    plan = _geometry(torch.float64)
    x = torch.zeros(1, plan.n_nodes, 4, dtype=torch.float64)
    monkeypatch.setattr(fused_stencil, "MODE", "0")
    assert fused_stencil.declined(plan, x) == "the switch is off."
    assert not fused_stencil.enabled(plan, x)
    monkeypatch.setattr(fused_stencil, "MODE", "1")
    assert fused_stencil.declined(plan, x) == "mode '1' runs the CUDA kernels and the field is on cpu."
    wide = fused_stencil.MAX_D_ATTN + 1
    many = fused_stencil.MAX_F + 1
    monkeypatch.setattr(fused_stencil, "MODE", "cpu")
    assert fused_stencil.declined(plan, x) is None and fused_stencil.enabled(plan, x)
    assert fused_stencil.enabled(plan, x, TYPE_ATTN)
    assert fused_stencil.declined(plan, x.to(torch.float16)) == "the dtype is torch.float16; the kernels take float32 and float64."
    assert fused_stencil.declined(plan, x, SO2FieldType({0: wide})) == f"the attention type is {wide} wide; the kernels take at most {fused_stencil.MAX_D_ATTN}."
    assert fused_stencil.declined(plan, x, SO2FieldType({f: 1 for f in range(many)})) == f"the attention type has {many} frequencies; the kernels take at most {fused_stencil.MAX_F}."
    deep = fused_stencil.MAX_TRUNK + 1
    torch.manual_seed(41)
    wide_trunk = SO2Attention(TYPE_IN, TYPE_ATTN, TYPE_OUT, cutoff=CUTOFF, dtype=torch.float64, radial_hidden_features=(deep,))
    monkeypatch.setattr(fused_stencil, "MODE", "cpu")
    assert fused_stencil.trunk_width(wide_trunk.value) == deep  # type: ignore[arg-type]
    assert fused_stencil.declined(plan, x, TYPE_ATTN, wide_trunk.value) == (  # type: ignore[arg-type]
        f"the value kernel's radial trunk is {deep} wide; the kernels hold at most {fused_stencil.MAX_TRUNK} floats per slot."
    )
    assert fused_stencil.declined_depthwise(plan, x) is None and fused_stencil.enabled_depthwise(plan, x)
    broad = torch.zeros(1, plan.n_nodes, fused_stencil.MAX_DEPTHWISE + 2, dtype=torch.float64)
    assert fused_stencil.declined_depthwise(plan, broad) == (
        f"the depthwise layer is {fused_stencil.MAX_DEPTHWISE + 2} wide; the fused mix takes at most {fused_stencil.MAX_DEPTHWISE} channels."
    )
    monkeypatch.setattr(fused_stencil, "MODE", "0")
    assert fused_stencil.declined_depthwise(plan, x) == "the switch is off."


def test_the_paper_attention_layer_fits_a_v100s_shared_memory() -> None:
    """The single-level arm's attention (two heads of 40 on an 80-wide field, at 64x128) is the layer the kernels exist
    for: in float32, with generated matrices and with the table, its largest kernel must fit half the 96 KiB a V100
    grants a block (two blocks per SM, the occupancy the kernels are tiled for), its widths the micro-tiles and its
    gradient tile the target kernel's registers, and ``declined`` must admit it on a CUDA field of the right shape. The
    first cluster build declined it (the source kernel staged a transposed copy of the slot matrix), so this pins the
    fit."""
    module = SO2MHSA(SO2FieldType({0: 16, 1: 16, 2: 16}), num_heads=2, cutoff=0.275715, dtype=torch.float32)
    head = module.heads[0]
    d_in, d_out, d_attn = head.field_type_in.dimension, head.value.field_type_out.dimension, head.field_type_attn.dimension
    columns = slot_assembly(head.value, transpose=True).pool_width - 1
    assert (d_in, d_out, d_attn) == (80, 40, 40)
    assert d_in * d_out <= fused_stencil.MAX_ENTRIES and d_attn <= fused_stencil.MAX_D_ATTN
    assert -(-d_in // fused_stencil.DM_ROWS) * -(-d_out // fused_stencil.CGROUPS) <= fused_stencil.MAX_DM
    assert fused_stencil.trunk_width(head.value) <= fused_stencil.MAX_TRUNK  # type: ignore[arg-type]
    for generate in (True, False):
        for logits in (True, False):
            needed = fused_stencil.shared_memory_bytes(torch.float32, d_attn, d_in, d_out, columns, generate=generate,
                                                       attention=True, logits=logits)
            assert needed <= fused_stencil.MAX_SMEM // 2, (
                f"generate={generate}, logits={logits}: {needed} B > {fused_stencil.MAX_SMEM // 2} B"
            )


def test_the_backward_agrees_with_eager_from_saved_and_from_recomputed_scores(setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The CUDA forward keeps its scores for the backward when they fit ``LOGITS_MB``; with the cap at zero the backward
    recomputes them from the queries and keys (the CPU driver always does). Both paths must give eager's gradients."""
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _mhsa(torch.float64, seed=45, device=device)
    x = _field(MHSA_TYPE, (plan.n_nodes,), torch.float64, seed=46, device=device)
    probe = torch.randn(plan.n_nodes, MHSA_TYPE.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(47)).to(device)
    parameters = list(module.parameters())
    eager = _eager(monkeypatch, lambda: _gradients(lambda f: stencil_mhsa(module, f, plan), x.to_flat(), MHSA_TYPE, probe, parameters))
    for cap in (0, 4096):
        monkeypatch.setattr(fused_stencil, "LOGITS_MB", cap)
        assert fused_stencil.saves_logits(1, 2, plan.n_slots, plan.n_longitude, torch.float64) == (cap > 0)
        fused = _gradients(lambda f: stencil_mhsa(module, f, plan), x.to_flat(), MHSA_TYPE, probe, parameters)
        for name, a, b in zip(["input", *(n for n, _ in module.named_parameters())], fused, eager):
            assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"cap {cap} MiB, {name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_a_capped_workspace_splits_the_target_pass_into_row_groups_that_agree_with_eager(setting: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """With the workspace cap at zero the CUDA backward runs the target kernel one row at a time and accumulates the
    readout's gradient over the groups; the gradients must still match eager (the CPU driver ignores the cap)."""
    _, device = setting
    monkeypatch.setattr(fused_stencil, "WORKSPACE_MB", 0)
    plan = _geometry(torch.float64, device)
    module = _mhsa(torch.float64, seed=42, device=device)
    x = _field(MHSA_TYPE, (plan.n_nodes,), torch.float64, seed=43, device=device)
    probe = torch.randn(plan.n_nodes, MHSA_TYPE.dimension, dtype=torch.float64, generator=torch.Generator().manual_seed(44)).to(device)
    parameters = list(module.parameters())
    fused = _gradients(lambda f: stencil_mhsa(module, f, plan), x.to_flat(), MHSA_TYPE, probe, parameters)
    eager = _eager(monkeypatch, lambda: _gradients(lambda f: stencil_mhsa(module, f, plan), x.to_flat(), MHSA_TYPE, probe, parameters))
    for name, a, b in zip(["input", *(n for n, _ in module.named_parameters())], fused, eager):
        assert torch.allclose(a, b, atol=GRAD_ATOL, rtol=0.0), f"{name}: max |diff| {float((a - b).abs().max()):.3e}"


def test_the_cuda_translation_unit_type_checks_as_cxx17_with_the_cuda_vocabulary_stubbed(tmp_path: Path) -> None:
    """nvcc is absent on the CPU hosts (the Mac, CI), and the first cluster build of the kernels failed on a template
    deduction error. This compiles ``stencil_cuda.cu`` as C++17 with ``tests/support/cuda_stubs.h`` standing in for
    the CUDA vocabulary and torch's CUDA helpers (``GM_STENCIL_SYNTAX_CHECK``), so every kernel is instantiated for
    both dtypes and every micro-tile depth through the host dispatch and type or template errors surface here; the
    kernels' semantics remain the cluster's to check."""
    compiler = next((c for c in ("c++", "g++", "clang++") if shutil.which(c)), None)
    if compiler is None:
        pytest.skip("no C++ compiler here")
    from torch.utils.cpp_extension import include_paths

    source = Path(fused_stencil.__file__).parent / "fused" / "stencil_cuda.cu"
    stubs = Path(__file__).resolve().parents[1] / "support" / "cuda_stubs.h"
    unit = tmp_path / "stencil_cuda_check.cpp"
    unit.write_text(f'#include "{stubs}"\n#include "{source}"\n')
    includes = [f"-I{p}" for p in [*include_paths(), sysconfig.get_paths()["include"]]]
    command = [compiler, "-std=c++17", "-fsyntax-only", "-x", "c++", "-DGM_STENCIL_SYNTAX_CHECK", "-Wno-unknown-pragmas", *includes, str(unit)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-6000:]


def test_the_eager_validation_still_rejects_mismatches(setting: tuple[str, str]) -> None:
    _, device = setting
    plan = _geometry(torch.float64, device)
    module = _mhsa(torch.float64, seed=35, device=device)
    wrong_type = _field(TYPE_IN, (plan.n_nodes,), torch.float64, seed=36, device=device)
    with pytest.raises(ValueError, match="Expected a field of type"):
        stencil_mhsa(module, wrong_type, plan)
    too_short = _field(MHSA_TYPE, (plan.n_nodes - 1,), torch.float64, seed=37, device=device)
    with pytest.raises(ValueError, match="must end in"):
        stencil_mhsa(module, too_short, plan)
    conv = _convolution(torch.float64, seed=38, device=device)
    with pytest.raises(ValueError, match="Expected a field of type"):
        stencil_convolution(conv, _field(MHSA_TYPE, (plan.n_nodes,), torch.float64, seed=38, device=device), plan)


def test_attend_rejects_heads_whose_value_kernels_disagree() -> None:
    _extension(False)
    plan = _geometry(torch.float64)
    a = _attention(torch.float64, seed=39, triple="all-frequencies")
    b = _attention(torch.float64, seed=40, triple="one-sided-frequencies")
    with pytest.raises(ValueError, match="share the field types"):
        fused_stencil.generation([a.value, b.value], plan.stencil)  # type: ignore[list-item]
    phases = attention_phases(a, plan)
    tables = attention_tables([a], plan)
    assert torch.equal(tables.bias, phases.bias) and torch.equal(tables.cosines, phases.cosines) and torch.equal(tables.sines, phases.sines)
