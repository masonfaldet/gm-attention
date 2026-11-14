"""The stencil path's attention and convolution as fused ops (``nn/fused/stencil.h``).

The eager stencil path (:mod:`gm_attention.nn.stencil_attention`,
:mod:`gm_attention.nn.stencil_convolution`) gathers an edge-sized copy of
every node field per bucket and feeds a batched GEMM; the fused ops loop over
each output row's slots inside one kernel, so no per-edge tensor exists in
either direction. Per target node ``n = (r, l)``, head ``h`` and slot ``k`` of
row ``r`` with source ``m_k = (source_row[k], (l + offset[k]) mod n_longitude)``::

    sigma_k = scale * sum_f ( cos(f gamma_k) <q_f, k_f[m_k]> + sin(f gamma_k) <J q_f, k_f[m_k]> ) + bias_k
    p_k     = softmax_k(sigma)                      (saved as one logsumexp per query)
    out     = sum_k p_k x[m_k] M_{h,k}              (the convolution: p_k = 1, M_k carrying c(v_s) w_s)

The slot matrix ``M_{h,k}`` comes from the value kernel's radial trunk output
at the slots (``trunk`` floats each), its readout weights and the per-slot
block factors, through the two-gather assembly of
:func:`~gm_attention.nn.stencil_kernel.steerable_slot_matrices` (whose table
it reproduces to rounding). By default the ops build the slot table
``(n_heads, n_slots + 1, d_in, d_out)`` from those inputs inside the autograd
Function with plain tensor ops and no autograd graph, recompute it in the
backward, and take the table's gradient back through the transposed assembly
and two GEMMs to ``d hidden`` and ``d readout``; this costs a few
milliseconds and a transient table. When the table and its gradient exceed
``GM_FUSED_STENCIL_TABLE_MB`` (default 1024) the kernels generate each slot's
matrix from the same inputs on the fly instead. The depthwise mix (the
segmentation model's blocks) has its own kernels: a real scalar per slot and
scalar copy and a real ``2 x 2`` per slot and pair copy become a per-channel
table ``(n_slots + 1, d, 2)``, and an edge costs ``2 d`` multiply-adds, so
the kernels are torch-harmonics' shape, one warp per node with lanes over the
channels and no shared memory; the table is built by a kernel from the radial
heads' outputs and the cached per-frequency geometry, with an adjoint kernel
for the heads' gradients. The backward is split as flash attention 2 splits
it: one pass over target rows for ``dq`` and the matrices' gradient (as the
table's gradient, or as each slot's coefficient gradient that two GEMMs turn
into ``d hidden`` and ``d readout``), one over source rows through the
reverse slot lists for ``dk`` and ``dx``. On CUDA every block owns a chunk of
one row's slots and writes a partial that is summed in a fixed order, so
nothing is accumulated with an atomic add and the results are reproducible
to the bit; the coefficient-gradient workspace is capped by
``GM_FUSED_STENCIL_WORKSPACE_MB`` (default 512) by splitting the target pass
into row groups. The forward keeps its scores ``(batch, n_heads, n_slots,
n_longitude)`` for the backward when they fit ``GM_FUSED_STENCIL_LOGITS_MB``
(default 256); otherwise the backward recomputes them from the queries and
keys. ``GM_FUSED_STENCIL_MIN_BLOCKS`` (default 2) is the blocks-per-SM
target the kernels are compiled for.

Off unless ``GM_FUSED_STENCIL`` is set: ``1`` (CUDA tensors) or ``cpu``
(also the CPU driver). Built on first use with
``torch.utils.cpp_extension.load``; ``GM_FUSED_STENCIL_VERBOSE=1`` shows the
compiler output. ``tests/nn/test_fused_stencil.py`` checks both providers
against the eager path.
"""

from __future__ import annotations

import functools
import os
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor

from gm_attention.nn.kernels import SO2SteerableKernel
from gm_attention.nn.radial import apply_radial_trunk, stacked_radial_features
from gm_attention.nn.stencil_kernel import SlotAssembly, slot_assembly, slot_block_factors
from gm_attention.nn.stencil_plan import StencilPlan
from gm_attention.representations.field_type import SO2FieldType

if TYPE_CHECKING:
    from gm_attention.discretization.stencil import TensorGridStencil
    from gm_attention.nn.attention import SO2Attention
    from gm_attention.nn.stencil_attention import AttentionPhases

#: Bounds of ``stencil.h`` and ``stencil_cuda.cu``: descriptor rows (attention frequencies), the query width, the
#: field widths of the CUDA micro-tiles, the slot matrix the target kernel keeps in registers.
MAX_F, MAX_D_ATTN, MAX_D, MAX_ENTRIES = 8, 64, 128, 4096
#: The radial trunk floats a thread holds in registers while generating a slot's matrix (both drivers).
MAX_TRUNK = 32
#: The channels of a depthwise layer the fused mix takes (32 lanes times 4).
MAX_DEPTHWISE = 128
#: The CUDA kernels' block, longitude tile and largest slot chunk (a launch halves it until its grid holds two blocks
#: per SM), the channel groups of a micro-tile, and the shared memory a V100 grants one block.
THREADS, TILE, CHUNK, CGROUPS, MAX_SMEM = 128, 32, 32, 16, 96 * 1024
#: The target kernel's register tile of a slot matrix's gradient: ``ceil(d_in / DM_ROWS) * ceil(d_out / CGROUPS)``
#: entries per thread, at most ``MAX_DM``.
DM_ROWS, MAX_DM = 8, 32
#: A pool column of the assembly feeds at most this many matrix entries.
READS = 2
#: The cap, in MiB, on the CUDA backward's coefficient-gradient workspace (``n_heads x slots x C`` floats): the
#: target pass runs in row groups that fit it.
WORKSPACE_MB = int(os.environ.get("GM_FUSED_STENCIL_WORKSPACE_MB", "512"))
#: The cap, in MiB, on the scores the CUDA forward keeps for the backward (``batch x n_heads x n_slots x
#: n_longitude`` floats); above it the backward recomputes them from the queries and keys.
LOGITS_MB = int(os.environ.get("GM_FUSED_STENCIL_LOGITS_MB", "256"))
#: The cap, in MiB, on the slot table the ops build inside the autograd Function plus its gradient (twice
#: ``n_heads x (n_slots + 1) x d_in x d_out`` floats); above it the kernels generate the matrices on the fly.
TABLE_MB = int(os.environ.get("GM_FUSED_STENCIL_TABLE_MB", "1024"))
#: Phase rows of the attention type a score table holds.
MAX_PHASES = MAX_F
#: ``"0"`` off; ``"1"`` on for CUDA tensors; ``"cpu"`` on everywhere (the extension's CPU driver).
MODE = os.environ.get("GM_FUSED_STENCIL", "0")


def _declined_common(plan: StencilPlan, x: Tensor) -> str | None:
    """The reasons every fused op shares: the mode, the device, the dtype, an empty stencil."""
    if MODE == "0":
        return "the switch is off."
    if MODE != "cpu" and x.device.type != "cuda":
        return f"mode {MODE!r} runs the CUDA kernels and the field is on {x.device.type}."
    if x.dtype not in (torch.float32, torch.float64):
        return f"the dtype is {x.dtype}; the kernels take float32 and float64."
    if plan.n_slots == 0:
        return "the stencil has no slots."
    return None


def declined_depthwise(plan: StencilPlan, x: Tensor) -> str | None:
    """Why the fused depthwise mix does not take a layer's call, or ``None`` when it does: the common reasons, and
    the channel bound of the warp-per-node kernels (``x`` is the flat field, ``(..., d)``)."""
    reason = _declined_common(plan, x)
    if reason is not None:
        return reason
    d = int(x.shape[-1])
    if d > MAX_DEPTHWISE:
        return f"the depthwise layer is {d} wide; the fused mix takes at most {MAX_DEPTHWISE} channels."
    return None


def enabled_depthwise(plan: StencilPlan, x: Tensor) -> bool:
    """Whether the fused depthwise mix takes a layer's call: :func:`declined_depthwise` gives no reason."""
    return declined_depthwise(plan, x) is None


def declined(plan: StencilPlan, x: Tensor, field_type_attn: SO2FieldType | None = None,
             kernel: SO2SteerableKernel | None = None) -> str | None:
    """Why the fused op does not take a layer's call, or ``None`` when it does: the mode must allow the device, the
    dtype be float32/64, the attention type (if any) fit the kernels' bounds, a generated value kernel's radial trunk
    fit a thread's registers and, on CUDA, the value kernel's widths fit the micro-tiles and the gradient tile and
    the largest kernel's shared memory the device's limit (``x`` is the flat source field, ``(..., d_in)``). The
    stencil entry points run the eager path for a declined layer without a word."""
    reason = _declined_common(plan, x)
    if reason is not None:
        return reason
    d_attn = 0
    if field_type_attn is not None:
        d_attn = field_type_attn.dimension
        if d_attn > MAX_D_ATTN:
            return f"the attention type is {d_attn} wide; the kernels take at most {MAX_D_ATTN}."
        if len(field_type_attn.frequencies) > MAX_F:
            return f"the attention type has {len(field_type_attn.frequencies)} frequencies; the kernels take at most {MAX_F}."
    if kernel is not None:
        trunk = trunk_width(kernel)
        if trunk > MAX_TRUNK:
            return f"the value kernel's radial trunk is {trunk} wide; the kernels hold at most {MAX_TRUNK} floats per slot."
    if x.device.type != "cuda":
        return None
    d_in = int(x.shape[-1])
    d_out = kernel.field_type_out.dimension if kernel is not None else d_in
    if d_in > MAX_D or d_out > MAX_D:
        return f"the value kernel is {d_in} -> {d_out} wide; the CUDA micro-tiles take at most {MAX_D} on either side."
    if d_in * d_out > MAX_ENTRIES:
        return f"the slot matrices have {d_in * d_out} entries; the CUDA target kernel holds at most {MAX_ENTRIES} per block."
    tile = -(-d_in // DM_ROWS) * -(-d_out // CGROUPS)
    if tile > MAX_DM:
        return f"the slot matrices' gradient tile is {tile} entries per thread; the CUDA target kernel holds at most {MAX_DM}."
    columns = slot_assembly(kernel, transpose=True).pool_width - 1 if kernel is not None else 0
    limit = getattr(torch.cuda.get_device_properties(x.device), "shared_memory_per_block_optin", MAX_SMEM)
    needed = shared_memory_bytes(x.dtype, d_attn, d_in, d_out, columns, generate=True, attention=d_attn > 0)
    if needed > limit:
        return f"the largest CUDA kernel needs {needed} bytes of shared memory and the device grants {limit}."
    return None


def enabled(plan: StencilPlan, x: Tensor, field_type_attn: SO2FieldType | None = None,
            kernel: SO2SteerableKernel | None = None) -> bool:
    """Whether the fused op takes a layer's call: :func:`declined` gives no reason."""
    return declined(plan, x, field_type_attn, kernel) is None


def builds_table(n_heads: int, n_slots: int, d_in: int, d_out: int, dtype: torch.dtype) -> bool:
    """Whether the ops build the slot table inside the Function (it and its gradient fit :data:`TABLE_MB`) rather
    than generating the matrices in the kernel."""
    return 2 * n_heads * (n_slots + 1) * d_in * d_out * (torch.finfo(dtype).bits // 8) <= TABLE_MB * 2**20


def saves_logits(batch: int, n_heads: int, n_slots: int, n_longitude: int, dtype: torch.dtype) -> bool:
    """Whether the CUDA forward keeps its scores for the backward: they fit :data:`LOGITS_MB`."""
    return batch * n_heads * n_slots * n_longitude * (torch.finfo(dtype).bits // 8) <= LOGITS_MB * 2**20


def trunk_width(kernel: SO2SteerableKernel) -> int:
    """The width of the value kernel's radial trunk output: what its coefficient heads read."""
    head = kernel.complex_head if kernel.complex_head is not None else kernel.real_head
    if head is None:
        raise ValueError("The value kernel has no coefficient head.")
    return int(head.in_features)


def _align(nbytes: int) -> int:
    return (nbytes + 15) & ~15


def tiles_per_block(d_out: int) -> int:
    """The longitude tiles a forward block owns: 4 while the micro-tile depth ``ceil(d_out / CGROUPS)`` is at most 4,
    else 2 (``stencil_cuda.cu``'s ``Tiles``)."""
    return 4 if -(-d_out // CGROUPS) <= 4 else 2


def shared_memory_bytes(dtype: torch.dtype, d_attn: int, d_in: int, d_out: int, columns: int, *, generate: bool,
                        attention: bool, logits: bool = False) -> int:
    """The dynamic shared memory the largest of the CUDA kernels requests (``stencil_cuda.cu``'s ``smem_*``): the
    padded slot matrix, a region shared by the generation pool and the tile buffers (rows padded to ``d + 1``), the
    aggregation kernel's resident query tiles and softmax state, and the per-longitude weights. A backward without
    saved ``logits`` stages both the query and the key tile, so the default is the larger need."""
    s = torch.finfo(dtype).bits // 8
    pool = columns + 1 if generate else 0
    matrix = _align(d_in * (d_out + 1) * s)
    tiles = tiles_per_block(d_out)
    aggregate = matrix + _align(max(TILE * (d_in + 1), pool) * s) + _align(TILE * s)
    if attention:
        aggregate += (_align(tiles * TILE * (d_attn + 1) * s) + _align(TILE * s) + 2 * _align(tiles * TILE * s)
                      + _align(2 * MAX_PHASES * s))
    two_tiles = attention and not logits
    backward_tiles = TILE * (d_in + 1) + TILE * (d_out + 1) + ((2 if two_tiles else 1) * TILE * (d_attn + 1) if attention else 0)
    backward = matrix + _align(max(backward_tiles, pool) * s) + 2 * _align(TILE * s)
    return max(aggregate, backward)


_BUILD_ERRORS: dict[bool, Exception] = {}


def extension(cuda: bool = False) -> Any:
    """Build (once, cached by torch) and import the extension: the CPU driver, or the CPU driver plus the CUDA kernels.
    A build that failed is not retried in the process: the same error is raised again (torch would otherwise report
    the library as missing on the second attempt and bury the compiler's message)."""
    if cuda in _BUILD_ERRORS:
        raise _BUILD_ERRORS[cuda]
    try:
        return _load(cuda)
    except Exception as error:
        _BUILD_ERRORS[cuda] = error
        raise


@functools.cache
def _load(cuda: bool) -> Any:
    from torch.utils.cpp_extension import load

    source_dir = Path(__file__).parent / "fused"
    verbose = os.environ.get("GM_FUSED_STENCIL_VERBOSE", "0") == "1"
    sources = [str(source_dir / "stencil_cpu.cpp")]
    if not cuda:
        return load(name="gm_fused_stencil_cpu", sources=sources, extra_cflags=["-O3"], verbose=verbose)
    defines = ["-DGM_STENCIL_WITH_CUDA"]
    cuda_defines = list(defines)
    min_blocks = os.environ.get("GM_FUSED_STENCIL_MIN_BLOCKS")
    if min_blocks is not None:
        cuda_defines.append(f"-DGM_STENCIL_MIN_BLOCKS={int(min_blocks)}")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ";".join(_visible_archs()))
    return load(
        name="gm_fused_stencil_cuda",
        sources=[*sources, str(source_dir / "stencil_cuda.cu")],
        extra_cflags=["-O3", *defines],
        extra_cuda_cflags=["-O3", *cuda_defines, *(["--ptxas-options=-v"] if verbose else [])],
        verbose=verbose,
    )


def _visible_archs() -> list[str]:
    archs = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
    return [f"{major}.{minor}" for major, minor in sorted(archs)]


# ---------------------------------------------------------------- per-stencil constants


class DepthwiseGeometry(NamedTuple):
    """What the depthwise table kernel takes besides the radial heads' outputs and the slot weights: the
    per-frequency geometry and the channel descriptor of :class:`DepthwiseTable`, cached per stencil, field type
    and cutoff (geometry only)."""

    #: ``(n_freq, n_slots, 2)``: ``e^{i n gamma}`` per nonzero frequency of the type, ascending, as real pairs.
    transport: Tensor
    #: ``(n_freq, n_slots, 2)``: ``(r/c)^{2n} e^{2 i n phi}`` per nonzero frequency, as real pairs.
    phase: Tensor
    #: ``(d,)`` int64 on the CPU: 0 for a scalar channel, 1 for the real and 2 for the imaginary half of a pair.
    kind: Tensor
    #: ``(d,)``: the channel's frequency index into :attr:`transport` and :attr:`phase` (0 for a scalar).
    freq: Tensor
    #: ``(d,)``: the column of the channel's coefficient in the real head (a scalar) or of A's real part in the complex head.
    column: Tensor
    #: ``(d,)``: the column of B's real part in the complex head (0 for a scalar).
    b_column: Tensor
    #: The real head's width (the scalar copies) and the complex head's (four per pair copy).
    n_real: int
    n_complex: int


class Reverse(NamedTuple):
    """The slots seen from their source rows (the source side of the backward walks them), and the pointer arrays
    on the host (the CUDA grids and row groups are sized from them without a device synchronization)."""

    #: ``(n_slots,)``: the output row each slot belongs to.
    target_row: Tensor
    #: ``(n_latitude + 1,)``: source row ``rho``'s slots are ``reverse_slots[reverse_ptr[rho]:reverse_ptr[rho + 1]]``.
    reverse_ptr: Tensor
    #: ``(n_slots,)``: the slots sorted by source row (stable, so by slot within a source row).
    reverse_slots: Tensor
    #: The stencil's ``row_ptr`` and :attr:`reverse_ptr` as CPU tensors.
    row_ptr_cpu: Tensor
    reverse_ptr_cpu: Tensor


_CACHE_LIMIT = 64
#: Per-stencil constants keyed by the identity of ``stencil.row_ptr`` (checked by weak reference), as
#: :mod:`fused_attention` keys its geometry per edge set.
_REVERSE: OrderedDict[tuple, tuple[Any, Reverse]] = OrderedDict()
_FACTORS: OrderedDict[tuple, tuple[Any, Tensor]] = OrderedDict()
_DEPTHWISE: OrderedDict[tuple, tuple[Any, DepthwiseGeometry]] = OrderedDict()


def _purge(cache: OrderedDict) -> None:
    for key in [k for k, (held, _) in cache.items() if held() is None]:
        del cache[key]


def _trim(cache: OrderedDict) -> None:
    while len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)


def cached_geometry(cache: OrderedDict, stencil: TensorGridStencil, key: tuple, build: Callable[[], Any]) -> Any:
    """``build()`` once per stencil and ``key``, held in ``cache`` as the other per-stencil constants are: keyed by the
    identity of ``stencil.row_ptr`` (checked by weak reference, so a rebuilt stencil never hits a stale entry), the
    oldest entries dropped past :data:`_CACHE_LIMIT`. For geometry-only tensors, which no parameter enters."""
    _purge(cache)
    full = (id(stencil.row_ptr), *key)
    held = cache.get(full)
    if held is not None and held[0]() is stencil.row_ptr:
        cache.move_to_end(full)
        return held[1]
    value = build()
    cache[full] = (weakref.ref(stencil.row_ptr), value)
    _trim(cache)
    return value


def reverse(stencil: TensorGridStencil) -> Reverse:
    """The reverse slot lists of ``stencil``, built once per stencil."""
    _purge(_REVERSE)
    key = (id(stencil.row_ptr), str(stencil.device))
    held = _REVERSE.get(key)
    if held is not None and held[0]() is stencil.row_ptr:
        _REVERSE.move_to_end(key)
        return held[1]
    device = stencil.device
    n_latitude = stencil.n_latitude
    target_row = torch.repeat_interleave(torch.arange(n_latitude, device=device), stencil.degrees())
    reverse_slots = torch.argsort(stencil.source_row, stable=True)
    counts = torch.bincount(stencil.source_row, minlength=n_latitude)
    reverse_ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).contiguous()
    result = Reverse(target_row.contiguous(), reverse_ptr, reverse_slots.contiguous(),
                     stencil.row_ptr.to("cpu").contiguous(), reverse_ptr.to("cpu").contiguous())
    _REVERSE[key] = (weakref.ref(stencil.row_ptr), result)
    _trim(_REVERSE)
    return result


def block_factors(kernel: SO2SteerableKernel, stencil: TensorGridStencil) -> Tensor:
    """``(n_slots, n_blocks, 2)``: :func:`~gm_attention.nn.stencil_kernel.slot_block_factors` as real pairs,
    cached per stencil and type pair (geometry only)."""
    _purge(_FACTORS)
    key = (id(stencil.row_ptr), kernel.field_type_in, kernel.field_type_out, stencil.dtype, str(stencil.device))
    held = _FACTORS.get(key)
    if held is not None and held[0]() is stencil.row_ptr:
        _FACTORS.move_to_end(key)
        return held[1]
    with torch.no_grad():
        factors = torch.view_as_real(slot_block_factors(kernel, stencil)).contiguous()
    _FACTORS[key] = (weakref.ref(stencil.row_ptr), factors)
    _trim(_FACTORS)
    return factors


def depthwise_geometry(field_type: SO2FieldType, cutoff: float, stencil: TensorGridStencil) -> DepthwiseGeometry:
    """The :class:`DepthwiseGeometry` of a depthwise kernel of ``field_type`` and ``cutoff`` over ``stencil``, built
    once per stencil, type and cutoff: the transport and the scaled angular harmonics of every nonzero frequency
    (``(r/c)^{2n}`` by repeated multiplication, as the kernel), and the packed layout's descriptor: the scalar
    copies first, then every pair copy of every frequency, ascending, as ``(re, im)``; the complex head holds, per
    frequency, every copy's ``A`` as ``(re, im)`` and then every copy's ``B``."""
    _purge(_DEPTHWISE)
    key = (id(stencil.row_ptr), field_type, float(cutoff), stencil.dtype, str(stencil.device))
    held = _DEPTHWISE.get(key)
    if held is not None and held[0]() is stencil.row_ptr:
        _DEPTHWISE.move_to_end(key)
        return held[1]
    geometry = stencil.geometry
    nonzero = [(frequency, multiplicity) for frequency, multiplicity in field_type.items() if frequency != 0]
    n_scalar = field_type.multiplicity(0) if 0 in field_type else 0
    kind, freq, column, b_column = [0] * n_scalar, [0] * n_scalar, list(range(n_scalar)), [0] * n_scalar
    offset = 0
    for index, (_, multiplicity) in enumerate(nonzero):
        for copy in range(multiplicity):
            for half in (1, 2):
                kind.append(half)
                freq.append(index)
                column.append(offset + 2 * copy)
                b_column.append(offset + 2 * multiplicity + 2 * copy)
        offset += 4 * multiplicity
    with torch.no_grad():
        normalized = geometry.distances / cutoff
        transports: list[Tensor] = []
        phases: list[Tensor] = []
        for frequency, _ in nonzero:
            scale = torch.ones_like(normalized)
            for _ in range(2 * frequency):
                scale = scale * normalized
            transports.append(torch.view_as_real(geometry.transport_harmonic(frequency)))
            phases.append(torch.view_as_real(scale * geometry.angular_harmonic(2 * frequency)))
        empty = torch.zeros(0, geometry.n_edges, 2, dtype=stencil.dtype, device=stencil.device)
        transport = torch.stack(transports).contiguous() if transports else empty
        phase = torch.stack(phases).contiguous() if phases else empty

    def index(values: list[int]) -> Tensor:
        return torch.tensor(values, dtype=torch.int64)

    result = DepthwiseGeometry(transport, phase, index(kind), index(freq), index(column), index(b_column), n_scalar, offset)
    _DEPTHWISE[key] = (weakref.ref(stencil.row_ptr), result)
    _trim(_DEPTHWISE)
    return result


# ---------------------------------------------------------------- the score descriptor

_DESCRIPTORS: dict[SO2FieldType, Tensor] = {}


def descriptor(field_type_attn: SO2FieldType) -> Tensor:
    """``(F, 4)`` int64 on the CPU: ``(frequency, offset, length, phase_row)`` per frequency of the attention
    type in its order, ``phase_row`` counting the nonzero frequencies (the rows of the cosine and sine tables)
    and ``-1`` for frequency 0."""
    cached = _DESCRIPTORS.get(field_type_attn)
    if cached is not None:
        return cached
    slices = field_type_attn.slices()
    rows: list[list[int]] = []
    phase = 0
    for frequency in field_type_attn.frequencies:
        block = slices[frequency]
        if frequency == 0:
            rows.append([0, block.start, block.stop - block.start, -1])
        else:
            rows.append([frequency, block.start, block.stop - block.start, phase])
            phase += 1
    result = torch.tensor(rows, dtype=torch.int64).reshape(-1, 4)
    _DESCRIPTORS[field_type_attn] = result
    return result


# ---------------------------------------------------------------- the generation inputs


class Generation(NamedTuple):
    """What the kernel generates a slot matrix from, for every head; the assembly is the type pair's."""

    #: ``(n_heads, n_slots, trunk)``: the radial trunk's output at every slot (differentiable).
    hidden: Tensor
    #: ``(n_heads, trunk + 1, C)``: the heads' readout, ``W^T`` over the complex then the real columns with the
    #: bias as the last row (differentiable).
    readout: Tensor
    #: ``(n_slots, n_blocks, 2)``: each block's phase times radial power.
    factors: Tensor
    #: ``(C_complex / 2,)``: the block of each complex column.
    column_block: Tensor
    #: ``(d_in * d_out,)`` each: the two pool columns every entry reads.
    first: Tensor
    second: Tensor
    #: ``(C + 1,)``: the sign the first read applies.
    signs: Tensor
    #: ``(C, 2)``: the entries reading each pool column (``-1`` where none) and their signs.
    reads_entry: Tensor
    reads_sign: Tensor
    #: ``(n_slots,)`` or empty: a per-slot factor on the matrix (a convolution's ``c(v_s) w_s``).
    slot_scale: Tensor


_READS: dict[tuple, tuple[Tensor, Tensor]] = {}


def _reads(assembly: SlotAssembly, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """The transposed gather plan: which entries read each pool column, with the sign of the read."""
    key = (assembly.first.data_ptr(), assembly.second.data_ptr(), str(device), dtype)
    cached = _READS.get(key)
    if cached is not None:
        return cached
    first, second = assembly.first.to(device), assembly.second.to(device)
    columns = assembly.pool_width - 1
    n_entries = first.shape[0]
    entries = torch.arange(n_entries, device=device)
    signs = assembly.signs.to(device=device, dtype=dtype)
    cols = torch.cat([first, second])
    ents = torch.cat([entries, entries])
    sign = torch.cat([signs[first], torch.ones(n_entries, device=device, dtype=dtype)])
    keep = cols < columns  # the zero column has no coefficient
    cols, ents, sign = cols[keep], ents[keep], sign[keep]
    order = torch.argsort(cols, stable=True)
    cols, ents, sign = cols[order], ents[order], sign[order]
    counts = torch.bincount(cols, minlength=columns)
    if columns and int(counts.max()) > READS:
        raise ValueError(f"A pool column is read by {int(counts.max())} entries; the kernel allows {READS}.")
    starts = counts.cumsum(0) - counts
    position = torch.arange(cols.shape[0], device=device) - starts[cols]
    reads_entry = torch.full((columns, READS), -1, dtype=torch.int64, device=device)
    reads_sign = torch.zeros((columns, READS), dtype=dtype, device=device)
    reads_entry[cols, position] = ents
    reads_sign[cols, position] = sign
    result = (reads_entry.contiguous(), reads_sign.contiguous())
    _READS[key] = result
    return result


def _readout(kernel: SO2SteerableKernel) -> Tensor:
    """``(trunk + 1, C)``: the complex head's then the real head's ``W^T``, the biases (zeros where absent) as the last row."""
    weights: list[Tensor] = []
    biases: list[Tensor] = []
    for head in (kernel.complex_head, kernel.real_head):
        if head is None:
            continue
        weights.append(head.weight.t())
        biases.append(head.bias if head.bias is not None else head.weight.new_zeros(head.out_features))
    if not weights:
        raise ValueError("The value kernel has no coefficient head.")
    return torch.cat([torch.cat(weights, dim=1), torch.cat(biases).unsqueeze(0)], dim=0)


_SIGNS: dict[tuple, Tensor] = {}


def _signs(assembly: SlotAssembly, dtype: torch.dtype) -> Tensor:
    """The assembly's signs in ``dtype``, cast once per assembly (its tensors are cached per device, so their
    addresses key it)."""
    key = (assembly.signs.data_ptr(), str(assembly.signs.device), dtype)
    cached = _SIGNS.get(key)
    if cached is None:
        cached = _SIGNS[key] = assembly.signs.to(dtype=dtype)
    return cached


def _same_trunk(kernels: Sequence[SO2SteerableKernel]) -> bool:
    """Whether every kernel's radial basis and trunk have the first's structure (the heads of one layer do), so the
    trunk can run once over the stacked weights."""
    first = kernels[0]
    basis = first.radial_basis
    for kernel in kernels[1:]:
        other = kernel.radial_basis
        if type(other) is not type(basis) or (other.n_basis, other.cutoff) != (basis.n_basis, basis.cutoff):
            return False
        if len(kernel.radial_trunk) != len(first.radial_trunk):
            return False
        for mine, theirs in zip(first.radial_trunk, kernel.radial_trunk, strict=True):
            if type(mine) is not type(theirs):
                return False
            if isinstance(mine, torch.nn.Linear) and (mine.weight.shape != theirs.weight.shape or (mine.bias is None) != (theirs.bias is None)):
                return False
    return True


def _batched_hidden(kernels: Sequence[SO2SteerableKernel], distances: Tensor) -> Tensor:
    """``(n_heads, n_slots, width)``: the radial trunks of the heads at every slot. Heads of one layer share the
    basis (fixed Gaussians of the same cutoff and count) and the trunk's structure, so the basis is evaluated once
    and each layer runs as one batched product over the heads' stacked weights
    (:func:`~gm_attention.nn.kernels.stacked_radial_features`); heads that differ fall back to one trunk each."""
    first = kernels[0]
    if len(kernels) == 1:
        return first.radial_features(distances).unsqueeze(0).contiguous()
    if not _same_trunk(kernels):
        return torch.stack([apply_radial_trunk(k.radial_trunk, k.radial_basis(distances)) for k in kernels]).contiguous()
    return stacked_radial_features(kernels, distances).contiguous()


def _batched_readout(kernels: Sequence[SO2SteerableKernel]) -> Tensor:
    """``(n_heads, trunk + 1, C)``: :func:`_readout` of every head, stacked, from the heads' stacked parameters in a
    handful of copies rather than four per head."""
    if len(kernels) == 1:
        return _readout(kernels[0]).unsqueeze(0).contiguous()
    weights: list[Tensor] = []
    biases: list[Tensor] = []
    for attribute in ("complex_head", "real_head"):
        heads = [getattr(kernel, attribute) for kernel in kernels]
        if heads[0] is None:
            continue
        weights.append(torch.stack([head.weight for head in heads]).transpose(-1, -2))  # (n_heads, trunk, C_part)
        biases.append(torch.stack([head.bias for head in heads]) if heads[0].bias is not None
                      else heads[0].weight.new_zeros(len(kernels), heads[0].out_features))
    if not weights:
        raise ValueError("The value kernel has no coefficient head.")
    weight = torch.cat(weights, dim=-1) if len(weights) > 1 else weights[0]
    bias = torch.cat(biases, dim=-1) if len(biases) > 1 else biases[0]
    return torch.cat([weight, bias.unsqueeze(-2)], dim=-2).contiguous()


def generation(kernels: Sequence[SO2SteerableKernel], stencil: TensorGridStencil, *, slot_scale: Tensor | None = None) -> Generation:
    """The generation inputs of ``kernels`` (one per head, sharing their types) over ``stencil``: the trunk once over
    the heads' stacked weights, the readouts stacked, the assembly's constants cached."""
    first = kernels[0]
    for kernel in kernels[1:]:
        if (kernel.field_type_in, kernel.field_type_out) != (first.field_type_in, first.field_type_out):
            raise ValueError("Every head's value kernel must share the field types.")
    geometry = stencil.geometry
    device, dtype = geometry.distances.device, geometry.distances.dtype
    assembly = slot_assembly(first, transpose=True, device=device)
    reads_entry, reads_sign = _reads(assembly, device, dtype)
    return Generation(
        hidden=_batched_hidden(kernels, geometry.distances),
        readout=_batched_readout(kernels),
        factors=block_factors(first, stencil) if first.complex_head is not None else torch.zeros(0, 0, 2, dtype=dtype, device=device),
        column_block=assembly.column_block,
        first=assembly.first,
        second=assembly.second,
        signs=_signs(assembly, dtype),
        reads_entry=reads_entry,
        reads_sign=reads_sign,
        slot_scale=torch.zeros(0, dtype=dtype, device=device) if slot_scale is None else slot_scale.contiguous(),
    )


def generated_matrices(gen: Generation, d_in: int, d_out: int) -> Tensor:
    """``(n_heads, n_slots, d_in, d_out)`` through the CPU driver's generator: the provider alone, for its tests."""
    ext = extension(cuda=False)
    return ext.generate_matrices(gen.hidden, gen.readout, gen.factors, gen.column_block, gen.first, gen.second, gen.signs,  # type: ignore[no-any-return]
                                 gen.reads_entry, gen.reads_sign, gen.slot_scale, d_in, d_out)


def _phase_factors(gen: Generation) -> Tensor:
    """``(n_slots, C_complex / 2)`` complex: each complex column's block factor."""
    return torch.view_as_complex(gen.factors)[:, gen.column_block]


def coefficients(gen: Generation) -> Tensor:
    """``(n_heads, n_slots, C)``: ``[hidden, 1] readout``, every slot's coefficients before the factors."""
    hidden = gen.hidden
    n_heads, n_slots, _ = hidden.shape
    return torch.bmm(torch.cat([hidden, hidden.new_ones(n_heads, n_slots, 1)], -1), gen.readout)


def table_from_generation(gen: Generation, d_in: int, d_out: int) -> Tensor:
    """``(n_heads, n_slots + 1, d_in, d_out)``: the slot table of
    :func:`~gm_attention.nn.stencil_kernel.steerable_slot_matrices` (``transpose=True, pad=True``, the slot scale
    applied) from the generation inputs: the coefficients ``[hidden, 1] readout`` (one GEMM), then the block factors
    on the complex columns, the slot scale, the zero column, the two gathers and the phantom row, by one small kernel
    per slot on CUDA (``materialize_table``) and by :func:`table_with_ops` on the CPU. Called inside the autograd
    Function, so no graph is recorded; the backward recomputes it and :func:`table_adjoint` takes the gradient back."""
    coef = coefficients(gen)
    if coef.is_cuda:
        ext = extension(cuda=True)
        return ext.materialize_table(coef.contiguous(), gen.factors, gen.column_block, gen.first, gen.second, gen.signs,  # type: ignore[no-any-return]
                                     gen.reads_entry, gen.reads_sign, gen.slot_scale, d_in, d_out)
    return table_with_ops(gen, coef, d_in, d_out)


def table_with_ops(gen: Generation, coef: Tensor, d_in: int, d_out: int) -> Tensor:
    """The assembly of :func:`table_from_generation` from the coefficients with tensor ops (the CPU path, and the
    oracle of the CUDA kernel): about a dozen passes over the table's size, which is why CUDA has the kernel."""
    n_heads, n_slots, _ = coef.shape
    complex_width = 2 * int(gen.column_block.shape[0])
    if complex_width:
        pairs = torch.view_as_complex(coef[..., :complex_width].reshape(n_heads, n_slots, complex_width // 2, 2).contiguous())
        phased = torch.view_as_real(pairs * _phase_factors(gen)).reshape(n_heads, n_slots, complex_width)
        pool = torch.cat([phased, coef[..., complex_width:]], -1)
    else:
        pool = coef
    if gen.slot_scale.numel():
        pool = pool * gen.slot_scale.unsqueeze(-1)
    pool = torch.cat([pool, pool.new_zeros(n_heads, n_slots, 1)], -1)  # the zero column
    matrices = pool[..., gen.first] * gen.signs[gen.first] + pool[..., gen.second]  # (H, S, d_in * d_out)
    padded = torch.cat([matrices, matrices.new_zeros(n_heads, 1, d_in * d_out)], 1)
    return padded.reshape(n_heads, n_slots + 1, d_in, d_out).contiguous()


def table_adjoint(dtable: Tensor, gen: Generation) -> tuple[Tensor, Tensor]:
    """``(d hidden (n_heads, n_slots, trunk), d readout (n_heads, trunk + 1, C))`` from the table's gradient
    ``(n_heads, n_slots + 1, d_in, d_out)``: the coefficient gradient through the transposed assembly (one small
    kernel per slot on CUDA, ``adjoint_table``; :func:`coefficient_gradient_with_ops` on the CPU: a gather through
    the plan, no atomics, so the result is reproducible), then the two contractions; the autograd of
    :func:`table_from_generation` to rounding."""
    hidden, readout = gen.hidden, gen.readout
    n_heads, n_slots, trunk = hidden.shape
    columns = int(readout.shape[-1])
    if dtable.is_cuda:
        ext = extension(cuda=True)
        dcoefficients = ext.adjoint_table(dtable.contiguous(), gen.factors, gen.column_block, gen.first, gen.second, gen.signs,
                                          gen.reads_entry, gen.reads_sign, gen.slot_scale, columns)
    else:
        dcoefficients = coefficient_gradient_with_ops(dtable, gen)
    dhidden = torch.bmm(dcoefficients, readout[:, :trunk].transpose(1, 2))
    hidden_one = torch.cat([hidden, hidden.new_ones(n_heads, n_slots, 1)], -1)
    dreadout = torch.bmm(hidden_one.transpose(1, 2), dcoefficients)
    return dhidden.contiguous(), dreadout.contiguous()


def coefficient_gradient_with_ops(dtable: Tensor, gen: Generation) -> Tensor:
    """``(n_heads, n_slots, C)``: the coefficient gradient of :func:`table_adjoint` with tensor ops (the CPU path,
    and the oracle of the CUDA kernel): the gather through ``reads_entry`` / ``reads_sign``, the slot scale, the
    conjugate factors on the complex columns."""
    n_heads, n_slots, _ = gen.hidden.shape
    dmatrices = dtable[:, :n_slots].reshape(n_heads, n_slots, -1)  # the phantom row's gradient is dropped
    dpool = (dmatrices[..., gen.reads_entry.clamp(min=0)] * gen.reads_sign).sum(-1)  # (H, S, C)
    if gen.slot_scale.numel():
        dpool = dpool * gen.slot_scale.unsqueeze(-1)
    complex_width = 2 * int(gen.column_block.shape[0])
    if complex_width:
        pairs = torch.view_as_complex(dpool[..., :complex_width].reshape(n_heads, n_slots, complex_width // 2, 2).contiguous())
        unphased = torch.view_as_real(pairs * _phase_factors(gen).conj()).reshape(n_heads, n_slots, complex_width)
        return torch.cat([unphased, dpool[..., complex_width:]], -1)
    return dpool


# ---------------------------------------------------------------- the ops


class Attend(torch.autograd.Function):
    """The stencil attention's aggregation as one differentiable op on ``(q, k, x)`` and the generation's inputs
    (``hidden`` and ``readout``); the phases, the stencil and the assembly are constants."""

    @staticmethod
    def forward(ctx: Any, q: Tensor, k: Tensor, x: Tensor, hidden: Tensor, readout: Tensor, factors: Tensor,
                column_block: Tensor, first: Tensor, second: Tensor, signs: Tensor, reads_entry: Tensor, reads_sign: Tensor,
                slot_scale: Tensor, desc: Tensor, bias: Tensor, cosines: Tensor, sines: Tensor, scale: float, row_ptr: Tensor,
                source_row: Tensor, offset: Tensor, target_row: Tensor, reverse_ptr: Tensor, reverse_slots: Tensor,
                n_longitude: int, row_ptr_cpu: Tensor, reverse_ptr_cpu: Tensor, workspace_bytes: int,
                save_logits: bool, build_table: bool) -> Tensor:
        ext = extension(cuda=q.is_cuda)
        gen = Generation(hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale)
        table = table_from_generation(gen, int(x.shape[-1]), first.numel() // int(x.shape[-1])) if build_table else x.new_zeros(0)
        with torch.profiler.record_function("gm::stencil/fused_attend"):
            out, lse, logits = ext.attend_forward(
                q, k, x, desc, bias, cosines, sines, scale, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots,
                n_longitude, table, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign,
                slot_scale, row_ptr_cpu, save_logits)
        ctx.save_for_backward(q, k, x, hidden, readout, factors, column_block, first, second, signs, reads_entry,
                              reads_sign, slot_scale, desc, bias, cosines, sines, row_ptr, source_row, offset, target_row,
                              reverse_ptr, reverse_slots, out, lse, row_ptr_cpu, reverse_ptr_cpu, logits)
        ctx.scale, ctx.n_longitude, ctx.workspace_bytes, ctx.build_table = scale, n_longitude, workspace_bytes, build_table
        return out  # type: ignore[no-any-return]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: Tensor) -> tuple:  # type: ignore[override]
        (q, k, x, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale,
         desc, bias, cosines, sines, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, out, lse, row_ptr_cpu,
         reverse_ptr_cpu, logits) = ctx.saved_tensors
        ext = extension(cuda=q.is_cuda)
        gen = Generation(hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale)
        table = table_from_generation(gen, int(x.shape[-1]), first.numel() // int(x.shape[-1])) if ctx.build_table else x.new_zeros(0)
        with torch.profiler.record_function("gm::stencil/fused_attend_backward"):
            dq, dk, dx, dmatrices, dhidden, dreadout = ext.attend_backward(
                grad_out.contiguous(), q, k, x, out, lse, desc, bias, cosines, sines, ctx.scale, row_ptr, source_row, offset,
                target_row, reverse_ptr, reverse_slots, ctx.n_longitude, table, hidden, readout, factors, column_block, first,
                second, signs, reads_entry, reads_sign, slot_scale, row_ptr_cpu, reverse_ptr_cpu, ctx.workspace_bytes, logits)
        if ctx.build_table:
            dhidden, dreadout = table_adjoint(dmatrices, gen)
        return (dq, dk, dx, dhidden, dreadout, *([None] * 25))


class Aggregate(torch.autograd.Function):
    """The stencil convolution's aggregation as one differentiable op on ``x`` and the provider's inputs."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, hidden: Tensor, readout: Tensor, factors: Tensor, column_block: Tensor,
                first: Tensor, second: Tensor, signs: Tensor, reads_entry: Tensor, reads_sign: Tensor, slot_scale: Tensor,
                row_ptr: Tensor, source_row: Tensor, offset: Tensor, target_row: Tensor, reverse_ptr: Tensor,
                reverse_slots: Tensor, n_longitude: int, row_ptr_cpu: Tensor, reverse_ptr_cpu: Tensor,
                workspace_bytes: int, build_table: bool) -> Tensor:
        ext = extension(cuda=x.is_cuda)
        gen = Generation(hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale)
        table = table_from_generation(gen, int(x.shape[-1]), first.numel() // int(x.shape[-1])) if build_table else x.new_zeros(0)
        with torch.profiler.record_function("gm::stencil/fused_aggregate"):
            out = ext.aggregate_forward(x, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude,
                                        table, hidden, readout, factors, column_block, first, second, signs, reads_entry,
                                        reads_sign, slot_scale, row_ptr_cpu)
        ctx.save_for_backward(x, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign,
                              slot_scale, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, row_ptr_cpu,
                              reverse_ptr_cpu)
        ctx.n_longitude, ctx.workspace_bytes, ctx.build_table = n_longitude, workspace_bytes, build_table
        return out  # type: ignore[no-any-return]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: Tensor) -> tuple:  # type: ignore[override]
        (x, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, row_ptr,
         source_row, offset, target_row, reverse_ptr, reverse_slots, row_ptr_cpu, reverse_ptr_cpu) = ctx.saved_tensors
        ext = extension(cuda=x.is_cuda)
        gen = Generation(hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale)
        table = table_from_generation(gen, int(x.shape[-1]), first.numel() // int(x.shape[-1])) if ctx.build_table else x.new_zeros(0)
        with torch.profiler.record_function("gm::stencil/fused_aggregate_backward"):
            dx, dmatrices, dhidden, dreadout = ext.aggregate_backward(
                grad_out.contiguous(), x, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, ctx.n_longitude,
                table, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale,
                row_ptr_cpu, reverse_ptr_cpu, ctx.workspace_bytes)
        if ctx.build_table:
            dhidden, dreadout = table_adjoint(dmatrices, gen)
        return (dx, dhidden, dreadout, *([None] * 19))


def attend(heads: Sequence[SO2Attention], plan: StencilPlan, queries: Tensor, keys: Tensor, source: Tensor,
           phases: AttentionPhases, field_type_attn: SO2FieldType, scale: float) -> Tensor:
    """The fused :func:`~gm_attention.nn.stencil_attention.attend`: ``(batch, n_heads, n_nodes, d_out)`` from the
    heads' stacked queries and keys ``(batch, n_heads, n_nodes, d_attn)``, the input field ``(batch, n_nodes, d_in)``,
    the layer's phases (:func:`~gm_attention.nn.stencil_attention.attention_phases`) and the heads' value kernels."""
    stencil = plan.stencil
    rev = reverse(stencil)
    kernels = [head.value for head in heads]
    for kernel in kernels:
        if not isinstance(kernel, SO2SteerableKernel):
            raise TypeError(f"The fused stencil attention needs steerable value kernels, got {type(kernel).__name__}.")
    gen = generation(kernels, stencil)
    save_logits = source.is_cuda and saves_logits(int(queries.shape[0]), int(queries.shape[1]), stencil.n_slots,
                                                  stencil.n_longitude, source.dtype)
    build_table = builds_table(len(kernels), stencil.n_slots, int(source.shape[-1]), kernels[0].field_type_out.dimension,
                               source.dtype)
    return Attend.apply(  # type: ignore[no-any-return]
        queries.contiguous(), keys.contiguous(), source.contiguous(), *gen, descriptor(field_type_attn),
        phases.bias.contiguous(), phases.cosines.contiguous(), phases.sines.contiguous(), float(scale),
        stencil.row_ptr, stencil.source_row, stencil.offset, rev.target_row, rev.reverse_ptr, rev.reverse_slots,
        stencil.n_longitude, rev.row_ptr_cpu, rev.reverse_ptr_cpu, WORKSPACE_MB * 2**20, save_logits, build_table,
    )


class DepthwiseAggregate(torch.autograd.Function):
    """The depthwise mix as one differentiable op on the field and the per-channel table."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, table: Tensor, partner: Tensor, row_ptr: Tensor, source_row: Tensor, offset: Tensor,
                target_row: Tensor, reverse_ptr: Tensor, reverse_slots: Tensor, n_longitude: int) -> Tensor:
        ext = extension(cuda=x.is_cuda)
        with torch.profiler.record_function("gm::stencil/fused_depthwise"):
            out = ext.depthwise_forward(x, table, partner, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots,
                                        n_longitude)
        ctx.save_for_backward(x, table, partner, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots)
        ctx.n_longitude = n_longitude
        return out  # type: ignore[no-any-return]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: Tensor) -> tuple:  # type: ignore[override]
        x, table, partner, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots = ctx.saved_tensors
        ext = extension(cuda=x.is_cuda)
        with torch.profiler.record_function("gm::stencil/fused_depthwise_backward"):
            dx, dtable = ext.depthwise_backward(grad_out.contiguous(), x, table, partner, row_ptr, source_row, offset, target_row,
                                                reverse_ptr, reverse_slots, ctx.n_longitude)
        return dx, dtable, *([None] * 8)


class DepthwiseTable(torch.autograd.Function):
    """The depthwise per-channel table ``(n_slots + 1, d, 2)`` from the radial heads' outputs, as one differentiable
    op on them (the slot weights and the geometry get no gradient)."""

    @staticmethod
    def forward(ctx: Any, real: Tensor, complex_: Tensor, weight: Tensor, transport: Tensor, phase: Tensor, kind: Tensor,
                freq: Tensor, column: Tensor, b_column: Tensor, d: int) -> Tensor:
        ext = extension(cuda=weight.is_cuda)
        with torch.profiler.record_function("gm::stencil/fused_depthwise_table"):
            table = ext.depthwise_table_forward(real, complex_, weight, transport, phase, kind, freq, column, b_column, d)
        ctx.save_for_backward(weight, transport, phase, kind, freq, column, b_column)
        ctx.widths = (int(real.shape[1]), int(complex_.shape[1]))
        return table  # type: ignore[no-any-return]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_table: Tensor) -> tuple:  # type: ignore[override]
        weight, transport, phase, kind, freq, column, b_column = ctx.saved_tensors
        ext = extension(cuda=weight.is_cuda)
        with torch.profiler.record_function("gm::stencil/fused_depthwise_table_backward"):
            dreal, dcomplex = ext.depthwise_table_backward(grad_table.contiguous(), weight, transport, phase, kind, freq, column,
                                                           b_column, *ctx.widths)
        return dreal, dcomplex, *([None] * 8)


def depthwise_table_from_heads(real: Tensor | None, complex_: Tensor | None, weight: Tensor, geometry: DepthwiseGeometry,
                               d: int) -> Tensor:
    """``(n_slots + 1, d, 2)`` by the table kernel: the per-channel weights of the depthwise mix from the real head's
    output ``(n_slots, a_0)`` and the complex head's ``(n_slots, sum 4 a_n)`` (either ``None`` when the type has no
    such copies), the slot weights ``c(v_s) w_s`` ``(n_slots,)`` and the cached geometry; the phantom row is zero.
    Differentiable with respect to the heads' outputs."""
    n_slots = int(weight.shape[0])
    real = weight.new_zeros(n_slots, 0) if real is None else real.contiguous()
    complex_ = weight.new_zeros(n_slots, 0) if complex_ is None else complex_.contiguous()
    return DepthwiseTable.apply(  # type: ignore[no-any-return]
        real, complex_, weight.contiguous(), geometry.transport, geometry.phase, geometry.kind, geometry.freq, geometry.column,
        geometry.b_column, d,
    )


_PARTNERS: dict[SO2FieldType, Tensor] = {}


def depthwise_partners(field_type: SO2FieldType) -> Tensor:
    """``(d,)`` int64 on the CPU: every channel's partner in the packed layout, itself for a scalar copy and the other
    half of its pair otherwise."""
    cached = _PARTNERS.get(field_type)
    if cached is not None:
        return cached
    n_scalar = field_type.multiplicity(0) if 0 in field_type else 0
    partners = list(range(n_scalar))
    for pair in range((field_type.dimension - n_scalar) // 2):
        partners += [n_scalar + 2 * pair + 1, n_scalar + 2 * pair]
    result = torch.tensor(partners, dtype=torch.int64)
    _PARTNERS[field_type] = result
    return result


def depthwise_table(scalar: Tensor | None, pairs: Tensor | None) -> Tensor:
    """``(n_slots + 1, d, 2)``: the per-channel weights of the depthwise mix from the tables of
    :func:`~gm_attention.nn.stencil_convolution.convolution_tables`: a scalar copy's coefficient on itself and 0 on
    its partner; for a pair copy with the real matrix ``D``, the real channel's ``(D[0, 0], D[0, 1])`` and the
    imaginary channel's ``(D[1, 1], D[1, 0])``, each weight on the channel itself first, then on its partner.
    Differentiable through the tables."""
    parts: list[Tensor] = []
    if scalar is not None:
        parts.append(torch.stack([scalar, torch.zeros_like(scalar)], -1))
    if pairs is not None:
        rows, n_pairs = pairs.shape[0], pairs.shape[1]
        real = torch.stack([pairs[..., 0, 0], pairs[..., 0, 1]], -1)
        imaginary = torch.stack([pairs[..., 1, 1], pairs[..., 1, 0]], -1)
        parts.append(torch.stack([real, imaginary], -2).reshape(rows, 2 * n_pairs, 2))
    if not parts:
        raise ValueError("A depthwise layer needs a scalar or a pair table.")
    return (torch.cat(parts, 1) if len(parts) > 1 else parts[0]).contiguous()


def depthwise(plan: StencilPlan, source: Tensor, table: Tensor, field_type: SO2FieldType) -> Tensor:
    """The fused depthwise :func:`~gm_attention.nn.stencil_convolution.aggregate`: ``(batch, n_nodes, d)`` from the
    input field ``(batch, n_nodes, d)`` and the per-channel table ``(n_slots + 1, d, 2)`` of
    :func:`depthwise_table_from_heads` or :func:`depthwise_table` (the phantom row included, the window and
    quadrature weight folded in); the caller divides by the row masses of a normalized layer, as the eager path
    does."""
    stencil = plan.stencil
    rev = reverse(stencil)
    return DepthwiseAggregate.apply(  # type: ignore[no-any-return]
        source.contiguous(), table.contiguous(), depthwise_partners(field_type), stencil.row_ptr, stencil.source_row,
        stencil.offset, rev.target_row, rev.reverse_ptr, rev.reverse_slots, stencil.n_longitude,
    )


def aggregate(kernel: SO2SteerableKernel, plan: StencilPlan, source: Tensor, weight: Tensor) -> Tensor:
    """The fused :func:`~gm_attention.nn.stencil_convolution.aggregate` of a general convolution: ``(batch,
    n_nodes, d_out)`` from the input field ``(batch, n_nodes, d_in)`` with the per-slot weight ``c(v_s) w_s``
    folded into the matrices; the caller divides by the row masses of a normalized layer, as the eager path."""
    stencil = plan.stencil
    rev = reverse(stencil)
    gen = generation([kernel], stencil, slot_scale=weight)
    build_table = builds_table(1, stencil.n_slots, int(source.shape[-1]), kernel.field_type_out.dimension, source.dtype)
    return Aggregate.apply(  # type: ignore[no-any-return]
        source.contiguous(), *gen, stencil.row_ptr, stencil.source_row, stencil.offset, rev.target_row,
        rev.reverse_ptr, rev.reverse_slots, stencil.n_longitude, rev.row_ptr_cpu, rev.reverse_ptr_cpu, WORKSPACE_MB * 2**20,
        build_table,
    )
