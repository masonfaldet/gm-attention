"""Profiling a model's training step through its evaluation paths, batch by batch, against the direct path.

A layer of this library can run through several implementations of the same function. The profiler names five
**paths** (:class:`PathConfig`), each a setting of the module constants the fast paths read at import
(``kernels.FACTORED``, ``fused_factored.MODE``, ``fused_attention.MODE``) plus whether the run hands the model its
stencil plans:

==========================  ===========  =================  ===================  ==========================
path                        ``FACTORED``  ``fused_factored``  ``fused_attention``  geometry
==========================  ===========  =================  ===================  ==========================
``direct``                  off          ``"0"``            ``"0"``              graph
``factored``                on           ``"0"``            ``"0"``              graph
``factor-fused``            on           on                 on                   graph
``stencil``                 off          ``"0"``            ``"0"``              stencil plans, graph rest
``stencil+factor-fused``    on           on                 ``"0"``              stencil plans, fused rest
==========================  ===========  =================  ===================  ==========================

"on" is ``"cpu"`` on a CPU (the extensions' CPU drivers, as the tests run them) and ``"1"`` on CUDA. The
``direct`` path is the reference. :func:`switched` sets a path's constants for the duration of a block and restores
them on exit, also when the block raises; on request it counts the calls into each fused entry point
(:data:`FUSED_ENTRY_POINTS`), so a fused path whose kernels declined a call (and ran native code) shows it.

**The measurement** (:func:`profile_paths`). The weights are fixed: the model is built once and never updated, so
every path evaluates the same function on the same batch. For each batch ``b = 1 ... B`` and each path ``p`` in
order, the released training step runs in train mode with autograd on: the forward (the step's loss) and the
backward are timed separately with the device synchronized, and on CUDA the peak allocation ``M`` and the
allocation before the forward ``m0`` are read. The model's output ``y`` is captured by a forward hook on the
top-level module; ``y``, the loss ``L`` and every parameter's gradient ``g_k`` are copied to the host after the
backward, outside the timed regions. The direct path's copies are the batch's reference; every other path is
compared with it at once:

    D_out  = max_i |y_i - y_ref,i|,          relative to max_i |y_ref,i|
    D_loss = |L - L_ref|,                    relative to |L_ref|
    D_grad = max_k max_j |g_kj - g_ref,kj|,  relative to max_k max_j |g_ref,kj|
    r_k    = max_j |g_kj - g_ref,kj| / max_j |g_ref,kj|, the worst parameter k* = argmax_k r_k

with ``|.|`` the modulus for complex tensors, every difference taken after upcasting to float64 (complex128),
``0 / 0 = 0`` and ``x / 0 = inf``. Each difference is maximized over **all** ``B`` batches and reported with the
1-based batch index where it first peaked. Times are the median and mean over batches ``w+1 ... B`` (the first
``w`` are warm-up: extension builds, allocator growth), memory the maximum over the same batches. Only the
activations (``M - m0``) compare paths: ``M`` and ``m0`` include state other paths built earlier in the same batch
(graph edges, tiled unions, fused geometry caches). The projected epoch is ``(median t_fwd + median t_bwd) * E``
for ``E`` steps per epoch, and :func:`batch_count` gives ``B = ceil(f * E)`` for an epoch fraction ``f``.

A path that raises (out of memory, an extension that does not build, any exception) is marked failed at that batch
and skipped from then on; its measurement ran in a helper frame of its own, so its graph and activations are
released before the next path runs. A failed or unavailable ``direct`` leaves every difference unavailable.

**The component breakdown.** After the timed batches, each path that completed runs one more step on the first
batch under :mod:`torch.profiler`, with ``record_function`` scopes on the model's components (:func:`scoped`,
through removable forward hooks, also around a ``forward_chunked``). The Chrome trace is saved, and
:func:`summarize_trace` attributes every kernel launch, its device time and every CPU-side op to the innermost
component scope on its thread (an exact sweep over the spans), launches outside every scope to ``(unscoped)``:
the backward, the loss, and the recomputation inside checkpointed closures that call no scoped module. The scopes'
post-hooks are registered with ``always_call=True``, so a scope closes even where checkpointing's early stop
raises inside a recomputed module. :func:`fold_scopes` sums the scopes into the rows an arm reports.

The entry points ``experiments.shallow_water_paper.profile_paths`` (single-level and depth-1) and
``experiments.stanford_2d3ds.profile_paths`` (SegFormer) build the arms as their ``train.py`` does and write
:func:`format_report` to the terminal, ``summary.json`` (:func:`write_summary`, with :func:`provenance`) and one
trace per path. Tested in ``tests/experiments/test_profiling.py``.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import gc
import json
import math
import statistics
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, record_function
from torch.utils.hooks import RemovableHandle

from gm_attention.nn import fused_attention, fused_factored, kernels
from gm_attention.representations.field_type import SO2FeatureField
from gm_attention.training.provenance import code_revision, runtime_switches

#: A fused kernel's entry point: the module and the function's name in it.
FusedEntry = tuple[ModuleType, str]


class PathUnavailable(Exception):
    """Raised by a run builder for a path the arm has no implementation of; the message is the reason."""


@dataclass(frozen=True)
class PathConfig:
    """One way of evaluating a model: the fast-path switches it sets and whether it runs on stencil plans.

    ``factored`` sets ``kernels.FACTORED``; ``fused_factored`` and ``fused_attention`` switch the two fused modes
    on (``"cpu"`` on a CPU, ``"1"`` on CUDA, see :func:`switch_states`); ``stencil`` tells the arm's run builder
    to hand the model its stencil plans, so same-grid operators run on the dense fixed-grid layout and only the
    operators between grids stay on the graph, where the switches act.
    """

    name: str
    factored: bool = False
    fused_factored: bool = False
    fused_attention: bool = False
    stencil: bool = False

    @property
    def description(self) -> str:
        """The geometry and the switches in words, e.g. ``"graph, factored, fused factored, fused attention"``."""
        parts = ["stencil plans" if self.stencil else "graph"]
        if self.factored:
            parts.append("factored")
        if self.fused_factored:
            parts.append("fused factored")
        if self.fused_attention:
            parts.append("fused attention")
        return ", ".join(parts)


#: The reference path: the graph path in eager PyTorch, every fast path off.
DIRECT = PathConfig("direct")
#: The steerable kernels in the factored order.
FACTORED = PathConfig("factored", factored=True)
#: The full fast graph path a training run would use: factored, the fused factored kernel and fused attention.
FACTOR_FUSED = PathConfig("factor-fused", factored=True, fused_factored=True, fused_attention=True)
#: Same-grid operators on their stencil plans, the operators between grids on the direct graph path.
STENCIL = PathConfig("stencil", stencil=True)
#: The stencil path with the operators between grids factored and fused (the SegFormer's merges).
STENCIL_FACTOR_FUSED = PathConfig("stencil+factor-fused", factored=True, fused_factored=True, stencil=True)
#: The paths every arm runs by default.
DEFAULT_PATHS: tuple[PathConfig, ...] = (DIRECT, FACTORED, FACTOR_FUSED, STENCIL)
#: The paths of a model with operators between grids, selectable through ``--paths``.
MULTI_GRID_PATHS: tuple[PathConfig, ...] = (*DEFAULT_PATHS, STENCIL_FACTOR_FUSED)

#: The functions the layers call to enter a fused kernel; counted while a path runs with ``count=True``.
FUSED_ENTRY_POINTS: tuple[FusedEntry, ...] = (
    (fused_factored, "forward"),
    (fused_factored, "forward_aggregated"),
    (fused_attention, "softmax"),
    (fused_attention, "softmax_head"),
    (fused_attention, "forward_depthwise"),
)


def _on_mode(device: torch.device) -> str:
    """A fused mode that is on: the CPU drivers on a CPU, the CUDA kernels otherwise."""
    return "cpu" if device.type == "cpu" else "1"


def _entry_key(module: ModuleType, name: str) -> str:
    """``"<module>.<name>"``, the module by its last dotted component."""
    return f"{module.__name__.rsplit('.', 1)[-1]}.{name}"


def switch_states(config: PathConfig, device: torch.device) -> dict[str, object]:
    """The values :func:`switched` sets for ``config`` on ``device``.

    Returns
    -------
    dict
        ``{"factored": bool, "fused_factored": "0" | "1" | "cpu", "fused_attention": ..., "stencil": bool}``.
    """
    on = _on_mode(device)
    return {
        "factored": config.factored,
        "fused_factored": on if config.fused_factored else "0",
        "fused_attention": on if config.fused_attention else "0",
        "stencil": config.stencil,
    }


def _counting(counts: dict[str, int], key: str, function: Callable[..., object]) -> Callable[..., object]:
    """``function`` with every call counted in ``counts[key]``."""

    @functools.wraps(function)
    def counted(*args: object, **kwargs: object) -> object:
        counts[key] += 1
        return function(*args, **kwargs)

    return counted


@contextlib.contextmanager
def switched(config: PathConfig, device: torch.device, *, count: bool = True) -> Iterator[dict[str, int]]:
    """Set ``kernels.FACTORED``, ``fused_factored.MODE`` and ``fused_attention.MODE`` to :func:`switch_states`.

    With ``count``, every :data:`FUSED_ENTRY_POINTS` function is replaced by a counting wrapper for the duration.
    Yields the counters keyed ``"<module>.<name>"`` (every key, zero initially; they stay zero without ``count``,
    when the entry points are the original functions). The three constants and the original functions are
    restored on exit, also when the body raises.
    """
    states = switch_states(config, device)
    saved = (kernels.FACTORED, fused_factored.MODE, fused_attention.MODE)
    originals = [(module, name, getattr(module, name)) for module, name in FUSED_ENTRY_POINTS]
    counts = {_entry_key(module, name): 0 for module, name in FUSED_ENTRY_POINTS}
    try:
        kernels.FACTORED = bool(states["factored"])
        fused_factored.MODE = str(states["fused_factored"])
        fused_attention.MODE = str(states["fused_attention"])
        if count:
            for module, name, function in originals:
                setattr(module, name, _counting(counts, _entry_key(module, name), function))
        yield counts
    finally:
        kernels.FACTORED, fused_factored.MODE, fused_attention.MODE = saved
        if count:
            for module, name, function in originals:
                setattr(module, name, function)


def select_paths(
    available: Sequence[PathConfig], names: Sequence[str] | None, default: Sequence[PathConfig]
) -> list[PathConfig]:
    """``default`` when ``names`` is None or empty, else the named paths in the given order, ``direct`` first.

    ``direct`` is moved to the front, or added there if it is not named, since every difference needs it.

    Raises
    ------
    ValueError
        For a name not in ``available`` (the message lists the choices) and for a name given twice.
    """
    if not names:
        return list(default)
    by_name = {config.name: config for config in available}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"unknown path(s) {unknown}; choose from {[p.name for p in available]}.")
    repeated = sorted({name for name in names if list(names).count(name) > 1})
    if repeated:
        raise ValueError(f"each path may be named once, got {list(names)} with {repeated} more than once.")
    return [by_name.get(DIRECT.name, DIRECT), *(by_name[name] for name in names if name != DIRECT.name)]


def batch_count(fraction: float, steps_per_epoch: int) -> int:
    """``B = ceil(f * E)`` with ``f`` taken as the exact decimal it is written as (``Fraction(str(fraction))``).

    Raises
    ------
    ValueError
        Unless ``0 < fraction <= 1`` and ``steps_per_epoch >= 1``.
    """
    if steps_per_epoch < 1:
        raise ValueError(f"steps_per_epoch must be at least 1, got {steps_per_epoch}.")
    exact = Fraction(str(fraction))
    if not 0 < exact <= 1:
        raise ValueError(f"fraction must satisfy 0 < fraction <= 1 (more than one epoch leaves epoch 0's loader), got {fraction}.")
    return math.ceil(exact * steps_per_epoch)


# ---------------------------------------------------------------- scopes and traces

#: Where a scoped module keeps the ``record_function`` of the call in flight.
_IN_FLIGHT = "_profile_scope"
#: Where a scoped module keeps its :class:`ScopeHandle`, the marker that it is scoped.
_HANDLE = "_profile_scope_handle"
#: Where a scoped module keeps an instance-level ``forward_chunked`` that the wrapper replaced, if it had one.
_SHADOWED_CHUNKED = "_profile_scope_chunked"
#: The scope of a point outside every component span.
_UNSCOPED = "(unscoped)"


def _exit_in_flight(module: nn.Module) -> None:
    """Close the scope a call of ``module`` still holds open, if any."""
    scope = module.__dict__.pop(_IN_FLIGHT, None)
    if scope is not None:
        scope.__exit__(None, None, None)


@dataclass(frozen=True)
class ScopeHandle:
    """What :func:`scoped` installed on a module, and how to take it off again."""

    module: nn.Module
    name: str
    hooks: tuple[RemovableHandle, RemovableHandle]
    wrapped_chunked: bool

    def remove(self) -> None:
        """Remove both hooks, restore the class's ``forward_chunked`` if it was wrapped, exit any scope still in
        flight on the module and clear its marker; idempotent."""
        for hook in self.hooks:
            hook.remove()
        state = self.module.__dict__
        if state.get(_HANDLE) is not self:
            return  # already removed (and possibly scoped anew since)
        if self.wrapped_chunked:
            state.pop("forward_chunked", None)
            if _SHADOWED_CHUNKED in state:
                state["forward_chunked"] = state.pop(_SHADOWED_CHUNKED)
        _exit_in_flight(self.module)
        del state[_HANDLE]


def scoped(module: nn.Module, name: str) -> ScopeHandle:
    """A ``record_function(name)`` scope around every call of ``module`` and of its ``forward_chunked``.

    The scope opens in a forward pre-hook and closes in a forward hook registered with ``always_call=True``, so it
    closes also when the forward raises: checkpointing's early stop raises ``_StopRecomputationError`` inside a
    recomputed module once the last tensor the backward needs exists, and nested scopes then close in LIFO order
    as the exception propagates. As a defense the pre-hook first closes a stale scope the module still holds. A
    layer driven through ``forward_chunked`` (the shallow-water arms' chunked training) never passes through
    ``__call__``, so that entry point is wrapped on the instance as well. Several modules may share a name (a
    feed-forward path of a few layers); their launches sum under it.

    Returns
    -------
    ScopeHandle
        Whose :meth:`~ScopeHandle.remove` takes the hooks and the wrapper off again.

    Raises
    ------
    ValueError
        If ``module`` already carries a profile scope.
    """
    existing = module.__dict__.get(_HANDLE)
    if existing is not None:
        raise ValueError(f"module {type(module).__name__} already carries the profile scope {existing.name!r}.")

    def enter(mod: nn.Module, inputs: tuple[Any, ...]) -> None:
        _exit_in_flight(mod)
        scope = record_function(name)
        scope.__enter__()
        mod.__dict__[_IN_FLIGHT] = scope

    def leave(mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        _exit_in_flight(mod)

    pre = module.register_forward_pre_hook(enter)
    post = module.register_forward_hook(leave, always_call=True)
    original = getattr(module, "forward_chunked", None)
    wrapped = callable(original)
    if wrapped:
        if "forward_chunked" in module.__dict__:
            module.__dict__[_SHADOWED_CHUNKED] = module.__dict__["forward_chunked"]

        @functools.wraps(original)  # type: ignore[arg-type]
        def forward_chunked(*args: Any, **kwargs: Any) -> Any:
            with record_function(name):
                return original(*args, **kwargs)  # type: ignore[misc]

        module.__dict__["forward_chunked"] = forward_chunked
    handle = ScopeHandle(module=module, name=name, hooks=(pre, post), wrapped_chunked=wrapped)
    module.__dict__[_HANDLE] = handle
    return handle


@dataclass(frozen=True)
class ComponentScopes:
    """An arm's components: how to scope a model, which scope names are components, and how they fold into rows."""

    scope_model: Callable[[nn.Module], list[ScopeHandle]]
    is_component: Callable[[str], bool]
    fold: Callable[[str], str]


def summarize_trace(trace: dict[str, Any] | Path, *, is_component: Callable[[str], bool]) -> dict[str, Any]:
    """Launches, device time and CPU ops per innermost component scope of a Chrome trace.

    Only complete events (``"ph": "X"``) count. A ``user_annotation`` that ``is_component`` accepts is a component
    span (the layers' own scopes and the ``step`` scope are not, or they would win as the innermost); a
    ``cudaLaunchKernel*`` (runtime) or ``cuLaunchKernel*`` (driver, e.g. Triton) event is a launch, a
    ``cudaMemcpyAsync*`` or ``cudaMemsetAsync*`` a transfer, a ``cpu_op`` a CPU-side op; ``kernel``,
    ``gpu_memcpy`` and ``gpu_memset`` events carry the device time, matched to the issuing call by correlation id.

    Each point belongs to the innermost span containing it on its thread, found by a sweep: span starts, points
    and span ends sorted by ``(ts, order, -dur)`` with starts before points before ends at one timestamp, so a
    point on a span's boundary belongs to it, and the longer of two spans opening together opens first. The open
    spans are a list; a point's scope is the last one opened, or ``(unscoped)``. The sweep is exact for nested
    or disjoint spans at any depth.

    Returns
    -------
    dict
        ``"launches"``, ``"device_time_us"``, ``"cpu_ops"`` (scope -> value), ``"total_launches"``,
        ``"total_transfers"``, ``"transfer_time_us"``, ``"total_device_time_us"``, ``"total_cpu_ops"``.
    """
    data = trace if isinstance(trace, dict) else json.loads(Path(trace).read_text())
    spans: dict[Any, list[tuple[float, float, str]]] = collections.defaultdict(list)
    points: dict[Any, list[tuple[float, str, int]]] = collections.defaultdict(list)
    device: dict[int, float] = {}
    for event in data["traceEvents"]:
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat", ""), event.get("name", "")
        tid, ts, duration = event.get("tid", 0), float(event["ts"]), float(event.get("dur", 0.0))
        correlation = int(event.get("args", {}).get("correlation", -1))
        if category == "user_annotation":
            if is_component(name):
                spans[tid].append((ts, duration, name))
        elif category in ("cuda_runtime", "cuda_driver") and name.startswith(("cudaLaunchKernel", "cuLaunchKernel")):
            points[tid].append((ts, "launch", correlation))
        elif category == "cuda_runtime" and name.startswith(("cudaMemcpyAsync", "cudaMemsetAsync")):
            points[tid].append((ts, "transfer", correlation))
        elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
            device[correlation] = device.get(correlation, 0.0) + duration
        elif category == "cpu_op":
            points[tid].append((ts, "cpu_op", correlation))

    launches: collections.Counter[str] = collections.Counter()
    device_time: collections.defaultdict[str, float] = collections.defaultdict(float)
    cpu_ops: collections.Counter[str] = collections.Counter()
    totals = {"launch": 0, "transfer": 0, "cpu_op": 0}
    transfer_time = 0.0
    start, point, end = 0, 1, 2
    for tid in set(spans) | set(points):
        timeline: list[tuple[float, int, float, int]] = []  # (ts, order, -dur, index into spans or points)
        for index, (ts, duration, _) in enumerate(spans.get(tid, [])):
            timeline.append((ts, start, -duration, index))
            timeline.append((ts + duration, end, -duration, index))
        for index, (ts, _, _) in enumerate(points.get(tid, [])):
            timeline.append((ts, point, 0.0, index))
        timeline.sort()
        names = [name for _, _, name in spans.get(tid, [])]
        open_spans: list[int] = []
        for _, order, _, index in timeline:
            if order == start:
                open_spans.append(index)
            elif order == end:
                open_spans.remove(index)
            else:
                _, kind, correlation = points[tid][index]
                scope = names[open_spans[-1]] if open_spans else _UNSCOPED
                totals[kind] += 1
                if kind == "cpu_op":
                    cpu_ops[scope] += 1
                    continue
                if kind == "launch":
                    launches[scope] += 1
                else:
                    transfer_time += device.get(correlation, 0.0)
                device_time[scope] += device.get(correlation, 0.0)
    return {
        "launches": dict(launches),
        "device_time_us": dict(device_time),
        "cpu_ops": dict(cpu_ops),
        "total_launches": totals["launch"],
        "total_transfers": totals["transfer"],
        "transfer_time_us": transfer_time,
        "total_device_time_us": sum(device.values()),
        "total_cpu_ops": totals["cpu_op"],
    }


def fold_scopes(counts: Mapping[str, float], folder: Callable[[str], str]) -> dict[str, float]:
    """Sum ``counts`` per ``folder(scope)``."""
    folded: collections.defaultdict[str, float] = collections.defaultdict(float)
    for scope, value in counts.items():
        folded[folder(scope)] += value
    return dict(folded)


class ComponentRow(NamedTuple):
    """One folded component of the profiled step."""

    #: Kernel launches attributed to the component.
    launches: int
    #: Device time of those launches and the transfers issued in the component, milliseconds.
    device_ms: float
    #: CPU-side operators dispatched in the component.
    cpu_ops: int


@dataclass(frozen=True)
class ComponentSummary:
    """The profiled step of one path, attributed to the arm's folded components."""

    #: The profiled step's wall time in seconds, profiler overhead included.
    wall_seconds: float
    total_launches: int
    total_transfers: int
    transfer_ms: float
    total_device_ms: float
    total_cpu_ops: int
    #: Folded families, ``(unscoped)`` included.
    rows: dict[str, ComponentRow]
    #: The saved Chrome trace.
    trace: Path


# ---------------------------------------------------------------- results


class TimeStats(NamedTuple):
    """Wall times over the batches after the warm-up."""

    #: Seconds.
    median: float
    #: Seconds.
    mean: float
    #: Batches the statistics cover.
    count: int


class Peak(NamedTuple):
    """A maximum over batches and the 1-based batch where it was first reached."""

    value: float
    batch: int


@dataclass(frozen=True)
class Difference:
    """A difference against the direct path, absolute and relative, each at its peak batch."""

    absolute: Peak
    relative: Peak


@dataclass(frozen=True)
class WorstParameter:
    """The parameter with the largest per-parameter relative gradient difference, at its peak batch."""

    name: str
    relative: float
    batch: int


#: A path's outcome: completed, failed at some batch (or while building), or not implemented for the arm.
PathStatus = Literal["ok", "failed", "not available"]


@dataclass
class PathResult:
    """Everything reported for one path."""

    config: PathConfig
    status: PathStatus = "ok"
    error: str | None = None
    #: The 1-based batch the path failed in; None if it failed while building or did not fail.
    error_batch: int | None = None
    completed_batches: int = 0
    forward: TimeStats | None = None
    backward: TimeStats | None = None
    #: Bytes: the maximum of the peak allocation ``M`` (CUDA only).
    peak_memory: int | None = None
    #: Bytes: the maximum of ``M - m0``; the only memory figure that compares paths.
    activation_memory: int | None = None
    #: Bytes: the maximum of the allocation before the forward ``m0`` (other paths' state included).
    baseline_memory: int | None = None
    #: None for direct and whenever no comparison exists.
    output: Difference | None = None
    loss: Difference | None = None
    gradient: Difference | None = None
    worst_parameter: WorstParameter | None = None
    projected_epoch_minutes: float | None = None
    #: Calls into each fused entry point during the path's batch 1, nonzero counts only.
    fused_calls: dict[str, int] = field(default_factory=dict)
    components: ComponentSummary | None = None
    #: Why the component step failed, if it did.
    component_error: str | None = None


@dataclass
class ProfileResult:
    """The paths' results and the run's batch counts."""

    paths: list[PathResult]
    n_batches: int
    warmup: int
    steps_per_epoch: int
    #: Why the differences are unavailable, if they are.
    reference_error: str | None = None


# ---------------------------------------------------------------- the loop


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _flat(output: object) -> Tensor:
    """A captured output as one ``(nodes, channels)`` tensor: a field packed (``to_flat``) with any leading batch
    axes folded into the node axis sample-major (so a batched call and the samples' single calls compare), a
    tensor likewise."""
    if isinstance(output, SO2FeatureField):
        return output.to_flat().reshape(-1, output.field_type.dimension)
    if isinstance(output, Tensor):
        return output.reshape(-1, output.shape[-1]) if output.ndim >= 2 else output
    raise TypeError(f"the model's output must be an SO2FeatureField or a Tensor to be compared, got {type(output).__name__}.")


def _host(t: Tensor) -> Tensor:
    """A detached host copy."""
    return t.detach().to("cpu", copy=True)


def _named_gradients(model: nn.Module) -> dict[str, Tensor]:
    """Every trainable parameter's gradient on the host, in ``named_parameters`` order; a missing one as zeros."""
    return {
        name: _host(parameter.grad) if parameter.grad is not None else torch.zeros_like(parameter, device="cpu")
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _error_text(error: BaseException) -> str:
    """``"<type>: <first line of the message, at most 200 characters>"``."""
    lines = str(error)[:200].splitlines()
    return f"{type(error).__name__}: {lines[0] if lines else ''}"


class _Measurement(NamedTuple):
    """One path on one batch: times, memory readings and host copies, nothing that holds the step's graph."""

    t_fwd: float
    t_bwd: float
    #: ``M``, the peak allocation (CUDA), None on a CPU.
    peak: int | None
    #: ``m0``, the allocation before the forward (CUDA), None on a CPU.
    baseline: int | None
    output: Tensor
    loss: float
    gradients: dict[str, Tensor]
    fused_calls: dict[str, int]


def _measure(
    config: PathConfig,
    run: Callable[[object], Tensor],
    batch: object,
    model: nn.Module,
    captured: list[object],
    device: torch.device,
    *,
    count: bool,
) -> _Measurement:
    """Run ``config`` on ``batch``: the timed forward and backward, then the host copies.

    The loss, the autograd graph and the activations are locals of this frame, so they are released when it
    returns or raises. Nothing but the synchronization runs inside the timed regions: the outputs the hook
    captured are only referenced there, and flattened and copied after the backward and the memory reading.
    """
    cuda = device.type == "cuda"
    baseline: int | None = None
    with switched(config, device, count=count) as counts:
        model.zero_grad(set_to_none=True)
        captured.clear()
        _synchronize(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        loss = run(batch)
        _synchronize(device)
        t_fwd = time.perf_counter() - start
        start = time.perf_counter()
        loss.backward()
        _synchronize(device)
        t_bwd = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if cuda else None
    if not captured:
        raise RuntimeError("the run did not call the model, so no output was captured.")
    with torch.no_grad():
        output = _host(torch.cat([torch.atleast_1d(_flat(o).detach()) for o in captured], dim=0))
    value = float(loss.detach())
    gradients = _named_gradients(model)
    captured.clear()
    model.zero_grad(set_to_none=True)
    return _Measurement(t_fwd, t_bwd, peak, baseline, output, value, gradients, {k: v for k, v in counts.items() if v})


def _exceeds(value: float, current: float) -> bool:
    """Whether ``value`` replaces the running maximum ``current``: strictly greater, or NaN over a number, so the
    first batch reaching the maximum is kept and a NaN difference is never hidden by a later finite one."""
    if math.isnan(value):
        return not math.isnan(current)
    return value > current


class _Comparison(NamedTuple):
    """One batch's differences of a path against the direct path (§2.3)."""

    output_abs: float
    output_rel: float
    loss_abs: float
    loss_rel: float
    gradient_abs: float
    gradient_rel: float
    worst_name: str
    worst_rel: float


def _compare(measurement: _Measurement, reference: tuple[Tensor, float, dict[str, Tensor]]) -> _Comparison:
    """The differences of §2.3; ``ValueError`` if the output's shape differs from the reference's."""
    y_ref, loss_ref, gradients_ref = reference
    y = measurement.output
    if y.shape != y_ref.shape:
        raise ValueError(f"output shape {tuple(y.shape)} differs from the reference's {tuple(y_ref.shape)}.")
    output_abs = max_abs_difference(y, y_ref)
    loss_abs = abs(measurement.loss - loss_ref)
    gradient_abs, gradient_rel, worst_name, worst_rel = gradient_difference(measurement.gradients, gradients_ref)
    return _Comparison(
        output_abs, ratio(output_abs, max_abs(y_ref)), loss_abs, ratio(loss_abs, abs(loss_ref)),
        gradient_abs, gradient_rel, worst_name, worst_rel,
    )


@dataclass
class _Accumulator:
    """One path's per-batch readings (index ``b - 1``; None for a batch not completed) and running peaks."""

    n_batches: int
    t_fwd: list[float | None] = field(default_factory=list)
    t_bwd: list[float | None] = field(default_factory=list)
    peak: list[int | None] = field(default_factory=list)
    baseline: list[int | None] = field(default_factory=list)
    activation: list[int | None] = field(default_factory=list)
    peaks: dict[str, Peak] = field(default_factory=dict)
    worst: WorstParameter | None = None

    def __post_init__(self) -> None:
        for readings in (self.t_fwd, self.t_bwd, self.peak, self.baseline, self.activation):
            readings.extend([None] * self.n_batches)

    def record(self, batch: int, measurement: _Measurement) -> None:
        index = batch - 1
        self.t_fwd[index], self.t_bwd[index] = measurement.t_fwd, measurement.t_bwd
        self.peak[index], self.baseline[index] = measurement.peak, measurement.baseline
        if measurement.peak is not None and measurement.baseline is not None:
            self.activation[index] = measurement.peak - measurement.baseline

    def update(self, batch: int, comparison: _Comparison) -> None:
        for key in ("output_abs", "output_rel", "loss_abs", "loss_rel", "gradient_abs", "gradient_rel"):
            value = float(getattr(comparison, key))
            if key not in self.peaks or _exceeds(value, self.peaks[key].value):
                self.peaks[key] = Peak(value, batch)
        if comparison.worst_name and (self.worst is None or _exceeds(comparison.worst_rel, self.worst.relative)):
            self.worst = WorstParameter(comparison.worst_name, comparison.worst_rel, batch)

    def difference(self, quantity: str) -> Difference | None:
        if f"{quantity}_abs" not in self.peaks:
            return None
        return Difference(absolute=self.peaks[f"{quantity}_abs"], relative=self.peaks[f"{quantity}_rel"])


def _validate_profile_arguments(
    paths: Sequence[PathConfig],
    *,
    n_batches: int,
    steps_per_epoch: int,
    warmup: int,
    components: ComponentScopes | None,
    trace_dir: Path | None,
) -> None:
    if not paths:
        raise ValueError("paths must hold at least one path, got an empty sequence.")
    if paths[0].name != DIRECT.name:
        raise ValueError(f"paths[0] must be the reference path 'direct', got {paths[0].name!r}.")
    names = [config.name for config in paths]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"paths must name each path once, got {names} with {repeated} more than once.")
    if warmup < 0:
        raise ValueError(f"warmup must be at least 0, got {warmup}.")
    if n_batches <= warmup:
        raise ValueError(
            f"n_batches must exceed warmup so that some batch is timed, got n_batches={n_batches} and warmup={warmup}."
        )
    if n_batches > steps_per_epoch:
        raise ValueError(
            "n_batches must not exceed steps_per_epoch (the batches come from one epoch), "
            f"got n_batches={n_batches} and steps_per_epoch={steps_per_epoch}."
        )
    if components is not None and trace_dir is None:
        raise ValueError("components needs trace_dir for the Chrome traces, got trace_dir=None.")


def _component_step(
    config: PathConfig,
    run: Callable[[object], Tensor],
    batch: object,
    model: nn.Module,
    device: torch.device,
    components: ComponentScopes,
    trace_dir: Path,
) -> ComponentSummary:
    """One more step of ``config`` on ``batch`` under the profiler, with the arm's components scoped.

    Checkpointing's early stop stays as in training; the scopes close where it raises (:func:`scoped`).
    """
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with switched(config, device, count=False):
        handles = components.scope_model(model)
        try:
            model.zero_grad(set_to_none=True)
            _synchronize(device)
            with torch.profiler.profile(activities=activities, record_shapes=False, profile_memory=False) as prof:
                start = time.perf_counter()
                with record_function("step"):
                    run(batch).backward()
                _synchronize(device)
                wall = time.perf_counter() - start
            trace = trace_dir / f"trace_{config.name}.json"
            trace_dir.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(trace))
            summary = summarize_trace(trace, is_component=components.is_component)
        finally:
            for handle in handles:
                handle.remove()
            model.zero_grad(set_to_none=True)
    launches = fold_scopes(summary["launches"], components.fold)
    device_us = fold_scopes(summary["device_time_us"], components.fold)
    cpu_ops = fold_scopes(summary["cpu_ops"], components.fold)
    rows = {
        family: ComponentRow(int(launches.get(family, 0)), device_us.get(family, 0.0) / 1e3, int(cpu_ops.get(family, 0)))
        for family in sorted(set(launches) | set(device_us) | set(cpu_ops))
    }
    return ComponentSummary(
        wall_seconds=wall,
        total_launches=int(summary["total_launches"]),
        total_transfers=int(summary["total_transfers"]),
        transfer_ms=float(summary["transfer_time_us"]) / 1e3,
        total_device_ms=float(summary["total_device_time_us"]) / 1e3,
        total_cpu_ops=int(summary["total_cpu_ops"]),
        rows=rows,
        trace=trace,
    )


def _reference_error(direct: PathResult) -> str:
    if direct.status == "not available":
        return f"the reference path direct is not available here ({direct.error}), so no difference is reported."
    where = "while building" if direct.error_batch is None else f"at batch {direct.error_batch}"
    return f"the reference path direct failed {where} ({direct.error}), so no difference is reported."


def profile_paths(
    paths: Sequence[PathConfig],
    build_run: Callable[[PathConfig], Callable[[object], Tensor]],
    model: nn.Module,
    batches: Iterable[object],
    *,
    n_batches: int,
    steps_per_epoch: int,
    warmup: int,
    device: torch.device,
    components: ComponentScopes | None = None,
    trace_dir: Path | None = None,
) -> ProfileResult:
    """Run every path on each of the first ``n_batches`` batches and compare it with the direct path at once.

    The model is put in train mode before the loop and again before the component step. ``build_run(config)``
    is called once per path, inside ``switched(config, device, count=False)``, and returns ``run(batch) -> loss``
    (a 0-dim tensor), or raises :class:`PathUnavailable`. ``batches`` is consumed lazily, each batch used by every
    path before the next is drawn. One forward hook on ``model`` captures its outputs, in call order, for the
    whole loop (references only: nothing is added to the timed forward). The fused-call counters are installed
    for batch 1 only, a warm-up batch at the default ``warmup``. A path that raises is failed from that batch on
    and the next path finds its graph released; a failed or unavailable ``direct`` leaves every difference
    unavailable (``reference_error``). ``components`` with ``trace_dir`` adds the component step, one profiled
    step per completed path on the first batch, its trace written to ``trace_dir / f"trace_{name}.json"``; a
    failure there sets the path's ``component_error`` and leaves its status alone.

    Parameters
    ----------
    paths
        The paths in run order, ``direct`` first.
    build_run
        The run of each path: the released training step's loss on a batch.
    model
        The top-level module the runs call; its outputs are compared and its parameters' gradients.
    batches
        The training loader's batches in epoch order, already on ``device``.
    n_batches, steps_per_epoch, warmup
        ``B``, ``E`` and ``w``.
    device
        Where the model runs; memory is read on CUDA only.
    components, trace_dir
        The arm's component scopes and where the traces go; either None skips the component step.

    Returns
    -------
    ProfileResult
        The reductions of §2.4 per path.

    Raises
    ------
    ValueError
        When ``paths`` is empty, does not start with ``direct`` or repeats a name; ``warmup < 0``;
        ``n_batches <= warmup``; ``n_batches > steps_per_epoch``; ``components`` is given without ``trace_dir``;
        the batches run out before ``n_batches``.
    """
    _validate_profile_arguments(
        paths, n_batches=n_batches, steps_per_epoch=steps_per_epoch, warmup=warmup, components=components,
        trace_dir=trace_dir,
    )
    model.train()
    results = {config.name: PathResult(config) for config in paths}
    runs: dict[str, Callable[[object], Tensor]] = {}
    for config in paths:
        result = results[config.name]
        try:
            with switched(config, device, count=False):
                runs[config.name] = build_run(config)
        except PathUnavailable as error:
            result.status, result.error = "not available", str(error)
        except Exception as error:
            result.status, result.error = "failed", _error_text(error)

    accumulators = {config.name: _Accumulator(n_batches) for config in paths}
    captured: list[object] = []
    hook = model.register_forward_hook(lambda module, inputs, output: captured.append(output))
    reference_ok = DIRECT.name in runs
    first_batch: object = None
    drawn = 0
    try:
        for b, batch in enumerate(batches, start=1):
            drawn = b
            if b == 1:
                first_batch = batch
            reference: tuple[Tensor, float, dict[str, Tensor]] | None = None
            for config in paths:
                result = results[config.name]
                if result.status != "ok":
                    continue
                failure: str | None = None
                comparison: _Comparison | None = None
                try:
                    measurement = _measure(config, runs[config.name], batch, model, captured, device, count=(b == 1))
                    if config.name != DIRECT.name and reference_ok and reference is not None:
                        comparison = _compare(measurement, reference)
                except Exception as error:  # one path's failure: keep only the text
                    failure = _error_text(error)
                if failure is not None:  # outside the except block: the traceback and its frames are gone
                    result.status, result.error, result.error_batch = "failed", failure, b
                    if config.name == DIRECT.name:
                        reference_ok = False
                    captured.clear()
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue
                if b == 1:
                    result.fused_calls = measurement.fused_calls
                accumulator = accumulators[config.name]
                accumulator.record(b, measurement)
                result.completed_batches += 1
                if config.name == DIRECT.name:
                    reference = (measurement.output, measurement.loss, measurement.gradients)
                elif comparison is not None:
                    accumulator.update(b, comparison)
                del measurement
            if b == n_batches:
                break
        if drawn < n_batches:
            raise ValueError(f"the batches ran out after {drawn} of n_batches={n_batches}.")
    finally:
        hook.remove()

    for config in paths:
        result, accumulator = results[config.name], accumulators[config.name]
        result.forward = time_statistics(accumulator.t_fwd, warmup)
        result.backward = time_statistics(accumulator.t_bwd, warmup)
        result.peak_memory = memory_peak(accumulator.peak, warmup)
        result.activation_memory = memory_peak(accumulator.activation, warmup)
        result.baseline_memory = memory_peak(accumulator.baseline, warmup)
        result.projected_epoch_minutes = projected_epoch_minutes(result.forward, result.backward, steps_per_epoch)
        if reference_ok and config.name != DIRECT.name:
            result.output = accumulator.difference("output")
            result.loss = accumulator.difference("loss")
            result.gradient = accumulator.difference("gradient")
            result.worst_parameter = accumulator.worst
    reference_error = None if reference_ok else _reference_error(results[DIRECT.name])

    if components is not None and trace_dir is not None:
        model.train()
        for config in paths:
            result = results[config.name]
            if result.status != "ok":
                continue
            try:
                result.components = _component_step(
                    config, runs[config.name], first_batch, model, device, components, trace_dir,
                )
            except Exception as error:
                result.components, result.component_error = None, _error_text(error)
    return ProfileResult(
        paths=[results[config.name] for config in paths], n_batches=n_batches, warmup=warmup,
        steps_per_epoch=steps_per_epoch, reference_error=reference_error,
    )


# ---------------------------------------------------------------- reductions


def time_statistics(times: Sequence[float | None], warmup: int) -> TimeStats | None:
    """Median, mean and count over ``times[warmup:]`` (index 0 is batch 1), ``None`` entries dropped.

    Returns
    -------
    TimeStats or None
        ``statistics.median`` and ``statistics.fmean`` of what remains; ``None`` if nothing does.
    """
    kept = [t for t in times[warmup:] if t is not None]
    if not kept:
        return None
    return TimeStats(median=statistics.median(kept), mean=statistics.fmean(kept), count=len(kept))


def memory_peak(values: Sequence[int | None], warmup: int) -> int | None:
    """The maximum over ``values[warmup:]`` ignoring ``None``; ``None`` if nothing remains."""
    kept = [v for v in values[warmup:] if v is not None]
    return max(kept) if kept else None


def ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator`` with ``ratio(0, 0) = 0`` and ``ratio(x, 0) = inf`` for ``x > 0``; NaN in
    either operand gives NaN, so a NaN difference is never reported as agreement."""
    if math.isnan(numerator) or math.isnan(denominator):
        return math.nan
    if denominator == 0:
        return 0.0 if numerator == 0 else math.inf
    return numerator / denominator


def _upcast(a: Tensor, *, complex_: bool) -> Tensor:
    """``a`` in complex128 if ``complex_``, else in float64."""
    return a.to(torch.complex128 if complex_ else torch.float64)


def max_abs_difference(a: Tensor, b: Tensor) -> float:
    """``max |a - b|`` after upcasting to float64 (complex128); ``0.0`` for empty tensors.

    The subtraction is done in the wider type, so the reported difference is not itself rounded to the operands'
    precision; ``|.|`` is the modulus for complex tensors.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if a.shape != b.shape:
        raise ValueError(f"the tensors to compare must have one shape, got {tuple(a.shape)} and {tuple(b.shape)}.")
    if a.numel() == 0:
        return 0.0
    complex_ = a.is_complex() or b.is_complex()
    return float((_upcast(a, complex_=complex_) - _upcast(b, complex_=complex_)).abs().max())


def max_abs(a: Tensor) -> float:
    """``max |a|`` in float64 (the modulus for complex tensors); ``0.0`` for an empty tensor."""
    if a.numel() == 0:
        return 0.0
    return float(_upcast(a, complex_=a.is_complex()).abs().max())


def gradient_difference(
    grads: Mapping[str, Tensor], reference: Mapping[str, Tensor]
) -> tuple[float, float, str, float]:
    """``(D_grad_abs, D_grad_rel, k*, r_k*)``: the gradient differences and the worst parameter.

    ``D_grad_abs = max_k max_j |g_kj - g_ref,kj|`` over all parameters together, ``D_grad_rel`` that over
    ``max_k max_j |g_ref,kj|``; ``r_k`` is parameter ``k``'s own difference over its own reference maximum, and
    ``k*`` the first parameter (in the mappings' order) where ``r_k`` is largest. A parameter whose gradient and
    reference are both zero has ``r_k = 0``. The reductions are NaN-aware (a NaN beats a number, as in the
    running peaks), so a NaN gradient makes ``D_grad_abs`` NaN and names its parameter, with a NaN ``r_k*``. An
    empty mapping gives ``(0.0, 0.0, "", 0.0)``.

    Raises
    ------
    ValueError
        If the two mappings do not name the same parameters in the same order.
    """
    if list(grads) != list(reference):
        raise ValueError(
            f"the gradients and the reference must name the same parameters in the same order, got {list(grads)} "
            f"and {list(reference)}."
        )
    absolute, reference_max, worst, worst_ratio = 0.0, 0.0, "", -1.0
    for name, gradient in grads.items():
        difference = max_abs_difference(gradient, reference[name])
        scale = max_abs(reference[name])
        if _exceeds(difference, absolute):
            absolute = difference
        if _exceeds(scale, reference_max):
            reference_max = scale
        relative = ratio(difference, scale)
        if _exceeds(relative, worst_ratio):
            worst, worst_ratio = name, relative
    return absolute, ratio(absolute, reference_max), worst, worst_ratio if worst else 0.0


def projected_epoch_minutes(
    forward: TimeStats | None, backward: TimeStats | None, steps_per_epoch: int
) -> float | None:
    """``(forward.median + backward.median) * steps_per_epoch / 60``; ``None`` if either is missing."""
    if forward is None or backward is None:
        return None
    return (forward.median + backward.median) * steps_per_epoch / 60


# ---------------------------------------------------------------- report and summary


#: The first block's columns after the path and its status.
_TIME_COLUMNS = (
    "fwd median ms", "fwd mean ms", "bwd median ms", "bwd mean ms", "peak MiB", "baseline MiB", "activations MiB",
    "epoch min",
)
#: The note under the first block.
_MEMORY_NOTE = (
    "only activations (peak minus the allocation before the forward) compare paths; peak and baseline include "
    "state other paths built in the same batch"
)


def _row(cells: Sequence[str], widths: Sequence[int]) -> str:
    return " | ".join(f"{cell:<{width}}" for cell, width in zip(cells, widths, strict=False)).rstrip()


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """``|``-separated columns padded to the widest cell; a row with fewer cells spans the rest."""
    widths = [max([len(header[i])] + [len(row[i]) for row in rows if i < len(row) and len(row) == len(header)])
              for i in range(len(header))]
    return [_row(header, widths), "-+-".join("-" * width for width in widths), *(_row(row, widths) for row in rows)]


def _failure(result: PathResult) -> str:
    where = "while building" if result.error_batch is None else f"at batch {result.error_batch}"
    return f"failed {where}: {result.error}"


def _milliseconds(stats: TimeStats | None, field_name: str) -> str:
    return "" if stats is None else f"{getattr(stats, field_name) * 1e3:.2f}"


def _mebibytes(value: int | None) -> str:
    return "" if value is None else f"{value / 2**20:.1f}"


def _difference_cell(difference: Difference | None) -> str:
    if difference is None:
        return "-"
    return f"{difference.absolute.value:.3e} ({difference.relative.value:.3e}) @{difference.absolute.batch}"


def _fused_cell(result: PathResult) -> str:
    if result.fused_calls:
        return ", ".join(f"{key} x{value}" for key, value in result.fused_calls.items())
    fused = result.config.fused_factored or result.config.fused_attention
    if fused and result.status == "failed" and result.error_batch in (None, 1):
        return _failure(result)  # it never completed the counted batch
    if fused and result.status == "ok":
        return "none (declined: native code ran)"
    return "none"


def format_report(result: ProfileResult, device: torch.device) -> str:
    """Three blocks: time and memory; differences against direct; per path its component rows and fused calls.

    Block 1 has one row per path with the median and mean forward and backward times, the three memory figures
    (blank on a CPU) and the projected epoch; a path that did not complete shows its status and error in place
    of the numbers. Block 2 has one row per non-reference path with each difference as ``abs (rel) @batch``, the
    worst parameter and the fused calls of batch 1, where a fused path with none says that its kernels declined.
    Block 3 has, per path with a component step, its totals and its folded components sorted by device time,
    then CPU ops, then name.
    """
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    lines = [
        f"B={result.n_batches} batches (the first {result.warmup} warm-up, excluded from times and memory), "
        f"E={result.steps_per_epoch} steps per epoch, device {device} ({device_name})",
        "",
    ]
    rows: list[list[str]] = []
    for r in result.paths:
        if r.status == "not available":
            rows.append([r.config.name, r.status, f"not available: {r.error}"])
        elif r.status == "failed":
            rows.append([r.config.name, r.status, _failure(r)])
        else:
            rows.append([
                r.config.name, r.status,
                _milliseconds(r.forward, "median"), _milliseconds(r.forward, "mean"),
                _milliseconds(r.backward, "median"), _milliseconds(r.backward, "mean"),
                _mebibytes(r.peak_memory), _mebibytes(r.baseline_memory), _mebibytes(r.activation_memory),
                "" if r.projected_epoch_minutes is None else f"{r.projected_epoch_minutes:.1f}",
            ])
    lines += _table(["path", "status", *_TIME_COLUMNS], rows)
    lines += [_MEMORY_NOTE, "", "differences against direct (maximum over all batches: abs (rel) @batch)"]
    if result.reference_error is not None:
        lines.append(f"differences unavailable: {result.reference_error}")
    rows = []
    for r in result.paths[1:]:
        if r.status == "not available":
            rows.append([r.config.name, f"not available: {r.error}"])
            continue
        worst = "-" if r.worst_parameter is None else (
            f"{r.worst_parameter.name} ({r.worst_parameter.relative:.3e} @{r.worst_parameter.batch})"
        )
        rows.append([
            r.config.name, _difference_cell(r.output), _difference_cell(r.loss), _difference_cell(r.gradient),
            worst, _fused_cell(r),
        ])
    lines += _table(["path", "output", "loss", "gradient", "worst parameter", "fused calls (batch 1)"], rows)
    for r in result.paths:
        if r.component_error is not None:
            lines += ["", f"{r.config.name}: the component step failed: {r.component_error}"]
        if r.components is None:
            continue
        c = r.components
        lines += [
            "",
            f"{r.config.name}: wall {c.wall_seconds:.3f} s under the profiler; {c.total_launches:,} launches, "
            f"{c.total_transfers:,} transfers ({c.transfer_ms:.1f} ms); device busy {c.total_device_ms:.1f} ms; "
            f"{c.total_cpu_ops:,} CPU ops",
        ]
        ordered = sorted(c.rows.items(), key=lambda item: (-item[1].device_ms, -item[1].cpu_ops, item[0]))
        lines += _table(
            ["component", "launches", "device ms", "cpu ops"],
            [[name, f"{row.launches:,}", f"{row.device_ms:.1f}", f"{row.cpu_ops:,}"] for name, row in ordered],
        )
    return "\n".join(lines)


def provenance(
    device: torch.device,
    *,
    config_dir: str,
    config_name: str,
    overrides: Sequence[str],
    paths: Sequence[PathConfig],
    parameters: int,
    **details: Any,
) -> dict[str, Any]:
    """What a saved profile records for its numbers to be attributable.

    Returns
    -------
    dict
        ``git_revision`` (:func:`~gm_attention.training.provenance.code_revision`), ``torch``, ``device``,
        ``device_name``, ``config_dir``, ``config_name``, ``overrides``, ``runtime_switches`` (the ``GM_*``
        environment), ``parameters``, ``path_switches`` (each path's :func:`switch_states`), then ``details``.

    Raises
    ------
    ValueError
        If a detail repeats one of those keys.
    """
    record: dict[str, Any] = {
        "git_revision": code_revision(),
        "torch": torch.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "config_dir": str(config_dir),
        "config_name": config_name,
        "overrides": list(overrides),
        "runtime_switches": runtime_switches(),
        "parameters": int(parameters),
        "path_switches": {config.name: switch_states(config, device) for config in paths},
    }
    repeated = sorted(set(record) & set(details))
    if repeated:
        raise ValueError(f"details must not repeat a provenance key, got {repeated}.")
    return {**record, **details}


def _jsonable(value: Any) -> Any:
    """Dataclasses and NamedTuples as objects, Paths as strings, mappings and sequences recursively."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return {name: _jsonable(getattr(value, name)) for name in value._fields}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _result_to_dict(result: PathResult) -> dict[str, Any]:
    """A path's result as JSON values: its config's fields under ``"config"``, every other field by name."""
    return _jsonable(result)


def write_summary(path: Path, provenance: Mapping[str, Any], result: ProfileResult) -> None:
    """``summary.json``: the provenance, the batch counts and every path's result.

    JSON with an indent of 2 and a trailing newline: ``{"provenance", "n_batches", "warmup", "steps_per_epoch",
    "reference_error", "paths"}``, each path a :class:`PathResult` as an object (NamedTuples as objects, Paths as
    strings, an infinite ratio as ``Infinity``). The parent directory is created.
    """
    data = {
        "provenance": _jsonable(provenance),
        "n_batches": result.n_batches,
        "warmup": result.warmup,
        "steps_per_epoch": result.steps_per_epoch,
        "reference_error": result.reference_error,
        "paths": [_result_to_dict(r) for r in result.paths],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def default_output_dir(config_dir: str | Path, config_name: str) -> Path:
    """``outputs/profile_paths/<bundle>/<config_name>``, the bundle the config directory's parent if the directory
    is named ``configs`` (``SWE_256x512_ZeroShot/configs``), else the directory itself."""
    directory = Path(config_dir).resolve()
    bundle = directory.parent.name if directory.name == "configs" else directory.name
    return Path("outputs/profile_paths") / bundle / config_name


def require_cuda() -> torch.device:
    """The CUDA device; ``SystemExit`` when none is available (per-path peak memory needs a device)."""
    if not torch.cuda.is_available():
        raise SystemExit("this profiler measures device memory and runs on CUDA only; no CUDA device is available.")
    return torch.device("cuda")


__all__ = [
    "DEFAULT_PATHS",
    "DIRECT",
    "FACTORED",
    "FACTOR_FUSED",
    "FUSED_ENTRY_POINTS",
    "MULTI_GRID_PATHS",
    "STENCIL",
    "STENCIL_FACTOR_FUSED",
    "ComponentRow",
    "ComponentScopes",
    "ComponentSummary",
    "Difference",
    "FusedEntry",
    "PathConfig",
    "PathResult",
    "PathStatus",
    "PathUnavailable",
    "Peak",
    "ProfileResult",
    "ScopeHandle",
    "TimeStats",
    "WorstParameter",
    "batch_count",
    "default_output_dir",
    "fold_scopes",
    "format_report",
    "gradient_difference",
    "max_abs",
    "max_abs_difference",
    "memory_peak",
    "profile_paths",
    "projected_epoch_minutes",
    "provenance",
    "ratio",
    "require_cuda",
    "scoped",
    "select_paths",
    "summarize_trace",
    "switch_states",
    "switched",
    "time_statistics",
    "write_summary",
]
