"""Tests for ``experiments.profiling``: the measurement loop, the path switches, the scopes and the trace attribution.

Oracles, each independent of the code under test:

- injected differences with known values, batch indices and parameter names: an output offset in one batch, a
  gradient scaled for one named parameter, a path running exactly what ``direct`` runs (S-T1 to S-T3);
- the direct path itself, in float64, on a ``GmAttentionSingleLevel`` over a Gauss-Legendre grid and on a
  checkpointed ``GmAttentionDepth1`` over an icosphere pair (S-T4, S-T5), with the fused-call counters nonzero on
  ``factor-fused`` so the agreement is not vacuous;
- the spec's switch table, written out literally below (S-T6 to S-T8);
- hand-computed counts of a hand-written Chrome trace, ported from gm-attention (S-T9, S-T10);
- the profiler's own event list, for the scopes (S-T11, S-T35);
- closed forms for the batch count, the reductions and the difference conventions (S-T13, S-T14, S-T20);
- the stated error messages (S-T18), a second run without a failing path (S-T16), the liveness of a weak reference
  to a failed path's saved tensor (S-T34), and the ``ProfileResult`` written to ``summary.json`` (S-T21).

Everything runs on the CPU; the fused paths use the extensions' CPU drivers (``"cpu"`` mode).
"""

from __future__ import annotations

import json
import math
import weakref
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile

from experiments.profiling import (
    DEFAULT_PATHS,
    DIRECT,
    FACTOR_FUSED,
    FACTORED,
    FUSED_ENTRY_POINTS,
    MULTI_GRID_PATHS,
    STENCIL,
    ComponentScopes,
    PathConfig,
    PathResult,
    PathUnavailable,
    ProfileResult,
    TimeStats,
    batch_count,
    fold_scopes,
    format_report,
    gradient_difference,
    max_abs,
    max_abs_difference,
    memory_peak,
    profile_paths,
    projected_epoch_minutes,
    provenance,
    ratio,
    scoped,
    select_paths,
    summarize_trace,
    switch_states,
    switched,
    time_statistics,
    write_summary,
)
from experiments.shallow_water.models import CONDITIONED_FIELD_TYPE, GmAttentionDepth1, GmAttentionSingleLevel
from gm_attention.discretization.grids.icosphere import build_icosphere_multiresolution
from gm_attention.nn import fused_attention, fused_factored, kernels
from gm_attention.nn.convolution import SO2Convolution
from gm_attention.nn.stencil_plan import build_tensor_grid_geometry
from gm_attention.representations.field_type import SO2FeatureField, SO2FieldType

CPU = torch.device("cpu")
#: float64 agreement of output and loss with the direct path (S-T4, S-T5).
ATOL = 1e-10
#: float64 agreement of the gradients with the direct path (D24).
ATOL_GRADIENT = 1e-9
#: Exact-arithmetic checks of the injected differences.
ATOL_INJECTED = 1e-12
#: The toy's batches: 7 rows of 5 features.
TOY_SHAPE = (7, 5)
#: The Gauss-Legendre grid and radii of the single-level and convolution checks.
GRID_SHAPE = (8, 16)
DEEP, CONV = 0.55, 0.4
FIELD_TYPE = SO2FieldType({0: 2, 1: 1, 2: 1})

#: The spec's switch table (§2.2): (kernels.FACTORED, fused_factored.MODE, fused_attention.MODE, stencil), "on"
#: standing for "cpu" on a CPU and "1" on CUDA.
SWITCH_TABLE: dict[str, tuple[bool, str, str, bool]] = {
    "direct": (False, "0", "0", False),
    "factored": (True, "0", "0", False),
    "factor-fused": (True, "on", "on", False),
    "stencil": (False, "0", "0", True),
    "stencil+factor-fused": (True, "on", "0", True),
}


class _ScaleGrad(torch.autograd.Function):
    """Identity forward; the backward multiplies the gradient by ``scale``."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: float) -> Tensor:
        ctx.scale = scale
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        return grad * ctx.scale, None


class _KeepAndFail(torch.autograd.Function):
    """Identity on ``loss`` that keeps ``kept`` for the backward, which raises an out-of-memory error."""

    @staticmethod
    def forward(ctx: Any, loss: Tensor, kept: Tensor) -> Tensor:
        ctx.save_for_backward(kept)
        return loss.clone()

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        raise RuntimeError("out of memory")


class _Toy(nn.Module):
    """``(x @ weight) * gain + bias + offset``, with ``gain``'s gradient scaled by ``grad_scale``.

    The parameters are in the order ``weight``, ``gain``, ``bias``, so the worst parameter of S-T2 is not the
    last one; ``weight`` is small and ``gain`` large, so ``weight``'s gradients dominate ``gain``'s.
    """

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(0.1 * torch.randn(5, 3, dtype=torch.float64, generator=generator))
        self.gain = nn.Parameter(2.0 + torch.rand(3, dtype=torch.float64, generator=generator))
        self.bias = nn.Parameter(torch.randn(3, dtype=torch.float64, generator=generator))
        self.offset = 0.0
        self.grad_scale = 1.0

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.weight) * _ScaleGrad.apply(self.gain, self.grad_scale) + self.bias + self.offset


def _toy_batches(count: int, seed: int) -> list[tuple[int, Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return [(b, torch.randn(*TOY_SHAPE, dtype=torch.float64, generator=generator)) for b in range(1, count + 1)]


def _toy_builder(
    model: _Toy,
    *,
    offset: Callable[[str, int], float] = lambda name, b: 0.0,
    grad_scale: Callable[[str, int], float] = lambda name, b: 1.0,
    fail: Callable[[str, int], bool] = lambda name, b: False,
) -> Callable[[PathConfig], Callable[[object], Tensor]]:
    """A run builder for the toy: per path name and batch index, an output offset, a gradient scale, a failure."""

    def build_run(config: PathConfig) -> Callable[[object], Tensor]:
        def run(batch: object) -> Tensor:
            b, x = batch  # type: ignore[misc]
            if fail(config.name, b):
                raise RuntimeError("boom")
            model.offset = offset(config.name, b)
            model.grad_scale = grad_scale(config.name, b)
            return model(x).square().mean()

        return run

    return build_run


def _path(result: ProfileResult, name: str) -> PathResult:
    return next(r for r in result.paths if r.config.name == name)


def _toy_reference(model: _Toy, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    """The direct path's output and gradients on one batch, by plain autograd outside the profiler."""
    model.offset, model.grad_scale = 0.0, 1.0
    model.zero_grad(set_to_none=True)
    y = model(x)
    y.square().mean().backward()
    gradients = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    return y.detach(), gradients


def _conditioned(n_nodes: int, seed: int) -> SO2FeatureField:
    generator = torch.Generator().manual_seed(seed)
    return SO2FeatureField(
        CONDITIONED_FIELD_TYPE,
        {
            0: torch.randn(n_nodes, 2, dtype=torch.float64, generator=generator),
            1: torch.randn(n_nodes, 1, 2, dtype=torch.float64, generator=generator),
        },
    )


def _assert_agrees_with_direct(result: ProfileResult, names: list[str]) -> None:
    for name in names:
        r = _path(result, name)
        assert r.status == "ok", f"{name}: {r.status} {r.error}"
        assert r.output is not None and r.loss is not None and r.gradient is not None
        assert r.output.absolute.value <= ATOL, f"{name} output: max |diff| {r.output.absolute.value:.3e}"
        assert r.loss.absolute.value <= ATOL, f"{name} loss: |diff| {r.loss.absolute.value:.3e}"
        assert r.gradient.absolute.value <= ATOL_GRADIENT, f"{name} gradients: max |diff| {r.gradient.absolute.value:.3e}"


def _saved_switches() -> tuple[object, object, object]:
    return kernels.FACTORED, fused_factored.MODE, fused_attention.MODE


def _sentinel_switches(monkeypatch: pytest.MonkeyPatch) -> tuple[object, object, object]:
    """Values no path sets, so a restoration check cannot pass by coincidence."""
    monkeypatch.setattr(kernels, "FACTORED", "sentinel-factored")
    monkeypatch.setattr(fused_factored, "MODE", "sentinel-fused-factored")
    monkeypatch.setattr(fused_attention, "MODE", "sentinel-fused-attention")
    return _saved_switches()


def _annotations(prof: Any, trace: Path) -> list[dict[str, Any]]:
    """The ``user_annotation`` events of a profiled block, read from its exported Chrome trace."""
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    return [e for e in events if e.get("ph") == "X" and e.get("cat") == "user_annotation"]


# ---------------------------------------------------------------- injected differences (S-T1 to S-T3)


def test_an_output_offset_in_one_batch_is_reported_at_that_batch() -> None:
    """S-T1: ``shifted`` adds ``delta`` to the output in batch 3 only; with ``warmup = 3`` that batch is a
    warm-up batch, so the reported peak shows that differences include the warm-up."""
    model = _Toy(seed=101)
    batches = _toy_batches(4, seed=102)
    delta = 1e-3
    build = _toy_builder(model, offset=lambda name, b: delta if (name == "shifted" and b == 3) else 0.0)
    result = profile_paths(
        [DIRECT, PathConfig("shifted")], build, model, iter(batches),
        n_batches=4, steps_per_epoch=4, warmup=3, device=CPU,
    )
    shifted = _path(result, "shifted")
    assert shifted.status == "ok" and shifted.output is not None
    y_ref, _ = _toy_reference(model, batches[2][1])
    expected_relative = delta / float(y_ref.abs().max())
    assert shifted.output.absolute.batch == 3, f"peak at batch {shifted.output.absolute.batch}, value {shifted.output.absolute.value:.3e}"
    assert abs(shifted.output.absolute.value - delta) <= ATOL_INJECTED, (
        f"max |diff| {abs(shifted.output.absolute.value - delta):.3e}"
    )
    assert shifted.output.relative.batch == 3
    assert abs(shifted.output.relative.value - expected_relative) <= ATOL_INJECTED, (
        f"max |diff| {abs(shifted.output.relative.value - expected_relative):.3e}"
    )


def test_a_scaled_gradient_names_its_parameter() -> None:
    """S-T2: ``scaled`` multiplies ``gain``'s gradient by ``1 + eps`` in every batch; ``gain`` is reported as the
    worst parameter with relative difference ``eps``, although ``weight``'s gradients are larger."""
    model = _Toy(seed=111)
    batches = _toy_batches(4, seed=112)
    eps = 1e-2
    references = [_toy_reference(model, x)[1] for _, x in batches]
    for b, gradients in enumerate(references, start=1):
        weight_max, gain_max = float(gradients["weight"].abs().max()), float(gradients["gain"].abs().max())
        assert weight_max > 2 * gain_max, f"batch {b}: max|g_weight| {weight_max:.3e} vs max|g_gain| {gain_max:.3e}"
    build = _toy_builder(model, grad_scale=lambda name, b: 1.0 + eps if name == "scaled" else 1.0)
    result = profile_paths(
        [DIRECT, PathConfig("scaled")], build, model, iter(batches),
        n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
    )
    scaled = _path(result, "scaled")
    assert scaled.status == "ok"
    assert scaled.worst_parameter is not None and scaled.worst_parameter.name == "gain", scaled.worst_parameter
    assert scaled.worst_parameter.relative == pytest.approx(eps, rel=1e-12, abs=0.0)
    expected_absolute = eps * max(float(g["gain"].abs().max()) for g in references)
    assert scaled.gradient is not None
    assert scaled.gradient.absolute.value == pytest.approx(expected_absolute, rel=1e-12, abs=0.0), (
        f"max |diff| {abs(scaled.gradient.absolute.value - expected_absolute):.3e}"
    )
    assert scaled.output is not None and scaled.loss is not None
    for label, difference in (("output", scaled.output), ("loss", scaled.loss)):
        assert abs(difference.absolute.value) <= ATOL_INJECTED, f"{label}: {difference.absolute.value:.3e}"
        assert abs(difference.relative.value) <= ATOL_INJECTED, f"{label}: {difference.relative.value:.3e}"


def test_an_identical_path_reports_exact_zeros() -> None:
    """S-T3: ``identical`` runs what ``direct`` runs and follows ``shifted``, which differs in every batch; exact
    zeros show that every path is compared with ``direct``, not with the path before it."""
    model = _Toy(seed=121)
    build = _toy_builder(model, offset=lambda name, b: 1e-3 if name == "shifted" else 0.0)
    result = profile_paths(
        [DIRECT, PathConfig("shifted"), PathConfig("identical")], build, model, iter(_toy_batches(4, seed=122)),
        n_batches=4, steps_per_epoch=4, warmup=3, device=CPU,
    )
    identical, shifted = _path(result, "identical"), _path(result, "shifted")
    for label in ("output", "loss", "gradient"):
        difference = getattr(identical, label)
        assert difference is not None
        assert difference.absolute.value == 0.0 and difference.relative.value == 0.0, f"{label}: {difference}"
    assert identical.worst_parameter is not None and identical.worst_parameter.relative == 0.0
    assert identical.fused_calls == {}
    assert shifted.output is not None and shifted.output.absolute.value > 0.0


def test_a_peak_reports_the_first_batch_reaching_it() -> None:
    """Build review CN-5: a maximum reached in several batches is reported at the first (strictly greater
    replaces); an identical path's zeros are all at batch 1."""
    model = _Toy(seed=125)
    result = profile_paths(
        [DIRECT, PathConfig("identical")], _toy_builder(model), model, iter(_toy_batches(4, seed=126)),
        n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
    )
    identical = _path(result, "identical")
    for label in ("output", "loss", "gradient"):
        difference = getattr(identical, label)
        assert difference is not None
        assert (difference.absolute.batch, difference.relative.batch) == (1, 1), f"{label}: {difference}"
    assert identical.worst_parameter is not None and identical.worst_parameter.batch == 1, identical.worst_parameter


# ---------------------------------------------------------------- real paths agree (S-T4, S-T5)


def test_the_paths_agree_on_a_single_level_model_in_float64() -> None:
    """S-T4: direct, factored, factor-fused and stencil on a chunked ``GmAttentionSingleLevel``."""
    discretization, plans = build_tensor_grid_geometry("legendre-gauss", *GRID_SHAPE, [DEEP, CONV])
    torch.manual_seed(131)
    model = GmAttentionSingleLevel(
        base_field_type={0: 1, 1: 1, 2: 1}, multiplicity=4, num_layers=2, num_heads=2,
        deep_cutoff=DEEP, conv_cutoff=CONV, window="hard", nonlinearity="scalar_gate_double_sigmoid",
        self_interaction="linear", dtype=torch.float64, chunk_size=16,
    )
    batches = [_conditioned(discretization.n_nodes, seed=132 + b) for b in range(3)]

    def build_run(config: PathConfig) -> Callable[[object], Tensor]:
        geometry = plans if config.stencil else discretization
        return lambda x: model(x, geometry).to_flat().square().mean()

    result = profile_paths(
        list(DEFAULT_PATHS), build_run, model, iter(batches), n_batches=3, steps_per_epoch=3, warmup=1, device=CPU,
    )
    assert model.training
    _assert_agrees_with_direct(result, ["factored", "factor-fused", "stencil"])
    assert sum(_path(result, "factor-fused").fused_calls.values()) > 0, "no fused kernel ran: the check is vacuous"
    for name in ("direct", "factored", "stencil"):
        assert _path(result, name).fused_calls == {}, f"{name}: {_path(result, name).fused_calls}"


def test_the_graph_paths_agree_on_a_depth1_model_in_float64() -> None:
    """S-T5: direct, factored and factor-fused on a ``GmAttentionDepth1`` with block checkpointing; its stencil
    path is reported as not available."""
    geometry = build_icosphere_multiresolution(
        3, depth=1, coarsest_cutoff=DEEP, local_cutoffs={0: CONV}, dtype=torch.float64,
    )
    torch.manual_seed(141)
    model = GmAttentionDepth1(
        base_field_type={0: 1, 1: 1, 2: 1}, multiplicity=4, num_layers=2, num_heads=2,
        encode_cutoff=geometry.hops[0].refinement.coarse_edge_length,
        deep_cutoff=DEEP, decode_refine_cutoff=CONV, fine_skip_init="zero", encode_mode="learned_integral",
        dtype=torch.float64, gradient_checkpointing=True,
    ).train()
    batches = [_conditioned(geometry.finest.n_nodes, seed=142 + b) for b in range(3)]
    reason = "GmAttentionDepth1 has no stencil path."

    def build_run(config: PathConfig) -> Callable[[object], Tensor]:
        if config.stencil:
            raise PathUnavailable(reason)
        return lambda x: model(x, geometry).to_flat().square().mean()

    result = profile_paths(
        [DIRECT, FACTORED, FACTOR_FUSED, STENCIL], build_run, model, iter(batches),
        n_batches=3, steps_per_epoch=3, warmup=1, device=CPU,
    )
    _assert_agrees_with_direct(result, ["factored", "factor-fused"])
    stencil = _path(result, "stencil")
    assert stencil.status == "not available" and stencil.error == reason
    assert sum(_path(result, "factor-fused").fused_calls.values()) > 0, "no fused kernel ran: the check is vacuous"


# ---------------------------------------------------------------- switches and counters (S-T6 to S-T8)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("name", list(SWITCH_TABLE))
def test_switched_sets_exactly_each_paths_switches_and_restores_them(
    name: str, device_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-T6: inside the context the three constants are the table's row; after it, the saved values."""
    saved = _sentinel_switches(monkeypatch)
    device = torch.device(device_type)  # the device object only: no CUDA is needed to set a mode string
    on = "cpu" if device_type == "cpu" else "1"
    factored, fused_factored_mode, fused_attention_mode, stencil = SWITCH_TABLE[name]
    expected = (
        factored,
        on if fused_factored_mode == "on" else fused_factored_mode,
        on if fused_attention_mode == "on" else fused_attention_mode,
    )
    config = {p.name: p for p in MULTI_GRID_PATHS}[name]
    with switched(config, device):
        assert _saved_switches() == expected
    assert _saved_switches() == saved
    assert switch_states(config, device) == {
        "factored": expected[0], "fused_factored": expected[1], "fused_attention": expected[2], "stencil": stencil,
    }


def test_switched_restores_the_switches_when_the_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T7: a raising body leaves the three constants and the five entry points as they were."""
    saved = _sentinel_switches(monkeypatch)
    originals = [getattr(module, name) for module, name in FUSED_ENTRY_POINTS]
    with pytest.raises(RuntimeError, match="inside the block"):
        with switched(FACTOR_FUSED, CPU):
            assert _saved_switches() != saved
            raise RuntimeError("inside the block")
    assert _saved_switches() == saved
    for (module, name), original in zip(FUSED_ENTRY_POINTS, originals, strict=True):
        assert getattr(module, name) is original, f"{module.__name__}.{name} was not restored"


def test_the_counters_count_only_calls_into_fused_kernels() -> None:
    """S-T8: a depthwise convolution enters ``forward_depthwise`` once under ``factor-fused`` and no fused kernel
    under ``direct``; with ``count=False`` the entry points are the original functions."""
    discretization, _ = build_tensor_grid_geometry("legendre-gauss", *GRID_SHAPE, [CONV])
    torch.manual_seed(161)
    module = SO2Convolution(FIELD_TYPE, FIELD_TYPE, cutoff=CONV, depthwise=True, dtype=torch.float64)
    x = SO2FeatureField.from_flat(
        FIELD_TYPE, torch.randn(discretization.n_nodes, FIELD_TYPE.dimension, dtype=torch.float64,
                                generator=torch.Generator().manual_seed(162)),
    )
    with switched(DIRECT, CPU) as counts:
        module(x, discretization)
    assert not any(counts.values()), counts
    with switched(FACTOR_FUSED, CPU) as counts:
        module(x, discretization)
    assert counts["fused_attention.forward_depthwise"] == 1, counts
    originals = [getattr(module_, name) for module_, name in FUSED_ENTRY_POINTS]
    with switched(FACTOR_FUSED, CPU, count=False) as counts:
        for (module_, name), original in zip(FUSED_ENTRY_POINTS, originals, strict=True):
            assert getattr(module_, name) is original, f"{module_.__name__}.{name} is wrapped"
        module(x, discretization)
    assert set(counts) == {f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m, n in FUSED_ENTRY_POINTS}
    assert not any(counts.values()), counts


def test_select_paths_puts_direct_first_and_refuses_unknown_names() -> None:
    """S-T19: the default for no names, ``direct`` moved or added to the front, the two refusals."""
    assert select_paths(MULTI_GRID_PATHS, None, DEFAULT_PATHS) == list(DEFAULT_PATHS)
    assert select_paths(MULTI_GRID_PATHS, [], DEFAULT_PATHS) == list(DEFAULT_PATHS)
    assert select_paths(MULTI_GRID_PATHS, ["stencil", "direct"], DEFAULT_PATHS) == [DIRECT, STENCIL]
    assert select_paths(MULTI_GRID_PATHS, ["factored"], DEFAULT_PATHS) == [DIRECT, FACTORED]
    with pytest.raises(ValueError, match="unknown path") as raised:
        select_paths(DEFAULT_PATHS, ["stencil+factor-fused"], DEFAULT_PATHS)
    assert all(p.name in str(raised.value) for p in DEFAULT_PATHS), str(raised.value)
    with pytest.raises(ValueError, match="more than once"):
        select_paths(MULTI_GRID_PATHS, ["stencil", "stencil"], DEFAULT_PATHS)
    assert FACTOR_FUSED.description == "graph, factored, fused factored, fused attention"
    assert STENCIL.description == "stencil plans"


# ---------------------------------------------------------------- trace attribution and scopes (S-T9 to S-T12)


def test_launches_land_in_the_innermost_component_scope(tmp_path: Path) -> None:
    """S-T9: gm-attention's hand-written trace, plus a driver-API launch inside ``block0``."""

    def span(name: str, cat: str, ts: float, dur: float, **args: Any) -> dict[str, Any]:
        return {"ph": "X", "cat": cat, "name": name, "tid": 1, "ts": ts, "dur": dur, "args": args}

    events = [
        span("block0", "user_annotation", 0, 100),
        span("block0/attention", "user_annotation", 10, 40),
        span("gm::kernel/pairs", "user_annotation", 12, 10),  # a layer's own scope: not a component
        span("step", "user_annotation", 0, 200),
        span("cudaLaunchKernel", "cuda_runtime", 15, 1, correlation=1),  # inside block0/attention (and gm::kernel/pairs)
        span("cudaLaunchKernel", "cuda_runtime", 60, 1, correlation=2),  # inside block0 only
        span("cudaLaunchKernel", "cuda_runtime", 150, 1, correlation=3),  # backward: no component
        span("cudaMemsetAsync", "cuda_runtime", 61, 1, correlation=4),
        span("cuLaunchKernel", "cuda_driver", 65, 1, correlation=5),  # a driver-API launch inside block0 only
        span("k1", "kernel", 20, 5, correlation=1),
        span("k2", "kernel", 70, 7, correlation=2),
        span("k3", "kernel", 160, 9, correlation=3),
        span("memset", "gpu_memset", 75, 2, correlation=4),
        span("aten::mul", "cpu_op", 16, 1),
        span("aten::add", "cpu_op", 155, 1),
    ]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events}))
    summary = summarize_trace(trace, is_component=lambda name: name.startswith("block"))
    assert summary["launches"] == {"block0/attention": 1, "block0": 2, "(unscoped)": 1}
    assert summary["device_time_us"] == {"block0/attention": 5.0, "block0": 9.0, "(unscoped)": 9.0}
    assert summary["cpu_ops"] == {"block0/attention": 1, "(unscoped)": 1}
    assert summary["total_launches"] == 4 and summary["total_transfers"] == 1 and summary["transfer_time_us"] == 2.0
    assert summary["total_device_time_us"] == 23.0 and summary["total_cpu_ops"] == 2
    folded = fold_scopes(summary["launches"], lambda k: k.split("/")[-1] if "/" in k else k)
    assert folded == {"attention": 1, "block0": 2, "(unscoped)": 1}


def test_scoped_wraps_forward_and_forward_chunked_and_removes_cleanly(tmp_path: Path) -> None:
    """S-T11: gm-attention's ``Layer`` test, then the scopes in the profiler's event list, and nothing after
    ``remove()``."""

    class Layer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1

        def forward_chunked(self, x: torch.Tensor, *, chunk_size: int) -> torch.Tensor:
            return x + chunk_size

    layer = Layer()
    handle = scoped(layer, "layer")
    x = torch.zeros(3)
    assert torch.equal(layer(x), x + 1)
    assert torch.equal(layer.forward_chunked(x, chunk_size=5), x + 5)
    assert "_profile_scope" not in layer.__dict__  # the hook pair closed its scope

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        layer(x)
        layer.forward_chunked(x, chunk_size=5)
    names = [e["name"] for e in _annotations(prof, tmp_path / "scoped.json")]
    assert names.count("layer") == 2, names

    handle.remove()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        assert torch.equal(layer(x), x + 1)
        assert torch.equal(layer.forward_chunked(x, chunk_size=5), x + 5)
    names = [e["name"] for e in _annotations(prof, tmp_path / "removed.json")]
    assert "layer" not in names, names
    assert "forward_chunked" not in layer.__dict__
    assert not layer._forward_hooks and not layer._forward_pre_hooks


def test_attribution_has_no_scan_back_bound() -> None:
    """S-T10: gm-attention scanned back at most 4096 spans; the sweep finds the outer span past 5000 inner ones."""
    events: list[dict[str, Any]] = [{"ph": "X", "cat": "user_annotation", "name": "outer", "tid": 1, "ts": 0.0, "dur": 20000.0}]
    events += [
        {"ph": "X", "cat": "user_annotation", "name": "inner", "tid": 1, "ts": 1.0 + 2.0 * i, "dur": 1.0}
        for i in range(5000)
    ]
    events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "tid": 1, "ts": 15000.0, "dur": 1.0,
                   "args": {"correlation": 7}})
    events.append({"ph": "X", "cat": "kernel", "name": "k", "tid": 7, "ts": 15001.0, "dur": 3.0, "args": {"correlation": 7}})
    summary = summarize_trace({"traceEvents": events}, is_component=lambda name: name in ("outer", "inner"))
    assert summary["launches"] == {"outer": 1}
    assert summary["device_time_us"] == {"outer": 3.0}


def test_scoped_refuses_a_module_scoped_twice() -> None:
    """S-T12: a second scope on one module is refused, naming the first; after ``remove()`` it is allowed."""
    layer = nn.Linear(2, 2)
    handle = scoped(layer, "first")
    with pytest.raises(ValueError, match="already carries the profile scope 'first'"):
        scoped(layer, "second")
    handle.remove()
    handle.remove()  # idempotent
    scoped(layer, "second").remove()
    assert not any(key.startswith("_profile_scope") for key in layer.__dict__), list(layer.__dict__)


def test_spans_opening_together_attribute_to_the_shorter() -> None:
    """Build review CN-4: of two component spans opening at one timestamp, the longer opens first, so a point in
    both belongs to the shorter (the innermost), whatever order the trace lists them in."""
    events: list[dict[str, Any]] = [
        {"ph": "X", "cat": "user_annotation", "name": "inner", "tid": 1, "ts": 0.0, "dur": 40.0},
        {"ph": "X", "cat": "user_annotation", "name": "outer", "tid": 1, "ts": 0.0, "dur": 100.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "tid": 1, "ts": 0.0, "dur": 1.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "tid": 1, "ts": 10.0, "dur": 1.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "tid": 1, "ts": 60.0, "dur": 1.0, "args": {"correlation": 3}},
    ]
    for ordered in (events, [events[1], events[0], *events[2:]]):
        summary = summarize_trace({"traceEvents": ordered}, is_component=lambda name: name in ("inner", "outer"))
        assert summary["launches"] == {"inner": 2, "outer": 1}, summary["launches"]


# ---------------------------------------------------------------- batch count and reductions (S-T13 to S-T15)


def test_batch_count_is_the_ceiling_of_the_fraction() -> None:
    """S-T13: ``ceil(f * E)`` with ``f`` as the exact decimal; ``0.1 * 30`` is 3, not 4."""
    assert batch_count(0.25, 256) == 64
    assert batch_count(0.25, 336) == 84
    assert batch_count(0.25, 10) == 3
    assert batch_count(0.1, 30) == 3
    assert batch_count(1.0, 7) == 7
    for fraction in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            batch_count(fraction, 10)
    with pytest.raises(ValueError, match="steps_per_epoch"):
        batch_count(0.25, 0)


def test_the_reductions_exclude_warmup_and_skip_missing_batches() -> None:
    """S-T14: times and memory over the batches after the warm-up, missing batches skipped; the projected epoch."""
    stats = time_statistics([0.5, 0.1, 0.3, 0.2, 0.9], 2)
    assert stats is not None and stats.median == 0.3 and stats.count == 3
    assert stats.mean == pytest.approx(1.4 / 3, rel=1e-15, abs=0.0)
    assert time_statistics([0.5, None, 0.4], 1) == TimeStats(0.4, 0.4, 1)
    assert time_statistics([0.5], 1) is None
    assert memory_peak([90, 70, 50, None, 30], 1) == 70  # skipping one batch too many gives 50
    assert memory_peak([None], 0) is None
    minutes = projected_epoch_minutes(TimeStats(0.3, 0.35, 3), TimeStats(0.6, 0.65, 3), 256)
    assert minutes == pytest.approx(0.9 * 256 / 60, rel=1e-15, abs=0.0)
    assert projected_epoch_minutes(None, TimeStats(0.6, 0.65, 3), 256) is None
    assert projected_epoch_minutes(TimeStats(0.3, 0.35, 3), None, 256) is None


def test_memory_is_absent_on_a_cpu() -> None:
    """S-T15: no memory figure on a CPU; the timed batches are those after the warm-up; train mode is set."""
    model = _Toy(seed=151).eval()
    result = profile_paths(
        [DIRECT, PathConfig("identical")], _toy_builder(model), model, iter(_toy_batches(4, seed=152)),
        n_batches=4, steps_per_epoch=4, warmup=3, device=CPU,
    )
    for r in result.paths:
        assert r.peak_memory is None and r.activation_memory is None and r.baseline_memory is None, r
        assert r.forward is not None and r.forward.count == 4 - 3, r.forward
    assert model.training


# ---------------------------------------------------------------- failures and validation (S-T16 to S-T18)


def test_a_failing_path_is_isolated() -> None:
    """S-T16: a path raising in batch 2 is reported failed there; the others' differences are those of a run
    without it."""
    paths = [DIRECT, PathConfig("shifted"), PathConfig("failing"), PathConfig("scaled")]

    def builder(model: _Toy) -> Callable[[PathConfig], Callable[[object], Tensor]]:
        return _toy_builder(
            model,
            offset=lambda name, b: 1e-3 * b if name == "shifted" else 0.0,
            grad_scale=lambda name, b: 1.0 + 1e-2 * b if name == "scaled" else 1.0,
            fail=lambda name, b: name == "failing" and b == 2,
        )

    model = _Toy(seed=171)
    with_failure = profile_paths(
        paths, builder(model), model, iter(_toy_batches(4, seed=172)), n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
    )
    model = _Toy(seed=171)
    without = profile_paths(
        [p for p in paths if p.name != "failing"], builder(model), model, iter(_toy_batches(4, seed=172)),
        n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
    )
    failing = _path(with_failure, "failing")
    assert failing.status == "failed" and failing.error_batch == 2 and failing.completed_batches == 1
    assert failing.error is not None and "boom" in failing.error
    for name in ("shifted", "scaled"):
        a, b = _path(with_failure, name), _path(without, name)
        assert a.status == "ok" and a.completed_batches == 4
        for label in ("output", "loss", "gradient", "worst_parameter"):
            assert getattr(a, label) == getattr(b, label), f"{name} {label}: {getattr(a, label)} != {getattr(b, label)}"


def test_a_failing_reference_leaves_every_difference_unavailable() -> None:
    """S-T17: ``direct`` raising in batch 1 leaves no difference, names the reason, and keeps the times."""
    model = _Toy(seed=181)
    result = profile_paths(
        [DIRECT, PathConfig("shifted"), PathConfig("identical")],
        _toy_builder(model, offset=lambda name, b: 1e-3 if name == "shifted" else 0.0, fail=lambda name, b: name == "direct"),
        model, iter(_toy_batches(4, seed=182)), n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
    )
    assert _path(result, "direct").status == "failed"
    assert result.reference_error is not None and "direct" in result.reference_error
    for r in result.paths:
        assert (r.output, r.loss, r.gradient, r.worst_parameter) == (None, None, None, None), r
    for name in ("shifted", "identical"):
        assert _path(result, name).forward is not None


def test_profile_paths_validates_its_arguments() -> None:
    """S-T18: every argument error the loop checks, with its message."""
    model = _Toy(seed=191)
    build = _toy_builder(model)

    def call(paths: list[PathConfig], batches: list[tuple[int, Tensor]] | None = None, **overrides: Any) -> None:
        arguments: dict[str, Any] = {"n_batches": 3, "steps_per_epoch": 3, "warmup": 1, "device": CPU}
        arguments.update(overrides)
        profile_paths(paths, build, model, iter(batches if batches is not None else _toy_batches(3, seed=192)), **arguments)

    with pytest.raises(ValueError, match="at least one path"):
        call([])
    with pytest.raises(ValueError, match=r"paths\[0\] must be the reference path 'direct'"):
        call([PathConfig("shifted"), DIRECT])
    with pytest.raises(ValueError, match="more than once"):
        call([DIRECT, PathConfig("twice"), PathConfig("twice")])
    with pytest.raises(ValueError, match="warmup must be at least 0"):
        call([DIRECT], warmup=-1)
    with pytest.raises(ValueError, match="n_batches must exceed warmup"):
        call([DIRECT], n_batches=2, warmup=2)
    with pytest.raises(ValueError, match="must not exceed steps_per_epoch"):
        call([DIRECT], n_batches=4, steps_per_epoch=3)
    with pytest.raises(ValueError, match="components needs trace_dir"):
        call([DIRECT], components=ComponentScopes(lambda m: [], lambda n: True, lambda s: s))
    with pytest.raises(ValueError, match="ran out after 2 of n_batches=3"):
        call([DIRECT], batches=_toy_batches(2, seed=193))


# ---------------------------------------------------------------- conventions (S-T20)


def test_the_relative_and_absolute_differences_follow_the_conventions() -> None:
    """S-T20: ``0/0 = 0``, ``x/0 = inf``, the upcast before subtracting, the complex modulus, empty tensors, the
    errors, and a zero gradient that is never the worst parameter."""
    assert ratio(0.0, 0.0) == 0.0
    assert ratio(1.0, 0.0) == math.inf
    # More than 2x apart, so the float32 difference would round to 1.0: a missing upcast fails.
    assert max_abs_difference(torch.tensor([1.0]), torch.tensor([2.0**-30])) == 1.0 - 2.0**-30
    assert max_abs_difference(torch.tensor([3 + 4j]), torch.tensor([0j])) == 5.0
    assert max_abs(torch.tensor([3 + 4j])) == 5.0
    assert max_abs_difference(torch.empty(0), torch.empty(0)) == 0.0
    assert max_abs(torch.empty(0)) == 0.0
    with pytest.raises(ValueError, match="shape"):
        max_abs_difference(torch.zeros(2), torch.zeros(3))
    with pytest.raises(ValueError):
        gradient_difference({"a": torch.zeros(1)}, {"b": torch.zeros(1)})
    with pytest.raises(ValueError):
        gradient_difference({"a": torch.zeros(1), "b": torch.zeros(1)}, {"b": torch.zeros(1), "a": torch.zeros(1)})
    grads = {"z": torch.zeros(2, dtype=torch.float64), "a": torch.tensor([1.0, 3.0], dtype=torch.float64)}
    reference = {"z": torch.zeros(2, dtype=torch.float64), "a": torch.tensor([1.0, 2.0], dtype=torch.float64)}
    assert gradient_difference(grads, reference) == (1.0, 0.5, "a", 0.5)


def test_a_nan_gradient_is_never_reported_as_agreement() -> None:
    """Build review CN-1: a NaN gradient makes the gradient difference NaN and is named as the worst parameter,
    wherever it sits among the parameters, and through the loop."""
    nan = math.nan
    for position in (0, 1):
        grads = {"a": torch.tensor([1.0]), "b": torch.tensor([1.0])}
        reference = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
        poisoned = "ab"[position]
        grads[poisoned] = torch.tensor([nan])
        absolute, relative, worst, worst_ratio = gradient_difference(grads, reference)
        assert math.isnan(absolute) and math.isnan(relative), (absolute, relative)
        assert worst == poisoned and math.isnan(worst_ratio), (worst, worst_ratio)
    assert math.isnan(ratio(nan, 0.0)) and math.isnan(ratio(1.0, nan))

    model = _Toy(seed=201)
    result = profile_paths(
        [DIRECT, PathConfig("poisoned")], _toy_builder(model, grad_scale=lambda name, b: nan if name == "poisoned" else 1.0),
        model, iter(_toy_batches(3, seed=202)), n_batches=3, steps_per_epoch=3, warmup=1, device=CPU,
    )
    poisoned_path = _path(result, "poisoned")
    assert poisoned_path.gradient is not None and math.isnan(poisoned_path.gradient.absolute.value), poisoned_path.gradient
    assert poisoned_path.worst_parameter is not None and poisoned_path.worst_parameter.name == "gain"
    assert math.isnan(poisoned_path.worst_parameter.relative)

    # Build review CN-9 (deviation B-5): NaN only in batch 3, after finite peaks in batches 1 and 2, replaces them
    # and is not replaced by batch 4's finite value.
    model = _Toy(seed=203)
    result = profile_paths(
        [DIRECT, PathConfig("late")],
        _toy_builder(model, grad_scale=lambda name, b: (nan if b == 3 else 1.01) if name == "late" else 1.0),
        model, iter(_toy_batches(4, seed=204)), n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
    )
    late = _path(result, "late")
    assert late.gradient is not None and math.isnan(late.gradient.absolute.value) and late.gradient.absolute.batch == 3, late.gradient
    assert late.worst_parameter is not None and late.worst_parameter.batch == 3 and math.isnan(late.worst_parameter.relative)


# ---------------------------------------------------------------- summary (S-T21)


def _named_tuple_object(value: Any) -> dict[str, Any]:
    return dict(value._asdict())


def test_the_summary_carries_every_quantity_and_the_provenance(tmp_path: Path) -> None:
    """S-T21: ``summary.json`` holds the provenance, the batch counts and every field of every path, a failed
    path's error included; a trace per completed path; an infinite ratio round-trips."""
    model = _Toy(seed=211)
    paths = [DIRECT, PathConfig("scaled"), PathConfig("failing")]
    # direct scales gain's gradient by 0, so scaled's relative gain difference is x / 0 = inf.
    build = _toy_builder(
        model, grad_scale=lambda name, b: 0.0 if name == "direct" else 1.0, fail=lambda name, b: name == "failing" and b == 2,
    )
    components = ComponentScopes(
        scope_model=lambda m: [scoped(m, "toy")], is_component=lambda n: n == "toy", fold=lambda s: s,
    )
    result = profile_paths(
        paths, build, model, iter(_toy_batches(4, seed=212)), n_batches=4, steps_per_epoch=4, warmup=1, device=CPU,
        components=components, trace_dir=tmp_path / "traces",
    )
    details = {"arm": "toy", "nodes": 7}
    record = provenance(
        CPU, config_dir="bundle/configs", config_name="toy", overrides=["seed=3"], paths=paths, parameters=21, **details,
    )
    summary_path = tmp_path / "out" / "summary.json"
    write_summary(summary_path, record, result)
    text = summary_path.read_text()
    assert text.endswith("\n")
    data = json.loads(text)

    assert set(data) == {"provenance", "n_batches", "warmup", "steps_per_epoch", "reference_error", "paths"}
    assert set(data["provenance"]) == {
        "git_revision", "torch", "device", "device_name", "config_dir", "config_name", "overrides",
        "runtime_switches", "parameters", "path_switches", *details,
    }
    assert data["provenance"]["config_name"] == "toy" and data["provenance"]["overrides"] == ["seed=3"]
    assert data["provenance"]["parameters"] == 21 and data["provenance"]["arm"] == "toy"
    assert data["provenance"]["path_switches"] == {p.name: switch_states(p, CPU) for p in paths}
    assert (data["n_batches"], data["warmup"], data["steps_per_epoch"], data["reference_error"]) == (4, 1, 4, None)

    assert [entry["config"]["name"] for entry in data["paths"]] == [p.name for p in paths]
    for entry, r in zip(data["paths"], result.paths, strict=True):
        assert set(entry) == {f.name for f in fields(PathResult)}, set(entry) ^ {f.name for f in fields(PathResult)}
        assert entry["config"] == asdict(r.config)
        for name in ("status", "error", "error_batch", "completed_batches", "peak_memory", "activation_memory",
                     "baseline_memory", "projected_epoch_minutes", "fused_calls", "component_error"):
            assert entry[name] == getattr(r, name), name
        for name in ("forward", "backward"):
            stats = getattr(r, name)
            assert entry[name] == (None if stats is None else _named_tuple_object(stats)), name
        for name in ("output", "loss", "gradient"):
            difference = getattr(r, name)
            expected = None if difference is None else {
                "absolute": _named_tuple_object(difference.absolute), "relative": _named_tuple_object(difference.relative),
            }
            assert entry[name] == expected, name
        expected_worst = None if r.worst_parameter is None else asdict(r.worst_parameter)
        assert entry["worst_parameter"] == expected_worst
        if r.components is None:
            assert entry["components"] is None
        else:
            assert entry["components"]["trace"] == str(r.components.trace)
            assert entry["components"]["rows"] == {k: _named_tuple_object(v) for k, v in r.components.rows.items()}
            assert entry["components"]["wall_seconds"] == r.components.wall_seconds

    failing = data["paths"][2]
    assert failing["status"] == "failed" and failing["error_batch"] == 2 and "boom" in failing["error"]
    assert math.isinf(data["paths"][1]["worst_parameter"]["relative"])
    for r in result.paths:
        assert (tmp_path / "traces" / f"trace_{r.config.name}.json").exists() == (r.status == "ok"), r.config.name


def test_the_report_shows_every_path_and_status() -> None:
    """S-T22: every path and status in the report, the declined fused kernels, a fused path's failure in batch 1
    in their place, and blank memory cells on a CPU."""
    model = _Toy(seed=221)
    paths = [
        DIRECT, PathConfig("shifted"), FACTOR_FUSED, STENCIL,
        PathConfig("fused-broken", fused_attention=True), PathConfig("late"),
    ]

    def build_run(config: PathConfig) -> Callable[[object], Tensor]:
        if config.stencil:
            raise PathUnavailable("no stencil plans here.")
        inner = _toy_builder(
            model, offset=lambda name, b: 1e-3 if name == "shifted" else 0.0,
            fail=lambda name, b: (name == "fused-broken") or (name == "late" and b == 2),
        )(config)
        return inner

    result = profile_paths(paths, build_run, model, iter(_toy_batches(3, seed=222)), n_batches=3, steps_per_epoch=3,
                           warmup=1, device=CPU)
    report = format_report(result, CPU)
    for config in paths:
        assert config.name in report, config.name
    assert "not available: no stencil plans here." in report
    assert "failed at batch 2: RuntimeError: boom" in report
    block2 = report.split("differences against direct", 1)[1].splitlines()
    factor_fused_row = next(line for line in block2 if line.startswith("factor-fused "))
    assert "declined" in factor_fused_row, factor_fused_row
    broken_row = next(line for line in block2 if line.startswith("fused-broken "))
    assert "failed at batch 1" in broken_row and "declined" not in broken_row, broken_row
    lines = report.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("path ") and "peak MiB" in line)
    columns = [cell.strip() for cell in lines[header].split("|")]
    for line in lines[header + 2:]:
        if not line.strip() or line.startswith("only activations"):
            break
        cells = [cell.strip() for cell in line.split("|")]
        if cells[1] != "ok":
            continue
        assert len(cells) == len(columns), line
        for column in ("peak MiB", "baseline MiB", "activations MiB"):
            assert cells[columns.index(column)] == "", f"{cells[0]} {column}: {cells[columns.index(column)]!r}"
        assert cells[columns.index("fwd median ms")] != "", line


# ---------------------------------------------------------------- release of a failed path (S-T34)


def test_a_failed_backward_releases_its_graph_before_the_next_path() -> None:
    """S-T34: a path whose backward raises keeps a tensor alive only through its graph; the next path finds it
    released before its own forward."""
    model = _Toy(seed=341)
    references: list[weakref.ref[Tensor]] = []

    def build_run(config: PathConfig) -> Callable[[object], Tensor]:
        def run(batch: object) -> Tensor:
            _, x = batch  # type: ignore[misc]
            model.offset, model.grad_scale = 0.0, 1.0
            if config.name == "oom":
                kept = torch.ones(1000, dtype=torch.float64)
                references.append(weakref.ref(kept))
                loss = _KeepAndFail.apply(model(x).square().mean(), kept)
                del kept
                assert references[-1]() is not None, "the control: only the graph keeps the tensor alive"
                return loss
            if config.name == "identical":
                assert all(ref() is None for ref in references), "the failed path's graph is still alive"
            return model(x).square().mean()

        return run

    result = profile_paths(
        [DIRECT, PathConfig("oom"), PathConfig("identical")], build_run, model, iter(_toy_batches(3, seed=342)),
        n_batches=3, steps_per_epoch=3, warmup=1, device=CPU,
    )
    oom, identical = _path(result, "oom"), _path(result, "identical")
    assert references, "the oom path never ran"
    assert oom.status == "failed" and oom.error_batch == 1 and "out of memory" in (oom.error or "")
    assert identical.status == "ok" and identical.completed_batches == 3, identical.error


# ---------------------------------------------------------------- checkpointed recomputation (S-T35)


class _Checkpointed(nn.Module):
    """A block of several layers run through non-reentrant checkpointing, early stop left on (the default)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.block = nn.Sequential(
            nn.Linear(4, 8, dtype=torch.float64), nn.Tanh(),
            nn.Linear(8, 8, dtype=torch.float64), nn.Tanh(),
            nn.Linear(8, 4, dtype=torch.float64),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=False)


def _cpu_ops(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("ph") == "X" and e.get("cat") == "cpu_op"]


def test_checkpointed_recomputation_closes_its_scope(tmp_path: Path) -> None:
    """S-T35: the recomputed forward's ops are attributed to its block; the backward ops after the recomputation
    stops are not; a forward that raises leaves no scope open."""
    model = _Checkpointed(seed=351)
    x = torch.randn(6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(352))
    components = ComponentScopes(
        scope_model=lambda m: [scoped(m.block, "block")], is_component=lambda n: n == "block", fold=lambda s: s,
    )
    result = profile_paths(
        [DIRECT], lambda config: (lambda batch: model(batch).square().sum()), model, iter([x]),
        n_batches=1, steps_per_epoch=1, warmup=0, device=CPU, components=components, trace_dir=tmp_path,
    )
    assert result.paths[0].components is not None, result.paths[0].component_error
    trace = tmp_path / "trace_direct.json"
    events = json.loads(trace.read_text())["traceEvents"]
    spans = sorted(
        (e["ts"], e["ts"] + e["dur"], e["tid"]) for e in events
        if e.get("ph") == "X" and e.get("cat") == "user_annotation" and e["name"] == "block"
    )
    assert len(spans) == 2, f"expected the forward and the recomputation, got {spans}"
    (_, forward_end, _), (recompute_start, recompute_end, recompute_tid) = spans
    assert forward_end <= recompute_start
    ops = _cpu_ops(events)
    inside = [e for e in ops if any(tid == e["tid"] and start <= e["ts"] <= end for start, end, tid in spans)]
    recomputed = [e for e in ops if e["tid"] == recompute_tid and recompute_start <= e["ts"] <= recompute_end]
    after = [e for e in ops if e["tid"] == recompute_tid and e["ts"] > recompute_end]
    assert recomputed, "no op inside the recomputation's scope"
    assert after, "no backward op after the recomputation stopped: its scope did not close"
    summary = summarize_trace(trace, is_component=lambda n: n == "block")
    assert summary["cpu_ops"].get("block", 0) == len(inside)
    assert summary["cpu_ops"].get("(unscoped)", 0) == len(ops) - len(inside)
    assert not any(key.startswith("_profile_scope") for key in model.block.__dict__), list(model.block.__dict__)

    class Raising(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            raise RuntimeError("raised inside the forward")

    raising = Raising()
    handle = scoped(raising, "raising")
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with pytest.raises(RuntimeError, match="raised inside the forward"):
            raising(x)
        assert "_profile_scope" not in raising.__dict__, "a scope is still in flight after the forward raised"
        torch.add(x, 1.0)
    handle.remove()
    events = [*_annotations(prof, tmp_path / "raising.json")]
    raised = [e for e in events if e["name"] == "raising"]
    assert len(raised) == 1, raised
    exported = json.loads((tmp_path / "raising.json").read_text())["traceEvents"]
    adds = [e for e in _cpu_ops(exported) if e["name"] == "aten::add"]
    assert adds and raised[0]["ts"] + raised[0]["dur"] <= min(e["ts"] for e in adds), "the scope stayed open"
