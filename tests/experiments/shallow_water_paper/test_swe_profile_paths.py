"""Tests for ``experiments.shallow_water_paper.profile_paths``: the shallow-water arms as the profiler builds them.

Oracles: ``build_scalar_experiment`` after the same ``set_seed`` (the depth-1 arm is the one ``train.py`` builds,
S-T23); the config and ``hydra.utils.instantiate`` (the single-level arm on its Gauss-Legendre level, S-T24); the
direct path through the released step on the solver's data, in float32 to relative 2e-4 (S-T25); the stated exits
of the entry point, which come before anything is built and before the CUDA check where they are argument errors
(S-T26, S-T27). The configs are the bundle primaries composed with ``tests/experiments/shallow_water_paper/
test_train.py``'s tiny overrides; everything runs on the CPU.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from torch import Tensor

import experiments.shallow_water_paper.profile_paths as swe
from experiments.profiling import PathConfig, ProfileResult
from experiments.shallow_water.models import GmAttentionDepth1
from experiments.shallow_water_paper.profile_paths import SweArm, SweOptions, build_swe_arm, profile
from experiments.shallow_water_paper.train import build_scalar_experiment
from gm_attention.discretization.grids.icosphere import IcosphereMultiresolution
from gm_attention.nn.stencil_plan import StencilPlans
from gm_attention.training.reproducibility import set_seed

ROOT = Path(__file__).resolve().parents[3]
#: The depth-1 arm's bundle and the single-level arm's.
BENCHMARK = ROOT / "SWE_128x256_Benchmark" / "configs"
ZERO_SHOT = ROOT / "SWE_256x512_ZeroShot" / "configs"
CPU = torch.device("cpu")
#: ``tests/experiments/shallow_water_paper/test_train.py``'s ``TINY``: small enough for CPU seconds.
TINY = [
    "grid.subdivisions=2",
    "device=cpu",
    "seed=0",
    "training.batch_size=2",
    "data.nlat=32",
    "data.nlon=64",
    "data.solver_substeps=1",
    "data.num_train_examples=4",
    "data.num_val_examples=2",
    "data.normalization_examples=1",
]
#: float32 agreement with the direct path, relative.
RTOL_FLOAT32 = 2e-4
#: The provenance keys every summary carries.
PROVENANCE_KEYS = {
    "git_revision", "torch", "device", "device_name", "config_dir", "config_name", "overrides",
    "runtime_switches", "parameters", "path_switches",
}
#: The shallow-water details keys.
SWE_DETAILS_KEYS = {
    "arm", "data", "shape", "nodes", "edges", "forced_config", "n_batches", "warmup", "steps_per_epoch", "epoch_fraction",
    "batch", "tensor_grid",
}
#: The depth-1 architecture on the 8x16 -> 4x8 Gauss-Legendre pair: radii with neighbours on both levels.
TENSOR_GRID_OVERRIDES = [
    "model.architecture.multiplicity=2", "model.architecture.num_layers=1", "model.architecture.deep_cutoff=1.2",
    "model.architecture.decode_refine_cutoff=0.6",
]
#: The two arms of S-T25, each small enough that the solver and four paths run in seconds.
ARMS: dict[str, tuple[Path, str, list[str], SweOptions]] = {
    "single-level": (
        ZERO_SHOT, "gm_l5_100",
        ["model.architecture.deep_cutoff=0.55", "model.architecture.conv_cutoff=0.4", "model.architecture.multiplicity=2",
         "model.architecture.num_layers=1", "model.architecture.chunk_size=16"],
        SweOptions(shape=(8, 16), epoch_fraction=0.75, warmup=1),
    ),
    "depth-1": (
        BENCHMARK, "gm_attention_depth1",
        ["model.architecture.multiplicity=2", "model.architecture.num_layers=1", "model.architecture.deep_cutoff=0.7",
         "model.architecture.decode_refine_cutoff=0.4"],
        SweOptions(epoch_fraction=0.75, warmup=1),
    ),
}


def _cfg(config_dir: Path, config_name: str, *overrides: str) -> DictConfig:
    """The bundle config with the tiny overrides; composed from the repository root (the search path)."""
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name=config_name, overrides=[*TINY, *overrides])


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ---------------------------------------------------------------- the arms (S-T23)


def test_the_depth1_arm_is_the_one_train_builds() -> None:
    """S-T23: the profiler's depth-1 arm against ``set_seed`` + ``build_scalar_experiment`` on the same config."""
    cfg = _cfg(BENCHMARK, "gm_attention_depth1")
    arm = build_swe_arm(cfg, CPU, shape=swe.DEFAULT_SHAPE, max_buckets=8)
    set_seed(int(cfg.seed))
    expected = build_scalar_experiment(cfg, CPU)
    model, reference = arm.experiment.model, expected.model
    assert arm.kind == "depth-1"
    assert type(model) is type(reference) is GmAttentionDepth1
    assert isinstance(arm.experiment.geometry, IcosphereMultiresolution)
    assert model.encode_cutoff == reference.encode_cutoff
    geometry = expected.geometry
    assert isinstance(geometry, IcosphereMultiresolution)
    assert list(arm.edges.values()) == [
        geometry.levels[0].edges_within(reference.decode_refine_cutoff).n_edges,
        geometry.levels[1].edges_within(reference.deep_cutoff).n_edges,
        geometry.hops[0].down_edges.n_edges,
        geometry.hops[0].up_edges.n_edges,
    ], arm.edges
    state, expected_state = model.state_dict(), reference.state_dict()
    assert list(state) == list(expected_state)
    for name, value in state.items():
        assert torch.equal(value, expected_state[name]), f"{name}: max |diff| {float((value - expected_state[name]).abs().max()):.3e}"


def test_the_single_level_arm_runs_on_a_gauss_legendre_level() -> None:
    """S-T24: the single-level arm on an 8x16 Gauss-Legendre level, its plans at the config's radii, the
    configured chunking, and the weights ``set_seed`` + ``instantiate`` give."""
    cfg = _cfg(ZERO_SHOT, "gm_l5_100", "model.architecture.chunk_size=16")
    arm = build_swe_arm(cfg, CPU, shape=(8, 16), max_buckets=8)
    architecture = cfg.model.architecture
    assert arm.kind == "single-level"
    assert arm.experiment.grid is not None and arm.experiment.grid.n_nodes == 128
    # StencilPlans keys its cutoffs rounded to 12 decimals (SphericalDiscretization._radius_key); build deviation B-9.
    assert arm.plans is not None
    assert arm.plans.cutoffs == pytest.approx((float(architecture.conv_cutoff), float(architecture.deep_cutoff)), abs=1e-12)
    model = arm.experiment.model
    assert model.chunk_size == 16
    set_seed(int(cfg.seed))
    expected = hydra.utils.instantiate(architecture, input_field_type={0: 4}, output_field_type={0: 3})
    state, expected_state = model.state_dict(), expected.state_dict()
    assert list(state) == list(expected_state)
    for name, value in state.items():
        assert torch.equal(value, expected_state[name]), f"{name}: max |diff| {float((value - expected_state[name]).abs().max()):.3e}"


# ---------------------------------------------------------------- the paths through the released step (S-T25)


@pytest.mark.parametrize("arm_name", list(ARMS))
def test_the_swe_paths_agree_through_the_released_step(
    arm_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-T25: every path against the direct path on three solver samples, the summary and the traces."""
    config_dir, config_name, overrides, options = ARMS[arm_name]
    cfg = _cfg(config_dir, config_name, *overrides)
    built: list[SweArm] = []
    original = swe.build_swe_arm
    # Which path is running, and the geometry each path hands the model (build review CN-2): a stencil path that
    # silently ran the graph step would agree with direct exactly and pass the agreement checks below.
    running = [""]
    geometries: dict[str, set[type]] = {}

    def capturing(*args: Any, **kwargs: Any) -> SweArm:
        arm = original(*args, **kwargs)
        arm.experiment.model.register_forward_pre_hook(
            lambda module, inputs: geometries.setdefault(running[0], set()).add(type(inputs[1]))
        )
        built.append(arm)
        return arm

    original_build_run = swe.build_run

    def spying_build_run(arm: SweArm, device: torch.device) -> Callable[[PathConfig], Callable[[Any], Tensor]]:
        build = original_build_run(arm, device)

        def spied(config: PathConfig) -> Callable[[Any], Tensor]:
            run = build(config)

            def recorded(sample: Any) -> Tensor:
                running[0] = config.name
                return run(sample)

            return recorded

        return spied

    monkeypatch.setattr(swe, "build_swe_arm", capturing)
    monkeypatch.setattr(swe, "build_run", spying_build_run)
    record, result = profile(
        cfg, CPU, options, config_dir=str(config_dir), config_name=config_name, overrides=[*TINY, *overrides],
        output_dir=tmp_path,
    )
    assert isinstance(result, ProfileResult) and len(built) == 1
    arm = built[0]
    assert arm.kind == arm_name
    by_name = {r.config.name: r for r in result.paths}
    available = ["direct", "factored", "factor-fused"] + (["stencil"] if arm_name == "single-level" else [])
    for name in available:
        assert by_name[name].status == "ok", f"{name}: {by_name[name].error}"
        expected_geometry = StencilPlans if name == "stencil" else type(arm.experiment.geometry)
        assert geometries.get(name) == {expected_geometry}, f"{name} ran on {geometries.get(name)}"
    for r in result.paths[1:]:
        if r.status != "ok":
            continue
        for label in ("output", "loss", "gradient"):
            difference = getattr(r, label)
            assert difference is not None and difference.relative.value <= RTOL_FLOAT32, (
                f"{r.config.name} {label}: relative max |diff| {difference.relative.value if difference else None}"
            )
    assert sum(by_name["factor-fused"].fused_calls.values()) > 0, "no fused kernel ran: the check is vacuous"
    if arm_name == "depth-1":
        assert by_name["stencil"].status == "not available"
    assert all(m.training for m in arm.experiment.model.modules())

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["provenance"] == record
    assert set(record) == PROVENANCE_KEYS | SWE_DETAILS_KEYS, set(record) ^ (PROVENANCE_KEYS | SWE_DETAILS_KEYS)
    assert record["arm"] == arm_name
    assert record["data"]["source"] == "solver" and "spectral_cache" in record["data"]
    assert record["shape"] == ([8, 16] if arm_name == "single-level" else None)
    assert record["nodes"] == arm.experiment.n_nodes
    assert record["edges"] == arm.edges
    assert record["forced_config"] == {}
    assert (record["n_batches"], record["warmup"], record["steps_per_epoch"], record["epoch_fraction"]) == (3, 1, 4, 0.75)
    for r in result.paths:
        if r.status == "ok":
            assert (tmp_path / f"trace_{r.config.name}.json").exists(), r.config.name
            assert r.components is not None, f"{r.config.name}: {r.component_error}"
            rows = set(r.components.rows)
            assert {"attention", "ffn", "block-other"} <= rows and rows & {"encoder", "encode"}, rows


def test_a_batch_runs_the_stencil_path_as_one_call_and_the_graph_paths_per_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--batch 2`` on the single-level arm: the stencil path sees ``(2, n_nodes)`` fields on its plans, every
    graph path one ``(n_nodes,)`` field per sample, the losses are the samples' means on both, and every path still
    agrees with direct; the batch is recorded and halves the steps per epoch."""
    config_dir, config_name, overrides, options = ARMS["single-level"]
    cfg = _cfg(config_dir, config_name, *overrides)
    running = [""]
    shapes: dict[str, set[tuple]] = {}
    geometries: dict[str, set[type]] = {}
    original = swe.build_swe_arm

    def capturing(*args: Any, **kwargs: Any) -> SweArm:
        arm = original(*args, **kwargs)

        def record(module: Any, inputs: Any) -> None:
            shapes.setdefault(running[0], set()).add(tuple(inputs[0].batch_shape))
            geometries.setdefault(running[0], set()).add(type(inputs[1]))

        arm.experiment.model.register_forward_pre_hook(record)
        return arm

    original_build_run = swe.build_run

    def spying_build_run(arm: SweArm, device: torch.device) -> Callable[[PathConfig], Callable[[Any], Tensor]]:
        build = original_build_run(arm, device)

        def spied(config: PathConfig) -> Callable[[Any], Tensor]:
            run = build(config)

            def recorded(sample: Any) -> Tensor:
                running[0] = config.name
                assert sample.input.ndim == 3 and sample.input.shape[0] == 2, tuple(sample.input.shape)
                return run(sample)

            return recorded

        return spied

    monkeypatch.setattr(swe, "build_swe_arm", capturing)
    monkeypatch.setattr(swe, "build_run", spying_build_run)
    batched = SweOptions(shape=options.shape, epoch_fraction=1.0, warmup=0, batch=2)
    record, result = profile(
        cfg, CPU, batched, config_dir=str(config_dir), config_name=config_name, overrides=[*TINY, *overrides],
        output_dir=tmp_path,
    )
    n = options.shape[0] * options.shape[1]
    by_name = {r.config.name: r for r in result.paths}
    for name in ("direct", "factored", "factor-fused", "stencil"):
        assert by_name[name].status == "ok", f"{name}: {by_name[name].error}"
    assert shapes["stencil"] == {(2, n)} and geometries["stencil"] == {StencilPlans}
    for name in ("direct", "factored", "factor-fused"):
        assert shapes[name] == {(n,)}, f"{name} saw {shapes[name]}"
    for r in result.paths[1:]:
        for label in ("output", "loss", "gradient"):
            difference = getattr(r, label)
            assert difference is not None and difference.relative.value <= RTOL_FLOAT32, (
                f"{r.config.name} {label}: relative max |diff| {difference.relative.value if difference else None}"
            )
    assert record["batch"] == 2 and record["steps_per_epoch"] == 2 and record["n_batches"] == 2


def test_the_depth1_arm_on_a_tensor_grid_pair_has_a_stencil_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--tensor-grid``: the depth-1 architecture with the bipartite decoder on the 8x16 -> 4x8 Gauss-Legendre
    pair, both levels with plans, the transfer radii at their defaults (the refinement radius, one coarse row
    spacing), a stencil step that agrees with direct, every path through the profiler, and the pair recorded."""
    from experiments.shallow_water.tensor_multiresolution import TensorGridMultiresolution
    from experiments.stanford_2d3ds.geometry import row_spacing
    cfg = _cfg(BENCHMARK, "gm_attention_depth1", *TENSOR_GRID_OVERRIDES)
    arm = build_swe_arm(cfg, CPU, shape=(8, 16), max_buckets=8, tensor_grid=True)
    assert arm.kind == "depth-1" and arm.stencil_step is not None and arm.plans is None
    model = arm.experiment.model
    assert isinstance(model, GmAttentionDepth1) and model.decode_mode == "bipartite"
    assert model.encode_cutoff == pytest.approx(0.6) and model.decode_interpolate_cutoff == pytest.approx(row_spacing(4, "legendre-gauss"))
    geometry = arm.experiment.geometry
    assert isinstance(geometry, TensorGridMultiresolution) and geometry.shapes == ((8, 16), (4, 8))
    assert arm.tensor_grid == {"fine": [8, 16], "coarse": [4, 8], "encode_cutoff": 0.6, "interpolate_cutoff": pytest.approx(row_spacing(4, "legendre-gauss"))}
    assert set(arm.edges) == {"fine r=0.6", "coarse r=1.2", "encode (fine->coarse)", "decode interpolate (coarse->fine)"}
    with pytest.raises(SystemExit, match="even"):
        build_swe_arm(cfg, CPU, shape=(7, 16), max_buckets=8, tensor_grid=True)
    with pytest.raises(SystemExit, match="single-level arm already runs"):
        build_swe_arm(_cfg(ZERO_SHOT, "gm_l5_100"), CPU, shape=(8, 16), max_buckets=8, tensor_grid=True)

    running = [""]
    geometries: dict[str, set[type]] = {}
    original = swe.build_swe_arm

    def capturing(*args: Any, **kwargs: Any) -> SweArm:
        built = original(*args, **kwargs)
        built.experiment.model.register_forward_pre_hook(
            lambda module, inputs: geometries.setdefault(running[0], set()).add(type(inputs[1].levels[1]))
        )
        return built

    original_build_run = swe.build_run

    def spying_build_run(built: SweArm, device: torch.device) -> Callable[[PathConfig], Callable[[Any], Tensor]]:
        build = original_build_run(built, device)

        def spied(config: PathConfig) -> Callable[[Any], Tensor]:
            run = build(config)

            def recorded(sample: Any) -> Tensor:
                running[0] = config.name
                return run(sample)

            return recorded

        return spied

    monkeypatch.setattr(swe, "build_swe_arm", capturing)
    monkeypatch.setattr(swe, "build_run", spying_build_run)
    options = SweOptions(
        shape=(8, 16), epoch_fraction=0.75, warmup=1, tensor_grid=True, batch=2,
        paths=["direct", "factored", "factor-fused", "stencil", "stencil+factor-fused"],
    )
    record, result = profile(
        cfg, CPU, options, config_dir=str(BENCHMARK), config_name="gm_attention_depth1",
        overrides=[*TINY, *TENSOR_GRID_OVERRIDES], output_dir=tmp_path,
    )
    by_name = {r.config.name: r for r in result.paths}
    for name in ("direct", "factored", "factor-fused", "stencil", "stencil+factor-fused"):
        assert by_name[name].status == "ok", f"{name}: {by_name[name].error}"
    from gm_attention.discretization.discretization import SphericalDiscretization
    assert geometries["stencil"] == geometries["stencil+factor-fused"] == {StencilPlans} and geometries["direct"] == {SphericalDiscretization}
    assert sum(by_name["stencil+factor-fused"].fused_calls.values()) > 0, "the transfers did not run fused"
    assert by_name["stencil"].fused_calls == {}
    for name in ("stencil", "stencil+factor-fused"):
        components = by_name[name].components
        assert components is not None and {"encode", "decode", "attention"} <= set(components.rows), (name, components and components.rows)
    for r in result.paths[1:]:
        for label in ("output", "loss", "gradient"):
            difference = getattr(r, label)
            assert difference is not None and difference.relative.value <= RTOL_FLOAT32, (
                f"{r.config.name} {label}: relative max |diff| {difference.relative.value if difference else None}"
            )
    assert record["shape"] == [8, 16] and record["tensor_grid"]["coarse"] == [4, 8] and record["batch"] == 2
    assert set(record) == PROVENANCE_KEYS | SWE_DETAILS_KEYS


# ---------------------------------------------------------------- the entry point's exits (S-T26, S-T27)


def test_the_swe_entry_point_needs_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T26: without CUDA the entry point exits before building anything."""
    _forbid_cuda(monkeypatch)

    def refuse(*args: Any, **kwargs: Any) -> SweArm:
        raise AssertionError("build_swe_arm ran before the CUDA check")

    monkeypatch.setattr(swe, "build_swe_arm", refuse)
    with pytest.raises(SystemExit, match="CUDA"):
        swe.main([])


def test_out_of_range_measurement_flags_exit_before_the_cuda_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build review CN-6 and CN-11: ``--epoch-fraction`` outside ``(0, 1]``, a negative ``--warmup``, a ``--shape``,
    ``--max-buckets`` or ``--batch`` below 1 exit naming the flag, before the CUDA check (spec §3.3)."""
    _forbid_cuda(monkeypatch)
    for argv, flag in ((["--epoch-fraction", "0"], "--epoch-fraction"), (["--epoch-fraction", "1.5"], "--epoch-fraction"),
                       (["--warmup", "-1"], "--warmup"), (["--shape", "0", "4"], "--shape"),  # CN-11
                       (["--max-buckets", "0"], "--max-buckets"), (["--batch", "0"], "--batch"),
                       (["--encode-cutoff", "0"], "--encode-cutoff"), (["--tensor-grid"], "--tensor-grid"),
                       (["--config-dir", str(BENCHMARK), "--config-name", "gm_attention_depth1", "--tensor-grid", "--shape", "7", "16"], "--shape")):
        with pytest.raises(SystemExit) as raised:
            swe.main(argv)
        assert flag in str(raised.value) and "CUDA" not in str(raised.value), str(raised.value)


def test_the_fifth_path_belongs_to_the_tensor_grid_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    """``stencil+factor-fused`` is refused without ``--tensor-grid`` (the released arms have no transfers to fuse,
    or none at all), before the CUDA check."""
    _forbid_cuda(monkeypatch)
    with pytest.raises(SystemExit) as raised:
        swe.main(["--config-dir", str(BENCHMARK), "--config-name", "gm_attention_depth1", "--paths", "stencil+factor-fused"])
    assert "stencil+factor-fused" in str(raised.value) and "CUDA" not in str(raised.value)


def test_an_unknown_path_exits_listing_the_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T27: an unknown ``--paths`` entry exits naming it and the choices, before the CUDA check."""
    _forbid_cuda(monkeypatch)
    with pytest.raises(SystemExit) as raised:
        swe.main(["--paths", "nope"])
    message = str(raised.value)
    assert "nope" in message and "factor-fused" in message, message
