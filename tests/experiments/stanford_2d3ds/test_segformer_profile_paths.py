"""Tests for ``experiments.stanford_2d3ds.profile_paths``: the GM SegFormer as the profiler builds and runs it.

Oracles: the stated exits of the entry point, which come before the CUDA check and before any synthetic file is
written (S-T28 to S-T30); the direct path through the released step on synthetic panoramas, in float32 to relative
2e-4, every path including the stencil paths, whose panoramas run as one batch on the tiled hierarchy with its plans (S-T31, slow); the profiler's event
list for the scopes (S-T32); the definition of the data record and of ``--dataset`` (S-T33). The tiny config is
``tests/experiments/stanford_2d3ds/test_train_stencil.py``'s; everything runs on the CPU.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.profiler import ProfilerActivity
from torch.utils.data import DataLoader

import experiments.stanford_2d3ds.profile_paths as seg
from experiments.profiling import PathConfig
from experiments.stanford_2d3ds.profile_paths import (
    DataSource,
    SegformerArm,
    SegformerOptions,
    apply_data_source,
    compose_config,
    profile,
    resolve_data_source,
    segformer_details,
)
from tests.support.synthetic_2d3ds import write_synthetic_dataset

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "S2D3DS_128x256_Segmentation" / "configs"
CPU = torch.device("cpu")
#: ``tests/experiments/stanford_2d3ds/test_train_stencil.py``'s ``TINY``.
TINY = [
    "model.architecture.multiplicities=[2,4]", "model.architecture.heads=[1,1]", "model.architecture.depths=[1,1]",
    "model.architecture.readout_channels=[8,16]", "model.architecture.drop_path_rate=0.0",
    "model.architecture.decoder_dropout=0.0", "model.grid_internal=legendre-gauss",
    "data.img_size=[32,64]", "data.split_ratios=[0.5,0.25,0.25]", "data.num_workers=0", "device=cpu",
]
#: Two panoramas per forward and per optimizer step: 8 training panoramas in pairs, so E = 4.
PAIRS = ["training.panoramas_per_forward=2", "training.batch_size=2"]
#: float32 agreement with the direct path, relative.
RTOL_FLOAT32 = 2e-4
PROVENANCE_KEYS = {
    "git_revision", "torch", "device", "device_name", "config_dir", "config_name", "overrides",
    "runtime_switches", "parameters", "path_switches",
}
SEGFORMER_DETAILS_KEYS = {
    "arm", "data", "panoramas_per_forward", "levels", "forced_config", "n_batches", "warmup", "steps_per_epoch",
    "epoch_fraction",
}


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _cfg(*overrides: str) -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        return compose(config_name="sos2_segformer", overrides=[*TINY, *overrides])


# ---------------------------------------------------------------- the entry point's exits (S-T28 to S-T30)


def test_a_missing_dataset_exits_naming_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T28: a missing ``--dataset`` file, or a missing default file, exits naming it and ``--synthetic``,
    before the CUDA check."""
    _forbid_cuda(monkeypatch)
    absent = tmp_path / "absent.h5"
    with pytest.raises(SystemExit) as raised:
        seg.main(["--dataset", str(absent)])
    assert str(absent) in str(raised.value) and "--synthetic" in str(raised.value), str(raised.value)
    absent_default = tmp_path / "absent_default.h5"
    with pytest.raises(SystemExit) as raised:
        seg.main([f"data.dataset_file={absent_default}"])
    assert str(absent_default) in str(raised.value) and "--synthetic" in str(raised.value), str(raised.value)


def test_dataset_and_synthetic_are_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T29: ``--dataset`` with ``--synthetic`` is refused before anything else."""
    _forbid_cuda(monkeypatch)
    with pytest.raises(SystemExit, match="exclusive"):
        seg.main(["--dataset", "panoramas.h5", "--synthetic"])


def test_out_of_range_measurement_flags_exit_before_the_cuda_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Build review CN-6: ``--epoch-fraction`` outside ``(0, 1]`` and a negative ``--warmup`` exit naming the flag,
    before the CUDA check and before any synthetic file is written."""
    _forbid_cuda(monkeypatch)
    for argv, flag in ((["--epoch-fraction", "0"], "--epoch-fraction"), (["--warmup", "-1"], "--warmup")):
        with pytest.raises(SystemExit) as raised:
            seg.main(["--synthetic", "--output", str(tmp_path), *argv])
        assert flag in str(raised.value) and "CUDA" not in str(raised.value), str(raised.value)
    assert not (tmp_path / "synthetic.h5").exists()


def test_the_segformer_entry_point_needs_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T30: ``--synthetic`` without CUDA exits before the synthetic file is written."""
    _forbid_cuda(monkeypatch)
    with pytest.raises(SystemExit, match="CUDA"):
        seg.main(["--synthetic", "--output", str(tmp_path)])
    assert not (tmp_path / "synthetic.h5").exists()


# ---------------------------------------------------------------- the paths through the released step (S-T31)


@pytest.mark.slow
def test_the_segformer_paths_agree_through_the_released_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-T31: all five paths on 16 synthetic panoramas (8 training panoramas in pairs, ``E = 4``, ``B = 3``)."""
    monkeypatch.setattr(seg, "SYNTHETIC_PANORAMAS", 16)
    built: list[SegformerArm] = []
    original = seg.build_segformer_arm
    # Which path is running, and the steps each path calls (build review CN-3): a stencil path that silently ran
    # the graph step would agree with direct exactly and pass the agreement checks below.
    running = [""]
    steps: dict[str, set[str]] = {}
    # Whether the hierarchy each path hands the model carries plans (build review CN-8): the step spy above alone
    # passes a plan_step built on the plan-stripped hierarchy.
    planned: dict[str, set[bool]] = {}

    def capturing(*args: Any, **kwargs: Any) -> SegformerArm:
        arm = original(*args, **kwargs)
        arm.experiment.model.register_forward_pre_hook(
            lambda module, inputs: planned.setdefault(running[0], set()).add(
                any(level.plans is not None for level in inputs[1].levels)
            )
        )
        for kind in ("graph_step", "plan_step"):

            def spied(*step_args: Any, _step: Any = getattr(arm, kind), _kind: str = kind, **step_kwargs: Any) -> Any:
                steps.setdefault(running[0], set()).add(_kind)
                return _step(*step_args, **step_kwargs)

            setattr(arm, kind, spied)
        built.append(arm)
        return arm

    original_build_run = seg.build_run

    def spying_build_run(arm: SegformerArm, device: torch.device) -> Callable[[PathConfig], Callable[[Any], Tensor]]:
        build = original_build_run(arm, device)

        def spied(config: PathConfig) -> Callable[[Any], Tensor]:
            run = build(config)

            def recorded(batch: Any) -> Tensor:
                running[0] = config.name
                return run(batch)

            return recorded

        return spied

    monkeypatch.setattr(seg, "build_segformer_arm", capturing)
    monkeypatch.setattr(seg, "build_run", spying_build_run)
    overrides = [*TINY, *PAIRS]
    cfg = compose_config(str(CONFIGS), "sos2_segformer", overrides, panoramas=None)
    source = resolve_data_source(cfg, dataset=None, synthetic=True)
    options = SegformerOptions(
        epoch_fraction=0.75, warmup=1, paths=["direct", "factored", "factor-fused", "stencil", "stencil+factor-fused"],
    )
    record, result = profile(
        cfg, CPU, options, source, config_dir=str(CONFIGS), config_name="sos2_segformer", overrides=overrides,
        output_dir=tmp_path,
    )
    assert len(built) == 1
    assert [r.config.name for r in result.paths] == list(options.paths or [])
    hierarchy = built[0].experiment.hierarchy
    assert hierarchy is not None
    stages = [level for level in hierarchy.levels if level.grid_kind == "legendre-gauss"]
    assert stages and all(level.plans is not None for level in stages), "the Gauss-Legendre stages carry no plans"
    for r in result.paths:
        expected_steps = {"plan_step"} if r.config.stencil else {"graph_step"}
        assert steps.get(r.config.name) == expected_steps, f"{r.config.name} ran {steps.get(r.config.name)}"
        assert planned.get(r.config.name) == {r.config.stencil}, f"{r.config.name}: hierarchy with plans {planned.get(r.config.name)}"
    for r in result.paths:
        assert r.status == "ok", f"{r.config.name}: {r.error}"
    for r in result.paths[1:]:
        for label in ("output", "loss", "gradient"):
            difference = getattr(r, label)
            assert difference is not None and difference.relative.value <= RTOL_FLOAT32, (
                f"{r.config.name} {label}: relative max |diff| {difference.relative.value if difference else None}"
            )
    by_name = {r.config.name: r for r in result.paths}
    for name in ("factor-fused", "stencil+factor-fused"):
        assert sum(by_name[name].fused_calls.values()) > 0, f"{name}: no fused kernel ran"
    assert all(m.training for m in built[0].experiment.model.modules())
    assert (result.n_batches, result.warmup, result.steps_per_epoch) == (3, 1, 4)

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["provenance"] == record
    assert set(record) == PROVENANCE_KEYS | SEGFORMER_DETAILS_KEYS, set(record) ^ (PROVENANCE_KEYS | SEGFORMER_DETAILS_KEYS)
    assert record["data"]["source"] == "synthetic"
    assert record["forced_config"] == {
        "model.grid_internal": "legendre-gauss", "model.stencil_plans": True,
        "model.architecture.drop_path_rate": 0.0, "model.architecture.decoder_dropout": 0.0,
    }
    assert not (tmp_path / "synthetic.h5").exists(), "the synthetic file outlived the profile"


# ---------------------------------------------------------------- the scopes (S-T32)


def test_the_segformer_scopes_cover_its_components(tmp_path: Path) -> None:
    """S-T32: one step under the profiler with ``scope_model`` applied names the stage, decoder and head
    components; after the handles are removed no hook ``scoped`` added remains on any module."""
    dataset = write_synthetic_dataset(tmp_path / "panoramas.h5", num_samples=8, shape=(32, 64), num_classes=4)
    cfg = compose_config(str(CONFIGS), "sos2_segformer", [f"data.dataset_file={dataset}", *TINY], panoramas=None)
    arm = seg.build_segformer_arm(cfg, CPU)
    model = arm.experiment.model.train()
    before = {name: (set(m._forward_hooks), set(m._forward_pre_hooks)) for name, m in model.named_modules()}
    batch = next(iter(DataLoader(arm.splits.subset("train"), batch_size=None, shuffle=False)))
    handles = seg.scope_model(model)
    try:
        with torch.profiler.profile(activities=[ProfilerActivity.CPU]) as prof:
            arm.graph_step(model, batch, CPU).loss.backward()
    finally:
        for handle in handles:
            handle.remove()
        arm.splits.dataset.reset() if hasattr(arm.splits.dataset, "reset") else None
    prof.export_chrome_trace(str(tmp_path / "trace.json"))
    events = json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
    names = {e["name"] for e in events if e.get("ph") == "X" and e.get("cat") == "user_annotation"}
    expected = {"stage1/merge", "stage1/block0/attention", "stage1/block0/mix", "stage1/readout",
                "decoder/interpolate_to_input", "head"}
    assert expected <= names, expected - names
    assert all(seg.is_component(name) for name in expected)
    assert seg.fold("stage1/block0/attention") == "stage1/attention" and seg.fold("stage1/block0") == "stage1/block-other"
    after = {name: (set(m._forward_hooks), set(m._forward_pre_hooks)) for name, m in model.named_modules()}
    assert after == before
    for name, module in model.named_modules():
        assert not any(key.startswith("_profile_scope") or key == "forward_chunked" for key in module.__dict__), name


def test_compose_config_forces_the_stencil_grid_and_turns_the_stochastic_layers_off() -> None:
    """Build review CN-10: on the released config (no tiny overrides, which already set these values),
    ``compose_config`` forces the Gauss-Legendre stages with plans and zeroes drop path and decoder dropout, and the
    summary's ``forced_config`` names exactly the values the composed config holds."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        released = compose(config_name="sos2_segformer")
    assert released.model.get("grid_internal") != "legendre-gauss", "precondition: the release is not forced already"
    assert float(released.model.architecture.drop_path_rate) > 0 and float(released.model.architecture.decoder_dropout) > 0
    for panoramas in (None, 2):
        cfg = compose_config(str(CONFIGS), "sos2_segformer", [], panoramas=panoramas)
        forced = seg._forced_config(cfg, panoramas)
        expected_keys = {"model.grid_internal", "model.stencil_plans", "model.architecture.drop_path_rate",
                         "model.architecture.decoder_dropout"} | ({"training.panoramas_per_forward"} if panoramas else set())
        assert set(forced) == expected_keys, set(forced) ^ expected_keys
        for key, value in forced.items():
            assert OmegaConf.select(cfg, key) == value, f"{key}: config {OmegaConf.select(cfg, key)!r}, recorded {value!r}"
        assert forced["model.grid_internal"] == "legendre-gauss" and forced["model.stencil_plans"] is True
        assert forced["model.architecture.drop_path_rate"] == 0.0 and forced["model.architecture.decoder_dropout"] == 0.0


# ---------------------------------------------------------------- the data record (S-T33)


def test_synthetic_data_is_recorded_as_synthetic(tmp_path: Path) -> None:
    """S-T33: a synthetic source, its record once written, a file source, and ``--dataset`` applied to the config;
    no model is built or run."""
    cfg = _cfg(f"data.dataset_file={tmp_path / 'missing.h5'}")
    synthetic = resolve_data_source(cfg, dataset=None, synthetic=True)
    assert synthetic == DataSource("synthetic", None)

    written = tmp_path / "synthetic.h5"
    details: dict[str, Any] = {
        "n_batches": 3, "warmup": 1, "steps_per_epoch": 4, "epoch_fraction": 0.75, "forced_config": {},
    }
    record = segformer_details(cfg, [], synthetic._replace(path=written), **details)
    assert record["data"] == {"source": "synthetic", "path": str(written)}
    file_record = segformer_details(cfg, [], DataSource("file", tmp_path / "panoramas.h5"), **details)
    assert file_record["data"]["source"] == "file"

    given = tmp_path / "given.h5"
    given.write_bytes(b"")
    source = resolve_data_source(cfg, dataset=str(given), synthetic=False)
    apply_data_source(cfg, source)
    assert cfg.data.dataset_file == str(given)
