"""Tests for the paper-state experiment's config, model wiring, step, and loop.

The configs are the bundle primaries: the ablation's ``gm_attention_full``
(model group ``d1_attention_full``, the depth-1 arm) and the zero-shot
bundle's ``gm_l5_100`` (model group ``sl_attention``, the single-level L5
arm), composed with the tiny overrides below.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from omegaconf import DictConfig

from experiments.shallow_water_paper.data import CHANNELS, ScalarState
from experiments.shallow_water_paper.metrics import MONITOR_METRIC, ScalarStateMetrics
from experiments.shallow_water_paper.train import (
    CONDITIONED_FIELD_TYPE,
    PROTOCOL_FILENAME,
    STATE_FIELD_TYPE,
    build_datasets,
    build_loaders,
    build_scalar_experiment,
)
from experiments.shallow_water_paper.train import main as train_main
from gm_attention.representations.field_type import SO2FeatureField, scale_field_type

#: Small enough for CPU seconds, while exercising the real path.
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


#: The depth-1 arm: the ablation bundle's primary (model group d1_attention_full).
DEPTH1 = ("../../../SWE_256x512_Ablation/configs", "gm_attention_full")
#: The single-level L5 arm: the zero-shot bundle's primary (model group sl_attention).
SINGLE_LEVEL = ("../../../SWE_256x512_ZeroShot/configs", "gm_l5_100")


def _cfg(*overrides: str, bundle: tuple[str, str] = DEPTH1) -> DictConfig:
    # The bundle primaries draw their groups through ``hydra.searchpath:
    # [file://configs]``, resolved against the working directory: compose
    # from the repository root.
    config_path, config_name = bundle
    with initialize(version_base=None, config_path=config_path):
        return compose(config_name=config_name, overrides=[*TINY, *overrides])


def test_the_paper_config_composes_the_main_benchmarks_si_ds_arm_unchanged() -> None:
    cfg = _cfg()
    architecture = cfg.model.architecture

    assert architecture._target_.endswith("GmAttentionDepth1")
    assert architecture.window == "hard"
    assert architecture.nonlinearity == "scalar_gate_double_sigmoid"
    assert architecture.decode_self_interaction == "linear"
    assert "input_field_type" not in architecture, "the types are injected by train.py"
    assert cfg.objective.residual is True
    assert cfg.training.scheduler.kind == "plateau"
    assert cfg.data.train_seed == 1000 and cfg.data.val_seed == 2000


def test_the_model_takes_four_scalars_in_and_three_out_with_the_arms_hidden_type() -> None:
    cfg = _cfg()
    experiment = build_scalar_experiment(cfg, torch.device("cpu"))
    model = experiment.model

    assert model.input_field_type == CONDITIONED_FIELD_TYPE
    assert model.output_field_type == STATE_FIELD_TYPE
    assert model.hidden_field_type == scale_field_type(
        cfg.model.architecture.base_field_type, cfg.model.architecture.multiplicity
    )


def test_the_step_scores_the_papers_loss_on_the_residual_reconstruction() -> None:
    cfg = _cfg()
    experiment = build_scalar_experiment(cfg, torch.device("cpu"))
    model, geometry, step = experiment.model, experiment.geometry, experiment.step_fn
    n = experiment.grid.n_nodes
    generator = torch.Generator().manual_seed(3)
    sample = ScalarState(
        torch.randn(n, 3, generator=generator), torch.randn(n, 3, generator=generator)
    )

    model.eval()
    with torch.no_grad():
        output = step(model, sample, torch.device("cpu"))

        # The same computation by hand: Coriolis appended at frequency 0,
        # the three-channel update added to the three-channel input.
        from gm_attention.data.shallow_water import coriolis_channel

        coriolis = coriolis_channel(experiment.grid.nodes)
        conditioned = SO2FeatureField(
            CONDITIONED_FIELD_TYPE, {0: torch.cat([sample.input, coriolis[:, None]], dim=-1)}
        )
        update = model(conditioned, geometry)[0]
        expected = ScalarStateMetrics(experiment.grid.quadrature_weights)(
            sample.input + update, sample.target
        )

    assert torch.isfinite(output.loss)
    torch.testing.assert_close(output.loss, expected[MONITOR_METRIC])
    assert {
        "paper_squared_l2", "paper_l1", "paper_l2",
        "geopotential_rmse", "vorticity_rmse", "divergence_rmse",
    } <= output.metrics.keys()
    # The paper's squared L2 is the channel mean of the per-channel MSEs.
    channel_mse = sum(output.metrics[f"{name}_rmse"] ** 2 for name in CHANNELS) / 3
    assert output.metrics["paper_squared_l2"] == pytest.approx(channel_mse, rel=1e-5)

def test_a_tiny_run_trains_writes_its_protocol_and_resumes(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    # Composed before the chdir (see _cfg); the runs happen in the run directory.
    first = _cfg("training.max_epochs=1")
    resumed = _cfg("training.max_epochs=2", "training.resume=true")
    previous = Path.cwd()
    os.chdir(run)
    try:
        train_main(first)
        assert (run / PROTOCOL_FILENAME).exists()
        assert (run / "checkpoints" / "last.pt").exists()
        protocol = json.loads((run / PROTOCOL_FILENAME).read_text())
        assert protocol["task"] == "(geopotential, vorticity, divergence)"
        assert protocol["normalization"]["channels"] == ["geopotential", "vorticity", "divergence"]

        train_main(resumed)
    finally:
        os.chdir(previous)

    rows = [json.loads(line) for line in (run / "logs" / "metrics.jsonl").read_text().splitlines() if line]
    val = [row for row in rows if row["split"] == "val"]
    assert [row["epoch"] for row in val] == [0, 1]
    assert all(MONITOR_METRIC in row and "vorticity_rmse" in row for row in val)


#: The depth-1 architecture on the 8x16 -> 4x8 Gauss-Legendre pair: radii with neighbours on both levels.
TENSOR_GRID = [
    "+model.tensor_grid=[8,16]", "model.architecture.multiplicity=2", "model.architecture.num_layers=1",
    "model.architecture.deep_cutoff=1.2", "model.architecture.decode_refine_cutoff=0.6",
]


def test_a_depth1_config_with_a_tensor_grid_trains_on_the_gauss_legendre_pair(tmp_path: Path) -> None:
    """``model.tensor_grid`` builds the bipartite depth-1 model on the pair with the data on the fine grid, on the
    discretizations or, with ``model.stencil_plans``, on the plans; both steps score the same loss, the protocol
    records the pair, the radii default to the refinement radius and one coarse row spacing, an odd shape or
    another kind is refused, and a tiny run trains."""
    from experiments.shallow_water.models import GmAttentionDepth1
    from experiments.shallow_water.tensor_multiresolution import TensorGridMultiresolution
    from experiments.shallow_water_paper.train import build_protocol, build_tensor_grid_depth1_experiments
    from experiments.stanford_2d3ds.geometry import row_spacing
    from gm_attention.nn.stencil_plan import StencilPlans

    cpu = torch.device("cpu")
    graph = build_scalar_experiment(_cfg(*TENSOR_GRID), cpu)
    plans = build_scalar_experiment(_cfg(*TENSOR_GRID, "+model.stencil_plans=true"), cpu)
    for experiment in (graph, plans):
        model = experiment.model
        assert isinstance(model, GmAttentionDepth1) and model.decode_mode == "bipartite"
        assert model.encode_cutoff == pytest.approx(0.6) and model.decode_interpolate_cutoff == pytest.approx(row_spacing(4, "legendre-gauss"))
        assert experiment.grid is not None and experiment.grid.n_nodes == 128 and not experiment.batched
        assert isinstance(experiment.geometry, TensorGridMultiresolution) and experiment.geometry.shapes == ((8, 16), (4, 8))
    assert all(isinstance(level, StencilPlans) for level in plans.geometry.levels)
    plans.model.load_state_dict(graph.model.state_dict())
    n = graph.grid.n_nodes
    generator = torch.Generator().manual_seed(5)
    sample = ScalarState(torch.randn(n, 3, generator=generator), torch.randn(n, 3, generator=generator))
    with torch.no_grad():
        a = graph.step_fn(graph.model.eval(), sample, cpu).loss
        b = plans.step_fn(plans.model.eval(), sample, cpu).loss
    assert torch.isfinite(a) and torch.isclose(a, b, rtol=2e-4, atol=0.0), f"graph {float(a):.6g} plans {float(b):.6g}"
    # A micro-batch of two samples is one call whose loss is the two single losses' mean, on both paths.
    other = ScalarState(torch.randn(n, 3, generator=generator), torch.randn(n, 3, generator=generator))
    pair = ScalarState(torch.stack([sample.input, other.input]), torch.stack([sample.target, other.target]))
    for experiment in (graph, plans):
        assert experiment.batchable
        with torch.no_grad():
            singles = [experiment.step_fn(experiment.model, state, cpu).loss for state in (sample, other)]
            batched = experiment.step_fn(experiment.model, pair, cpu).loss
        assert torch.isclose(batched, torch.stack(singles).mean(), rtol=2e-4, atol=0.0), (
            f"{type(experiment.geometry.levels[0]).__name__}: batch {float(batched):.6g}, singles' mean {float(torch.stack(singles).mean()):.6g}"
        )
    micro_cfg = _cfg(*TENSOR_GRID, "+model.stencil_plans=true", "training.micro_batch_size=2")
    train_set, val_set = build_datasets(micro_cfg, plans, cpu, None)
    loader, _, accumulation = build_loaders(micro_cfg, train_set, val_set, batched=True)
    assert loader.batch_size == 2 and accumulation == 1  # TINY's batch_size is 2
    protocol_micro = build_protocol(micro_cfg, None, plans)
    assert protocol_micro["micro_batch_size"] == 2
    protocol = build_protocol(_cfg(*TENSOR_GRID, "+model.stencil_plans=true"), None, plans)
    assert protocol["tensor_grid"] == [8, 16] and protocol["stencil_plans"] is True and protocol["grid_subdivisions"] is None
    assert protocol["grid_n_nodes"] == 128
    with pytest.raises(ValueError, match="even"):
        build_tensor_grid_depth1_experiments(_cfg(*TENSOR_GRID), cpu, shape=(7, 16))
    with pytest.raises(ValueError, match="kind"):
        build_tensor_grid_depth1_experiments(_cfg(bundle=SINGLE_LEVEL), cpu, shape=(8, 16))
    # Composed before the chdir (the bundle's search path is relative to the repository root); the run happens in
    # the run directory.
    tiny_run = _cfg(*TENSOR_GRID, "+model.stencil_plans=true", "training.max_epochs=1", "training.lr=1e-3",
                    "training.micro_batch_size=2")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cwd = Path.cwd()
    os.chdir(run_dir)
    try:
        train_main(tiny_run)
    finally:
        os.chdir(cwd)
    assert (run_dir / "logs" / "metrics.jsonl").exists() and (run_dir / "paper_protocol.json").exists()
    saved = json.loads((run_dir / "paper_protocol.json").read_text())
    assert saved["tensor_grid"] == [8, 16] and saved["micro_batch_size"] == 2


def test_the_single_level_arm_runs_on_the_paper_state_too() -> None:
    """The zero-shot bundle's gm_l5_100 primary (the single-level arm)
    through the same entry point: one discretization with both radii
    prepared, the same two field types injected."""
    cfg = _cfg("model.architecture.chunk_size=17", bundle=SINGLE_LEVEL)
    experiment = build_scalar_experiment(cfg, torch.device("cpu"))

    assert cfg.model.kind == "gm_attention_single"
    assert experiment.model.input_field_type == CONDITIONED_FIELD_TYPE
    assert experiment.model.output_field_type == STATE_FIELD_TYPE
    assert experiment.model.chunk_size == 17
    assert experiment.grid.n_nodes == 162

    n = experiment.grid.n_nodes
    sample = ScalarState(torch.randn(n, 3), torch.randn(n, 3))
    experiment.model.eval()
    with torch.no_grad():
        output = experiment.step_fn(experiment.model, sample, torch.device("cpu"))
    assert torch.isfinite(output.loss)
    assert "vorticity_rmse" in output.metrics
