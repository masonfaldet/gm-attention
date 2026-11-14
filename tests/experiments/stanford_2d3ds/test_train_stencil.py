"""``build_experiment`` with ``model.stencil_plans``: the trainer's hierarchy carries plans on Gauss-Legendre stages.

The profiler ``experiments/stanford_2d3ds/profile_paths.py`` relies on this: the arm
built from the bundle config with ``model.grid_internal=legendre-gauss`` and
``model.stencil_plans=true`` runs its stages on the stencil path, and the
released step (``gm_step``) computes the same loss on that hierarchy and on
the same hierarchy with the plans stripped.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from experiments.stanford_2d3ds.train import SegmentationScorer, build_experiment, gm_step, open_splits
from gm_attention.nn.stencil_plan import StencilPlans
from tests.support.synthetic_2d3ds import write_synthetic_dataset

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "S2D3DS_128x256_Segmentation" / "configs"
TINY = [
    "model.architecture.multiplicities=[2,4]", "model.architecture.heads=[1,1]", "model.architecture.depths=[1,1]",
    "model.architecture.readout_channels=[8,16]", "model.architecture.drop_path_rate=0.0",
    "model.architecture.decoder_dropout=0.0", "model.grid_internal=legendre-gauss",
    "data.img_size=[32,64]", "data.split_ratios=[0.5,0.25,0.25]", "data.num_workers=0", "device=cpu",
]


@pytest.fixture(scope="module")
def dataset_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_synthetic_dataset(tmp_path_factory.mktemp("data") / "synthetic.h5", num_samples=8, shape=(32, 64), num_classes=4)


def _cfg(dataset_file: Path, *overrides: str) -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        return compose(config_name="sos2_segformer", overrides=[f"data.dataset_file={dataset_file}", *TINY, *overrides])


def test_stencil_plans_in_the_config_give_the_stages_their_plans(dataset_file: Path) -> None:
    plain = _cfg(dataset_file)
    splits = open_splits(plain)
    without = build_experiment(plain, torch.device("cpu"), shape=splits.shape, num_classes=splits.num_classes)
    assert without.hierarchy is not None and all(level.plans is None for level in without.hierarchy.levels)

    torch.manual_seed(0)
    with_plans = build_experiment(
        _cfg(dataset_file, "+model.stencil_plans=true"), torch.device("cpu"), shape=splits.shape, num_classes=splits.num_classes
    )
    hierarchy = with_plans.hierarchy
    assert hierarchy is not None and hierarchy.levels[0].plans is None
    for level, cutoffs in zip(hierarchy.levels[1:], zip(with_plans.radii.attention, with_plans.radii.mix, with_plans.radii.readout, strict=True), strict=True):
        assert isinstance(level.plans, StencilPlans) and level.grid_kind == "legendre-gauss"
        assert level.plans.cutoffs == pytest.approx(sorted(cutoffs), abs=1e-12)


def test_the_released_step_computes_the_same_loss_on_both_hierarchies(dataset_file: Path) -> None:
    cfg = _cfg(dataset_file, "+model.stencil_plans=true")
    splits = open_splits(cfg)
    torch.manual_seed(1)
    experiment = build_experiment(cfg, torch.device("cpu"), shape=splits.shape, num_classes=splits.num_classes)
    model, hierarchy = experiment.model, experiment.hierarchy
    assert hierarchy is not None
    model.eval()
    stripped = dataclasses.replace(hierarchy, levels=tuple(dataclasses.replace(level, plans=None) for level in hierarchy.levels))
    scorer = SegmentationScorer.build(splits.shape, grid="equiangular", label_smoothing=0.0, device=torch.device("cpu"))
    image, target = next(iter(DataLoader(splits.subset("train"), batch_size=None, shuffle=False)))
    batch = (image, target)
    on_plans = gm_step(hierarchy, splits.shape, scorer)(model, batch, torch.device("cpu")).loss
    on_graph = gm_step(stripped, splits.shape, scorer)(model, batch, torch.device("cpu")).loss
    assert torch.allclose(on_plans, on_graph, atol=1e-5, rtol=0.0)
    assert experiment.step_fn(model, batch, torch.device("cpu")).loss.item() == pytest.approx(on_plans.item(), abs=1e-5)
