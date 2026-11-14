"""Profile the GM SegFormer's training step through its evaluation paths: ``python -m`` entry point.

Builds the arm as ``train.py`` does from ``S2D3DS_128x256_Segmentation/configs`` ``sos2_segformer``, with the
stencil path's requirements forced: Gauss-Legendre stage grids in the coordinate gauge
(``model.grid_internal=legendre-gauss``, the released model runs on icosphere stages) carrying their stencil plans
(``model.stencil_plans=true``), and drop path and decoder dropout zeroed so every path computes the same function.
The forced values are recorded in the summary's ``forced_config``. Then
:func:`experiments.profiling.profile_paths` runs on the first ``--epoch-fraction`` (a quarter) of epoch 0's
training batches, every path on every batch with the weights fixed, each compared with the direct path at once:

- ``direct``, ``factored``, ``factor-fused``: the graph path, the hierarchy with its plans stripped, the
  ``training.panoramas_per_forward`` panoramas of a batch as one tiled graph, as it trains;
- ``stencil``: the stages' blocks and readouts on their plans (the dense fixed-grid layout), the panoramas one at
  a time since a tiled union is not a tensor grid, their outputs concatenated in panorama order (the union's node
  layout) and the loss their mean; the merges and interpolations between grids on the direct graph path;
- ``stencil+factor-fused`` (only through ``--paths``): the same with the transfers between grids factored and
  fused.

The batches are moved to the device as the loop draws them, outside every timed region. The SegFormer does not
checkpoint, so its component breakdown has no recomputation. A missing dataset file is an error: ``--synthetic``
writes synthetic panoramas in the released converter's layout beside the outputs for a smoke run (recorded as such
in the summary) and deletes them afterwards.

Usage, from the repository root (CUDA only)::

    uv run python -m experiments.stanford_2d3ds.profile_paths --dataset data/2D3DS/stanford_2d3ds_dataset_ds16.h5
    uv run python -m experiments.stanford_2d3ds.profile_paths --synthetic --epoch-fraction 0.05
    uv run python -m experiments.stanford_2d3ds.profile_paths --paths stencil,stencil+factor-fused --panoramas 2

Writes ``summary.json`` and ``trace_<path>.json`` under ``outputs/profile_paths/<bundle>/<config_name>``
(``--output``). Tested in ``tests/experiments/stanford_2d3ds/test_segformer_profile_paths.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple

import hydra
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, open_dict
from torch import Tensor, nn
from torch.utils.data import DataLoader

from experiments.profiling import (
    DEFAULT_PATHS,
    MULTI_GRID_PATHS,
    ComponentScopes,
    PathConfig,
    ProfileResult,
    ScopeHandle,
    batch_count,
    default_output_dir,
    format_report,
    profile_paths,
    provenance,
    require_cuda,
    scoped,
    select_paths,
    write_summary,
)
from experiments.stanford_2d3ds.data import SegmentationSplits
from experiments.stanford_2d3ds.model import GmSegformer, real_parameter_count
from experiments.stanford_2d3ds.train import (
    SegmentationExperiment,
    SegmentationScorer,
    build_experiment,
    build_loaders,
    gm_step,
    open_splits,
    panoramas_per_forward,
)
from gm_attention.training.engine import StepFn
from gm_attention.training.reproducibility import set_seed

log = logging.getLogger(__name__)

#: The SegFormer's bundle.
DEFAULT_CONFIG_DIR = "S2D3DS_128x256_Segmentation/configs"
#: The SegFormer's config.
DEFAULT_CONFIG_NAME = "sos2_segformer"
#: Panoramas in a ``--synthetic`` file: enough that ``ceil(0.25 * E)`` exceeds the default warm-up.
SYNTHETIC_PANORAMAS = 64
#: Classes in a ``--synthetic`` file.
SYNTHETIC_CLASSES = 14
#: Where the SegFormer's recomputation lands in the component breakdown (it has none).
_RECOMPUTATION = "no checkpointing"


class DataSource(NamedTuple):
    """Where the panoramas come from."""

    kind: Literal["file", "synthetic"]
    #: The file; for ``"synthetic"``, None until :func:`profile` writes ``output_dir / "synthetic.h5"``.
    path: Path | None


@dataclass
class SegformerArm:
    """The GM SegFormer as the profiler runs it."""

    #: The hierarchy with its stencil plans.
    experiment: SegmentationExperiment
    #: ``gm_step`` on the hierarchy with the plans stripped.
    graph_step: StepFn
    #: ``gm_step`` on the hierarchy with plans.
    plan_step: StepFn
    splits: SegmentationSplits
    #: Per level: index, description, node count, coverage edges (or None).
    levels: list[dict[str, Any]]


def compose_config(
    config_dir: str, config_name: str, overrides: Sequence[str], *, panoramas: int | None
) -> DictConfig:
    """The bundle config with the stencil path's requirements forced and the stochastic layers off.

    ``model.grid_internal="legendre-gauss"``, ``model.stencil_plans=True``,
    ``model.architecture.drop_path_rate=0.0``, ``model.architecture.decoder_dropout=0.0`` if the config has it,
    and ``training.panoramas_per_forward=panoramas`` if given.

    Raises
    ------
    ValueError
        From ``train.panoramas_per_forward`` when the panoramas per forward do not divide the batch.
    """
    with initialize_config_dir(version_base=None, config_dir=str(Path(config_dir).resolve())):
        cfg = compose(config_name=config_name, overrides=list(overrides))
    with open_dict(cfg):
        cfg.model.grid_internal = "legendre-gauss"
        cfg.model.stencil_plans = True
        cfg.model.architecture.drop_path_rate = 0.0
        if "decoder_dropout" in cfg.model.architecture:
            cfg.model.architecture.decoder_dropout = 0.0
        if panoramas is not None:
            cfg.training.panoramas_per_forward = int(panoramas)
    panoramas_per_forward(cfg)
    return cfg


def _forced_config(cfg: DictConfig, panoramas: int | None) -> dict[str, Any]:
    """The config values :func:`compose_config` forced, as the summary records them."""
    forced: dict[str, Any] = {
        "model.grid_internal": "legendre-gauss",
        "model.stencil_plans": True,
        "model.architecture.drop_path_rate": 0.0,
    }
    if "decoder_dropout" in cfg.model.architecture:
        forced["model.architecture.decoder_dropout"] = 0.0
    if panoramas is not None:
        forced["training.panoramas_per_forward"] = int(panoramas)
    return forced


def resolve_data_source(cfg: DictConfig, *, dataset: str | None, synthetic: bool) -> DataSource:
    """``--synthetic``, else ``--dataset FILE``, else the config's ``data.dataset_file``.

    Raises
    ------
    SystemExit
        For a file that does not exist: an unattended run must not silently time synthetic data.
    """
    if synthetic:
        return DataSource("synthetic", None)
    path = Path(dataset) if dataset is not None else Path(hydra.utils.to_absolute_path(str(cfg.data.dataset_file)))
    if not path.is_file():
        raise SystemExit(
            f"the dataset file {path} does not exist; pass --dataset FILE, or --synthetic for a smoke run on "
            "synthetic panoramas."
        )
    return DataSource("file", path)


def apply_data_source(cfg: DictConfig, source: DataSource) -> None:
    """Point ``cfg.data.dataset_file`` at the source's file, so ``open_splits`` reads what the summary names.

    Raises
    ------
    ValueError
        If the source has no file yet (a synthetic source before :func:`profile` writes it).
    """
    if source.path is None:
        raise ValueError(f"the data source has no file to apply yet, got {source}.")
    with open_dict(cfg):
        cfg.data.dataset_file = str(source.path)


def data_record(source: DataSource) -> dict[str, Any]:
    """``{"source": kind, "path": str(path) or None}``: the ``"data"`` entry of the summary's details."""
    return {"source": source.kind, "path": str(source.path) if source.path else None}


def segformer_details(
    cfg: DictConfig,
    levels: list[dict[str, Any]],
    source: DataSource,
    *,
    n_batches: int,
    warmup: int,
    steps_per_epoch: int,
    epoch_fraction: float,
    forced_config: Mapping[str, Any],
) -> dict[str, Any]:
    """The provenance details of a SegFormer profile; pure, so they are checked without a model.

    Returns
    -------
    dict
        ``arm``, ``data`` (:func:`data_record`), ``panoramas_per_forward``, ``levels``, ``forced_config``,
        ``n_batches``, ``warmup``, ``steps_per_epoch``, ``epoch_fraction``.
    """
    return {
        "arm": "segformer",
        "data": data_record(source),
        "panoramas_per_forward": panoramas_per_forward(cfg),
        "levels": list(levels),
        "forced_config": dict(forced_config),
        "n_batches": n_batches,
        "warmup": warmup,
        "steps_per_epoch": steps_per_epoch,
        "epoch_fraction": epoch_fraction,
    }


def build_segformer_arm(cfg: DictConfig, device: torch.device) -> SegformerArm:
    """The arm ``cfg`` names, as ``train.py`` builds it, with the graph and the plan steps.

    ``set_seed(cfg.seed)``, ``open_splits``, ``build_experiment`` (the hierarchy with plans), then the same
    hierarchy with the plans stripped for the graph paths, and the released scorer.

    Raises
    ------
    SystemExit
        If the config does not build the GM SegFormer with a hierarchy.
    """
    set_seed(int(cfg.seed))
    splits = open_splits(cfg)
    experiment = build_experiment(
        cfg, device, shape=splits.shape, num_classes=splits.num_classes, in_channels=splits.in_channels,
    )
    hierarchy = experiment.hierarchy
    if not isinstance(experiment.model, GmSegformer) or hierarchy is None:
        raise SystemExit(
            f"this profiler runs the GM SegFormer; the config builds {type(experiment.model).__name__} without a "
            "hierarchy. Use it with the sos2_segformer configs."
        )
    graph_hierarchy = dataclasses.replace(
        hierarchy, levels=tuple(dataclasses.replace(level, plans=None) for level in hierarchy.levels)
    )
    scorer = SegmentationScorer.build(
        splits.shape, grid=str(cfg.data.get("grid", "equiangular")),
        label_smoothing=float(cfg.training.get("label_smoothing", 0.0)), device=device,
    )
    levels = [
        {
            "index": index,
            "description": level.describe(),
            "n_nodes": int(level.n_nodes),
            "coverage_edges": None if level.discretization is None else int(level.discretization.n_edges),
        }
        for index, level in enumerate(hierarchy.levels)
    ]
    for level in levels:
        log.info("level %d %s: %d nodes, coverage edges %s", level["index"], level["description"], level["n_nodes"],
                 level["coverage_edges"])
    return SegformerArm(
        experiment=experiment, graph_step=gm_step(graph_hierarchy, splits.shape, scorer),
        plan_step=gm_step(hierarchy, splits.shape, scorer), splits=splits, levels=levels,
    )


def segformer_batches(cfg: DictConfig, arm: SegformerArm) -> tuple[DataLoader, int]:
    """``train.build_loaders(cfg, arm.splits, batched=False)[0]`` and ``E = len(loader)``: epoch 0's batches of
    ``training.panoramas_per_forward`` panoramas, in the training shuffle order."""
    loader = build_loaders(cfg, arm.splits, batched=False)[0]
    return loader, len(loader)


def build_run(
    arm: SegformerArm, device: torch.device
) -> Callable[[PathConfig], Callable[[tuple[Tensor, Tensor]], Tensor]]:
    """The run builder: the graph step on graph paths, the plan step on stencil paths, each on the whole batch.

    Either returns its step's loss: for one ``(C, H, W)`` panorama on the hierarchy, for ``(P, C, H, W)`` panoramas
    on the hierarchy tiled ``P`` times, whose levels keep their stencil plans (the model views the union's
    sample-major nodes as a batch axis for them), so the captured output is in the tiled union's node layout on
    every path.
    """
    model = arm.experiment.model

    def build(config: PathConfig) -> Callable[[tuple[Tensor, Tensor]], Tensor]:
        step = arm.plan_step if config.stencil else arm.graph_step
        return lambda batch: step(model, batch, device).loss

    return build


def scope_model(model: nn.Module) -> list[ScopeHandle]:
    """Scope every stage's merge, conditioning, blocks and readout, the decoder's parts and the head.

    For stage ``i`` (``N = i + 1``): ``stageN/merge`` (the merge and its norm), ``stageN/conditioning`` (the
    vertical and gravity conditioners and the gravity projector, those present), per block ``j``
    ``stageN/block{j}``, ``stageN/block{j}/attention`` and ``stageN/block{j}/mix``, ``stageN/readout`` (the
    readout convolution and the gravity readout head if present). The decoder: ``decoder/fusion_in``,
    ``decoder/interpolate_to_stage{k}`` and ``decoder/fuse_stage{k}`` per lateral step, ``decoder/interpolate_to_input``,
    ``decoder/stem`` if present; then ``head``. If a registration raises partway, the handles already registered
    are removed.
    """
    handles: list[ScopeHandle] = []

    def add(module: object, name: str) -> None:
        if isinstance(module, nn.Module):
            handles.append(scoped(module, name))

    segformer: Any = model
    try:
        for i in range(segformer.num_stages):
            stage = f"stage{i + 1}"
            add(segformer.merges[i], f"{stage}/merge")
            add(segformer.merge_norms[i], f"{stage}/merge")
            if i < len(segformer.conditioners):
                add(segformer.conditioners[i], f"{stage}/conditioning")
            for container in (segformer.gravity_conditioners, segformer.gravity_projectors):
                if str(i) in container:
                    add(container[str(i)], f"{stage}/conditioning")
            for j, block in enumerate(segformer.stages[i]):
                add(block, f"{stage}/block{j}")
                add(block.attention, f"{stage}/block{j}/attention")
                add(block.mix, f"{stage}/block{j}/mix")
            add(segformer.upsample_linears[i], f"{stage}/readout")
            if i < len(segformer.readout_heads):
                add(segformer.readout_heads[i], f"{stage}/readout")
        add(segformer.fusion_in, "decoder/fusion_in")
        for j, k in enumerate(range(segformer.num_stages - 2, -1, -1)):
            add(segformer.lateral_interpolations[j], f"decoder/interpolate_to_stage{k + 1}")
            add(segformer.fusions[j], f"decoder/fuse_stage{k + 1}")
        add(segformer.final_interpolation, "decoder/interpolate_to_input")
        if segformer.stem is not None:
            add(segformer.stem, "decoder/stem")
        add(segformer.head, "head")
    except BaseException:
        for handle in handles:
            handle.remove()
        raise
    return handles


def is_component(name: str) -> bool:
    """Whether a ``record_function`` name is one of :func:`scope_model`'s scopes."""
    return name == "head" or name.startswith(("stage", "decoder"))


def fold(scope: str) -> str:
    """``stageN/block{j}/X -> stageN/X``, ``stageN/block{j} -> stageN/block-other``, else the name."""
    parts = scope.split("/")
    if len(parts) >= 2 and parts[0].startswith("stage") and parts[1].startswith("block"):
        return f"{parts[0]}/{parts[2]}" if len(parts) == 3 else f"{parts[0]}/block-other"
    return scope


#: The SegFormer's components.
SEGFORMER_SCOPES = ComponentScopes(scope_model=scope_model, is_component=is_component, fold=fold)


@dataclass(frozen=True)
class SegformerOptions:
    """The command line's measurement options."""

    epoch_fraction: float = 0.25
    warmup: int = 2
    paths: Sequence[str] | None = None
    #: ``--panoramas``, recorded in ``forced_config`` when given (build deviation B-1).
    panoramas: int | None = None


def profile(
    cfg: DictConfig,
    device: torch.device,
    options: SegformerOptions,
    source: DataSource,
    *,
    config_dir: str,
    config_name: str,
    overrides: Sequence[str],
    output_dir: Path,
) -> tuple[dict[str, Any], ProfileResult]:
    """Write the synthetic file if asked, build, draw the batches, profile the paths, write the summary.

    A synthetic source is first written to ``output_dir / "synthetic.h5"`` (:data:`SYNTHETIC_PANORAMAS` panoramas
    of ``data.img_size``, :data:`SYNTHETIC_CLASSES` classes) and applied to ``cfg``; a file source was applied by
    :func:`main`. The splits' dataset is reset and the synthetic file deleted when the profile ends, also on an
    error. Runs on any device (the tests use the CPU); the entry point requires CUDA before calling it.

    Returns
    -------
    tuple
        The provenance, its details built by :func:`segformer_details`, and the result.
    """
    paths = select_paths(MULTI_GRID_PATHS, options.paths, DEFAULT_PATHS)
    written: Path | None = None
    arm: SegformerArm | None = None
    try:
        if source.kind == "synthetic":
            from tests.support.synthetic_2d3ds import write_synthetic_dataset

            shape = (int(cfg.data.img_size[0]), int(cfg.data.img_size[1]))
            output_dir.mkdir(parents=True, exist_ok=True)
            written = write_synthetic_dataset(
                output_dir / "synthetic.h5", num_samples=SYNTHETIC_PANORAMAS, shape=shape, num_classes=SYNTHETIC_CLASSES,
            )
            source = source._replace(path=written)
            apply_data_source(cfg, source)
            log.warning("timing on %d synthetic panoramas (%s)", SYNTHETIC_PANORAMAS, written)
        arm = build_segformer_arm(cfg, device)
        model = arm.experiment.model
        loader, steps_per_epoch = segformer_batches(cfg, arm)
        n_batches = batch_count(options.epoch_fraction, steps_per_epoch)
        log.info("%d parameters; profiling %s on %d of %d batches of %d panoramas (%d warm-up)",
                 real_parameter_count(model), [p.name for p in paths], n_batches, steps_per_epoch,
                 panoramas_per_forward(cfg), options.warmup)
        batches = ((image.to(device), target.to(device)) for image, target in loader)
        result = profile_paths(
            paths, build_run(arm, device), model, batches, n_batches=n_batches, steps_per_epoch=steps_per_epoch,
            warmup=options.warmup, device=device, components=SEGFORMER_SCOPES, trace_dir=output_dir,
        )
        details = segformer_details(
            cfg, arm.levels, source, n_batches=n_batches, warmup=options.warmup, steps_per_epoch=steps_per_epoch,
            epoch_fraction=options.epoch_fraction, forced_config=_forced_config(cfg, options.panoramas),
        )
        record = provenance(
            device, config_dir=config_dir, config_name=config_name, overrides=overrides, paths=paths,
            parameters=real_parameter_count(model), **details,
        )
        write_summary(output_dir / "summary.json", record, result)
    finally:
        if arm is not None and hasattr(arm.splits.dataset, "reset"):
            arm.splits.dataset.reset()
        if written is not None:
            written.unlink(missing_ok=True)
    return record, result


def _paths_argument(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.stanford_2d3ds.profile_paths",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR, help="the bundle's config directory")
    parser.add_argument("--config-name", default=DEFAULT_CONFIG_NAME, help="the arm's config")
    parser.add_argument("--dataset", default=None, help="the HDF5 file (default: the config's data.dataset_file)")
    parser.add_argument("--synthetic", action="store_true", help="time synthetic panoramas instead (a smoke run)")
    parser.add_argument("--panoramas", type=int, default=None,
                        help="panoramas per forward (default: training.panoramas_per_forward)")
    parser.add_argument("--epoch-fraction", type=float, default=0.25, help="the share of epoch 0 profiled")
    parser.add_argument("--warmup", type=int, default=2, help="leading batches excluded from times and memory")
    parser.add_argument("--paths", type=_paths_argument, default=None,
                        help=f"comma-separated subset of {[p.name for p in MULTI_GRID_PATHS]}; direct always runs first")
    parser.add_argument("--output", default=None, help="where summary.json and the traces go "
                        "(default: outputs/profile_paths/<bundle>/<config_name>)")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. model.architecture.depths=[1,1,1,1]")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse, check the flags, compose, resolve the paths and the data, require CUDA, profile and print.

    Every argument error, a missing dataset included, comes before the CUDA check.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parser().parse_args(argv)
    if args.dataset is not None and args.synthetic:
        raise SystemExit("--dataset and --synthetic are exclusive.")
    if not 0 < args.epoch_fraction <= 1:
        raise SystemExit(f"--epoch-fraction must satisfy 0 < fraction <= 1, got {args.epoch_fraction}.")
    if args.warmup < 0:
        raise SystemExit(f"--warmup must be at least 0, got {args.warmup}.")
    try:
        cfg = compose_config(args.config_dir, args.config_name, args.overrides, panoramas=args.panoramas)
        select_paths(MULTI_GRID_PATHS, args.paths, DEFAULT_PATHS)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    source = resolve_data_source(cfg, dataset=args.dataset, synthetic=args.synthetic)
    if source.kind == "file":
        apply_data_source(cfg, source)
    device = require_cuda()
    output = Path(args.output) if args.output is not None else default_output_dir(args.config_dir, args.config_name)
    options = SegformerOptions(
        epoch_fraction=args.epoch_fraction, warmup=args.warmup, paths=args.paths, panoramas=args.panoramas,
    )
    record, result = profile(
        cfg, device, options, source, config_dir=args.config_dir, config_name=args.config_name,
        overrides=args.overrides, output_dir=output,
    )
    print()
    print(f"segformer arm, {args.config_dir}/{args.config_name} on Gauss-Legendre stages with stencil plans, "
          f"{record['panoramas_per_forward']} panoramas per forward; data: {record['data']['source']} "
          f"({record['data']['path']}); {_RECOMPUTATION}")
    print(format_report(result, device))
    print(f"\nsummary and traces under {output}")


if __name__ == "__main__":
    main()
