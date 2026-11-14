"""Profile the shallow-water GM arms' training step through their evaluation paths: ``python -m`` entry point.

Builds the arm a bundle config names as ``train.py`` does and runs :func:`experiments.profiling.profile_paths` on
the first ``--epoch-fraction`` (a quarter) of epoch 0's training samples, every path on every sample with the
weights fixed, each compared with the direct path at once:

- **single-level** (``SWE_256x512_ZeroShot/configs`` ``gm_l5_100``, the default): the model as
  ``build_scalar_experiment`` builds it, with the level replaced by a ``--shape`` Gauss-Legendre grid in the
  coordinate gauge, since the stencil path needs a tensor grid.
  :func:`~gm_attention.nn.stencil_plan.build_tensor_grid_geometry` builds the grid's discretization and its
  stencil plans at the model's two radii side by side, so the graph paths and the stencil path see the same
  geometry. The graph paths chunk as configured (``chunk_size`` 2048, checkpointed per chunk); the plans run
  whole. Paths: direct, factored, factor-fused, stencil.
- **depth-1** (``SWE_128x256_Benchmark/configs`` ``gm_attention_depth1``): built by ``build_scalar_experiment``
  itself on the released icosphere L5/L4 pair, with its block checkpointing. Its decoder needs nested icosphere
  levels, so it has no stencil path: ``stencil`` is reported as not available. With ``--tensor-grid`` the same
  architecture runs instead on a Gauss-Legendre pair, ``--shape`` and half of it (128x256 -> 64x128 by default),
  both levels in the coordinate gauge with stencil plans, the transfers bipartite edge sets, and the decoder's
  upsample a normalized low-pass interpolation (``decode_mode="bipartite"``,
  :mod:`experiments.shallow_water.tensor_multiresolution`): a throughput experiment on another architecture,
  not the released one. ``--encode-cutoff`` (default: the decoder's refinement radius, the reference's DISCO
  radius at the coarse rows) and ``--interpolate-cutoff`` (default: one coarse row spacing) set its transfers.
  Its ``stencil`` path keeps those transfers on the direct graph path, whose per-edge matrices on millions of
  bipartite edges cost gigabytes; ``stencil+factor-fused`` (through ``--paths``, this arm only) runs them
  factored and fused, as the SegFormer does.

The grid. The default 64x128 Gauss-Legendre grid is chosen by edge count, because the cost is per edge. At the
released radii (0.2757 attention, 0.1396 convolution) the icosphere L5 arm has 1,996,422 attention and 510,102
convolution edges and the 64x128 grid 1,939,968 and 545,280 (0.97x and 1.07x), with 20% fewer nodes (8,192
against 10,242). A node-matched 72x144 grid would have 3,138,048 and 932,256 (1.57x and 1.83x), because
Gauss-Legendre rows crowd toward the poles.

The data is the paper's: the solver's state at the grid's nodes, normalized as the runs normalize it, the training
loader's epoch-0 order, from the spectral cache when ``--spectral-cache`` names one, else the config's, else
``data/spectral_cache`` if it is a directory. A config with a nonzero ``model.architecture.dropout`` has it zeroed
(recorded in the summary's ``forced_config``) so every path computes the same function.

Where checkpointed recomputation lands in the component breakdown: the single-level arm's per-chunk checkpoints
wrap internal closures that call no scoped module, so their recomputation is in ``(unscoped)``; depth-1's per-block
recomputation is under its block.

Usage, from the repository root (CUDA only)::

    uv run python -m experiments.shallow_water_paper.profile_paths
    uv run python -m experiments.shallow_water_paper.profile_paths \\
        --config-dir SWE_128x256_Benchmark/configs --config-name gm_attention_depth1
    uv run python -m experiments.shallow_water_paper.profile_paths --paths factored,stencil --epoch-fraction 0.05
    uv run python -m experiments.shallow_water_paper.profile_paths --config-dir SWE_128x256_Benchmark/configs \\
        --config-name gm_attention_depth1 --tensor-grid --shape 128 256 --paths stencil --batch 4

Writes ``summary.json`` and ``trace_<path>.json`` under ``outputs/profile_paths/<bundle>/<config_name>``
(``--output``). Tested in ``tests/experiments/shallow_water_paper/test_swe_profile_paths.py``.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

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
    PathUnavailable,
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
from experiments.shallow_water.models import BipartiteDecode, GmAttentionDepth1, GmAttentionSingleLevel
from experiments.shallow_water_paper.data import CHANNELS, ScalarState
from experiments.shallow_water_paper.metrics import ScalarStateMetrics
from experiments.shallow_water_paper.train import (
    build_tensor_grid_depth1_experiments,
    SINGLE_LEVEL_KIND,
    ScalarExperiment,
    build_datasets,
    build_loaders,
    build_normalization,
    build_scalar_experiment,
    real_parameter_count,
    scalar_step,
)
from gm_attention.data.shallow_water import coriolis_channel
from gm_attention.discretization.discretization import SphericalDiscretization
from gm_attention.discretization.grids.icosphere import IcosphereMultiresolution
from gm_attention.nn.stencil_plan import DEFAULT_MAX_BUCKETS, StencilPlans, build_tensor_grid_geometry
from gm_attention.training.engine import StepFn
from gm_attention.training.reproducibility import set_seed

log = logging.getLogger(__name__)

#: The single-level arm's bundle.
DEFAULT_CONFIG_DIR = "SWE_256x512_ZeroShot/configs"
#: The single-level arm's config.
DEFAULT_CONFIG_NAME = "gm_l5_100"
#: The single-level arm's Gauss-Legendre level, whose edge counts at the released radii track the L5 arm.
DEFAULT_SHAPE: tuple[int, int] = (64, 128)
#: Where the runs keep the solved spectral states; used when neither the command line nor the config names one.
DEFAULT_SPECTRAL_CACHE = Path("data/spectral_cache")
#: The two GM arms of the shallow-water bundles.
SweArmKind = Literal["single-level", "depth-1"]
#: ``cfg.model.kind`` of the depth-1 arm.
_DEPTH1_KIND = "gm_attention_depth1"
#: Where each arm's checkpointed recomputation lands in the component breakdown.
_RECOMPUTATION: dict[str, str] = {
    "single-level": "per-chunk recomputation is in (unscoped)",
    "depth-1": "each block's recomputation is under its block",
}


@dataclass
class SweArm:
    """A shallow-water arm as the profiler runs it."""

    kind: SweArmKind
    #: The model, the graph-path step, the grid and the geometry.
    experiment: ScalarExperiment
    #: The step on the stencil plans; single-level only.
    stencil_step: StepFn | None
    #: The stencil plans at both radii; single-level only.
    plans: StencilPlans | None
    #: Labelled edge counts.
    edges: dict[str, int]
    #: Every config value the profiler changed, ``{key: value}`` (build deviation B-1).
    forced_config: dict[str, Any] = field(default_factory=dict)
    #: The depth-1 arm on a tensor-grid pair: ``{"fine": [nlat, nlon], "coarse": [...], "encode_cutoff": ...,
    #: "interpolate_cutoff": ...}``; ``None`` on the released geometries.
    tensor_grid: dict[str, Any] | None = None


def arm_kind(cfg: DictConfig) -> SweArmKind:
    """``"single-level"`` or ``"depth-1"`` from ``cfg.model.kind``.

    Raises
    ------
    SystemExit
        For any other kind: the reference arms have no GM paths.
    """
    kind = str(cfg.model.get("kind", ""))
    if kind == SINGLE_LEVEL_KIND:
        return "single-level"
    if kind == _DEPTH1_KIND:
        return "depth-1"
    raise SystemExit(
        f"this profiler runs the GM arms ({SINGLE_LEVEL_KIND!r}, {_DEPTH1_KIND!r}); the config builds {kind!r}, "
        "which has no GM paths."
    )


def compose_config(
    config_dir: str, config_name: str, overrides: Sequence[str], *, spectral_cache: str | None
) -> DictConfig:
    """The bundle config, with ``data.spectral_cache_dir`` resolved.

    ``spectral_cache`` wins when given; otherwise the config's own value stays, and a config naming none gets
    :data:`DEFAULT_SPECTRAL_CACHE` if that is a directory.
    """
    with initialize_config_dir(version_base=None, config_dir=str(Path(config_dir).resolve())):
        cfg = compose(config_name=config_name, overrides=list(overrides))
    with open_dict(cfg):
        if spectral_cache is not None:
            cfg.data.spectral_cache_dir = spectral_cache
        elif cfg.data.get("spectral_cache_dir", None) is None and DEFAULT_SPECTRAL_CACHE.is_dir():
            cfg.data.spectral_cache_dir = str(DEFAULT_SPECTRAL_CACHE)
    return cfg


def _zero_dropout(cfg: DictConfig) -> dict[str, Any]:
    """Zero a nonzero ``model.architecture.dropout`` in place; the forced entries."""
    rate = cfg.model.architecture.get("dropout", 0.0)
    if rate is None or float(rate) == 0.0:
        return {}
    with open_dict(cfg):
        cfg.model.architecture.dropout = 0.0
    log.info("model.architecture.dropout %s -> 0.0, so every path computes the same function", rate)
    return {"model.architecture.dropout": 0.0}


def build_swe_arm(
    cfg: DictConfig, device: torch.device, *, shape: tuple[int, int], max_buckets: int, tensor_grid: bool = False,
    encode_cutoff: float | None = None, interpolate_cutoff: float | None = None,
) -> SweArm:
    """The arm ``cfg`` names: single-level on a Gauss-Legendre level of ``shape``, depth-1 on its icosphere, or,
    with ``tensor_grid``, depth-1 on the Gauss-Legendre pair ``shape`` and half of it with the bipartite decoder
    (``encode_cutoff`` defaults to the decoder's refinement radius, ``interpolate_cutoff`` to one coarse row
    spacing).

    The weights are seeded with ``set_seed(cfg.seed)`` before construction, as ``train.main`` does.

    Raises
    ------
    SystemExit
        If the config's model is not the GM model its kind names, or ``tensor_grid`` is asked of the single-level
        arm or with an odd ``shape``.
    """
    kind = arm_kind(cfg)
    forced = _zero_dropout(cfg)
    set_seed(int(cfg.seed))
    if tensor_grid and kind != "depth-1":
        raise SystemExit("--tensor-grid describes the depth-1 arm; the single-level arm already runs on a tensor grid.")
    if kind == "depth-1" and tensor_grid:
        return _build_tensor_grid_depth1(cfg, device, shape=shape, max_buckets=max_buckets, forced=forced,
                                         encode_cutoff=encode_cutoff, interpolate_cutoff=interpolate_cutoff)
    if kind == "depth-1":
        experiment = build_scalar_experiment(cfg, device)
        model, geometry = experiment.model, experiment.geometry
        if not isinstance(model, GmAttentionDepth1) or not isinstance(geometry, IcosphereMultiresolution):
            raise SystemExit(f"a {_DEPTH1_KIND} config must build GmAttentionDepth1; it built {type(model).__name__}.")
        edges = {
            f"fine r={model.decode_refine_cutoff:.4g}": geometry.levels[0].edges_within(model.decode_refine_cutoff).n_edges,
            f"coarse r={model.deep_cutoff:.4g}": geometry.levels[1].edges_within(model.deep_cutoff).n_edges,
            "encode (fine->coarse)": geometry.hops[0].down_edges.n_edges,
            "decode upsample (coarse->fine)": geometry.hops[0].up_edges.n_edges,
        }
        return SweArm(kind, experiment, stencil_step=None, plans=None, edges=edges, forced_config=forced)

    nlat, nlon = shape
    architecture = cfg.model.architecture
    deep, conv = float(architecture.deep_cutoff), float(architecture.conv_cutoff)
    start = time.perf_counter()
    discretization, plans = build_tensor_grid_geometry(
        "legendre-gauss", nlat, nlon, [deep, conv], dtype=torch.float32, device=device, max_buckets=max_buckets,
    )
    grid = discretization.grid
    log.info("%dx%d Gauss-Legendre level and its plans built in %.1fs: %d nodes", nlat, nlon,
             time.perf_counter() - start, grid.n_nodes)
    model = hydra.utils.instantiate(
        architecture, input_field_type={0: len(CHANNELS) + 1}, output_field_type={0: len(CHANNELS)},
    ).to(device)
    if not isinstance(model, GmAttentionSingleLevel):
        raise SystemExit(f"a {SINGLE_LEVEL_KIND} config must build GmAttentionSingleLevel; it built {type(model).__name__}.")
    metrics = ScalarStateMetrics(grid.quadrature_weights).to(device)
    coriolis = coriolis_channel(grid.nodes).to(device)
    residual = bool(cfg.objective.residual)
    experiment = ScalarExperiment(
        model=model, step_fn=scalar_step(discretization, metrics, coriolis, residual=residual), grid=grid,
        geometry=discretization,
    )
    edges = {
        f"attention r={deep:.4g}": discretization.edges_within(deep).n_edges,
        f"convolution r={conv:.4g}": discretization.edges_within(conv).n_edges,
    }
    return SweArm(
        "single-level", experiment, stencil_step=scalar_step(plans, metrics, coriolis, residual=residual),  # type: ignore[arg-type]
        plans=plans, edges=edges, forced_config=forced,
    )


def _build_tensor_grid_depth1(
    cfg: DictConfig, device: torch.device, *, shape: tuple[int, int], max_buckets: int, forced: dict[str, Any],
    encode_cutoff: float | None, interpolate_cutoff: float | None,
) -> SweArm:
    """The depth-1 architecture on a Gauss-Legendre pair, ``shape`` and half of it, with the bipartite decoder
    (:func:`~experiments.shallow_water_paper.train.build_tensor_grid_depth1_experiments`): the graph step on the
    pair's discretizations, the stencil step on its plans, the data on the fine grid."""
    start = time.perf_counter()
    try:
        pair = build_tensor_grid_depth1_experiments(
            cfg, device, shape=shape, encode_cutoff=encode_cutoff, interpolate_cutoff=interpolate_cutoff, max_buckets=max_buckets,
        )
    except ValueError as error:
        raise SystemExit(f"--tensor-grid: {error}") from None
    info = pair.info
    log.info("%dx%d -> %dx%d Gauss-Legendre pair and its plans built in %.1fs: %d and %d nodes; encode r=%.4g, interpolate r=%.4g",
             *info["fine"], *info["coarse"], time.perf_counter() - start, pair.graph.n_nodes,
             cast(SphericalDiscretization, cast(Any, pair.graph.geometry).levels[1]).n_nodes, info["encode_cutoff"],
             info["interpolate_cutoff"])
    if not isinstance(pair.graph.model, GmAttentionDepth1):
        raise SystemExit(f"a {_DEPTH1_KIND} config must build GmAttentionDepth1; it built {type(pair.graph.model).__name__}.")
    return SweArm("depth-1", pair.graph, stencil_step=pair.plans.step_fn, plans=None, edges=pair.edges,
                  forced_config=forced, tensor_grid=dict(info))


def swe_batches(cfg: DictConfig, arm: SweArm, device: torch.device, batch: int = 1) -> tuple[DataLoader, int]:
    """``train.py``'s epoch-0 training loader and ``E = len(loader)``.

    ``build_normalization``, ``build_datasets`` (samples synthesized on ``device`` as they are drawn),
    ``set_epoch(0)``, and ``build_loaders(batched=False)``: one sample per step, in the shuffle order of epoch 0.
    ``batch > 1`` draws that many samples per step in the same order, stacked ``(batch, n_nodes, 3)``: the stencil
    path runs them as one call, a graph path one at a time.
    """
    normalization = build_normalization(cfg, device)
    train, val = build_datasets(cfg, arm.experiment, device, normalization)
    train.set_epoch(0)
    if batch == 1:
        loader = build_loaders(cfg, train, val, batched=False)[0]
        return loader, len(loader)
    order = torch.Generator()
    order.manual_seed(int(cfg.data.loader_order_seed))
    loader = DataLoader(train, batch_size=batch, shuffle=True, generator=order)
    return loader, len(loader)


def build_run(arm: SweArm, device: torch.device) -> Callable[[PathConfig], Callable[[ScalarState], Tensor]]:
    """The run builder :func:`~experiments.profiling.profile_paths` takes: the released step's loss per path.

    A stencil path runs the step on the plans, every other path the graph-path step; the switches are set
    around each run by the loop. A batch of samples ``(B, n_nodes, 3)`` (``--batch``) goes to the stencil step
    whole, with a leading batch axis; a graph path takes one sample per call, so the batch's samples run in turn
    and their losses are averaged, the same loss the stencil step forms.

    Raises
    ------
    PathUnavailable
        For a stencil path of an arm without plans (depth-1).
    """
    model = arm.experiment.model

    def build(config: PathConfig) -> Callable[[ScalarState], Tensor]:
        if config.stencil and arm.stencil_step is None:
            raise PathUnavailable(f"{type(model).__name__} has no stencil path.")
        step = arm.stencil_step if config.stencil and arm.stencil_step is not None else arm.experiment.step_fn

        def run(sample: ScalarState) -> Tensor:
            if sample.input.ndim == 2 or config.stencil:
                return step(model, sample, device).loss
            losses = [step(model, ScalarState(sample.input[b], sample.target[b]), device).loss for b in range(int(sample.input.shape[0]))]
            return torch.stack(losses).mean()

        return run

    return build


def scope_model(model: nn.Module) -> list[ScopeHandle]:
    """Scope the encoder, every block's attention and feed-forward path, the decoder and the fine skip.

    For whichever modules exist: ``encoder`` / ``encode``, ``decoder`` / ``decode`` (a bipartite decoder's
    interpolation and convolution, which the model calls directly), ``fine_skip``; per block
    ``i``, ``block{i}`` (the block), ``block{i}/attention`` and ``block{i}/ffn`` (``linear1``, ``activation``,
    ``linear2``). If a registration raises partway, the handles already registered are removed.
    """
    handles: list[ScopeHandle] = []
    try:
        for name in ("encoder", "encode", "decoder", "decode", "fine_skip"):
            module = getattr(model, name, None)
            if isinstance(module, BipartiteDecode):
                # The depth-1 model calls its interpolation and its convolution directly (the convolution on the
                # fine level's plans with the batch axis), so the parts carry the scope.
                handles.append(scoped(module.interpolate, name))
                handles.append(scoped(module.conv, name))
            elif isinstance(module, nn.Module):
                handles.append(scoped(module, name))
        for i, block in enumerate(getattr(model, "blocks", ())):
            handles.append(scoped(block, f"block{i}"))
            handles.append(scoped(block.attention, f"block{i}/attention"))
            for layer in (block.linear1, block.activation, block.linear2):
                handles.append(scoped(layer, f"block{i}/ffn"))
    except BaseException:
        for handle in handles:
            handle.remove()
        raise
    return handles


def is_component(name: str) -> bool:
    """Whether a ``record_function`` name is one of :func:`scope_model`'s scopes."""
    return name in {"encoder", "encode", "decoder", "decode", "fine_skip"} or name.startswith("block")


def fold(scope: str) -> str:
    """``block{i}/attention -> attention``, ``block{i}/ffn -> ffn``, ``block{i} -> block-other``, else the name."""
    if scope.startswith("block"):
        parts = scope.split("/")
        return parts[1] if len(parts) == 2 else "block-other"
    return scope


#: The shallow-water arms' components.
SWE_SCOPES = ComponentScopes(scope_model=scope_model, is_component=is_component, fold=fold)


@dataclass(frozen=True)
class SweOptions:
    """The command line's measurement options."""

    shape: tuple[int, int] = DEFAULT_SHAPE
    max_buckets: int = DEFAULT_MAX_BUCKETS
    epoch_fraction: float = 0.25
    warmup: int = 2
    paths: Sequence[str] | None = None
    #: Samples per step: the stencil path runs them as one batched call, a graph path one at a time.
    batch: int = 1
    #: The depth-1 arm on the Gauss-Legendre pair ``shape`` -> ``shape / 2`` with the bipartite decoder.
    tensor_grid: bool = False
    #: The tensor-grid pair's transfer radii; ``None`` takes the defaults (the refinement radius, one coarse spacing).
    encode_cutoff: float | None = None
    interpolate_cutoff: float | None = None


def profile(
    cfg: DictConfig,
    device: torch.device,
    options: SweOptions,
    *,
    config_dir: str,
    config_name: str,
    overrides: Sequence[str],
    output_dir: Path,
) -> tuple[dict[str, Any], ProfileResult]:
    """Build the arm, draw the batches, profile the paths and write ``output_dir / "summary.json"``.

    Runs on any device (the tests use the CPU); the entry point requires CUDA before calling it.

    Returns
    -------
    tuple
        The provenance (with the details ``arm``, ``data``, ``shape``, ``nodes``, ``edges``, ``forced_config``,
        ``n_batches``, ``warmup``, ``steps_per_epoch``, ``epoch_fraction``) and the result.
    """
    kind = arm_kind(cfg)
    arm = build_swe_arm(cfg, device, shape=options.shape, max_buckets=options.max_buckets, tensor_grid=options.tensor_grid,
                        encode_cutoff=options.encode_cutoff, interpolate_cutoff=options.interpolate_cutoff)
    # The tensor-grid arm has transfers between grids, so it also offers them factored and fused.
    paths = select_paths(MULTI_GRID_PATHS if arm.tensor_grid is not None else DEFAULT_PATHS, options.paths, DEFAULT_PATHS)
    model = arm.experiment.model
    log.info("%s arm: %d parameters, %d nodes, edges %s", kind, real_parameter_count(model), arm.experiment.n_nodes,
             arm.edges)
    loader, steps_per_epoch = swe_batches(cfg, arm, device, options.batch)
    n_batches = batch_count(options.epoch_fraction, steps_per_epoch)
    log.info("profiling %s on %d of %d steps of %d sample(s) (%d warm-up)", [p.name for p in paths], n_batches,
             steps_per_epoch, options.batch, options.warmup)
    result = profile_paths(
        paths, build_run(arm, device), model, loader, n_batches=n_batches, steps_per_epoch=steps_per_epoch,
        warmup=options.warmup, device=device, components=SWE_SCOPES, trace_dir=output_dir,
    )
    cache = cfg.data.get("spectral_cache_dir", None)
    record = provenance(
        device, config_dir=config_dir, config_name=config_name, overrides=overrides, paths=paths,
        parameters=real_parameter_count(model),
        arm=kind,
        data={"source": "solver", "spectral_cache": None if cache is None else str(cache)},
        shape=list(options.shape) if kind == "single-level" or options.tensor_grid else None,
        nodes=arm.experiment.n_nodes,
        edges=dict(arm.edges),
        forced_config=dict(arm.forced_config),
        n_batches=n_batches, warmup=options.warmup, steps_per_epoch=steps_per_epoch,
        epoch_fraction=options.epoch_fraction, batch=options.batch, tensor_grid=arm.tensor_grid,
    )
    write_summary(output_dir / "summary.json", record, result)
    return record, result


def _paths_argument(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.shallow_water_paper.profile_paths",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR, help="the bundle's config directory")
    parser.add_argument("--config-name", default=DEFAULT_CONFIG_NAME, help="the arm's config")
    parser.add_argument("--shape", type=int, nargs=2, default=list(DEFAULT_SHAPE), metavar=("NLAT", "NLON"),
                        help="the single-level arm's Gauss-Legendre level")
    parser.add_argument("--max-buckets", type=int, default=DEFAULT_MAX_BUCKETS, help="buckets per stencil plan")
    parser.add_argument("--spectral-cache", default=None,
                        help=f"spectral cache directory (default: the config's, else {DEFAULT_SPECTRAL_CACHE} if present)")
    parser.add_argument("--epoch-fraction", type=float, default=0.25, help="the share of epoch 0 profiled")
    parser.add_argument("--warmup", type=int, default=2, help="leading batches excluded from times and memory")
    parser.add_argument("--batch", type=int, default=1,
                        help="samples per step (default 1): the stencil path runs them as one batched call, a graph path one at a time")
    parser.add_argument("--tensor-grid", action="store_true",
                        help="depth-1 arm only: run it on the Gauss-Legendre pair --shape and half of it, with the bipartite decoder")
    parser.add_argument("--encode-cutoff", type=float, default=None,
                        help="--tensor-grid: the fine -> coarse encode radius (default: the decoder's refinement radius)")
    parser.add_argument("--interpolate-cutoff", type=float, default=None,
                        help="--tensor-grid: the coarse -> fine interpolation radius (default: one coarse row spacing)")
    parser.add_argument("--paths", type=_paths_argument, default=None,
                        help=f"comma-separated subset of {[p.name for p in DEFAULT_PATHS]} (with --tensor-grid also "
                             "'stencil+factor-fused': the transfers between grids factored and fused); direct always runs first")
    parser.add_argument("--output", default=None, help="where summary.json and the traces go "
                        "(default: outputs/profile_paths/<bundle>/<config_name>)")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. model.architecture.chunk_size=1024")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse, compose, resolve the paths, require CUDA, profile and print the report.

    Every argument error comes before the CUDA check.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parser().parse_args(argv)
    if not 0 < args.epoch_fraction <= 1:
        raise SystemExit(f"--epoch-fraction must satisfy 0 < fraction <= 1, got {args.epoch_fraction}.")
    if args.warmup < 0:
        raise SystemExit(f"--warmup must be at least 0, got {args.warmup}.")
    if min(args.shape) < 1:
        raise SystemExit(f"--shape must be two positive sizes NLAT NLON, got {args.shape[0]} {args.shape[1]}.")
    if args.batch < 1:
        raise SystemExit(f"--batch must be a positive integer, got {args.batch}.")
    for name, value in (("--encode-cutoff", args.encode_cutoff), ("--interpolate-cutoff", args.interpolate_cutoff)):
        if value is not None and not value > 0:
            raise SystemExit(f"{name} must be positive, got {value}.")
    if args.max_buckets < 1:
        raise SystemExit(f"--max-buckets must be at least 1, got {args.max_buckets}.")
    cfg = compose_config(args.config_dir, args.config_name, args.overrides, spectral_cache=args.spectral_cache)
    kind = arm_kind(cfg)
    if args.tensor_grid and kind != "depth-1":
        raise SystemExit("--tensor-grid describes the depth-1 arm; the single-level arm already runs on a tensor grid.")
    if args.tensor_grid and (args.shape[0] % 2 or args.shape[1] % 2):
        raise SystemExit(f"--tensor-grid needs an even --shape so the coarse level is half of it, got {args.shape[0]} {args.shape[1]}.")
    try:
        select_paths(MULTI_GRID_PATHS if args.tensor_grid else DEFAULT_PATHS, args.paths, DEFAULT_PATHS)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    device = require_cuda()
    output = Path(args.output) if args.output is not None else default_output_dir(args.config_dir, args.config_name)
    options = SweOptions(
        shape=(int(args.shape[0]), int(args.shape[1])), max_buckets=args.max_buckets, batch=int(args.batch),
        tensor_grid=bool(args.tensor_grid), encode_cutoff=args.encode_cutoff, interpolate_cutoff=args.interpolate_cutoff,
        epoch_fraction=args.epoch_fraction, warmup=args.warmup, paths=args.paths,
    )
    record, result = profile(
        cfg, device, options, config_dir=args.config_dir, config_name=args.config_name, overrides=args.overrides,
        output_dir=output,
    )
    grid = (f"{options.shape[0]}x{options.shape[1]} Gauss-Legendre" if kind == "single-level"
            else f"{options.shape[0]}x{options.shape[1]} -> {options.shape[0] // 2}x{options.shape[1] // 2} Gauss-Legendre pair"
            if options.tensor_grid else "icosphere")
    print()
    print(f"{kind} arm, {args.config_dir}/{args.config_name} on the {grid} level; data: solver "
          f"(spectral cache {record['data']['spectral_cache']}); {_RECOMPUTATION[kind]}")
    print(format_report(result, device))
    print(f"\nsummary and traces under {output}")


if __name__ == "__main__":
    main()
