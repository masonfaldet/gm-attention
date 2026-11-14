"""A two-level tensor-grid multiresolution for :class:`~experiments.shallow_water.models.GmAttentionDepth1`.

The released depth-1 arm runs on an icosphere L5/L4 pair whose decoder upsamples through the levels' nesting:
the first ``n_coarse`` fine nodes are the coarse nodes and every other fine node is the midpoint of two parents.
Two Gauss-Legendre grids do not nest, so this geometry hands the model what its bipartite form
(``decode_mode="bipartite"``) consumes instead: each level's same-grid geometry, its
:class:`~gm_attention.discretization.discretization.SphericalDiscretization` on the graph path or its
:class:`~gm_attention.nn.stencil_plan.StencilPlans` on the stencil path; fine -> coarse edges at the encode
radius for :class:`~gm_attention.nn.blocks.IcoEncode`; and coarse -> fine edges at an interpolation radius for
the decoder's normalized low-pass interpolation (:class:`~gm_attention.nn.blocks.IcoLowPassRestriction`, the
SegFormer decoder's). Both levels are in the coordinate gauge and carry stencil plans, so the blocks on the
coarse level and the refinement convolution on the fine level run on the fused stencil path.

``tile(count)`` is the disjoint union of ``count`` samples, node ``b * n + i`` of a level being node ``i`` of
sample ``b``: the transfers are tiled, a discretization level is tiled, and a plan level keeps one sample's plans
while the copy count is recorded, since the model views the union's sample-major field as a leading batch axis
for the plans (as the SegFormer does on a tiled hierarchy). Tested in
``tests/experiments/shallow_water/test_depth1_tensor_grid.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gm_attention.discretization.discretization import SphericalDiscretization
from gm_attention.discretization.edge_geometry import EdgeGeometry
from gm_attention.discretization.frames import build_coordinate_frames
from gm_attention.discretization.grids.equiangular import build_grid_hierarchy
from gm_attention.discretization.grids.torch_harmonics import build_torch_harmonics_grid
from gm_attention.nn.stencil_plan import DEFAULT_MAX_BUCKETS, StencilPlans, build_stencil_plans

#: What a level's same-grid operators aggregate over on either path.
Local = SphericalDiscretization | StencilPlans


@dataclass(frozen=True)
class TensorGridHop:
    """The transfers between a fine level and the next coarser one."""

    #: Fine -> coarse, at the encode radius; what :class:`~gm_attention.nn.blocks.IcoEncode` takes.
    down_edges: EdgeGeometry
    #: Coarse -> fine, at the interpolation radius; what the bipartite decoder's interpolation takes.
    up_edges: EdgeGeometry


@dataclass(frozen=True)
class TensorGridMultiresolution:
    """``depth + 1`` tensor-grid levels, finest first, with the transfers between adjacent levels.

    ``levels[k]`` is what level ``k``'s same-grid operators aggregate over (a discretization or stencil plans),
    ``hops[k]`` relates ``levels[k]`` to ``levels[k + 1]``, ``shapes[k]`` is level ``k``'s ``(nlat, nlon)`` for
    one sample, and ``copies`` the samples the geometry is a union of (:meth:`tile`).
    """

    levels: tuple[Local, ...]
    hops: tuple[TensorGridHop, ...]
    shapes: tuple[tuple[int, int], ...]
    copies: int = 1

    @property
    def depth(self) -> int:
        return len(self.hops)

    @property
    def finest(self) -> Local:
        return self.levels[0]

    def nodes_per_copy(self, level: int) -> int:
        """One sample's nodes on ``level``."""
        nlat, nlon = self.shapes[level]
        return int(nlat) * int(nlon)

    def n_nodes(self, level: int) -> int:
        """The union's nodes on ``level``: every copy's."""
        return self.nodes_per_copy(level) * self.copies

    def tile(self, count: int) -> TensorGridMultiresolution:
        """The union of ``count`` samples: the hops' edges tiled, a discretization level tiled, a plan level kept
        with the copy count multiplied. ``count == 1`` returns ``self``."""
        count = int(count)
        if count < 1:
            raise ValueError(f"count must be a positive integer, got {count}.")
        if count == 1:
            return self
        levels = tuple(level.tile(count) if isinstance(level, SphericalDiscretization) else level for level in self.levels)
        hops = tuple(
            TensorGridHop(
                down_edges=hop.down_edges.tile(count, n_sources=self.n_nodes(k)),
                up_edges=hop.up_edges.tile(count, n_sources=self.n_nodes(k + 1)),
            )
            for k, hop in enumerate(self.hops)
        )
        return TensorGridMultiresolution(levels=levels, hops=hops, shapes=self.shapes, copies=self.copies * count)


def build_tensor_grid_multiresolution(
    fine_shape: tuple[int, int],
    coarse_shape: tuple[int, int],
    *,
    encode_cutoff: float,
    interpolate_cutoff: float,
    deep_cutoff: float,
    decode_refine_cutoff: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> tuple[TensorGridMultiresolution, TensorGridMultiresolution]:
    """The depth-1 pair of Gauss-Legendre grids in the coordinate gauge, for both paths: ``(graph, plans)`` share
    the hops and differ in their levels, the discretizations (the coverage radius of each level's own cutoff,
    its window prepared) and the stencil plans at that cutoff.

    The fine level carries the decoder's refinement convolution at ``decode_refine_cutoff``, the coarse level the
    blocks at ``deep_cutoff``; ``down_edges`` are built at ``encode_cutoff``, ``up_edges`` at
    ``interpolate_cutoff``, both integrating with the source grid's quadrature.

    Raises
    ------
    ValueError
        For a shape below 1, a coarse grid with as many nodes as the fine one, or a cutoff that is not positive.
    """
    shapes = (tuple(int(v) for v in fine_shape), tuple(int(v) for v in coarse_shape))
    for shape in shapes:
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"shapes must be two positive sizes (nlat, nlon), got {shape}.")
    for name, cutoff in (("encode_cutoff", encode_cutoff), ("interpolate_cutoff", interpolate_cutoff),
                         ("deep_cutoff", deep_cutoff), ("decode_refine_cutoff", decode_refine_cutoff)):
        if not float(cutoff) > 0.0:
            raise ValueError(f"{name} must be positive, got {cutoff}.")
    grids = [build_torch_harmonics_grid("legendre-gauss", shape[0], shape[1], dtype=dtype, device=device) for shape in shapes]
    frames = [build_coordinate_frames(grid.nodes) for grid in grids]
    hierarchy = build_grid_hierarchy(
        grids, ["legendre-gauss", "legendre-gauss"], list(shapes),
        restrict_cutoffs=[float(encode_cutoff)], interpolate_cutoffs=[float(interpolate_cutoff)],
        local_cutoffs=[[float(decode_refine_cutoff)], [float(deep_cutoff)]], frames=frames,
    )
    discretizations: list[SphericalDiscretization] = []
    plans: list[StencilPlans] = []
    for level, cutoff in zip(hierarchy.levels, (float(decode_refine_cutoff), float(deep_cutoff)), strict=True):
        assert level.discretization is not None
        discretizations.append(level.discretization)
        nlat, nlon = level.shape
        plans.append(build_stencil_plans(level.discretization, [cutoff], n_latitude=int(nlat), n_longitude=int(nlon),
                                         max_buckets=max_buckets))
    hop = TensorGridHop(down_edges=hierarchy.down_edges[0], up_edges=hierarchy.up_edges[0])
    graph = TensorGridMultiresolution(levels=tuple(discretizations), hops=(hop,), shapes=shapes)
    return graph, TensorGridMultiresolution(levels=tuple(plans), hops=(hop,), shapes=shapes)
