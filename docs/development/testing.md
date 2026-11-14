# Testing

```bash
uv run pytest                 # from the repository root
uv run pytest -m slow         # the full-resolution checks, minutes on a CPU
uv run pytest tests/nn        # one directory
```

The suite runs on the CPU and downloads nothing: the shallow-water tests synthesize their trajectories
with torch-harmonics' solver at a small resolution, and the segmentation tests write a synthetic Stanford
2D-3D-S file in the released converter's layout (`tests/support/synthetic_2d3ds.py`). Run it from the
repository root: the bundle configurations resolve their shared groups through a Hydra search path
relative to the working directory.

## What is checked

| directory | subject |
|---|---|
| `tests/representations` | the irreps of $SO(2)$ and their complex form, field types and feature fields, the gauge-transformation law; the dense reference implementations themselves |
| `tests/discretization` | the grids and their quadrature, tangent frames and regauging, edge geometry (log map, transport angles, angular harmonics, the cutoff rule), the icosphere and equiangular hierarchies, the coordinate frames and the per-row stencil of a tensor-product grid against its edge set |
| `tests/nn` | every layer and block: gauge equivariance, the steerable kernel and the intertwiner against the dense references in `tests/support`, the factored kernel against the per-edge readout, the fused kernels against the pure-PyTorch path, chunked evaluation against unchunked, the fixed-grid reference and the stencil path against the graph path (below), the route every layer reports against the implementations that ran, the chunk runner's contract |
| `tests/training` | the training loop, checkpointing and bit-for-bit resumption, the losses and metrics of the paper, logging, seeding |
| `tests/data` | the solver-synthesized shallow-water data: determinism per index and seed, agreement with the solver's own synthesis |
| `tests/experiments` | the shallow-water models and protocol (training, transfer across grids, spectral comparison, rollouts) and the segmentation model, data and training, each through a tiny end-to-end run of the bundle's configuration; the path profilers ([below](#profiling-the-paths)) |
| `tests/test_*.py` | the four bundles' evaluators, table renderers and the released-baseline harness, on small synthetic runs |

## The fixed grid

The tensor-product grid in the coordinate gauge has its own files, each with the graph path as the oracle
on the same `SphericalDiscretization` (`build_tensor_grid_discretization`), in float64 (`atol` 1e-10) and
float32, with and without leading batch axes against the tiled graph:

| file | subject |
|---|---|
| `tests/discretization/test_stencil.py` | the coordinate frames and the fold of the edge geometry into per-row slots, checked against every edge |
| `tests/nn/test_fixed_grid_attention.py`, `tests/nn/test_fixed_grid_oracle.py` | the per-row reference: the slot matrices against the kernel on basis vectors, the attention and MHSA against the graph path and against an oracle written from the definition |
| `tests/nn/test_stencil_plan.py` | the bucketed plan: every row in one bucket, padding to the bucket's width, the phantom slot, the gathers against the stencil's own, the partition against brute force |
| `tests/nn/test_stencil_kernel.py` | the gather assembly of the slot matrices against the reference's `steerable_kernel_matrices` on every shape of type pair, both layouts, the phantom row, the per-slot factor, and its gradients |
| `tests/nn/test_stencil_attention.py` | the vectorized attention and MHSA against the graph path and the reference for every bucket count, gradients with respect to the input and every parameter, bitwise equivariance to longitude shifts, `torch.compile(fullgraph=True)` of the dense stage |
| `tests/nn/test_stencil_forward.py` | the layers' `forward(x, plan=...)`: identical to the stencil functions, against the graph path in both dtypes, leading batch axes, gradients, the plan in place of the edges through a transformer block, a `StencilPlans` container resolved at each layer's cutoff (the segmentation block's two radii from one container), and the errors for both arguments, neither, a missing cutoff, or a plan passed to chunked evaluation |
| `tests/experiments/shallow_water/test_single_level_stencil.py`, `tests/experiments/shallow_water/test_depth1_tensor_grid.py`, `tests/experiments/stanford_2d3ds/test_model_stencil.py` | the models on Gauss-Legendre grids: `GmAttentionSingleLevel` on the plans of `build_tensor_grid_geometry` against the (chunked) graph path and, with a leading batch axis, against the single calls, `GmAttentionDepth1` with the bipartite decoder on a Gauss-Legendre pair (`build_tensor_grid_multiresolution`: both levels' plans, the two bipartite hops, tiling) on the plans against the discretizations and two samples through the tiled geometry against the single calls, and the GM SegFormer on a hierarchy with `stencil_plans=True` against the same hierarchy without them, values and gradients in both; the tiled hierarchy keeping its plans with the copy count and running two panoramas as one batch equal to the single calls and the graph union, with drop path drawing per sample dtypes; tiling drops the plans, equiangular or icosphere stages are refused |
| `tests/nn/test_stencil_convolution.py` | the convolution with the general and the depthwise kernel, both windows, `self_interaction` and `normalize`, against the graph path; the depthwise tables against the kernel on basis vectors; the two consumers of the depthwise mix (`SO2TransformerBlock` with its convolution mixer and the segmentation block) with the stencil path swapped in |
| `tests/nn/test_fused_stencil.py` | the fused stencil ops (`GM_FUSED_STENCIL`) against the eager stencil path through the CPU driver and, with a device, the CUDA kernels, each with both providers (the slot table built inside the op, generation in the kernel): values in both dtypes over frequency sets that differ per side, heads, batch axes and degenerate grids; gradients with respect to the input and every parameter (trunk and readouts included); bitwise equivariance to longitude shifts of the forward and the per-node gradients; the generated matrices and the op's table against the eager slot table, the table's adjoint against autograd and the CUDA table kernels against the tensor ops; the reverse slot lists and the transposed gather plan; the switch, the depthwise mix (its own warp-per-node kernels) against the eager path in values, gradients and bitwise shift equivariance, its per-channel table by the table kernel against the tensor-op assembly and its adjoint by the inner-product identity, the packed layout's descriptor, the fused path's glue (the assembled projection and output GEMMs against the heads' own intertwiners in values and gradients, the assembled GEMM's reads-table adjoint against autograd, the batched generation against the per-head one, the cached phases and window weights), the eager validation, the shared-memory and register bounds admitting the paper's attention layer, a capped coefficient workspace (row groups) agreeing with eager, the backward agreeing with eager from the saved and from the recomputed scores, and the CUDA translation unit type-checking as C++17 with `tests/support/cuda_stubs.h` standing in for the CUDA vocabulary (nvcc is absent on the CPU hosts) |

## Routes, chunking and the kernel's interface

A layer chooses its implementation in one place, a chunked forward is scheduled in one place, and the
modules that evaluate a steerable kernel their own way read it through one interface
([Routing](../api/nn.md#routing), [Chunked evaluation](../api/nn.md#chunked-evaluation),
[Steerable kernels](../api/nn.md#steerable-kernels)). Each has its own file, with an oracle that does not
pass through the code under test:

| file | subject |
|---|---|
| `tests/nn/test_routing.py` | the route of `SO2Attention`, `SO2MHSA`, `SO2Convolution` and `IcoEncode` under every setting of `GM_FACTORED_KERNEL`, `GM_FUSED_FACTORED` and `GM_FUSED_ATTENTION`, against a count of the implementations that ran (the named one, as often as the head strategy and the chunking say, and no other); the stencil routes; the reason each fast path gives when it declines, bound by bound; the chunk policy, a chunked `SO2MHSA` running head by head, a chunk routed on its own edges |
| `tests/nn/test_chunking.py` | the scheduling of `gm_attention.nn.chunking`: the chunks partition the edges into whole neighbourhoods (also with isolated targets), their sum is the whole segment sum in both dtypes, `bind` runs once per chunk and `compute` again only in a rematerialized backward, gradients, and a rematerialized chunk redrawing the dropout its forward drew |
| `tests/nn/test_graph_attention.py` | the eager softmax against the definition written out target by target (both dtypes and windows, one head and several, gradients), exactly zero weight outside the window however large the score, each head of a stacked softmax against that head alone; `attend` and `attend_stacked` against the layers' `forward` to the bit |
| `tests/nn/test_kernel_evaluations.py` | `evaluate_stacked` against one kernel's `forward` after another; `aggregate_messages` in its three implementations against the weighted sum accumulated edge by edge from `forward`'s messages, with gradients; the kernel's own `forward_factored*` choosing by the fused switch; `KernelLayout` against the heads' widths and the radial-power rule |
| `tests/nn/test_radial.py` | `radial_features` and `radial_coefficients` against the kernel's own modules to the bit, on the steerable and the depthwise kernel; their stacked forms against one kernel after another with gradients; `radial_power_table` against `pow` and for a finite gradient at `r = 0` |
| `tests/nn/test_window.py` | `softmax_bias` against `log c + log w` from the windows' formulas, its support mask, a finite bias where the window is zero; the fused kernels' geometry table and the stencil path's phases reading that same bias |

## Markers and switches

`slow` marks checks that build a full-resolution model and run a real forward and backward pass; they are
deselected by default (`addopts` in `pyproject.toml`). The fused kernels are switched on per test through
the `GM_FUSED_FACTORED`, `GM_FUSED_ATTENTION`, `GM_FUSED_STENCIL` and `GM_FACTORED_KERNEL` environment
variables, so the environment's own values do not change what a test checks; a test of a fused path builds
its C++ CPU version on first use, which needs a C++17 compiler and `ninja`. `GM_CUTOFF_RULE` is likewise
set by the tests that compare the two cutoff rules.

## The support package

`tests/support` holds code the tests need that the library does not ship: `bases.py` and
`intertwiners.py`, dense real-arithmetic implementations of the steerable kernel bases and the $SO(2)$
intertwiners, written for transparency rather than speed, against which the complex-arithmetic fast paths
in `gm_attention.nn.kernels` and `gm_attention.nn.linear` are checked; and the synthetic dataset writer.
Nothing under `src/` imports from it.

## Profiling the paths

Two entry points run a model's released training step, loss included, through each implementation of the same
function and compare every path with the direct one, batch by batch, on real training data:

```bash
uv run python -m experiments.shallow_water_paper.profile_paths                    # single-level, SWE_256x512_ZeroShot gm_l5_100
uv run python -m experiments.shallow_water_paper.profile_paths \
    --config-dir SWE_128x256_Benchmark/configs --config-name gm_attention_depth1  # depth-1
uv run python -m experiments.stanford_2d3ds.profile_paths --dataset data/2D3DS/stanford_2d3ds_dataset_ds16.h5
```

A path is a setting of the module constants the fast paths read at import, set on the modules for each run, plus
whether the run hands the model its stencil plans ("on" is `1` on CUDA, `cpu` in the tests):

| path | `kernels.FACTORED` | `fused_factored.MODE` | `fused_attention.MODE` | geometry |
| --- | --- | --- | --- | --- |
| `direct` (the reference) | off | `0` | `0` | graph |
| `factored` | on | `0` | `0` | graph |
| `factor-fused` | on | on | on | graph |
| `stencil` | off | `0` | `0` | stencil plans for the same-grid operators; transfers between grids on the direct graph path |
| `stencil+factor-fused` (SegFormer, through `--paths`) | on | on | `0` | stencil plans; transfers factored and fused |

Each entry point builds its arm from the bundle's Hydra config as `train.py` does. The single-level arm runs on a
64x128 Gauss-Legendre grid in the coordinate gauge (`--shape`), since the stencil path needs a tensor grid; the
grid is chosen by edge count, because the cost is per edge: at the released radii it has 1,939,968 attention and
545,280 convolution edges against the icosphere L5 arm's 1,996,422 and 510,102. `--batch B` draws `B` samples per step: the stencil path runs them as one call with a leading batch axis (its
loss the samples' mean), a graph path one at a time. The depth-1 arm runs on its
released icosphere L5/L4 pair, whose decoder needs nested levels, so it has no stencil path (reported as not
available); with `--tensor-grid` it runs instead on a Gauss-Legendre pair (`--shape` and half of it) with the
bipartite decoder of `experiments.shallow_water.tensor_multiresolution`, both levels on their plans, another
architecture than the released one; that arm also offers `stencil+factor-fused`, its transfers between grids
factored and fused. The trainer builds the same pair from a depth-1 config with `+model.tensor_grid=[nlat,nlon]`
(`+model.stencil_plans=true` for the plans), so the architecture can be trained on it, and `training.micro_batch_size`
then groups its single-sample steps into batched calls. The SegFormer runs on Gauss-Legendre stages with their plans (`model.grid_internal=legendre-gauss`,
`model.stencil_plans=true`), its `training.panoramas_per_forward` panoramas as one tiled graph on every path: the
tiled hierarchy keeps the stages' plans, on which the model runs the panoramas as a batch. Drop path and dropout are zeroed so every path computes the same function;
the summary records what was changed.

The measurement. The weights are seeded once and never updated. The batches are the first `--epoch-fraction` (a
quarter) of epoch 0's training loader; on each, every path runs forward (train mode, autograd on) and backward, each
timed with the device synchronized, and its output, loss and gradients are compared with the direct path's at once:
absolute and relative differences of each, and the parameter with the largest relative gradient difference. Times
are the median and mean over the batches after the warm-up (`--warmup`, 2), memory the maximum over the same
batches; differences are the maximum over all batches, with the batch where they peaked. Of the memory columns only
the activations (the peak minus the allocation before the forward) compare paths: the peak and the baseline include
state other paths built in the same batch. The projected epoch is the median forward plus backward times the steps
per epoch, and the calls into each fused kernel during the first batch show where a kernel declined and the layer
ran its native code. A path that fails is reported with its error, and the others go on.

The component breakdown. After the timed batches each path runs one more step under `torch.profiler` with
`record_function` scopes on the arm's components (removable hooks, so no scope is active while timing), and the
trace's launches, device time and CPU ops are attributed to the innermost component. The backward has no scope of
its own and lands in `(unscoped)`; so does the single-level arm's per-chunk recomputation, whose checkpointed
closures call no scoped module, while the depth-1 arm's per-block recomputation lands under its block. The SegFormer
does not checkpoint.

The terminal report, `summary.json` (every reported quantity with the git revision, the device, the switches and
the config) and one Chrome trace per path go to `outputs/profile_paths/<bundle>/<config_name>/` (`--output`). The
entry points run on CUDA only, since per-path peak memory needs a device; the SegFormer's exits when its dataset file
is missing, and `--synthetic` times synthetic panoramas instead, recorded as such. The loop itself runs on any
device, and the tests run it on the CPU:

| file | subject |
| --- | --- |
| `tests/experiments/test_profiling.py` | the loop against injected differences, the direct path on small single-level and depth-1 models in float64, the switch table, the trace attribution against a hand-written trace, the scopes (also through checkpointed recomputation), the reductions, failure isolation, the summary |
| `tests/experiments/shallow_water_paper/test_swe_profile_paths.py` | the depth-1 arm against `build_scalar_experiment`, the single-level arm on its Gauss-Legendre level, every path through the released step on the solver's data, the entry point's exits |
| `tests/experiments/stanford_2d3ds/test_segformer_profile_paths.py` | every path through the released step on synthetic panoramas (`slow`), the scopes, the data record, the entry point's exits |

## Continuous integration

`.github/workflows/ci.yml` lints with `ruff check .` (the rules in `ruff.toml`), byte-compiles every
Python file and runs the suite on a CPU runner. `.github/workflows/docs.yml` builds this site with
`mkdocs build --strict` and publishes it to GitHub Pages.
