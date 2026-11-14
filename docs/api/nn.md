# Neural network layers

Gauge-equivariant `torch.nn.Module`s built on the [representations](representations.md) and
[discretization](discretization.md) layers.

Every layer maps `SO2FeatureField`s to `SO2FeatureField`s. A field stores one tensor per frequency `n`:
`(*batch, a_n)` at `n = 0` and `(*batch, a_n, 2)` at `n >= 1`, with `a_n` the multiplicity of the
frequency-`n` irrep. A layer that needs the phase of a non-scalar copy reads the trailing pair as a complex
scalar. These are the fast paths: they act on this layout frequency by frequency. The dense real-arithmetic
references they are checked against (the intertwiner and steerable-kernel bases) are test code and live in
`tests/support`; see [Testing](../development/testing.md#the-support-package).

The layers that aggregate over a neighborhood take their geometry as an `EdgeGeometry`; `SO2Convolution`,
`SO2Attention`, `SO2MHSA` and `SO2TransformerBlock` also accept a `SphericalDiscretization`, from which the
layer takes `edges_within(cutoff)`. Edges are stored target-major with a CSR-style `row_ptr` (see
[Edge geometry](discretization.md#edge-geometry)), and a node field has batch shape `(n_nodes,)` with
`n_nodes = row_ptr.shape[0] - 1`. Every layer that sums edge-level messages back to nodes does so with
`torch.segment_reduce` against `row_ptr` -- not a COO-style scatter; the fused kernels take the same
`row_ptr`. Neighbors are weighted by an aggregation window of the geodesic distance (`"hard"` or
`"quartic"`) and by the tangent-space quadrature weight. The package `gm_attention.nn` re-exports
`SO2Linear`, `SO2SteerableKernel`, `SO2Convolution`, `SO2Attention`, `SO2MHSA`, `SO2LayerNorm`,
`SO2Dropout`, `SO2TransformerBlock` and `WindowKind`; everything else is imported from its module.

Several modules carry opt-in fast paths selected by `GM_*` environment variables, collected under
[Fast-path switches](#fast-path-switches). Without them every layer runs through plain PyTorch. Which
implementation a given call runs is decided in one place and can be asked for: see [Routing](#routing).

## Segment reductions

`gm_attention.nn._scatter` is private plumbing, but it fixes the conventions every aggregating layer shares.
`gather_to_edges` copies a node field to edge shape along `edges.source_index` or `edges.target_index`, with
`index_select` so that its backward is a plain scatter-add. `scatter_add_to_nodes` and `scatter_max_to_nodes`
reduce edge-level values to nodes with `torch.segment_reduce` against `row_ptr`; the values must be in the
target-major edge order that `row_ptr` indexes. A node with no incident edges sums to `0` and has maximum
`-inf`. The maximum is what the attention softmax subtracts before exponentiating. `weighted_segment_sum` is
what every aggregating layer does with per-edge messages, `sum_{e -> i} weights_e message_e` per frequency,
and `validate_node_field` the entry check of a graph-path forward.

::: gm_attention.nn._scatter

## Linear layers

The intertwiner constraint as a module: a pointwise, position-independent equivariant linear map between
field types, `W rho_in(g) = rho_out(g) W` for all `g` in `SO(2)`. The map is block diagonal in frequency.
At frequency `0` the block is a real `(b_0, a_0)` matrix; at `n >= 1` it is a complex `(b_n, a_n)` matrix,
stored as a real pair on a trailing axis of size 2. A frequency present in the input type but not in the
output type contributes nothing and gets no parameter; a frequency present only in the output type is
output as zero. A bias exists only on the frequency-`0` channels, the one place equivariance permits it.
The constraint and its solution are in
[Intertwiners between arbitrary representations](../math/so2_representations.md#intertwiners-between-arbitrary-representations);
the paper states them in Appendix B.1.

::: gm_attention.nn.linear

## Radial coefficient functions

A steerable kernel factors into an angular part fixed by the field types and free radial coefficient
functions. `gm_attention.nn.radial` is the radial part, shared by the steerable and the depthwise kernel: a
fixed Gaussian basis of `(r/cutoff)^2`, an MLP trunk of `Linear`/`SiLU` pairs, and two linear heads that read
the trunk's features out as coefficients. `RadialReadout` is that evaluation as a mixin of both kernel
classes, `radial_features(distances)` then `radial_coefficients(hidden)`, and it is what every module that
assembles a kernel its own way calls: the factored and fused kernels on the edges of a graph, the stencil
path and the fixed-grid reference on the slots of a stencil. `stacked_radial_features` and
`stacked_radial_coefficients` evaluate several kernels at once over their stacked parameters, for the heads
of a multi-head attention, which share the basis and the trunk's structure. Every linear layer runs through
`split_k_linear`, whose weight gradient is summed in blocks of rows; `GM_SPLIT_K_BACKWARD=0` restores
autograd's. `radial_power_table` is the regularity factor `(r/cutoff)^p`, built by repeated multiplication
so that it differentiates at `r = 0`.

::: gm_attention.nn.radial

## Steerable kernels

The position-dependent value transformation `W_V(v)` with
`W_V(gv) = rho_out(g) W_V(v) rho_in(g)^{-1}`, evaluated on every edge: one message per edge, from source
features gathered to edge shape and transported into the target gauge with `transport_field`. A fixed Gaussian
basis of `(r/cutoff)^2` feeds an MLP trunk of `Linear`/`SiLU` pairs, and two linear heads read the trunk's
features out as radial coefficients: a real head for the `(0, 0)` block and a complex head for every other
`(n, m)` pair, holding a `linear` coefficient and, for `n, m >= 1`, an `antilinear` one. Each coefficient
of the complex head multiplies a harmonic `e^{ik phi}` tabulated in the `EdgeGeometry` and carries the factor
`(r/cutoff)^|k|`; the real `(0, 0)` block has neither. The kernel is therefore evaluated uniformly on every
edge, coincident points included: at `r = 0` what remains is an intertwiner, and no branch is taken on
`target_index == source_index`. A learned pointwise self map is the aggregation layer's concern
(`self_interaction`), added outside the quadrature sum. Every pair of an input frequency with an output
frequency contributes, so the edge geometry must tabulate harmonics up to the sum of the two top frequencies,
and no edge may lie beyond `cutoff`. The parameterization is derived in
[Steerable transformations between arbitrary representations](../math/so2_representations.md#steerable-transformations-between-arbitrary-representations)
and stated in the paper, Appendix B.1.

`forward_factored` and `forward_factored_aggregated` evaluate the same kernel in a different order. The
readout is linear in the trunk's features `h`, so `(sum_t h_t W_t) v = sum_t h_t (W_t v)`: the channel mixing
`W_t v_j` is paid once per source node (`node_products`) and only combined on the edges. The two orders agree
to summation order. The layers take this path when `GM_FACTORED_KERNEL` is set (`factored_enabled`); the
paper, Section 6, describes the regrouping. `GM_APPLY_BACKWARD=0` replaces the block contraction's
hand-written backward by autograd's.

The module is also where a kernel is evaluated for a layer. `aggregate_messages` forms each target's weighted
sum of a kernel's messages by a named implementation, `"direct"`, `"factored"` or `"fused-factored"`, and is
the value half of the attention and the whole of a convolution; the layers pass the implementation their
[route](#routing) selected, while `forward_factored` and `forward_factored_aggregated` choose for themselves
when called directly. `evaluate_stacked` is the direct order for several kernels on the same edges, with a
leading kernel axis: one transport of the input, one radial embedding, and the same pair arithmetic as a
single kernel's forward. A module that assembles the kernel its own way reads the coefficient layout from
`kernel.layout` (`KernelLayout`: the blocks in readout order with their column ranges and radial powers)
rather than from the kernel's private tables.

::: gm_attention.nn.kernels

## Depthwise kernels

The steerable kernel restricted to `m = n` and to diagonal copy pairs: one steerable kernel per irrep copy,
acting on that copy alone, the equivariant counterpart of a `groups = channels` convolution. A scalar copy
has one real radial function. A copy of frequency `n >= 1` is `A(r) z + (r/c)^{2n} B(r) e^{2 i n phi} conj(z)`
with complex radial functions `A` and `B`, so the parameter count is linear in the multiplicity. The radial
embedding and trunk are those of the general kernel. The edge geometry must tabulate harmonics up to twice the
top frequency. `SO2Convolution(depthwise=True)` installs this kernel in place of the general one, which
requires the input and output types to agree; the paper defines the depthwise convolution in Appendix D.2.
`stacked_coefficients` reads out the coefficients of several such kernels at once as grouped matmuls over
their stacked parameters.

::: gm_attention.nn.depthwise

## Aggregation window

`evaluate_aggregation_window` is the window shared by the convolution, the attention and the grid-transfer
blocks: gauge invariance forces `c` to depend on the geodesic distance `r` alone, and the two windows are
the indicator `1[r <= radius]` and the quartic `(1 - (r/radius)^2)^2`. A convolution multiplies its messages
by `c(v_ij) w_ij`; an attention adds `log c(v_ij) + log w_ij` to each score before its softmax. `softmax_bias`
is that log-space form with the mask of the window's support, defined once for the eager softmax, the fused
kernels' geometry tables and the stencil path. `WindowKind` and `evaluate_aggregation_window` remain
importable from `gm_attention.nn.convolution`.

::: gm_attention.nn.window

## Convolution

GM-convolution, the trivial-affinity case of the discretized aggregation (the paper, Section 4; see
[The discretized aggregation](../math/discretization.md#the-discretized-aggregation)),
`y_i = sum_{j in N_i} c(v_ij) w_ij V(v_ij) rho_in(g_{i<-j}) f_j`. The per-edge term, transport included, is
the steerable kernel; the layer supplies the gather of source features, the aggregation window `c`, the
tangent-space quadrature weight `w_ij` (`edges.tangent_quadrature_weights`) and the segment sum over
`row_ptr`. The sum is unnormalized unless `normalize=True`, which divides each target's sum by its window
mass `sum_j c w` (one invariant scalar per target, so equivariance is preserved). With
`self_interaction="linear"` a learned pointwise intertwiner of the node's own feature is added after the
aggregation, outside the quadrature weight, the window and the normalization. `forward_chunked` evaluates a
range of target nodes at a time; each chunk holds whole neighborhoods, so the chunks sum to the result of
`forward` up to summation order, and in training mode each chunk runs under a non-reentrant checkpoint (see
[Chunked evaluation](#chunked-evaluation)). `route(x, edges)` reports which implementation a call runs.

::: gm_attention.nn.convolution

## Attention

GM-self-attention: the attention case of the discretized aggregation (the paper, Section 4;
[GM-Attention](../math/gm_aggregation.md#gm-attention)). [`SO2Attention`][gm_attention.nn.attention.SO2Attention]
is a single head with intertwiner query and key maps `rho_in -> rho_attn`
([`SO2Linear`][gm_attention.nn.linear.SO2Linear]) and a steerable value kernel `rho_in -> rho_out`
([`SO2SteerableKernel`][gm_attention.nn.kernels.SO2SteerableKernel]); over the neighbors within `cutoff`,

```
s_ij     = <W_Q f_i, rho_attn(g_{i<-j}) W_K f_j> / sqrt(dim rho_attn)
alpha_ij = c(v_ij) w_ij exp(s_ij) / sum_k c(v_ik) w_ik exp(s_ik)
y_i      = sum_j alpha_ij V(v_ij) rho_in(g_{i<-j}) f_j
```

Queries and keys are projected once per node, and the keys are transported per edge, which is exact because
`W_K` intertwines. The softmax runs in the log domain: `s_ij + log c + log w` is shifted by each target's
maximum (a segment max, detached) before exponentiation and normalized by a segment sum, and an edge outside
the window gets weight zero. [`SO2MHSA`][gm_attention.nn.attention.SO2MHSA] splits the input type evenly across
heads -- the multiplicity of every present frequency must be divisible by `num_heads` -- gives each head
`rho_attn = rho_out` of `1/num_heads` of each multiplicity, concatenates the heads' outputs head-major along
each frequency's multiplicity axis and fuses them with a final intertwiner `field_type_in -> field_type_in`.
With `batched=True` all heads run in one pass over their stacked parameters: the same function and
parameters in a different summation order. `forward_chunked` evaluates a range of target nodes at a time as
in the convolution; in training mode each chunk is recomputed in the backward unless
`GM_CHUNK_REMATERIALIZE=0`. A chunked `SO2MHSA` runs its heads one after another whatever `batched` says.
Under `GM_FUSED_ATTENTION` the scores and softmax are a single fused op (see
[Fused attention](#fused-attention-and-depthwise-convolution)).

`gm_attention.nn.attention` holds the two layers: their parameters, their entry checks and what `forward`
does with its arguments. A forward chooses its implementation once (`route(x, edges)`, see
[Routing](#routing)) and runs it. Over an edge list that is `gm_attention.nn.graph_attention`, laid out in
the order it runs: project the queries and keys, weigh each neighbourhood, aggregate the values. `attend`
does this for one head and `attend_stacked` for the stacked heads of a batched `SO2MHSA`, each with one
branch per step on the route. `softmax_weights` is the one eager softmax, for a single head and for stacked
heads alike. Over a stencil plan the forward runs [the stencil path](#stencil-path).

::: gm_attention.nn.attention

::: gm_attention.nn.graph_attention

## Chunked evaluation

An `EdgeGeometry` stores its edges sorted by target, so slicing at `row_ptr`'s segment boundaries gives
chunks that each hold the whole neighbourhoods of a contiguous run of targets: a chunk computes exactly what
the whole forward computes for its targets, an attention's softmax included, and the chunks' contributions
add up to the whole result. `gm_attention.nn.chunking` is that scheduling and nothing else. `target_chunks`
cuts the edge set; `sum_over_chunks` runs a layer's computation on each chunk and adds the results, under a
non-reentrant checkpoint when the layer trains, so that the backward rematerializes one chunk at a time. What
a chunk's computation is, and what a fused backend needs prepared for it, is the layer's side of a small
contract: the layer passes `bind(chunk) -> compute`, where `bind` does that chunk's preparation once and
`compute()` returns the chunk's contribution sized for the full node set, holding everything it reads because
a rematerialized backward runs it again.

::: gm_attention.nn.chunking

## Fixed-grid reference

The attention evaluated on a fixed tensor-product grid from a
[`TensorGridStencil`][gm_attention.discretization.stencil.TensorGridStencil]
rather than from the edge set, on the dense `(..., n_latitude, n_longitude,
channels)` layout.
[`steerable_kernel_matrices`][gm_attention.nn.fixed_grid.steerable_kernel_matrices]
turns the value kernel into one `(d_out, d_in)` matrix per slot from one
evaluation of its radial coefficients, phases and radial powers per slot, the
kernel's block formula assembled into a real matrix, so the radial MLP runs
`n_longitude` times less often than per edge (the tests check the matrices
against the kernel's forward on the basis vectors of its input type);
[`attention_fixed_grid`][gm_attention.nn.fixed_grid.attention_fixed_grid]
and [`mhsa_fixed_grid`][gm_attention.nn.fixed_grid.mhsa_fixed_grid] gather
each output row's slots along longitude, transport the keys by the slot's
phase, take the softmax over the slots and apply the slot matrices under the
attention weights. They agree with the graph path on the same discretization
to summation order, gradients included, and are exactly equivariant to the
grid's own rotations (a longitude shift). They are the reference a stencil
kernel on this layout has to reproduce, not a fast path; the
[stencil path](#stencil-path) below is that kernel in PyTorch.

::: gm_attention.nn.fixed_grid

## Stencil path

The same layers on the same layout with every output row evaluated at once.
A [`StencilPlan`][gm_attention.nn.stencil_plan.StencilPlan]
([`build_stencil_plan`][gm_attention.nn.stencil_plan.build_stencil_plan])
groups the rows of a stencil into a few buckets of similar slot count (the
count is skewed on a Gauss-Legendre grid: a cap of fixed radius holds a
handful of neighbours at the equator and whole latitude circles near the
poles), pads every row of a bucket to the bucket's width with a *phantom
slot* whose table entries are neutral (a zero matrix, a `-inf` softmax bias),
and tabulates the flat source node of every `(row, target longitude,
position)`. The partition minimizes the padded slot count over the degree-
sorted rows (a dynamic program; eight buckets leave a few percent of padding
where one bucket would pad two thirds), and every shape a layer sees is
fixed once the plan is built. Each layer then has two stages:

- a *tables* stage that evaluates what depends on the parameters but not on
  the field, once per slot:
  [`attention_tables`][gm_attention.nn.stencil_attention.attention_tables]
  (the value kernel's matrices, the window and quadrature bias, the cosine
  and sine of each attention frequency's transport angle) and
  [`convolution_tables`][gm_attention.nn.stencil_convolution.convolution_tables]
  (the kernel's matrices times window times quadrature weight, the
  per-copy tables of a depthwise kernel through
  [`depthwise_kernel_matrices`][gm_attention.nn.stencil_convolution.depthwise_kernel_matrices],
  the per-row window mass of a normalized layer). The kernel's matrices come
  from [`steerable_slot_matrices`][gm_attention.nn.stencil_kernel.steerable_slot_matrices]:
  the values of the reference's `steerable_kernel_matrices` (to rounding;
  the tests compare the two at float64 precision), assembled not block by
  block but by phasing every complex column of the radial head's output in
  one complex multiply and gathering the one or two signed terms of every
  matrix entry with two `torch.gather` calls, from a plan built once per
  type pair; it also writes the transposed layout, the phantom row and a
  convolution's per-slot weight directly. This is the only complex
  arithmetic, on `n_slots` rows; under `torch.no_grad()` with fixed
  parameters the tables can be reused across forwards.
- a dense stage in real arithmetic with static shapes,
  [`attend`][gm_attention.nn.stencil_attention.attend] and
  [`aggregate`][gm_attention.nn.stencil_convolution.aggregate]: per bucket
  one `index_select` gathers every row's whole neighbourhood, the scores are
  broadcast products of the gathered keys against the queries (the transport
  `<q, rho(g_s) k>` is `cos(f gamma_s) <q, k> + sin(f gamma_s) <q_perp, k>`,
  so the keys are never rotated), the softmax runs over the slot axis, and
  the aggregation is one matmul of the (attention-weighted) gathered sources
  `(rows, n_longitude, width * d_in)` against the stacked slot matrices
  `(rows, width * d_in, d_out)`: the contraction over slots and input
  channels is a single GEMM, and no per-edge message tensor exists. A
  depthwise kernel contracts per copy, with one real `2 x 2` block per slot
  and non-scalar copy. Both compile with `torch.compile(fullgraph=True)`.

[`stencil_attention`][gm_attention.nn.stencil_attention.stencil_attention],
[`stencil_mhsa`][gm_attention.nn.stencil_attention.stencil_mhsa] (every head
in one pass over stacked queries, keys and slot matrices) and
[`stencil_convolution`][gm_attention.nn.stencil_convolution.stencil_convolution]
(general or depthwise kernel, both windows, `self_interaction` and
`normalize`) agree with the graph path and the reference to summation order,
gradients included, and are equivariant to longitude shifts to the bit. The
layers' own `forward` reaches them: `layer(x, plan=plan)`, or the plan in
place of the edges, `layer(x, plan)`, which is what a block forwards to its
mixer, so `SO2TransformerBlock(x, plan)` runs its mixer on the stencil; the
chunked entry points stay on the graph path and refuse a plan. A model's
layers run at several cutoffs on one grid, so
[`StencilPlans`][gm_attention.nn.stencil_plan.StencilPlans] holds one plan
per cutoff, keyed as a `SphericalDiscretization` keys its radius subsets, and
a layer given the container resolves the plan at its own cutoff: a block with
an attention radius and a mix radius hands the container to both, as it hands
a discretization.
[`build_tensor_grid_geometry`][gm_attention.nn.stencil_plan.build_tensor_grid_geometry]
builds a Gauss-Legendre grid's discretization, windows prepared at every
cutoff, and its plans side by side, so `model(x, discretization)` and
`model(x, plans)` evaluate the same function; the shallow-water
`GmAttentionSingleLevel` takes either, and the segmentation hierarchy
(`build_segformer_hierarchy(..., stencil_plans=True)`) carries each
Gauss-Legendre stage level's plans in `TensorGridLevel.plans`, on which the
GM SegFormer runs that stage's blocks and readout while the merges and
interpolations stay on their bipartite edges (`tests/experiments`).
`python -m experiments.shallow_water_paper.profile_paths` and
`python -m experiments.stanford_2d3ds.profile_paths` time the models through the
direct, factored, fused and stencil paths
([Profiling the paths](../development/testing.md#profiling-the-paths)). The
per-edge arithmetic of the steerable value kernel is unchanged, about thirty
times that of torch-harmonics' neighbourhood S2 transformer; what the path
removes is the per-edge geometry, radial MLP, gather and scatter of the graph
path and the per-row launches of the reference. CPU times on an Apple M5 Pro
(six threads, float32, the released field type `16 (rho_0 + rho_1 + rho_2)`,
two heads, the released cutoffs `0.2757` for the attention and `0.1396` for
the convolutions, best of a few runs):

| layer, grid | graph path | per-row reference | stencil path | of which tables | dense stage, eager and `torch.compile` |
|---|---|---|---|---|---|
| MHSA, 32x64 | 407 ms | 67 ms | 25 ms | 9 ms | 16 ms, 10 ms |
| MHSA, 64x128 | 6271 ms (chunked, 1024 targets) | 476 ms | 214 ms | 64 ms | 145 ms, 85 ms |
| convolution, 32x64 | 99 ms | | 5.4 ms | 3.6 ms | 1.6 ms, 3.0 ms |
| convolution, 64x128 | 1825 ms | | 33 ms | 19 ms | 14 ms, 16 ms |
| depthwise, normalized, 32x64 | 5.8 ms | | 5.2 ms | 0.8 ms | 4.4 ms, 3.0 ms |
| depthwise, normalized, 64x128 | 53 ms | | 18 ms | 4 ms | 14 ms, 14 ms |

Forward and backward together, graph path / reference / stencil path: MHSA
765 / 189 / 81 ms at 32x64 and 20346 / 1411 / 661 ms at 64x128;
convolution 223 / 14 ms and 3800 / 107 ms; depthwise 12 / 13 ms and
114 / 43 ms. The unchunked graph path at 64x128 did not complete on 48 GB
(its per-edge coefficient tensors), so the attention's graph path is timed as
the released configurations train it, `forward_chunked` with 1024 targets per
chunk.

At 64x128 the attention's dense stage runs at the GEMM roofline of the value
contraction, and the tables (the radial MLP and the gather assembly, two
heads) are a third of the eager forward.

::: gm_attention.nn.stencil_plan

::: gm_attention.nn.stencil_kernel

::: gm_attention.nn.stencil_attention

::: gm_attention.nn.stencil_convolution

## Nonlinearities

[`SO2ScalarGatedNonlinearity`][gm_attention.nn.nonlinearities.SO2ScalarGatedNonlinearity] is the one
nonlinearity: a pointwise self map `field_type -> field_type`. Scalar (frequency-`0`) channels pass through
`SiLU`. Every nonzero frequency gets one gate per multiplicity copy, a learned affine function of the raw
scalar channels followed by an activation, multiplying both real coordinates of the copy; a gauge-invariant
scalar commutes with `rho_n`, so the map is equivariant. The field type must contain frequency `0`. The
activation is `gate="silu"` or `gate="double_sigmoid"` (`2 * sigmoid`, strictly positive and bounded in
`(0, 2)`), the form written in the paper, Appendix B.2. The argument `eps` is accepted for signature
compatibility and unused.

::: gm_attention.nn.nonlinearities

## Normalization

[`SO2LayerNorm`][gm_attention.nn.normalization.SO2LayerNorm] is a merged equivariant layer normalization
(after Equiformer; the paper, Appendix B.2): one scalar denominator shared by every frequency, pooled with
equal weight per frequency from the mean-square magnitudes; only frequency `0` is centered, and the learned
bias exists only there. [`SO2Dropout`][gm_attention.nn.normalization.SO2Dropout] is irrep-wise dropout, with
one Bernoulli mask per multiplicity copy scaling both real coordinates together; it is the identity in eval
mode or at `p = 0`. Both are meant to sit inside a pre-norm residual block.

::: gm_attention.nn.normalization

## Stochastic depth

[`SO2DropPath`][gm_attention.nn.stochastic_depth.SO2DropPath] drops a residual branch's whole output with
probability `p` in training and rescales survivors by `1 / (1 - p)`. The output is multiplied by one scalar,
which commutes with every `rho_n`. The draw is made once per sample, not per node: a forward call carries one
sample unless it runs inside the context manager `copies(count)`, which declares the fields a sample-major
disjoint union of `count` graphs along the leading batch axis; each sample's block of nodes then receives its
own draw. `SO2TransformerBlock` drops with `SO2Dropout` instead; the segmentation model in
`experiments/stanford_2d3ds` assembles its own blocks from `SO2MHSA`, `SO2LayerNorm`, a depthwise
`SO2Convolution` and `SO2DropPath`.

::: gm_attention.nn.stochastic_depth

## Blocks

[`SO2TransformerBlock`][gm_attention.nn.blocks.SO2TransformerBlock]: a pre-norm transformer block assembled
entirely from the layers above,

```
x'  = x  + Drop(mixer(SO2LayerNorm(x), edges))
x'' = x' + Drop(SO2Linear(nonlinearity(SO2Linear(SO2LayerNorm(x')))))
```

The mixer is `SO2MHSA` by default, or a type-preserving `SO2Convolution` over the same neighborhood and
window, without feature-dependent weights, with `mixer="convolution"` (`num_heads` is then ignored). The
feed-forward branch widens `field_type` to `hidden_field_type`
(`ffn_multiplier` times `field_type`, or a type stated exactly), applies the nonlinearity `nonlinearity`
names and narrows back; `"scalar_gate"` and `"scalar_gate_double_sigmoid"` (the default) are the two
activations of `SO2ScalarGatedNonlinearity`, and `build_nonlinearity` is the single reader of that name
table. Both `Drop`s are `SO2Dropout`. Nothing new is proven equivariant here; the block is a composition of
already-equivariant pieces. The paper describes the block in Section 4 and its components in Appendix B.2.

The remaining blocks move a field between grids through bipartite edge sets built once with the
discretizations. `IcoEncode` is the bipartite form of the convolution's sum: fine-grid sources, coarse-grid
targets, the steerable kernel's per-edge term under window times quadrature weight; the coarse nodes are the
fine grid's first `n_coarse` nodes, as `build_icosphere_refinement` produces them, and `cutoff` must equal
the radius the edges from `build_icosphere_downsample_edges` were built with, which `forward` cannot check.
`IcoLowPassRestriction` is the fixed, unlearned counterpart: a normalized average of transported neighbors,
one invariant denominator per target, type-preserving and exact on scalar constants. `IcoDecode` goes the
other way in two steps: inherited fine nodes copy their coarse feature, each new fine node averages its two
parents' features transported into its gauge (edges from `build_icosphere_upsample_edges`), and a
fine-to-fine `SO2Convolution` then refines the result and performs the type change. `EquiEncode` is the
cross-grid counterpart of `IcoEncode` for two grids that share no indexing, with edges from
`build_grid_hierarchy`; `mode="learned_integral"` is the only accepted value.

::: gm_attention.nn.blocks

## Routing

Every aggregating layer computes one function and has several ways to evaluate it. A call is a choice along
a few independent axes: the geometry (`graph`, an edge list, or `stencil`, a plan over a tensor grid), the
head strategy of an attention (`single`, `sequential` or `stacked`), the softmax (`eager` or `fused`), the
value aggregation (`direct`, `factored`, `fused-factored`, and the stencil path's own), and whether the
forward is whole or chunked. The geometry is the caller's choice and the head strategy the layer's; the rest
follows from the [switches](#fast-path-switches) and from whether a fused kernel's bounds admit the layer on
this device and dtype.

`gm_attention.nn.routing` makes that choice in one place. A layer consults it once at the top of `forward`
and runs the implementations the route names, which do not choose again. The same route is public:

```python
>>> print(layer.route(x, edges))
geometry=graph, heads=stacked, softmax=eager, values=factored, whole
  not GM_FUSED_ATTENTION: the switch is off.
  not GM_FUSED_FACTORED: mode '1' runs the CUDA kernels and the field is on cpu.
```

`SO2Attention`, `SO2MHSA`, `SO2Convolution` and `IcoEncode` have `route`; pass `plan=` for the stencil path
and `chunk_size=` for a `forward_chunked` call. A route records, for every fast path it passes over, the
reason: the switch, the device, the dtype, or the bound of the kernel the layer exceeds. Each fused module
exposes the same reasons as `declined(...) -> str | None`, with `enabled(...)` its negation. On a chunked
forward the implementations are resolved for each chunk on that chunk's own edges, since a chunk's
neighbourhoods can fit a kernel's bounds where the whole edge set's largest does not; the route of the call
describes the whole edge set. `tests/nn/test_routing.py` checks every route against the implementations that
ran.

::: gm_attention.nn.routing

## Fast-path switches

Apart from the `VERBOSE` variables, each switch below is read once, when the module that defines it is first
imported, so it must be set before the first forward call. The two fused modes take `0` (off, the default),
`1` (on for CUDA tensors) or `cpu` (on everywhere, through the extension's CPU driver). A fast path
computes the same function as the PyTorch path up to summation order; a layer whose shapes, dtype or device
fall outside a fused kernel's bounds runs the PyTorch path instead.

| Variable | Module | Effect |
| --- | --- | --- |
| `GM_FACTORED_KERNEL` | `kernels` | any value other than `0` evaluates the layers' steerable kernels in the factored order |
| `GM_FUSED_FACTORED` | `fused_factored` | the factored kernel and its weighted segment sum as one op; acts inside the factored path, so it is reached under `GM_FACTORED_KERNEL` |
| `GM_FUSED_ATTENTION` | `fused_attention` | the scores and softmax, and the depthwise convolution, as fused ops |
| `GM_FUSED_STENCIL` | `fused_stencil` | the stencil path's attention, general convolution and depthwise mix as fused ops over each row's slots: `1` (CUDA tensors) or `cpu` (everywhere, through the extension's CPU driver); the ops build the slot table inside the autograd Function when it fits `GM_FUSED_STENCIL_TABLE_MB` and generate the matrices in the kernel above it |
| `GM_FUSED_STENCIL_WORKSPACE_MB` | `fused_stencil` | the cap, in MiB (default 512), on the CUDA backward's coefficient-gradient workspace; the target pass runs in row groups that fit it |
| `GM_FUSED_STENCIL_LOGITS_MB` | `fused_stencil` | the cap, in MiB (default 256), on the scores the CUDA forward keeps for the backward; above it the backward recomputes them from the queries and keys |
| `GM_FUSED_STENCIL_TABLE_MB` | `fused_stencil` | the cap, in MiB (default 1024), on the slot table the ops build inside the autograd Function plus its gradient; above it the kernels generate the matrices on the fly |
| `GM_FUSED_STENCIL_MIN_BLOCKS` | `fused_stencil` | the blocks-per-SM target the CUDA kernels are compiled for (default 2; read when the extension is built, it caps the registers per thread) |
| `GM_FUSED_FACTORED_VERBOSE`, `GM_FUSED_ATTENTION_VERBOSE`, `GM_FUSED_STENCIL_VERBOSE` | the same | `1` shows the compiler output when the extension is built |
| `GM_SPLIT_K_BACKWARD` | `radial` | `0` replaces the blocked weight gradient of the radial MLP and its heads by autograd's |
| `GM_APPLY_BACKWARD` | `kernels` | `0` replaces the block contraction's backward by autograd's |
| `GM_CHUNK_REMATERIALIZE` | `attention` | `0` makes `SO2Attention.forward_chunked` keep each chunk's saved tensors instead of recomputing them in the backward |

The fused modules are C++/CUDA extensions under `src/gm_attention/nn/fused/`, compiled on first use with
`torch.utils.cpp_extension.load`, which needs `ninja` and a C++ compiler, and `nvcc` for CUDA. Their
correctness is checked in `tests/nn` against the PyTorch path. The paper, Section 6, describes the
factorizations and kernels at the level of the method.

## Fused factored kernel

`GM_FUSED_FACTORED` fuses the factored evaluation of
[the steerable kernel](#steerable-kernels). The edges are grouped by source; one thread block stages the
source's node-side mixes in shared memory, and each of its edges forms every block's combination of the
mixes with the trunk's features in registers, under its own phases and radial powers, writing only its
output row. `Factored` is the autograd function; its backward is the same grouping with the roles swapped,
and its gradients reach the trunk features and the node-side mixes, from which autograd handles the trunk,
the heads' weights and the input field. The phases and the radius ratio are the geometry's and get no
gradient. `FactoredAggregate` also performs what every layer does with the messages, the weighted sum per
target, as one op with a backward that reads each target's gradient through the target index, so no weighted
per-edge tensor exists in either direction. Both functions are once-differentiable. `enabled` declines when
the trunk width plus one exceeds `MAX_K` = 20, when the output dimension, the widest block or the packed-mix
width exceeds `MAX_OUT` = 128, `MAX_BM` = 32 or `MAX_C` = 320, when the dtype is not `float32` or `float64`, or
when there are no edges.

::: gm_attention.nn.fused_factored

## Fused attention and depthwise convolution

`GM_FUSED_ATTENTION` provides two ops, each with one thread block per target node. `Softmax` stages the node's
query, scores its edges into shared memory under the window and quadrature bias, normalizes there and returns
the attention weights; its backward forms the softmax adjoint and the score's gradients with respect to the
queries and keys. It serves `SO2Attention` (one head) and `SO2MHSA(batched=True)`; the value messages still
come from the value kernels as before. `Depthwise` is the aggregation of `SO2Convolution(depthwise=True)`:
transport, coefficient products, weighting and the segment sum in one op, the radial MLP that produces the
coefficients staying in PyTorch. The ops differentiate with respect to the flat node fields and the
coefficients only, and are once-differentiable. The source-side gradients accumulate with atomic adds on
CUDA, so their summation order is not fixed from run to run. The per-edge constants (phase tables, `r/cutoff`,
aggregation weights, softmax bias) are built once per edge set and served to chunks registered with
`register_chunk` as views of the parent's tables. `softmax_enabled` and `softmax_head_enabled` decline when
the head count (for `SO2MHSA`), the number of frequencies or the flat width exceed `MAX_H` = 8, `MAX_F` = 8
or `MAX_D` = 512, when the largest neighborhood (times the head count) exceeds `MAX_SLOTS` = 8192, or when
the backward's shared memory exceeds the device's limit; `enabled_depthwise` applies the same bounds without the
neighborhood one.

::: gm_attention.nn.fused_attention

## Fused stencil aggregation

`GM_FUSED_STENCIL` replaces the dense stage of the stencil path (`attend` in `stencil_attention`, the general
kernel's `aggregate` in `stencil_convolution`) by kernels that loop over chunks of each output row's slots: an
aggregation kernel (a block owns a chunk of one row's slots and a few tiles of longitudes with their query rows
resident, forms each slot's scores with the lanes of a longitude group spread over the channels, keeps an online
softmax per longitude, and streams the slot matrices and the shifted source tiles through shared memory into
register accumulators) and a backward split as flash attention 2 splits it, one kernel over target rows for the
queries' and the matrices' gradients, one over source rows through the stencil's reverse slot lists for the keys'
and the source's. Every block writes a partial (with its running max and sum in the forward) that is merged in a
fixed order, so no gradient is accumulated with an atomic add and the results are reproducible to the
bit; the chunks keep the polar rows, which hold several times the slots of the others, from setting the kernels'
span, and a launch halves the chunk until its grid holds two blocks per SM, so the segmentation model's small
grids fill the device too. The source kernel owns one head per block and forms each edge's gradient through the
matrix once, `u = g M^T`, taking the probability's gradient as `<x, u>` and the source's as `p u`; the target
kernel's matrix-gradient tile is fitted to the input width. No per-edge tensor exists in
either direction; the eager path's gathered copies and its batched GEMM operand are gone. The slot matrices come
from the value kernel's radial trunk output at the slots, its readout weights and the slots' block factors through
the two-gather assembly of `steerable_slot_matrices` (whose table is reproduced to rounding). By default the ops
build that table `(n_heads, n_slots + 1, d_in, d_out)` inside the autograd Function with no graph (one GEMM for the
coefficients and, on CUDA, one small kernel per slot for the assembly; tensor ops on the CPU), recompute it in the
backward, and take the table's gradient back through the transposed assembly (a gather through the plan, no
atomics; again one kernel per slot on CUDA), the conjugate factors and two GEMMs; the main kernels then read
matrices from it. When
the table and its gradient exceed `GM_FUSED_STENCIL_TABLE_MB` (default 1024 MiB, so at resolutions well above
64x128) the kernels generate each slot's matrix on the fly from the same inputs and push its gradient through the
transposed assembly in the kernel into a coefficient-gradient workspace capped by `GM_FUSED_STENCIL_WORKSPACE_MB`. The
forward keeps its scores for the backward when they fit `GM_FUSED_STENCIL_LOGITS_MB`, so the backward's weights
are one exponential per node and slot and one warp forms them while the other three stage the tiles; above the
cap the backward recomputes the scores from the queries and keys. The
window bias, the transport phases and the block factors are the geometry's and get no gradient. `enabled`
declines dtypes other than float32/64, attention types wider than `MAX_D_ATTN` = 64 or with more than
`MAX_F` = 8 frequencies, generated value kernels whose radial trunk exceeds `MAX_TRUNK` = 32, and on CUDA value
kernels whose widths exceed the micro-tiles (`d_in`, `d_out` <= 128), whose gradient tile exceeds the target
kernel's registers (`ceil(d_in / 8) * ceil(d_out / 16)` <= 32) or whose shared memory exceeds the device's limit.
The depthwise convolution (the segmentation model's mix) has its own kernels: its real scalar per slot and scalar
copy and real `2 x 2` per slot and pair copy become a per-channel table `(n_slots + 1, d, 2)`, built by a kernel from
the radial heads' outputs and the cached per-frequency geometry with an adjoint kernel for the heads' gradients, and an
edge costs `2 d` multiply-adds, so the
kernels follow torch-harmonics' neighborhood attention: one warp per node with lanes over the channels, no shared
memory, the source gradient over the reverse slot lists and the table gradient one block per slot, all
deterministic; `enabled_depthwise` declines only the common reasons and widths above `MAX_DEPTHWISE` = 128.
A declined layer runs the eager path without a word: `declined` names the reason.
Around the op the stencil entry points keep their Python glue small, for the fused branch alone: the layer's
phases and a convolution's window weights are geometry and are cached per plan; the heads' query and key
intertwiners run as one real GEMM against a block-diagonal matrix assembled from every head's weights (a complex
`(b, a)` block as its real `2 x 2` form), as does the multi-head output intertwiner on the heads' concatenated
output, so the projections' launches no longer scale with heads and frequencies, and their backward forms the
parameter gradient through a reads table (each parameter sits in at most two entries of the assembled matrix)
rather than autograd's sort-based scatter; and the value kernels' radial trunks run once over the heads' stacked
weights.

::: gm_attention.nn.fused_stencil
