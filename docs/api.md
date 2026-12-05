# API

Everything below is imported from the top-level package, e.g.
`from natto import get_extraction_operators`.

## Operators

Every operator builder returns exact operators: sums of products of Kronecker deltas
and Levi-Civita symbols with rational coefficients, which print in that notation. An
operator of the orthonormal basis may also carry an overall factor $\sqrt{s}$, with
the integer $s$ its `radicand`.
`get_gram_matrices` returns exact rational matrices instead. The reduction builders
key their operators by `(ell, p)`, the weight and the channel of that weight.

| function | returns | see |
|---|---|---|
| `get_extraction_operators(n, ell=None, symmetry=None, basis="dual")` | the operators taking a rank-`n` tensor to its ICTs | [](extraction_and_embedding.md) |
| `get_embedding_operators(n, ell=None, symmetry=None, basis="dual")` | the operators taking each ICT back to its part of the tensor | [](extraction_and_embedding.md) |
| `get_reduction(n, ell=None, symmetry=None, basis="dual")` | both, as `{(ell, p): {"embedding": ..., "extraction": ...}}` | [](reduction.md) |
| `get_composed_operators(n, ell=None, symmetry=None)` | the two composed, a rank-`2n` operator per channel | [composed operator](#eq-composed-collapse) |
| `get_gram_matrices(n, ell=None, symmetry=None)` | the exact Gram matrix of each weight, keyed by `ell` | [Gram matrix](#eq-objects) |
| `get_natural_projector(ell)` | the natural projector of weight `ell` | [natural projector](#eq-projector-matchings) |
| `get_coupling_operator(l1, l2, l3, normalize="legendre")` | the coupling operator of a weight triple | [](coupling.md) |
| `get_harmonic_operator(n, normalize="legendre")` | the harmonic operator of rank `n` | [](harmonics.md) |

The arguments shared by the reduction builders:

- `n`: the rank of the Cartesian tensor.
- `ell`: the one weight to build, or `None` for every weight.
- `symmetry`: the intrinsic symmetry, as index equalities such as `"ijkl=jikl=klij"`,
  or `None`.
- `basis`: `"dual"` for the mappings and their exact duals, or `"orthonormal"` for the
  self-dual basis.

## Compact coordinates

These are in the submodule, e.g. `from natto.compact import get_compact_coupling`;
see [](compact.md). Each returns a `CompactArray`, exact rational entries with an
optional radicand, whose `numpy()` gives a float array.

| function | returns |
|---|---|
| `get_retained_components(ell)` | the axis counts `(a, b, c)` of the `2 ell + 1` stored components, in order |
| `get_lift(ell)` | `U`, shape `(3,) * ell + (2 ell + 1,)`: compact to full ICT |
| `get_lift_rows(ell)` | the distinct rows of `U`, one per monomial in `get_monomials` order, built without the `3^ell` rows |
| `get_selection(ell)` | `S`, shape `(2 ell + 1,) + (3,) * ell`: full ICT to compact |
| `get_metric(ell)` | `G = U^T U`, the Frobenius product in compact coordinates |
| `get_compact_coupling(l1, l2, l3, normalize="legendre")` | `S K (U x U)`, shape `(2 l3 + 1, 2 l1 + 1, 2 l2 + 1)` |
| `get_compact_harmonic(ell, normalize="legendre")` | the harmonic as a matrix over `get_monomials(ell)` |
| `get_compact_generators(ell)` | `J(e_x), J(e_y), J(e_z)`, the rotation generators |
| `get_compact_rotation(R, ell)` | `D(R) = S R^(x)ell U`, numerically, batched |
| `get_compact_extraction(n, symmetry=None, basis="dual")` | `S A` per `(ell, p)`: physical tensor to compact ICT |
| `get_compact_embedding(n, symmetry=None, basis="dual")` | `B U` per `(ell, p)`: compact ICT to physical tensor |

## Tensor-product expressions

These are in the submodule `natto.expression`. They write a tensor product of
compact features with a coefficient per path, `z[l3] = sum_p w_p K_p(x[l1], y[l2])`,
as its exact nonzero terms `c x[a] y[b]`, with `x` and `y` flattened in weight order.

| function | returns |
|---|---|
| `get_tp_expression(paths, normalize="legendre", L1=None, L2=None)` | a `TPExpression`: per path, its `Term(output, a, b, coefficient)`s, with exact rational coefficients times the path's `sqrt(radicand)`; `L1`, `L2` set the input layout (default: the largest weights the paths read, `path_L1`, `path_L2`) |
| `share(expression)` | a `Sharing`: the distinct products `(a, b)` and the terms that use each |
| `symmetrize(expression)` | the expression of a self-product (`x = y`), with `x[a] x[b]` and `x[b] x[a]` merged and cancelled terms dropped |
| `align_x(expression, normalize="legendre")` | per path, the exact `CompactArray` `M_p` of shape `(2 l3 + 1, (L1 + 1)^2)`: the path with `y` fixed to the harmonics of the unit vector `x`, so that `K_p(x, h(n)) = D(Q)^-1 M_p D(Q) x` for any rotation with `Q n = x` |

`TPExpression.counts()` gives the number of nonzero terms and of distinct products
`x[a] y[b]`. The coefficients `w_p` are symbolic: how they are learned, batched or
evaluated is up to the caller.

## Batched operations (`natto.ops`)

The submodule `natto.ops` evaluates compact features in PyTorch, batched and with
gradients. Before using this submodule, install the
[PyTorch build for your platform](https://pytorch.org/get-started/locally/).
Features have shape `(..., S, F, (L + 1)^2)`: S sectors (1, or 2 with a
Z2 grading where sector 1 is odd), F channels, and the compact layout.

| name | what it is |
|---|---|
| `Harmonics(L)` | module: unit vectors `(..., 3)` to compact harmonics `(..., (L + 1)^2)` |
| `CompactRotation(L)` | module: rotations `(..., 3, 3)` to `D_l(Q)`, `l = 0, ..., L`, by one recurrence |
| `edge_frame(n)` | a smooth rotation `Q` with `Q n = x` for each unit vector `n`, on two charts |
| `EdgeTP(paths, L1, L2, L3, strategy="dense", parity=False, backend="torch", chunk=2**24)` | module: `forward(x, y, W)`, x `(..., S, F, W1)`, y `(..., W2)` without channels, path weights `W (..., S or 1, P, F)`; with `parity`, path p routes sector e to e XOR (l2 mod 2) |
| `AtomTP(paths, L1, L2, L3, strategy="dense", Nz=1, backend="torch", chunk=2**24)` | module: `forward(x, y, W, index=None)`, x and y `(..., Nz, F, W)`, `W (P, F)` or `(2, 2, P, F)`, or a table of them that `index` selects per row |
| `EDGE_STRATEGIES`, `ATOM_STRATEGIES` | the evaluation strategies by name: `dense`, `shared`, `harmonic_first`, `so2_reference`, `fused`, `fused_harmonic`, `so2`; `dense`, `shared`, `folded`, `self`, `self_folded`, `fused` |
| `GENERAL_STRATEGY` | for each atom strategy, the one to use when y is not x |
| `MessageTP(paths, L1, L2, L3, strategy="dense", parity=False, backend="torch", chunk=2**24)` | module: `forward(x, y, W, sender, receiver, num_receivers)`, the edge TP of the sender features `x[sender]` summed onto receivers; `strategy` is an edge strategy: `fused` and `fused_harmonic` form neither gathered features nor messages; `so2` gathers/scatters within its rotations and retains per-edge intermediate features; the others gather, apply `EdgeTP` and scatter |
| `natto.ops.fused.Contraction(table, num_events, slots, backend)` | the four-way contraction behind the `fused` strategies; `slots` declares per slot a `Slot(rows, num_rows, channel)`, with rows `Rows.IDENTITY`, `Rows.SINGLE` or an index tensor, and `backend` a `TorchBackend`, `TritonBackend` or `TileLangBackend`: every derivative of it is again one, so derivatives of any order use one operation, on PyTorch or one GPU kernel |
| `MESSAGE_STRATEGIES` | the edge strategies |
| backend, chunk | where `fused` runs, chosen when the operator is built (`natto.ops.fused.select_backend`): `torch` (default), `triton` or `tilelang`. GPU backends raise at construction without their optional compiler package and at call time on non-CUDA inputs. TileLang accepts float32 and float64; the recorded GPU acceptance below covers float32. `chunk` is the target number of (row, channel, term) products per PyTorch step, with one row as the minimum unit (so exceeded when channels × terms > chunk, and not a peak-memory bound); other strategies ignore both |
| `ExactBuffers` | base module whose coefficient buffers are regenerated from float64 on every cast |

All strategies give the same outputs and derivatives; they differ in arithmetic
and memory, so the best one depends on the hardware. The weights are inputs: how
they are produced is up to the caller.

## Applying operators

| function | returns | see |
|---|---|---|
| `evaluate(operator)` | `(array, rule)`: the operator as an array, with the einsum rule that applies it | [arrays and einsum rules](#arrays-and-rules) |
| `act(operator, *arrays)` | the operator applied to one array per input group | [arrays and einsum rules](#arrays-and-rules) |

The array has its output indices first, and the rule contracts one array into each
input group of the operator, with a leading ellipsis on every operand for batches:
`act(operator, *arrays)` is `numpy.einsum(rule, array, *arrays)`. The inputs are the
tensor of an extraction operator and of the natural projector, the ICT of an embedding
operator, `X` and `Y` of a coupling operator, and each copy of the unit vector of a
harmonic operator.


### Explicit GPU schedules and saved tuning profiles

Ordinary execution keeps the current fixed defaults and never searches for a
schedule. Execution settings are separate from model parameters and checkpoints.
Wrap **both forward and backward** when applying settings:

```python
from natto.ops import TritonSchedule, gpu_execution

with gpu_execution(triton=TritonSchedule(block_f=64, num_warps=2)):
    output = operator(...)
    loss = output.square().mean()
    loss.backward()

with gpu_execution(profile="gpu-profile.json") as profile:
    output = operator(...)
    # Include positional and parameter derivatives inside the same context.
print(profile.hits, profile.misses)
```

Execution choices are independent schedule fields on both backends:

- `contraction`: `default`, `direct`, `harmonic_first`, or `generated`.
- `message_reduction`: `atomic` (default), `receiver_grouped`, or `receiver_segmented`.
- `weight_reduction`: `atomic` (default) or `two_stage`.

Receiver-owned grouping requires `contraction="direct"`. Eight-edge segmentation
requires `contraction="generated"`. Unsupported
combinations raise at schedule construction, including `default` with `receiver_grouped`.
Weight reduction can be combined with every arithmetic choice. Harmonic arithmetic
falls back to direct for ineligible slots and two-stage shared-weight outputs;
generated arithmetic is preserved for two-stage outputs. Both backends use the
same slot resolver. These fields select existing kernels, not new compositions.

This replaces `algorithm` and `shared_reduction`. Saved profiles use schema 2;
recalibrate older profiles rather than reusing schema-1 settings.

`TileLangSchedule` controls event/channel tiles, threads and shared-row tiles.
Both schedule classes validate a bounded set of supported settings; their
`contraction` is `default`, `direct` or `harmonic_first`. `default` preserves the operator
strategy. A manual backend schedule takes precedence over a profile. Harmonic
execution requires a channel-free harmonic input; atom and harmonic-output
contractions retain direct execution.

Both backends also accept `contraction="generated"` as an explicit experiment.
For each output component, the generator groups terms by a repeated pair of
input components and emits a factored expression, for example
`A[a] * B[b] * (k0 * C[c0] + k1 * C[c1])`. Each required input component is loaded
once in that expression. All three possible pairs are considered; the one with
the fewest groups is selected, with deterministic tie breaking. This reduces
scalar multiplications and removes the runtime term loop and component-index
loads. It is a local algebraic heuristic, not an optimal expression search.

The generated paths use the same event/channel schedules and row reductions as
direct execution. They cover all four derivative slots through the existing
autograd contraction identity. Learned and radial weights remain independent
inputs; only the coupling expression is specialized. Coefficients are loaded
from their preserved float64 sources at the execution dtype, never baked from a
rounded float32 buffer. There is no numerical threshold for dropping terms.

Generation and compilation are cached for a fixed coupling structure. Graph row
counts and strides remain runtime inputs; changes in geometry do not regenerate
the formulas. Generated source is kept inspectable for compiler diagnostics
while its owning callable is live, then removed from `linecache` after the last
owner is collected. Identical sources share ownership, and failed generation
releases its entry. For TileLang, the returned factory owns the source because
the compiler can retain parsed macro objects independently.

TileLang direct and generated arithmetic use one execution builder for grid
layout, fragments, reductions, synchronization and output writes. Arithmetic is
supplied through a compile-time macro; the generated module no longer duplicates
the execution body in a string template. Each generated factory has its own JIT
cache, scoped by the existing bounded factory cache.
Larger coupling tables can increase compilation time and register pressure, so
this option is excluded from automatic candidate enumeration and does not change
defaults. Measure warmed-up whole-model time and peak memory on the target device.
With `weight_reduction="two_stage"`, generated shared-weight outputs use the
same partial-buffer reduction as direct execution.

The RTX 5090 pilot (2026-11-16) compared identical NaCl models with 1,000 atoms,
128 channels and two layers. Each entry below is the median of three independent
trial medians (five warmup steps and 20 measured steps per trial). Timings include
model execution and dispatch, exclude neighbor construction and cold compilation,
and measure energy **and forces** for inference. Baselines use the existing direct
schedules, without changing their tile settings.

| Backend | L | Energy/forces, direct → generated (ms) | Training, direct → generated (ms) |
|---|---:|---:|---:|
| Triton | 2 | 13.78 → 14.17 | 46.29 → 45.27 |
| TileLang | 2 | 16.06 → 15.19 | 52.06 → 46.09 |
| Triton | 3 | 28.93 → 24.26 | 116.35 → 85.96 |
| TileLang | 3 | 40.26 → 33.66 | 153.36 → 119.20 |

Peak allocated GPU memory was unchanged in every completed pair: approximately
892/1,525 MiB for L=2 inference/training and 1,680/2,608 MiB for L=3 on both backends.
Both backends passed all-slot first/second derivatives and L=2 whole-model
energy, force, stress and force-loss parameter-gradient acceptance (two/three
layers). Worst whole-model normalized error against same-input float64 PyTorch
was 1.03e-6; tolerances were unchanged. Final GPU regression checks also cover
generated TileLang kernel reuse across graph sizes/strides and generated
two-stage shared-weight reductions. The extended TileLang L=3 run additionally
passed whole-model energy, force, stress and force-loss parameter-gradient
acceptance at two layers, with worst normalized error 7.94e-7 against the
same-input float64 PyTorch reference and unchanged tolerances.

Cold setup is a significant limitation. The initial Triton L=3 case completed
energy/force setup in about 186 seconds but exhausted its 240-second case budget
before training completed. One continuation using the compiler cache completed
all paired trials. TileLang L=3 exhausted the same budget on both initial
attempts. A subsequent run allowed 20 minutes for whole-model acceptance and
cold compilation, and 10 minutes per benchmark process; it passed correctness
and completed all three paired trials without changing the implementation.
The earlier failures were setup-budget limits, not numerical failures.
Compilation and warmup remain excluded from the table above. Keep generated
arithmetic opt-in; cold compilation still takes several minutes at L=3.

Reproduction and provenance are under
`/home/mjwen/playground/carnet_dev/261116-generated-arithmetic-r2/` (job 17512,
L=2 timings and whole-model acceptance), `261116-generated-acceptance/`
(job 17513, final source and 12 passing GPU regression cases),
`261116-generated-l3/` (job 17514, completed Triton L=3 pairs), and
`261116-generated-l3-tilelang/` (job 17541, bounded TileLang continuation).
The completed TileLang L=3 measurements and additional whole-model acceptance
are in `261116-tilelang-l3-long/` (job 17542), with `acceptance.json`,
`summary.jsonl`, and separate setup/warmup records in `setup.jsonl`.
Each directory contains `submit.py`, immutable source snapshots, hashes, logs
and JSONL results. The initial selection-only failure is retained separately
as job 17511; no GPU test ran in that attempt.

Select eight-edge segmentation with `TritonSchedule(contraction="generated",
message_reduction="receiver_segmented")` or the equivalent `TileLangSchedule`.
The option applies to indexed, channelled receiver outputs. The contraction sorts
receiver indices internally, reusing the ordering through higher derivatives.
Complete receivers within each eight-edge tile have a single writer. Receivers
that cross tile boundaries use atomic additions. Compare with generated atomic
accumulation including sorting and workspace costs.

Both backends additionally accept `contraction="direct", message_reduction="receiver_grouped"` in their schedule as
an explicit experiment. Indexed `g` outputs group events by receiver and accumulate locally
before writing; all other outputs use direct execution. Inputs keep their original
edge order. Sorting and offsets are prepared inside the contraction call and reused
within its autograd graph, including higher derivatives. They are not cached across
model calls or neighbor-list updates. This option does not change the default and
is not included in automatic candidate enumeration; compare whole-model runtime
and peak memory with `contraction="direct"`, including preparation costs.
TileLang processes `block_e` incoming events concurrently, reduces their
contributions inside the receiver-owned block, and uses the same prepared
permutation and offsets as Triton.

The first RTX 5090 pilot (2026-11-15, job 17504) passed irregular/empty-graph
first- and second-derivative checks and two-/three-layer whole-model acceptance.
For 1,000-atom NaCl, 128 channels and two layers, three paired process trials
(5 warmups, 20 timed steps each) gave these medians of trial medians, in ms:

| Maximum rank | Workload | Direct | Receiver grouped |
| --- | --- | ---: | ---: |
| 2 | Energy + forces | 13.72 | 13.67 |
| 2 | Training | 46.21 | 42.86 |
| 3 | Energy + forces | 28.85 | 26.92 |
| 3 | Training | 116.31 | 106.69 |

Peak allocated memory increased by less than 1 MiB. These measurements include
receiver metadata construction on every model call and exclude neighbor
construction, compilation and warmup. They establish a benefit for this pilot,
not a portable default. Reproducible source snapshots, submission scripts,
acceptance logs and raw JSONL are in
`/home/mjwen/playground/carnet_dev/261115-receiver-pilot/`.

The corresponding TileLang pilot (job 17506) passed eight operator checks across
both backends and two whole-model acceptance cases. Its initial receiver schedule
used four incoming events, 32 channels and 128 threads. On the same workload and
three-trial protocol, it was slower than direct TileLang:

| Maximum rank | Workload | Direct | Receiver grouped |
| --- | --- | ---: | ---: |
| 2 | Energy + forces | 15.91 | 17.84 |
| 2 | Training | 51.86 | 58.39 |
| 3 | Energy + forces | 40.22 | 46.97 |
| 3 | Training | 153.38 | 180.82 |

The additional peak allocation was approximately 0.50 MiB. TileLang receiver
execution remains an experiment, with no default change or speedup claim.
Its source snapshots, acceptance evidence and paired JSONL are under
`/home/mjwen/playground/carnet_dev/261115-tilelang-receiver-pilot/`.

A receiver-only schedule screen (jobs 17507/17508) kept other contractions at
ordinary direct settings. One event with 32 channels and 64 threads was slower
at both ranks. Three other variants did not finish compiling within the pilot
budget at L=2: `(block_e, block_f, threads)` of `(4, 32, 64)`, `(8, 32, 128)`
and `(4, 64, 128)`. They are unmeasured, not numerical failures, and were not
retried at L=3. See `screen-cases.jsonl`, `screen-result.jsonl` and compiler logs.
This supports retaining direct TileLang for the measured workloads; it does not
rule out a better receiver layout or compiler configuration.

Both schedule classes also accept `weight_reduction="two_stage"` as an opt-in
experiment for channelled shared weight outputs (`w`, a single `Rows.SINGLE`
row). With more than one event block, the selected backend writes independent
partial sums using direct or generated arithmetic. A PyTorch CUDA reduction sums
those partials into the weight gradient. First and second derivatives continue
to use the existing contraction identities. Other output slots retain their
selected arithmetics, and a single event block uses ordinary execution.

The temporary buffer contains `ceil(events / shared_events) * channels * paths`
values and is released after the contraction; it is not saved for backward.
Every partial component is written, so the scratch buffer needs no zero-fill.
Measure its allocation and reduction cost as part of training.
The default remains `weight_reduction="atomic"`; the two-stage option is not
included in automatic candidate enumeration. It can be combined independently
with receiver message reduction. When selected for an eligible shared weight output,
its partial contraction uses direct arithmetic even if harmonic reuse was requested.

The joint RTX 5090 pilot (2026-11-15, job 17510) passed 14 GPU checks, including
first/second derivatives and whole-model energy, force, stress and parameter-gradient
acceptance. The worst whole-model normalized error against the same-input float64
PyTorch reference was approximately `9.1e-7`, with unchanged tolerances.
For 1,000-atom NaCl, 128 channels and two layers, three paired process trials
(5 excluded warmups, 20 timed training steps each) gave these medians in ms:

| Backend | Maximum rank | Atomic | Two-stage |
| --- | --- | ---: | ---: |
| Triton | 2 | 46.06 | 46.19 |
| Triton | 3 | 116.20 | 116.35 |
| TileLang | 2 | 51.84 | 51.98 |
| TileLang | 3 | 153.12 | 153.02 |

There is no meaningful whole-model speedup in this pilot. The scratch buffer did
not raise the measured model peak allocation: approximately 1525 MiB at L=2 and
2609 MiB at L=3 for both modes and backends. Keep atomic reduction as the default.
These results do not isolate atomic cost from partial-buffer traffic and the
final reduction; the earlier shared-gradient timing share alone did not establish
that atomic accumulation was the bottleneck.

Source snapshots, submission script, acceptance logs and paired JSONL are under
`/home/mjwen/playground/carnet_dev/261115-shared-weight-reduction-r2/`.
`summary.jsonl` preserves individual trial medians and paired differences;
`acceptance-errors.json` preserves reference errors. The earlier job 17509 used
zero-filled scratch and is retained separately as an initial implementation run.

Tune explicitly using `python -m natto.ops.tune --backend triton --out gpu-profile.json`
(or `tilelang`), or wrap a representative workload in `tune_gpu("gpu-profile.json")`.
Include first and second derivatives to cover inference and force training.
The command calibrates a synthetic operator; calibrating an actual application
workload gives profiles for its exact couplings and layouts. No search occurs
when merely loading or applying a profile.

The search compares a small supported candidate set, including direct and
harmonic execution where eligible. Each encountered contraction, including those
used by derivatives, is checked on at most 137 sampled events against PyTorch
float64 using the same float32 values. Indexed/shared row semantics are retained.
The existing 5e-6 relative L2/peak bounds and zero-reference 1e-6 absolute bound
are unchanged. Sampling bounds calibration cost; it does not replace whole-model
acceptance on the actual application workload. GPU candidates use float32 only.
Fresh zeroed outputs prevent atomic accumulation from leaking between trials.
Compilation/validation and warmup are excluded from synchronized repeated timing.
Every candidate, including failures, is recorded in `<profile>.trials.jsonl`.
Profiles are saved atomically; interrupted runs retain only verified entries.
Existing tuning outputs are not silently overwritten.

Compatibility keys include GPU class/capability, compiler and Torch/CUDA versions,
source revision, dtype, coupling fingerprint, output slot, input layouts and
reduction modes. Event and row counts use ranges (1--1024, 1025--32768, larger),
not exact counts. Missing or incompatible entries use ordinary defaults, without
retuning or graph-size-specific compilation. Hit/miss counters make fallback
visible. Profiles may choose different schedules for different derivative slots.
Re-tune explicitly for new hardware/software; a measured winner is not universal.

### Harmonic-first fused contractions

The fused edge/message plan uses **direct contraction by default on both GPU
backends** (`strategy="fused"`). Opt into harmonic-first explicitly with
`strategy="fused_harmonic"` and either `backend="triton"` or `backend="tilelang"`.
CarNet exposes the same choice as `edge_strategy="fused_harmonic"`; leave
`atom_strategy="fused"`. The model's portable default remains dense PyTorch.
On the PyTorch backend both fused strategies use the direct reference evaluation.
This GPU option is distinct from the existing PyTorch `harmonic_first` strategy.

At setup, terms sharing `(path, output component, input component)` are grouped.
The kernel contracts those coefficients with the channel-free edge harmonic,
then reuses the result across its channel tile. Channel-dependent path weights
remain outside this intermediate. No graph-sized intermediate is stored;
separate channel tiles recompute it. The harmonic-slot derivative and atom TP
retain direct evaluation. Both low-level GPU implementations also accept
`TermTable(..., harmonic=True)`.

The modest measured TileLang benefit does not justify a hardware-independent
default change. Keep harmonic-first opt-in for both backends and include it in
future tuning. Harmonic-first GPU plans report no fixed multiplication count
because reuse depends on channel tiling. Numerical tolerances are unchanged.

The comparison is archived under
`/home/mjwen/playground/carnet_dev/261115-harmonic-first-paired/`: NaCl with 1000
atoms, L=2, 128 channels, two/three layers, three trials, model-only energy/force
inference and training after warmup. TileLang reduced median runtime by roughly
2--3%; Triton harmonic-first increased it by roughly 3--4%. Peak allocated memory
was effectively unchanged. Both candidates passed 22 GPU operator, derivative,
cache-reuse and model/integration checks. Broader hardware tuning remains open.

### TileLang backend

The schedule tiles events and channels, accumulating one output component in a
local fragment. Shared-row derivatives reduce events within a block, and
channel-free outputs reduce channels before global accumulation. Indexed rows
use atomics; summation order is not deterministic. Input strides and event/atom
row counts are runtime symbols, so transposed
weights are read directly and varying graph sizes reuse a kernel. Only model
dimensions, dtype and schedule choices specialize compilation. Reduced fragments
are staged through small shared buffers before explicitly owned atomic writes.
Benchmarking must include dispatch and coefficient/index preparation. No per-edge
gathered feature or message array is formed.

Float32 GPU acceptance passed on the RTX 5090 for both backends, including
operator values, first and second derivatives, and CarNet nonmagnetic model and
checkpoint/ASE integration (`261115-schedule-final`, acceptance job 17460).
Float64 PyTorch supplies the numerical reference; the fused GPU acceptance runs
use float32. Graph-size and stride tests verify kernel reuse without input packing.

For generated edge messages, `TileLangSchedule(contraction="generated",
receiver_output_group=9)` assigns up to nine consecutive output components
to each event/channel block. The default is one. A per-workload execution
profile can set this independently for each layer. On the RTX 5090 pilot
with 8,192 Si atoms, two layers and 128 channels, group sizes 1 and 9 for
the respective layers at maximum rank 2, and 16 for both at maximum rank 3,
reduced whole-model time by about 3.5–4.7%.

The fixed TileLang schedule uses four ordinary events by 32 channels with 128
threads; shared-row reductions retain 32 events. This schedule was selected from
measured candidates, not an exhaustive search. The archived screening and paired
model comparisons are under `/home/mjwen/playground/carnet_dev/261115-schedule-final/`.
Performance remains device- and workload-dependent. Use
`dev/ops/bench_tp.py --backend tilelang` with the fused strategy for operator
comparisons; CarNet provides model-only energy/force and training benchmarks.


### Cartesian aligned-edge contractions

The edge strategy `so2` selects the optimized aligned-edge implementation;
`so2_reference` selects the original PyTorch formulation. These replace the
strategy names `fused_frame` and `edge_frame`, respectively. The geometric
function `edge_frame(n)` retains its name. Atom strategies are independent:

```python
edge_strategy="so2"
atom_strategy="fused"
backend="triton"  # or "tilelang"
```


`strategy="so2"` uses the exact aligned maps from `align_x` with either
GPU backend, or the PyTorch contraction reference. Its second input must be the
Legendre-normalized compact harmonics of a unit edge direction. Stored features
remain Cartesian; there is no spherical-coordinate conversion.

The plan rotates inputs into a two-chart frame with `Q n = x`, combines weighted
aligned maps, and rotates the accumulated output back with `D(Q.T)`. Message
passing reads sender rows in the input rotation and scatters to receivers in the
output kernel. Only rotated input features are materialized per edge: the aligned
weighted product and output rotation share a kernel. Scalar input features use
the direct contraction because rotating them back simply reconstructs the
harmonics already supplied by the caller.

Dedicated float32 GPU kernels implement the input rotation and the combined
output operation. The contraction autograd supplies first and higher derivatives;
frame and representation-matrix construction use differentiable PyTorch
operations, with `D_1(Q) = Q` used directly. For derivatives of the output
operation, each kernel factors its contraction through the same aligned component
space. This retains the geometric chain rule and independent path weights.

Use `edge_strategy="so2"` and `atom_strategy="fused"` in CarNet. This is
an opt-in alternative, not the performance default. Both backends passed operator
first/second-derivative and whole-model energy/force/stress/force-loss-gradient
checks. The L=2 pilot remains slower than direct execution, including frame
construction and geometric derivatives. Compare complete model timing and peak
memory for the intended workload; fewer aligned coupling terms alone do not
establish a speedup.

The experimental frame kernels currently use fixed schedules. Manual GPU
settings, saved profiles and calibration do **not** support their rotation or
combined output stages: these stages raise `NotImplementedError` when reached
under a relevant execution policy, including one captured for backward. Use
`so2` without that policy, or choose `fused` for calibrated execution.
Scalar-only frame paths delegate to ordinary fused contractions and retain their
normal execution-policy support.


### Experimental Triton atomic ordering

TritonSchedule(atomic_order="relaxed") explicitly selects relaxed accumulation
for direct, generated and harmonic-first contractions. The default remains
atomic_order="acq_rel". Atomicity and GPU scope are unchanged.

These kernels accumulate into initialized output buffers without using atomic
results as synchronization signals. Consumers run after the contraction through
ordinary stream dependencies. Relaxed ordering does not remove the requirement
for correct stream synchronization. This experiment requires derivative and
whole-model validation; no automatic candidate search or default change is made.


### Experimental Triton shared-weight output partition

Set `TritonSchedule(contraction="generated", shared_output_partition="component")`
to assign each shared, channelled weight-output component to a separate program.
Explicit `contraction="direct"` is also supported. The default `"serial"` keeps
all output components in each event/channel program. Other output slots and
TileLang execution are unchanged. Harmonic-first arithmetic is not supported
with this option and is rejected explicitly.

The partition composes with `weight_reduction="atomic"` or `"two_stage"`.
The two-stage scratch shape is unchanged; each program owns one component of
its event-block partial row, including zero-valued unused components. Event and
channel tiles still use `shared_events` and `block_f`. Saved profiles preserve
this option; automatic calibration does not add it to the candidate search.
Evaluate complete training time and peak memory before selecting the option.


### Experimental TileLang edge-weight layout

Use `gpu_execution(tilelang=TileLangSchedule(weight_layout="channel_contiguous"))`
to store per-edge weight outputs with adjacent channels in memory. Their logical
shape remains `(events, channels, paths)`; allocation uses physical
`(events, paths, channels)` storage without a transpose copy. This applies to
direct, generated and harmonic-first arithmetic, including derivative contractions.
Shared weights and other output slots keep their ordinary layout. The default is
unchanged, and automatic calibration does not enumerate this experimental choice.
Measure the whole workload as later consumers can also be affected by the stride.
