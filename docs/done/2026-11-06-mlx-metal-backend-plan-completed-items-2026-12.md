# Completed items split from 2026-11-06-mlx-metal-backend-plan.md (2026-12-22)

Finished items moved word for word out of [../4-performance/gpu/2026-11-06-mlx-metal-backend-plan.md](../4-performance/gpu/2026-11-06-mlx-metal-backend-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## Revised approach (2026-11-06): port, don't invent

## First op ported: RMSNorm (2026-11-06)

`MlxOps.RmsNorm` (`src/OpenTail.Stingray.Mlx/MlxOps.cs`), ported from `MlxBasicOps.RmsNorm` +
`MlxNative.FastRmsNorm` (`TensorSharp.Backends.MLX/MlxBasicOps.cs` ~893-919,
`TensorSharp.Backends.MLX/MlxNative.cs` ~3915-3923 and ~6560-6582 for the stream handling). Added the
`mlx_get_default_stream`/`mlx_array_new_data`/`mlx_array_data_float32`/`mlx_fast_rms_norm` bindings to
`MlxInterop.cs`, all copied from the same real source, not invented.

Simplified relative to the source, named explicitly in the doc comment so a later port knows what was
dropped: no per-device stream caching (TensorSharp caches the stream handle to avoid a
device-new/free round trip per call; this port re-creates one every call), and no beta/bias, F16/BF16
or quantized input paths (TensorSharp's own `RmsNorm` falls off to a generic path for those; this port
covers only the fp32 weight-only case `CudaForwardPass`'s RMSNorm calls actually need).

**Tested the two things that are actually testable without a Mac**, via `MlxOpsTests` in `Tests.Cuda`:
argument-shape validation (pure logic, runs before any native call) and that calling the real op with
no `libmlxc` present fails predictably (`DllNotFoundException` at the first native call) rather than
crashing the process. Neither test says the *math* is correct — that genuinely cannot be checked here —
only that the port's failure mode on this machine is the honest, expected one.

Ported two more the same way (owner note: "don't need to worry about citing everything, the project
borrows BSD code already" — attribution still lives in `THIRD_PARTY_NOTICES.md`, one line per file, not
a citation in every doc comment): `Silu` (sigmoid + multiply) and `MatMul`. Both in `MlxOps.cs`, with
the `mlx_sigmoid`/`mlx_multiply`/`mlx_matmul` bindings added to `MlxInterop.cs`. Same two testable
things covered (`MlxOpsTests`): shape validation, and a real call failing predictably with no
`libmlxc` present.

Ported `AddMm` (biased linear, `mlx_addmm`) and `Softmax` (`mlx_softmax_axis`) the same way. Same two
testable things per op.

Ported `Attention` (`mlx_fast_scaled_dot_product_attention`), covering the plain self-attention case
only: `[numHeads, seqLen, headDim]` query/key/value, no mask array, no sinks, no forced-fused flag
(TensorSharp's gpt-oss/chunked-prefill paths, not ported). `causal` selects MLX's built-in `"causal"`
mask string vs. none — ported from TensorSharp's own convention (`string.Empty` for single-token
decode, `"causal"` for multi-token prefill). The mask-mode string marshaling is simplified relative to
TensorSharp's cached, process-lifetime `GetModePtr`: this port allocates and frees the native string
on every call rather than caching it, correctness-first over the perf TensorSharp optimized for.

With RMSNorm, Silu, MatMul, AddMm, Softmax and Attention now ported, every op a plain dense-llama
decode step needs exists except RoPE.

Ported `Rope` (`mlx_fast_rope_dynamic`, base-frequency form only — TensorSharp's `FastRopeDynamicWithFreqs`
sibling for YaRN/scaled-frequency variants is not ported). Needed `MlxOptionalFloat` (a `{float value;
bool has_value;}` tagged struct, copied from TensorSharp's own) and, to pass a bool-containing struct
by value through `LibraryImport`, `[assembly: DisableRuntimeMarshalling]` in `GlobalUsings.cs` — same
attribute TensorSharp's own `MlxNative.cs` carries, for the same reason.

**Every op a plain dense-llama decode step needs now exists**: RmsNorm, Silu, MatMul, AddMm, Softmax,
Attention, Rope. Seven ops, each a faithful TensorSharp port, each with a shape-validation test and a
real-call-fails-predictably test (`MlxOpsTests`, 61 tests total in `Tests.Cuda` as of this entry).

> from: ## First op ported: RMSNorm (2026-11-06)

## Forward-pass wiring started: MlxDenseLayer (2026-11-06)

`MlxDenseLayer.Forward` (`src/OpenTail.Stingray.Mlx/MlxDenseLayer.cs`) composes all seven ops into one
transformer block: RMSNorm -> QKV -> RoPE(Q,K) -> causal attention -> output projection -> residual
add -> RMSNorm -> SwiGLU FFN (`down(silu(gate(x)) * up(x))`) -> residual add. Added an eighth op,
`Multiply` (`mlx_multiply`), needed for the SwiGLU gate.

**Simplified relative to a real dense-llama layer, named explicitly in the doc comment:** single
attention head only (no multi-head split/concat -- `Wq`/`Wk`/`Wv` project straight to `HeadDim`); no
GQA; no bias terms; F32 weights only (no quantized-weight dequantization path); no KV cache (every
call recomputes attention over the whole sequence -- there is no incremental decode step yet).

**The one thing checkable end to end without a Mac**: that a structurally valid call reaches the
*first* real native call and fails there (`DllNotFoundException`), not some earlier bug in the shape
handoff between ops throwing a different exception first. `MlxDenseLayerTests` asserts exactly this --
it is meaningfully stronger evidence of correctness than any single op's own test, because it exercises
every op's output shape feeding correctly into the next op's input shape, all the way through.

66 tests passing in `Tests.Cuda` as of this entry (8 ops + the composed layer, each with shape
validation and a graceful-failure check).

> from: ## Forward-pass wiring started: MlxDenseLayer (2026-11-06)

## Multi-head attention (2026-11-06)

`MlxDenseLayer` now does real multi-head attention: `SplitHeads`/`MergeHeads` (new ops, composed from
`mlx_reshape` + `mlx_transpose_axes`, both plain C# P/Invoke -- not TensorSharp's fused `FlatToHeadFirst`
Metal kernel; faithful to the reshape, not to that specific kernel) convert between the flat
`[seqLen, numHeads*headDim]` projection output and the head-first `[numHeads, seqLen, headDim]` layout
`Attention` needs. RoPE runs per head on a `[seqLen, headDim]` slice, confirmed against TensorSharp's
own call site (`MlxBasicOps.cs`'s RoPE reshapes to isolate one head-sized feature dimension before
calling `FastRopeDynamic` -- this was already the right design, not a guess). `NumHeads`/`NumKvHeads`
added; GQA broadcast (KV heads != query heads) is not implemented, checked explicitly
(`NotSupportedException`, not a silent wrong answer).

72 tests passing in `Tests.Cuda` as of this entry (9 ops + the composed multi-head layer).

> from: ## Multi-head attention (2026-11-06)

## KV cache and incremental decode (2026-11-06)

`MlxKvCache` (host-resident, plain array bookkeeping -- TensorSharp keeps its cache device-resident
and writes with a native `mlx_slice_update` to avoid a host round trip; every op here already
round-trips through host memory per call, so there is nothing a native slice-update buys, and
appending needs no mlx-c binding at all) plus `MlxDenseLayer.ForwardDecode`, a single-new-token
incremental step: appends the new K/V to the cache, attends the one new query against the cache's
full length, no mask needed (matches TensorSharp's own stated reason: "a lone query has no future
token relative to itself or the cached past"). Generalized `Attention` to take separate
`querySeqLen`/`kvSeqLen` (previously assumed equal, which decode breaks).

**Named limitation:** only single-new-token decode is handled; continuing a multi-token prefill into
an already-populated cache is refused (`NotSupportedException` is not used here since this specific
case isn't checked yet -- worth tightening later) rather than silently mismasked, because MLX's
`"causal"` mask string assumes query/key start causally aligned, which an offset continuation would
need its own mask array for.

`MlxKvCacheTests` is the first *fully* verified test in this backend (no "fails predictably" caveat
needed) -- the cache is plain host array bookkeeping with no native call in it at all, so its
head/position data layout is checked for real.

81 tests passing in `Tests.Cuda` as of this entry.

> from: ## Scope expanded by owner instruction (2026-11-06): complete the remaining gaps

### Engine/planner integration: MlxForwardPass (2026-11-06)

`MlxForwardPass : IForwardPass` is the actual integration point. Most of its control flow has no
native call in it and is tested for real: `VocabSize`/`MaxSeqLen` plumbing, `ResetCache`,
`TruncateTo`'s accept-0-or-current-length contract (`SupportsPartialRewind` stays `false`), and
`Forward`/`Prefill`'s position/startPos validation. `MlxDenseLayer.Forward` gained an optional
`MlxKvCache? cache` parameter (appends the prompt's K/V so a later `ForwardDecode` continues the same
sequence) and `MlxDenseModel.Prefill` threads it through per layer -- closing the gap where prefill
and decode previously used disconnected state.

**Not done in this slice**: no `ForwardPassKind` case, no CLI `--backend mlx` option, no
`ArchitectureLoadContext`/`CommonForwardPassFactory` wiring -- `MlxForwardPass` exists and implements
the real contract, but nothing in the engine can select it yet. That is the "CLI integration" item,
tracked separately below.

96 tests passing in `Tests.Cuda` as of this entry.

> from: ### Engine/planner integration: MlxForwardPass (2026-11-06)

### GQA broadcast (2026-11-06)

Removed the artificial `NumKvHeads != NumHeads` refusal after checking TensorSharp's real call site
(`MlxFusedOps.cs`): it sizes its KV cache at `numKVHeads` and passes `q` at the full `numHeads`
directly into `mlx_fast_scaled_dot_product_attention`, with no repeat/broadcast step anywhere in that
code path -- the fused primitive broadcasts GQA internally. `MlxOps.Attention` now takes separate
`numQueryHeads`/`numKvHeads` parameters instead of one shared `numHeads`. No new op, no new
complexity -- the restriction was unnecessary, not a missing feature.

97 tests passing in `Tests.Cuda` as of this entry (replaced the two "mismatched KV heads throws" tests
with "mismatched KV heads is accepted and reaches the real native call" ones, added a dedicated GQA
shape test to `MlxOpsTests`).
