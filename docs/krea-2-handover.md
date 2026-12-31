# Krea-2 handover — 2026-12-31

Owner wants Krea-2 Turbo faster without sacrificing its standout image quality; extra memory is acceptable if worthwhile. Pause before further inference until the owner starts the next session.

## State

- Default CLI backend is Vulkan (`auto`), CPU fallback; `--backend cpu` forces CPU. Turbo defaults to six steps, no CFG. Historical 512px: Vulkan 98.4 s, CPU 278.3 s, including loading.
- Shipped: skip unused vocabulary projection, cache rotary tables, stream stacked quantized uploads and reuse Vulkan modulation buffers. See recent main commits `abc7bc44`, `781b4737`, `994e8ecf`.
- Current working tree contains further experimental joint GQA, block batching, resolution-aware memory admission and opt-in stage profiling. Review and commit only after verification. Other agents are updating main; fetch and rebase carefully, preserving their changes.
- `docs/models/krea-2.md` records provisional A/B timings. Joint GQA was slower; opt-in only. Two-block batching was 124.1→117.2 s at 512, 453.2→457.2 s at 1024; identical pixels. Leave default at one pending repeatable benefit. A rejected FP16-down experiment was not quality-validated and used much more memory.
- Build succeeded; 34 Krea fast tests, 2 joint-GQA parity tests and 3 precompiled shader tests passed. No full-suite claim. Check `git diff --check`, branch and remote before committing. Test again if rebasing changes relevant code.
- References cloned to `C:\\Git-Public\\example\\krea-2` and `C:\\Git-Public\\example\\stable-diffusion.cpp`; useful for sampler and implementation comparisons, not wholesale copying. No weights downloaded.
- Bullshark gallery evidence is in `C:\\Git-Public\\worktrees\\bullshark-model-evidence`; keep existing sidecars and provisional measurements. Its remaining coverage is separate from Krea optimization.

## Next session

Inspect the live branch and owner changes first. Review the experimental diff and retain only defensible improvements. If continuing optimization, prioritize measured Vulkan GEMM bottlenecks; preserve six-step quality and compare fixed-seed outputs. Avoid OpenBLAS entirely. Do not run benchmarks just to recheck compilation. The continuation automation was paused at the owner's request.
