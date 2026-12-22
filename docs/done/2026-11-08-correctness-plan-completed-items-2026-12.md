# Completed items split from 2026-11-08-correctness-plan.md (2026-12-22)

Finished items moved word for word out of [../1-correctness/2026-11-08-correctness-plan.md](../1-correctness/2026-11-08-correctness-plan.md). Open items stay there. Each block notes the section it came from.

> from: ### A3. LLaVA-NeXT AnyRes residual (bug log entry 15)

### A4. External-cache sequential prefill vs the decode path (resolved 2026-11-29, iteration 27)

- **Why:** `PrefillWithCache`'s sequential step (`ForwardCore`) ran its own simplified layer loop, separate from the decode trunk. It diverged from the decode path on MoE leading dense blocks (an access violation on the real Ring-mini checkpoint, bailingmoe2), on partial rotary (wrong logits there), and, by reading the code and not measuring, on sliding-window attention, per-layer head counts, post norms, residual scale, NoRope steps and the attention-scale override.
- **Done:** `ForwardCore` now runs `ForwardWithCache`, which is the decode trunk with an explicit cache (`RunTrunk` takes the cache; `Forward` passes its own). One computation for both paths, so the divergence cannot come back by construction. Measured on real weights: Ring-mini's external-cache logits equal its decode logits exactly (max |diff| 0, argmax 32441), SmolLM2's too (max |diff| 0). The synthetic bailingmoe2 regression test passes (`BailingMoe2LeadingDenseSyntheticTests`). The CLI's generation and embedding output are byte-identical to the build before the change, on SmolLM2 and on ling3-tiny.
- **Open evidence:** sliding-window parity beyond the window on a real checkpoint (a gemma2-class model has a 4096-token window, too long for a quick run). It holds by construction, since both sides run the same trunk, but it is not measured.
