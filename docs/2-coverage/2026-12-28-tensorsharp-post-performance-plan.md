# TensorSharp comparison — post-performance coverage plan

## Purpose

Use the supplied TensorSharp comparison as a source of candidates for Stingray after the performance pass. Prioritize useful, feasible gaps on the Ryzen 7 5700G host. The comparison is a family-level inventory, so verify each checkpoint and route before making a support claim.

This is a proposed sequence. Existing admission and performance plans remain authoritative for their work. See the [current work queue](../00-current-work.md), [Qwen4 lessons](../4-performance/2026-12-22-qwen4-lessons-for-other-models-plan.md), [porting inventory](2026-11-29-porting-inventory.md) and [admission guide](../reference/architecture-admission-agent-playbook.md).

## Entry gate

Finish or explicitly record the blockers for the current performance pass. Work one candidate at a time. Check existing code, STATUS, plans, local files and active owners before starting. Use scout on the exact GGUF with the host memory budget and intended context. Check license, free disk, peak working set and reference availability. For non-GGUF pipelines use their component inventory workflow. Keep large inference runs serial and avoid downloading weights that cannot fit.

## Proposed order

| Order | Candidate | Current position | Next evidence and exit |
| --- | --- | --- | --- |
| 1 | EmbeddingGemma 2 | CPU text encoder verified on Q8_0 and BF16 against llama.cpp, including token IDs, retrieval ordering and a 587-token input. [Evidence](../validation/embeddings.md#embeddinggemma-2-cpu-text-2026-12-29). | Text route complete. Vision and audio components remain separate admission work. |
| 2 | LFM3-Omni image/audio | [LFM3 text](2026-11-24-lfm3-omni-2b-port-plan.md) is admitted on CPU; multimodal inputs and speech output need separate evidence. | Follow the [LFM3 Omni completion plan](2026-12-29-lfm3-omni-completion-plan.md), beginning with the verified still-image lane and then audio understanding. Verify each route independently before exposing it. |
| 3 | Muse-Glimmer vision | [Text path](2026-10-03-muse-glimmer-port-plan.md) is admitted on CPU; vision remains open. | Check real projector availability and license, compare preprocessing and projected tokens, then run a grounded image prompt with an independent reference. |
| 4 | GLM-5.x | [GLM-5 port](2026-10-03-glm5-port-plan.md) has code with incomplete numeric evidence. Large checkpoints constrain this host. | Resolve sparse selection parity with a fitting, licensed checkpoint and pinned reference. Keep unverified variants internal. Record a memory blocker if no suitable checkpoint exists. |
| 5 | DeepSeek V4 / V4.1 | [Review plan](2026-10-03-deepseek-v4-review-plan.md) records alpha V4 and partial V4.1. | Inventory actual compressed attention, routing and V4.1 state. Validate each architecture independently with reference traces before admission; defer if no feasible real checkpoint exists. |
| 6 | MiniMax H3 video/audio | [H3 plan](2026-10-03-minimax-h3-port-plan.md) describes the integrated pipeline foundation. Image support has separate evidence. | Check licensing and component fit first. Validate conditioning, video and stereo audio separately, then check a short synchronized clip. Keep the existing image route independent. |
| 7 | LTX 2.5 Distilled | Integrated audio/video is a possible product extension. Existing coverage tracker defers it for memory fit. | Establish an exact checkpoint, reference, component sizes and a feasible peak-memory estimate before implementation. Defer while no credible fit exists. |

### LFM3-Omni image/audio evidence in progress — 2026-12-29

- The local Q8_0 projector `mmproj-LFM3-Omni-2B-Q8_0.gguf` is 506,842,528 bytes with SHA-256 `8a25f9d1931244429de404fccacfb7fb933970a36aa5688d2f5069f29c6b27b1`, from `LiquidAI/LFM3-Omni-2B-GGUF` revision `d508b88f08a5b4286f2d2805a6a8d69a0ff44c72`.
- `Lfm3ImageProcessorTests` validates the projector's 57 metadata entries and exact 458-tensor name inventory, with representative tensor shapes and dtypes. The header-only inventory check passed against that local file.
- The deterministic 100x80 synthetic RGB input produces the exact 288x256x3 float32 CHW SHA-256 `8dcc591b8f27c77bcdc608b9c3f4de76f80ae34e3539639c488d1ea7d159edbf`, matching pinned llama.cpp mtmd checkout `ce54623002ad98e7dca6620e43af2a5ca1086a73`. The 1920x1080 geometry case rounds to 1920x1088, which remains under the projector's 2,097,152-pixel cap.
- Focused processor tests passed 8/8 on the Ryzen 7 5700G. This verifies preprocessing and checkpoint inventory. The complete image-question path is now covered by the end-to-end comparison below, while public loader integration remains a separate step.
- `Lfm3VisionEncoderTests.SmallSyntheticImageMatchesLlamaCppQ8ProjectorReference` now runs the 14-block encoder and projector on that preprocessed image. With Q8 activation midpoints rounded to nearest-even, it matches the pinned Q8 projector fixture at sample-row cosine scores 0.999860, 0.999686 and 0.999857, relative RMS error 1.7820%, normalized mean difference 0.0012% and RMS ratio 1.001555. The implementation keeps the F16 activation scales and packed GEMM path. Nearest-even matches the pinned llama.cpp x86 AVX2 quantizer and TensorSharp's managed quantizer; the generic default remains unchanged for other encoders. This test verifies projected tokens for the synthetic image fixture. Prompt insertion is covered by the end-to-end test below.
- `Lfm3ImageAnswerTests.EngineImageAnswer_NamesBothColours` now covers the complete CPU path through `InferenceEngine`'s image splice. It uses the LFM3 Q4 text GGUF, Q8 projector and a checked-in synthetic red/blue image. Stingray returned “The colors visible are red and blue,” matching the output from the pinned llama.cpp `llama-mtmd-cli` run on the same image and question. The focused LFM3 suite passed 10/10 in 55.5 seconds on the Ryzen 7 5700G, including a context-overflow check that refuses the expanded image prompt before emitting usage. The adapter remains internal and the LFM3 architecture descriptor/server loader still do not advertise image input. No audio-input or speech-output inference has been tested.

## Already covered or requiring a narrower follow-up

- Snowflake Arctic Embed L v2 already has real-weight encoder validation in [embedding validation](../validation/embeddings.md). Check other variants individually.
- Hunyuan Dense and Inkling 2 Mini have admitted text paths. Check specific variants and backends before opening new work.
- Muse-Glimmer and LFM3 text are admitted as described above. Their multimodal claims need separate verification.
- Bonsai 2 uses an experimental PRISM CPU path. Check its gate and independent parity before promoting it.
- MiniMax H3 Image has its own implementation and verification history. Keep image, video and audio evidence separate.
- Qwen-VL, Gemma vision, Mistral, Nemotron and established text and speech families already have coverage. Check a specific missing checkpoint or modality before adding a task.

## Parked candidates

- MiniMax M3.1 text and vision need an exact architecture ID, checkpoint and independent reference. Check whether an existing MiniMax descriptor covers the text path. Keep the vision projector and memory assessment separate.
- GLM-5.3-Flash and DeepSeek V4.1 vision need projector and preprocessing evidence in addition to text admission. Assess fitting checkpoints after the corresponding text paths are verified.
- Muse Spark and other very large frontier checkpoints need a credible host-fit plan. Record size, runtime reserve and licensing before considering a port.
- Raon-1 Nano needs a defined task, upstream reference and checkpoint inventory. Assess whether its speech or multimodal components fit the existing runtime.
- Inkling drafting, GLM sparse acceleration and other backend extensions follow their existing plans after text correctness and performance are established.
- Additional vision families need a usable projector and independent reference. Avoid claiming all modalities from a text-only admission.

## Completion evidence for each candidate

1. Record exact revision, file hashes, terms, quantization, hardware and context.
2. Compare the relevant intermediate values or teacher-forced outputs with an independent pinned reference. Include long-context or modality-specific cases where applicable.
3. Run focused regression tests, record skips and limitations, then measure realistic latency and peak memory. For speed claims use at least three interleaved pairs with equivalent outputs.
4. Update the owning plan, STATUS and product documentation only for the verified route. Record blockers and move to the next feasible item.

### LFM3 Omni follow-up, 2026-12-29

Native CPU speech and synchronized video HTTP paths now pass focused acceptance tests. Fixed-mask depthformer, fixed-code waveform and LM hidden-state comparisons use pinned llama.cpp fixtures. See the [Omni completion plan](2026-12-29-lfm3-omni-completion-plan.md) for measurements and remaining full-duplex work. Muse-Glimmer and EmbeddingGemma multimodal remain next in the parent queue.
