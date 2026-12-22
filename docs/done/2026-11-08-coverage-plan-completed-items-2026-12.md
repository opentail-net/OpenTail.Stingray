# Completed items split from 2026-11-08-coverage-plan.md (2026-12-22)

Finished items moved word for word out of [../2-coverage/2026-11-08-coverage-plan.md](../2-coverage/2026-11-08-coverage-plan.md). Open items stay there. Each block notes the section it came from.

> from: ### A1. DeepSeek-V4 (`deepseek4`): synthetic specification test, then the real-weight run

### A2. DiffusionGemma: the enc_layer_output_scale question

- **Why:** the parity ladder cannot be finished until it is known what `enc_layer_output_scale` and `layer_output_scale` mean, either in the prefill or the canvas pass. The Hugging Face `config.json` does not have these keys. The GGUF metadata does.
- **Next step:** read the HF or vLLM source for those names, and write down the answer with its source. If it is not there, record that and ask the owner.
- **Done when:** the meaning is recorded with its source, and the parity ladder step that depends on it is unblocked or documented as blocked.
- **Owner doc:** [2026-10-03-diffusiongemma-port-plan.md](../2-coverage/2026-10-03-diffusiongemma-port-plan.md).
- **Status 2026-11-08: done.** Both are the same per-layer scalar. The upstream safetensors index, vLLM, and the GGUF tensor values (30 of 30 layers equal) agree, read by range request with no download. The GGUF has the scale as tensors, not metadata. The port should fail on a missing scale, not default it to 1.0. The parity ladder step is unblocked. Details, revisions, and the consequence are in the owner doc. The Q4_K_M download and the parity ladder itself are still open.
