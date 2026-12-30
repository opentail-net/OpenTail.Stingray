# Qwen4-35B-A3B (`qwen4exp`)

[← Back to Architecture Cards](README.md)

| Property | Value |
|---|---|
| **Provider** | Alibaba Cloud (Qwen Team) |
| **GGUF architecture key** | `qwen4exp` (shared with [Qwen 3.8 Flash Next](qwen38-flash-next.md)) |
| **Checkpoint used** | bartowski `Qwen4-35B-A3B-Q4_K_M.gguf` (30.6 GiB) and `mmproj-Qwen4-35B-A3B-f16.gguf` (vision) |
| **Engine** | `Qwen4ExpForwardPass` (CPU), `Qwen4ExpBatchedForwardPass` (continuous batching) |
| **Reference engine** | llama.cpp `de96f03`, `-t 12` |
| **Machine** | Ryzen 7 5700G (8 cores, AVX2), 64 GB RAM, no discrete GPU |
| **Status** | Working on CPU: text, thinking, tools, images, video, MTP, sessions. See [STATUS](../STATUS.md). |

Everything below was measured on the machine above in December 2026. The engineering history is in
[the CPU performance plan](../4-performance/2026-12-10-qwen4-cpu-performance-plan.md) and
[the remaining-levers plan](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md).

## The model

From the official model card: 35B parameters with 3B active per token, plus a 20B n-gram embedding table and a 2B
multi-token-prediction (MTP) head. 40 layers: 30 Gated DeltaNet (recurrent) and 10 Qwen Sparse Attention layers, each
followed by a mixture of experts (256 experts, 8 routed + 1 shared). Native context 1,048,576 tokens; each sparse
attention token reads its best 2,048 cached tokens. Inputs: text, images and video (through the mmproj). Output: text.
No audio.

## What works

| Feature | State | Notes |
|---|---|---|
| Text, thinking on/off | ✓ | `reasoning_effort` xhigh/high/low/off; OpenAI values medium/minimal/none are mapped to the nearest one the template accepts |
| Tool calling (OpenAI chat, Anthropic, Responses API) | ✓ | `tool_choice` required/named/none honoured; arguments typed by the schema; invalid calls refused with `invalid_tool_call` |
| Streamed tool arguments | opt-in | `STINGRAY_STREAM_TOOL_ARGUMENTS=1` (an invalid call then shows as a started call plus the error) |
| Image input | ✓ | `STINGRAY_MMPROJ` = the mmproj file; works with `STINGRAY_MAX_BATCH` above 1 too. First word about a 512x512 picture after 8.0 s, about the same picture again after 0.3 s (2026-12-23) (2026-12-22, [checked](../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md)) |
| Video input | ✓ | needs ffmpeg on PATH |
| MTP draft head (faster decode, identical output) | on by default (Auto, since 2026-12-19) | 10.3 against 9.9 tok/s plain on a short prose prompt |
| Prefix reuse across turns | ✓ | the next agent turn resumes after the previous reply |
| Several conversations at once | ✓ | `STINGRAY_MAX_BATCH=2` or more; each conversation's state is kept (about 100 MB each) |
| Save a conversation to disk, restore after a restart | ✓ | sessions API with `EnableSessions` and a `SessionStorageDirectory` |
| Image generation next to the chat model | ✓ | `STINGRAY_IMAGE_MODEL` = SDXL-Turbo (recommended: fast), another SDXL checkpoint, FLUX.1, Chroma1, Z-Image Turbo, FLUX.2 Klein (4B or 9B), FLUX.3 Klein, Krea-2, Qwen-Image 2.1, MiniMax-H3-Image or Mage-Flow Turbo. SDXL, FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3-Image and Mage-Flow Edit Turbo (which does nothing else) can edit a picture; all but SDXL follow an instruction ("make the apple green") but take minutes on a CPU. Asked for in the chat beside Qwen4 Q4_K_M, a 768x576 picture on the integrated graphics took 61.0 s with Mage-Flow Turbo, 173.6 s with Qwen-Image 2.1 Turbo, 189.6 s with FLUX.3 Klein and 190.2 s with Krea-2 Turbo, answer included (2026-12-25, 64 GB PC, one run each) |
| Long context | ✓ | measured to 128k: one planted-fact run at 112,622 tokens (2026-12-17; prefill about 67.5 minutes, saved state 5.03 GB, correct answer after a restart, reload 37.0 s). 64k also measured. 256k not measured (owner decision, 2026-12-17); 1M would need about 53 GB of state beside the 31 GB model ([features plan, 7.4](../done/2026-12-12-qwen4-features-plan.md)) |

## Running it

CLI:

```bash
stingray -m C:/_models/qwen4-bartowski/Qwen4-35B-A3B-Q4_K_M.gguf -p "prompt"
```

Server (OpenAI, Anthropic and Responses APIs on one port):

```bash
STINGRAY_MODEL=C:/_models/qwen4-bartowski/Qwen4-35B-A3B-Q4_K_M.gguf \
ASPNETCORE_URLS=http://127.0.0.1:8080 \
OpenTail.Stingray.Server.Host.exe
```

Useful settings:

| Setting | Effect |
|---|---|
| `STINGRAY_MMPROJ=<mmproj file>` | image and video input |
| `STINGRAY_MAX_BATCH=2` (or more) | several conversations, each keeping its state (recommended for agents) |
| `STINGRAY_PREFIX_CACHE_MB` | retained-state budget; unset = automatic, min(4 GiB, 8% of RAM) for qwen4exp |
| `OpenTail.Stingray__ContextSize` | longest conversation in tokens; 0 = 32,768 for Qwen4 (since 2026-12-22, 8,192 before). Memory grows with use: about 1.8 GB for a full 32,768 |
| `OpenTail.Stingray__Sampling__KeepAnswerRoom=false` | lets thinking use the whole reply. By default (since 2026-12-22) a request without a thinking limit stops thinking in time to leave half of the reply, at most 1,024 tokens, for the answer |
| `OpenTail.Stingray__Sampling__ThinkingMaxNewTokens` | longest reply, thinking included, when the request does not say. Default 4,096 with thinking on (since 2026-12-22), 512 without. Six everyday questions with unlimited thinking used 89 to 1,349 tokens. Not used when `MaxNewTokens` is configured |
| `STINGRAY_IMAGE_MODEL=<SDXL checkpoint>` | `POST /v1/images/generations` draws images |
| `STINGRAY_STREAM_TOOL_ARGUMENTS=1` | stream tool-call arguments as they are written |
| `OpenTail.Stingray__EnableSessions=true`, `OpenTail.Stingray__SessionStorageDirectory=<dir>` | sessions API, saved to disk after each turn |
| `STINGRAY_Q4E_QSA_COMPACT=0` | turns off the faster long-context attention (on by default since 2026-12-22; perplexity over 33k tokens 2.0845 on, 2.0903 off) |
| `STINGRAY_Q4E_Q4K_Q8K=1` | experimental: ggml's Q8_K activations for Q4_K weights; no measured prompt-speed gain |

Sampling presets from the model card: thinking temperature 1.0, top_p 0.95, top_k 20; non-thinking temperature 0.7,
top_p 0.80, top_k 20, presence_penalty 1.5.

## Speed against llama.cpp

Final comparison, quiet machine, one session (2026-12-11), tokens per second:

| Case | Stingray | llama.cpp |
|---|---|---|
| Prompt reading, 141 tokens | 42.1-42.6 | 58.9 |
| Prompt reading, 620 tokens | 52.4-53.3 | 59.5 |
| Prompt reading, 8,200 tokens | 51.0 | 52.6 |
| Prompt reading, 33,100 tokens | 43.4 | 38.9 (earlier the same day) |
| Decode, short prompt | 9.7-10.0; 10.3 with MTP | 10.8 |
| Decode at 8.2k context | 8.8 | 9.5 |
| Decode at 33k context | 8.0 | 9.0 (earlier the same day) |

Agent loops (same model, same machine):

| Test | Stingray | llama.cpp |
|---|---|---|
| File-write follow-up turn (reply reused) | 12.1 s | 18.1 s |
| Two agent conversations taking turns, 11 turns | 73 s, 82% of prompt tokens reused (batching mode) | 86 s, 68% |

Accuracy: perplexity on `acc-text-lf.txt` (512 tokens, second half) 4.7387 against llama.cpp's 4.7031; token ids match
llama.cpp.

## Saved document caches

Read a long document once, save the model's state after it, and ask about it later, also after a restart, without
re-reading it. Needs batching mode: `STINGRAY_MAX_BATCH=2` and a prefix cache large enough for the document
(`STINGRAY_PREFIX_CACHE_MB`, about 55 MB per 1,000 tokens).

- `POST /v1/caches` with `{"name": "...", "messages": [...]}` saves the messages (for example a system message holding
  the document). `GET /v1/caches` lists, `POST /v1/caches/{name}/load` loads, `DELETE /v1/caches/{name}` deletes.
- Saved caches load at startup (`STINGRAY_CACHE_AUTOLOAD`, on by default) from `STINGRAY_CACHE_DIR` (default: a
  `_caches` folder beside the model), at most `STINGRAY_CACHE_MAX_GB` (50).
- Any chat whose messages start with the same messages resumes from the saved state; nothing else changes in the
  request. Send the same `enable_thinking` / `reasoning_effort` as when saving.
- A cache file records the model, chat template and tokenizer it was made with and a checksum; a mismatch refuses to load.

Measured 2026-12-12, 8,204-token document: saving took 168 s (the one-off read) and wrote 455 MB. A question then took
5.0 s instead of 193 s; after a server restart, 10.3 s instead of 162 s, with the same answer text as a cold run.

## Answers from your documents

For the passages Qwen4 answers from, use Qwen3-Embedding 0.6B with Qwen3-Reranker 0.6B (0.64 GB each). In a comparison with the bge pair on 40 questions
(2026-12-22, without Qwen4 itself) they found the right passage more often, at about 2.5 times the time. Set `STINGRAY_EMBEDDING_MODEL` and
`STINGRAY_RERANK_MODEL`, then use [collections](../guides/search-embeddings-rerank.md#let-the-server-keep-the-documents).

## Server tools (MCP)

The server can run tools itself. Point `STINGRAY_MCP_CONFIG` at a JSON file in the common MCP client shape (the
same file another MCP client uses):

```json
{
  "mcpServers": {
    "orca": { "command": "path/to/server.exe", "args": ["--stdio"], "env": { "KEY": "value" } },
    "remote": { "url": "http://localhost:8080/mcp" }
  }
}
```

Each entry is a stdio command or a streamable HTTP/SSE URL. Nothing connects until a request uses the server.

A chat request opts in with `stingray_tools`, naming servers or `"*"` for all of them:

```json
{ "model": "qwen4", "messages": [ ... ], "stingray_tools": ["orca"] }
```

`"stingray_tools": []` turns the feature off for one request. `STINGRAY_SERVER_TOOLS` sets the default for requests
that do not say: `*`, or a comma list of server names. It is off by default.

How a request runs: each server's tools reach the model as `<server>__<tool>`. When a model turn calls only server
tools, the server runs them, gives the results back to the model and asks again, for at most
`STINGRAY_TOOL_MAX_STEPS` turns (default 8). The client receives the final answer, as JSON or as SSE with
`stream: true`. If the model is still calling tools at that limit, the client receives its last tool call instead, which only
the server could have run. A failed tool call, a call past `STINGRAY_TOOL_TIMEOUT_SECONDS` (default 120; the built-in picture tools may take 30 minutes), or a result longer than
`STINGRAY_TOOL_RESULT_MAX_CHARS` (default 16000, cut and marked `[truncated]`) reaches the model as an `Error:` or a
truncated result, not as an HTTP error. The response carries `stingray_tool_trace`, one entry per server call (name,
arguments, result size, seconds, and an error when there was one). A turn that mixes a server call with a client tool
call is returned as the model produced it, for the client to handle.

Status: covered by `ServerToolLoopTests` and a live OpenTail Orca lookup of a nonexistent action on 2026-12-29. The model received and reported `not_found`.

## Limits

- Prompt reading on short prompts trails llama.cpp (0.72-0.90x); the 4-bit expert kernel is the main gap.
- Streaming of Responses-API tool calls sends each finished item at the end, not token by token.
- The server's image route runs SDXL, Stable Diffusion 3.5, FLUX.1, Z-Image Turbo and FLUX.2 Klein (4B and 9B); SDXL and Klein can edit a picture. A picture to edit may have any ordinary size: it is scaled to at most 1024 pixels and trimmed to multiples of 64.
- With FLUX.2 Klein 4B on integrated graphics in the same server (Ryzen 5700G, 64 GB, 2026-12-23, one run on a shared PC): the picture route alone takes 54.3 s at 512x512, and 54.1 s while a chat runs; the chat writes 10.8
  tokens per second alone and 8.5 beside a picture. A picture asked for in the chat took 118.9 s the first time, with loading, and 97.7 s after that. The process peaked at 14.3 GB of its own memory. Qwen4 then read the sign in the picture correctly.
- Video input needs `STINGRAY_MAX_BATCH` at 1. The continuous batch engine does not advertise video support, so chat rejects video requests with HTTP 400. With several requests at once, a text request waits while pictures sent with it are read.
- A picture already read is known by its content: a further question about it, or the next turn, starts from the saved state while that state is kept (see `STINGRAY_PREFIX_CACHE_MB`). Such a state cannot be saved to disk.
- Each retained conversation state is about 100 MB in memory (mostly recurrent state); a saved session at 8.2k tokens
  took 436 MB on disk (measured; it grows with the context).

### Experimental media drafting

Set `STINGRAY_Q4E_MTP_MEDIA=1` to enable MTP for Qwen4 image and video requests. The head replays placeholder tokens against trunk residuals recorded at logical positions. Media requests bypass prefix reuse and conversation snapshots in this mode. Short greedy image and video checks matched ordinary decoding; this mode has no established speed advantage.

`STINGRAY_Q4E_DSPARK_MEDIA=1` enables the corresponding DSpark path when a compatible draft head is attached. Qwen4 taps contain the full hyper-connection residual, so the head must be trained for that width and declare it as `target_hidden_size` in its config. No trained Qwen4 DSpark head has been validated. Synthetic media embeddings and scripted proposals have been checked for greedy parity, including rejection and rollback.

Precomputed audio embeddings can use the same opt-in replay paths when an audio projector is attached. The Qwen4 checkpoint documented here has no audio projector. Real audio input and audio drafting remain unvalidated.

### Experimental weight reduction

Set `STINGRAY_Q4E_Q4_WEIGHTS` to `gdn`, `output` or `all` to create Q4_0 copies of eligible Q8_0 weights at load time. Other types remain unchanged. This uses additional memory while the original mapping remains open. The default is unchanged. Check perplexity and speed before using the experiment for deployment.

### Collection copy drafts

For Qwen4 MTP requests, set `stingray_collection_copy_drafts: true` alongside `stingray_collection` to propose drafts from documents selected by retrieval. The verifier still checks each token. The lookup is request-local, limited to 131,072 characters and 65,536 tokens, and never matches across chunk boundaries. This currently applies to the single-request MTP path.

The output projection also handles batched prefill and verification rows when `STINGRAY_Q4E_VULKAN_OUTPUT=1` is set. Unsupported types and oversized output tiles fall back to CPU.

### Experimental SafeTensors text loading

Set `STINGRAY_Q4E_SAFETENSORS=1` to load the official Qwen4 MoE checkpoint directory on CPU. The loader maps BF16 weights, translates GDN head ordering and keeps PLE rows in their original shards. Supply the full directory with `config.json`, the shard index, all shards and `tokenizer-compat` assets. The native path currently supports text generation only. The in-file MTP and vision weights are not loaded. Full-checkpoint logit parity remains to be measured.

### Experimental Vulkan projections

Set `STINGRAY_Q4E_VULKAN_OUTPUT=1` for the output projection or `STINGRAY_Q4E_VULKAN_EXPERTS=1` for routed expert projections. Other operations run on CPU unless separately enabled. The expert cache defaults to 384 expert entries (three projections each) and can be bounded with `STINGRAY_Q4E_VULKAN_EXPERT_CACHE`. On the tested Q4_K_M checkpoint this represents about 702 MiB of weight storage, plus scratch and driver overhead. The larger cache eliminated misses when repeating one token and reduced misses over a short sequence. These paths passed short iGPU correctness checks; full backend coverage and speed remain unverified.

On a cache miss, eviction first considers unused experts from the current layer, then the oldest unselected entry across layers. Experts selected for the current call are preserved when space permits. A bounded iGPU comparison reduced uploads slightly at the same cache limit.

Set `STINGRAY_Q4E_VULKAN_MIXERS=1` to offload eligible single-token attention and GDN projections. The device cache is bounded by `STINGRAY_Q4E_VULKAN_MIXER_MIB` (512 MiB by default). Eligible GDN and QSA input and output projections use 16-token Vulkan tiles during layer-major prefill. A one-token checkpoint comparison on the local iGPU produced a logit cosine of 0.999786 against CPU; end-to-end speed remains unmeasured.

Set `STINGRAY_Q4E_VULKAN_SHARED=1` to offload the shared expert's gate, up, activation and down operations during single-token execution. Intermediate activations stay on the device. When enabled alongside mixers, both use the same bounded device cache.

Set `STINGRAY_Q4E_VULKAN_SHARED_PREFILL=1` to also offload eligible shared-expert projections and activation during layer-major prefill. This uses 16-token tiles and the same weight cache. Other prefill operations remain on the CPU unless separately enabled. The experimental path can change logits.

Set `STINGRAY_Q4E_VULKAN_EXPERT_PREFILL=1` to offload eligible routed experts with two or more tokens per expert. The path gathers tokens on CPU and executes quantized GEMM and activation on Vulkan. Eligible tiles scatter expert rows and combine them on the device in top-k order. It shares the bounded projection cache and can change logits.

The mixer opt-in also offloads eligible GDN input projections during layer-major prefill. A 20-token iGPU checkpoint comparison gave logit cosine 0.983141 and the same top token. Attention and output prefill projections remain on CPU because an exploratory combined run fell below 0.98. This path can change logits; speed and broader quality remain unverified.

The experimental `STINGRAY_Q4E_VULKAN_GDN=1` runs the sigmoid-gated GDN recurrence on Vulkan for decode and prefill. The device also performs causal convolution, SiLU, Q/K normalization and head tiling for eligible layers. The host retains sequence state and convolution history. Speculative captures use the CPU recurrence. Each scan currently uploads and downloads state, so this path is a correctness baseline and may be slow.

`STINGRAY_Q4E_VULKAN_GDN_CACHE=1` retains GDN recurrent state in a 256 MiB device cache. Each call compares the host state with the last downloaded state before reuse, so CPU fallback and snapshot restoration invalidate stale device copies. State is still downloaded for host snapshots. The combined Vulkan switch enables the cache.

The experimental `STINGRAY_Q4E_VULKAN_QSA=1` runs attention over the selected keys on Vulkan. The host still builds the indexer selection, packs compact grouped-query K/V and applies the attention gate. The Vulkan kernel maps query heads to K/V heads directly. The temporary compact K/V is bounded; larger requests fall back to CPU attention. These opt-ins can change logits and need broader quality and performance validation.

`STINGRAY_Q4E_VULKAN_INDEXER=1` scores QSA indexer queries on Vulkan and enables selected-key attention. Prefill batches queries against shared K/V uploads. The batched kernel also applies the sigmoid attention gate on device. Top-k selection and tie handling remain on the CPU. Bounded buffers fall back to CPU or single-query paths when needed.

`STINGRAY_Q4E_VULKAN_QSA_CACHE=1` retains QSA K/V rows in a 512 MiB least-recently-used device cache. Appended rows upload incrementally. Shortened or replaced sequences invalidate their cached rows. The host remains authoritative for rollback. The combined Vulkan switch also enables this cache. The same switch retains pooled indexer keys in a separate 64 MiB device cache with incremental uploads.

The experimental `STINGRAY_Q4E_VULKAN_HC=1` offloads Q8 hyper-connection normalization, down/up/injection projections, gating, stream collapse and residual injection. Prefill uses 16-token tiles where the weight shapes permit it. Intermediate results still pass through host memory. Unsupported weight types retain the CPU path. The checkpoint smoke test matched the sampled top tokens with logit cosine 0.9852 at prefill and 0.9778–0.9850 over three decode steps. Broader quality and speed validation remain open.

Set `STINGRAY_Q4E_VULKAN_HC_ROUND=1` to round HC projection activations to Q8_0 as on CPU. On the iGPU this matched CPU greedy tokens for all eight steps on three prompts, including a JSON prompt that diverged without rounding. Broader quality and performance checks remain open.

The experimental `STINGRAY_Q4E_VULKAN_PLE=1` offloads eligible PLE key/value projections and the gated dilated convolution and residual update. The host still gathers n-gram rows and maintains sequence history. Prefill applies PLE gates and causal convolution in tiles of up to 16 tokens. Rollback captures use the per-token path. The checkpoint smoke test matched sampled top tokens, with logit cosine 0.9881 at prefill and 0.9543–0.9832 over three decode steps. State and projection transfers remain unoptimized.

The experimental `STINGRAY_Q4E_VULKAN_ROUTER=1` offloads eligible router projections, softmax and stable top-k selection. Expert grouping and result combination remain on the host. Synthetic tests cover ties and normalized weights. The checkpoint smoke test matched sampled top tokens, with logit cosine 0.9845 at prefill and 0.9690–0.9789 over three decode steps.

Set `STINGRAY_Q4E_VULKAN=1` to enable all experimental Qwen4 Vulkan paths together. The combined path remains experimental. On an eight-token iGPU smoke test, prefill cosine was 0.9950, and two decode steps scored 0.9852 and 0.9826. One decode step selected a different top token. Host-side state, selection and data transfers remain, so this is not yet a fully device-resident backend.

### Experimental routed gate repacking

Set `STINGRAY_Q4E_Q4K_REPACK=copy` or `1` for a bounded copy cache, or `cow` for private GGUF views. The default is 0. Both layouts use the same Q4_Kx8 kernel and retain the selected Q8_KS or Q8_K activation scheme. Repacking is lazy, limited to 512 MiB, and applies to routed gate prefill. Copy-on-write never changes the GGUF file and requires a GGUF source. The packed layout uses about 5.6% more bytes than the source slice. The local 620-token test found no stable speed gain, and a 512-target sample gave perplexity 5.782528 against 5.777161 baseline. See the open work plan for timings and limits.
