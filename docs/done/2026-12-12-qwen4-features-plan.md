# Qwen4 features beyond llama.cpp (plan, 2026-12-12)

> **Completed; moved from `docs/3-product-and-runtime/2026-12-12-qwen4-features-plan.md` on 2026-12-22.** Everything planned here is built. The few leftovers are in section K of the [remaining-levers plan](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md).

Owner request (2026-12-12): "Can we plan all of these to work for us please?" for six features built around
Qwen4-35B-A3B in one Stingray server. Model page: [qwen4.md](../models/qwen4.md). Earlier work and measurements:
[remaining-levers plan](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md).

Machine: Ryzen 7 5700G, 64 GB RAM, no discrete GPU. Qwen4 Q4_K_M takes about 31 GB; every feature below must leave room
for it (an image model adds 7-12 GB, speech and embedding models less than 2 GB each).

## Facts this plan rests on (checked 2026-12-12)

| Piece | State | Where |
|---|---|---|
| Tool calling (chat, Anthropic, Responses) with typed, validated arguments | works, live-checked on chat and Anthropic | `OpenAiEndpoints`, `AnthropicEndpoints`, `ResponsesTools` |
| Image route `POST /v1/images/generations` | works with SDXL family live next to Qwen4; Z-Image and FLUX.1 wired 2026-12-12 | `ServerImageGenerator` |
| Image speed at 512x512 (same prompt) | SDXL-Turbo 53 s first / 29 s next (painterly); FLUX.1-schnell 184 s / 155 s (sharp, photographic); Z-Image Turbo Q4_0 302 s first image, load included (most natural); pictures compared by eye, 2026-12-12 | levers plan, section I |
| Exact save and restore of a Qwen4 conversation | works across a server restart (8.2k tokens: 436 MB, 9.5 s against about 170 s) | `Qwen4ExpSequenceState.Export/Import`, sessions API |
| Sessions API: create, turns, suspend/resume, checkpoints, rollback, tree, skills | exists; Qwen4 accepted by the gate | `SessionEndpoints`, `OpenTail.Stingray.Sessions` |
| Text to speech `POST /v1/audio/speech` | returns WAV from the speech engines | `OpenAiAudioEndpoints` |
| Speech to text `POST /v1/audio/transcriptions` | runs the ASR pipelines (Whisper and others, by catalog id) | `OpenAiAudioEndpoints` |
| Embeddings `/v1/embeddings`, rerank `/v1/rerank` | real, resident encoder models resolved by id | `OpenAiEmbeddingEndpoints`, `RerankEndpoints` |
| Qwen4 image input | works (mmproj) | `STINGRAY_MMPROJ` |
| img2img | in `SdxlPipeline.Generate(initImageRgb, strength)`; not exposed on the server | SDXL only |

## Contracts this must satisfy

- **OpenAI/Anthropic wire shapes stay valid.** New behaviour is opt-in per request or per server setting; a client that
  does not ask for a feature sees exactly today's responses.
- **One heavy job at a time per model.** The image generator already serialises images; speech and embeddings run on
  their own models. CPU contention between Qwen4 and an image job is accepted (documented), not hidden.
- **Exactness.** Saved caches and branches restore bit-identical state (the standard `Qwen4ExpStatePersistenceTests`
  and the cross-restart check set). Anything that cannot be exact says so.
- **Every new setting is a `STINGRAY_*` variable registered in `KnownEnvironmentVariables`, `EnvironmentVariableClasses`
  and `env-var-inventory.md`** (the inventory test enforces it).
- **Evidence per feature:** fast tests with the fake engine for the wire contract, plus one live run against Qwen4,
  recorded in this plan with timings.

## Order and why

Owner, 2026-12-12: "info processing will be the key thing"; images are kept in mind but only lightly tested. Order:

1. 2 Saved document caches (read once, ask many times).
2. 1.0 Tool runtime with an MCP client (Orca's tools: files, SQL, web, email, calendar), first built-in tools for documents.
3. 5 RAG through Dolphin (Stingray serves embeddings and rerank), the small built-in index as fallback.
4. 7.1 Structured output and 7.2 reasoning effort matrices; 7.4 long context.
5. 4 Branching.
6. 3 Voice.
7. Image items last and light: 1.1-1.5 drawing in chat, 6 editing, 7.6 vision in batching mode.

## 1. Qwen4 draws in chat

Goal: "draw me a cabin at dusk" in an ordinary chat request returns Qwen4's reply with the picture.

- [x] 1.0 A general server-side tool registry and dispatcher (review 2026-12-12): each built-in tool declares its
  schema, runs with a timeout, honours cancellation and reports progress; multi-step calls loop until the model answers;
  generated media go back to the client as attachments (and to the model as a short reference, never base64). Why:
  image, edit, speech, transcription, music and document tools then cost one registration each.
- [x] 1.1 First built-in tool `generate_image(prompt, size?, seed?)`, offered to the model when the request opts in
  (`"stingray_tools": ["generate_image"]`, or server default `STINGRAY_BUILTIN_TOOLS=generate_image`). Why opt-in: a
  client with its own tools must not get calls it cannot handle.
- [x] 1.2 Server loop: when Qwen4 calls the built-in tool, the server runs the image route itself, feeds a short tool
  result back ("image 1 generated, 512x512"), and continues the turn; client-declared tools still go to the client.
  Why: one request, one answer; the model can still comment on the image.
- [x] 1.3 **Done 2026-12-18; live checks done (OpenAI streamed picture event; Anthropic JSON and stream):** the non-streamed OpenAI answer's assistant message is a content-part array (the text,
  then `image_url` parts with `data:image/png;base64,...`), checked live (`live-1-3-parts.log`) and in
  `BuiltInImageLoopTests`. The `stingray_images` field stays.
  - **Streamed image event, built 2026-12-18:** a streamed answer sends each picture as a named SSE event
    `event: stingray_image` with `data: {"index","mime_type","base64"}` after the text that announced it and before the
    tool-call and finish frames (`ServerToolLoop.WriteAnswerAsync`; `ChatImageEvent` is registered in the JSON context). A
    client that does not know the event skips it, since it is not a `data:` frame. Test:
    `BuiltInImageLoopTests.A_streamed_answer_sends_the_picture_as_a_stingray_image_event_after_the_text` (fake engine, a
    picture stub; the event follows the text, carries the picture's base64, and the stream ends with `[DONE]`). Tests
    `BuiltInImageLoopTests` 3 of 3, `Tests.Server.Fast` 895 total, 0 failed, 2 skipped. **Live, 2026-12-18** (`live-1-3-openai-stream.log`,
    `oa-stream-picture.png`; Qwen4, SDXL-Turbo, streamed chat): the frames came in order: role, content, `stingray_image` (index 0,
    image/png, 926,940 base64 characters; a red bicycle against brick, checked by eye), finish, `[DONE]`; 102.8 s.
  - **Anthropic `image` block, built 2026-12-18 (option A below); live check done.** Before this, `/v1/messages`
    (`AnthropicEndpoints.HandleMessages`) runs only the client's own tools and has no `stingray_tools`, so no picture can come
    back on that route. `ServerToolLoop` is written for the OpenAI request and answer shapes and writes OpenAI frames. The
    Anthropic block therefore needs server tools on `/v1/messages`: a request-to-OpenAI converter, the loop run on it, and an
    answer converter that writes `tool_use`/`tool_result` and an `image` block (JSON and the Anthropic stream events).
  - **Decision 2026-12-18: option A (server tools on `/v1/messages`).** The owner was AFK and asked for continued work, so the
    recommended option is taken and recorded here. **Design:**
    - **One loop for both protocols.** `ServerToolLoop` splits into `RunAsync`, which returns an outcome (not selected; refused
      with a status and a JSON body; or the answer with its trace, usage and pictures), and the OpenAI writer, which keeps its
      frames byte for byte. The Anthropic route calls `RunAsync` too; its turns go through `OpenAiEndpoints.ExecuteChatAsync`
      as the OpenAI loop's turns do.
    - **Request:** `stingray_tools` on `/v1/messages` with the same meaning as on chat; the server default
      (`STINGRAY_SERVER_TOOLS`) applies to both routes. Without the field and without the default the route is unchanged.
    - **Request conversion (Anthropic to OpenAI shape):** `system` (string or blocks) to a system message; user text and image
      blocks to text and `image_url` parts (base64 sources become data URLs, the form the picture-input path reads); assistant
      `tool_use` blocks to `tool_calls`; user `tool_result` blocks to `tool` messages, placed before any user text. `thinking`
      blocks are dropped, as the route drops them by default. Tools map to function tools; `max_tokens`, `temperature`, `top_p`
      carry over.
    - **Answer conversion (OpenAI to Anthropic):** text, then a `thinking` block when the answer has reasoning, then one `tool_use`
      block per client tool call (arguments parsed), then one `image` block per picture (base64 source, `image/png`). `stop_reason`
      is `tool_use` when the answer calls a client tool, otherwise `end_turn`, or `max_tokens` when the answer was cut. Usage
      maps the prompt and cached tokens as the route already does.
    - **Errors:** a refusal keeps its status and gets the Anthropic error shape (`type: error`).
    - **Streaming:** the loop runs without streaming and the answer is then sent as the Anthropic events (`message_start`, one
      `content_block_start`/`delta`/`stop` per block, `message_delta`, `message_stop`). Token-level streaming of the final turn
      is not done on this route; recorded as a limit.
    - **Built (2026-12-18):** `ServerToolLoop.RunAsync` returns a `ServerToolOutcome` (not selected, refused with a status and a JSON
      body, or the answer with trace, usage and pictures); the OpenAI route writes it as before (`TryRunAsync`, whose output is
      unchanged: the full server suite passed before and after the split). `AnthropicServerTools` converts the request
      (`ToChatRequest`), runs the loop and writes the answer (`TryHandleAsync`, `ToAnthropic`, JSON and the event stream).
      `AnthropicEndpoints.HandleMessages` calls it after skills are applied, and only when the request or the server default
      selects a server. `AImageSource` and an `image` block on `AContent` and `AContentBlock`. A remote image URL is not fetched
      and is left out of the prompt. Thinking is not carried into the loop's turns.
    - **Tests:** `AnthropicServerToolsTests` 7 of 7 (the request conversion, tool results before the user's text, a remote image
      left out, the answer's block order and usage, stop reasons, the JSON endpoint with the picture, the event order, an unknown
      server refused in the Anthropic error shape). `Tests.Server.Fast` 932 total, 0 failed, 2 skipped.
    - **Live, 2026-12-18 (`live-1-3-anthropic.log`, `anth-live-picture.png`, `anth-live-stream.txt`; Qwen4 Q4_K_M, SDXL-Turbo, one
      request each form; `stingray_tools: ["builtin"]`):** JSON answer in 106.1 s, `stop_reason` end_turn, a text block ("I drew a
      small red bicycle leaning against an old brick wall in soft sunlight.") and an `image` block (image/png, 695,977 bytes; the picture
      shows a red bicycle against brick, checked by eye). Stream in 78.8 s; events in order: message_start, content_block_start,
      content_block_delta, content_block_stop (text), content_block_start, content_block_stop (image), message_delta, message_stop.
    - **Limits:** on both routes the final turn is sent after the loop finishes, not token by token, when server tools ran.
  The picture in the response: OpenAI chat as a content part (`{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`)
  on the assistant message, Anthropic as an `image` content block.
- [x] 1.4 Default image model choice: a setting, not hard-coded. **Recorded 2026-12-18:** the setting is `STINGRAY_IMAGE_MODEL`
  (it already exists for the image route). Its **code default is off** (unset = no image model, and the chat tool is not offered):
  an image checkpoint stays resident (SDXL-Turbo about 6.9 GB) and lowers the automatic KV budget (7.5), so the default must not
  load it for every server. The **value to set** is the owner's: FLUX.1-schnell for quality (155 s at 512x512 in the comparison),
  or SDXL-Turbo for speed (29 s; its file is on F:). The pick recorded earlier (FLUX.1-schnell, 2026-12-17) and the owner-decisions
  section (SDXL-Turbo until decided) disagree; this entry records what the code does, and the owner's choice stays open in
  **Owner decisions** below.
- [x] 1.5 Tests: fake engine scripting a `generate_image` call and a fake generator (no model); live: Qwen4 + SDXL-Turbo,
  "draw me ..." returns text and a PNG.
  - **Loop test added 2026-12-18:** `BuiltInImageLoopTests` 2 of 2 (the scripted model calls `builtin__generate_image`; the
    answer carries the picture as base64; the model's second prompt holds the short result and never the bytes; without the
    opt-in no picture is made). The "fake generator" is a stub tool that adds bytes to the request's collector, because the
    real generator needs a model; the real tool is unit-tested (`BuiltInImageSourceTests`). Mutation check: leaking the
    base64 into the text the model reads fails the test; restored and passing. `Tests.Server.Fast` 881 total, 0 failed.
  - **Built 2026-12-18** (`ServerTools/BuiltInImageSource.cs`, `ImageAttachments`, the loop in `ServerToolLoop.cs`). Decisions
    (AFK, recorded): the built-in source is named **`builtin`**, so a request opts in with `"stingray_tools": ["builtin"]` (or
    `STINGRAY_SERVER_TOOLS=builtin`), not `["generate_image"]`. The existing naming rule then exposes it as
    `builtin__generate_image`; changing that rule would have touched MCP names. It exists only when `STINGRAY_IMAGE_MODEL` is
    set. Size: `WIDTHxHEIGHT`, default 512x512, sides multiples of 8 from 64 to 1024. The model reads `image N generated, WxH`;
    the PNG goes to the client only (1.0's rule: never base64 to the model). Answers carry it as `stingray_images`
    (`mime_type`, `base64`), not as content parts (see 1.3).
  - **Tests:** `BuiltInImageSourceTests` 11 of 11 (schema, prompt required, unknown tool, size rules, no model → the loop's
    tool error, the picture collector's scope). The loop test with a fake picture source is not written; the live run covers it.
  - **Live, 2026-12-18 01:17 (`live-1-5-draw.log`, `draw-1.png`):** Qwen4 Q4_K_M, SDXL-Turbo, one request with
    `stingray_tools: ["builtin"]`: the model called `builtin__generate_image` (prompt "A small red bicycle leaning against a
    brick wall, realistic style, daylight", 512x512); the tool took 80.8 s (the image cap of 2 from 7.7); the answer was one
    sentence and carried one PNG, 512x512, which shows a red bicycle against a brick wall. Total 100.7 s.
  - **1.3 status (2026-12-18):** the OpenAI content-part format and the streamed image event are built (see 1.3 below); the
    Anthropic `image` block is not. 1.3 stays unchecked.

## 2. Saved document caches

Goal: read a long document once, save the state under a name, ask about it later (also after a restart) without
re-reading.

Design (2026-12-12, after reading `ContinuousBatchingEngine`): batching mode already keeps retained states and
every request takes the longest one its prompt starts with (`TryTakePrefix`). A saved cache is therefore an exported
retained state on disk; loading it puts it back into that list, and any request whose prompt starts with the document
resumes from it with no special request path. The list is the batcher's own working set (`_prefixCache`, touched only on
the scheduler thread) and the Qwen4 pass is not thread-safe, so export and import run as work items on the batcher loop.

- [x] 2.1 Engine: a control queue on `ContinuousBatchingEngine` drained at the top of each loop iteration (and waking
  the idle wait): `SaveCacheAsync(tokens, path)` (prefill if not retained, then `IPersistableSequenceKvCache` export)
  and `LoadCacheAsync(path)` (import, `InsertPrefixEntry`, pinned so LRU eviction skips it). Why: keeps the
  single-thread contract the list relies on.
- [x] 2.2 Server: `POST /v1/caches {name, messages}` renders the messages with the chat template (the same rendering a
  chat request uses, so the token prefix matches), saves under `name`; `GET /v1/caches`; `DELETE /v1/caches/{name}`;
  `POST /v1/caches/{name}/load`. Saved caches are reloaded at server start. Use from chat: send the same messages
  followed by the question; no new request field is needed (`"stingray_cache"` dropped).
- [x] 2.2a Saved-state file: format version, model file identity (name, size, a hash of the header), tokenizer and
  chat-template hashes, token count, the tokens, then the state, with a checksum. A mismatch refuses to load with the
  reason. Why: a state restored into the wrong model or template gives silent garbage.
- [x] 2.3 Byte budget and eviction for caches on disk (`STINGRAY_CACHE_DIR`, `STINGRAY_CACHE_MAX_GB`).
- Live result 2026-12-12 (Qwen4 Q4_K_M, 12 threads, batching mode, 8,204-token document, commits c574c830, 9e2b6b11,
  d515ea60): save 168.4 s reading + 0.57 s writing, 455 MB file. Question 1 right after saving: 4.97 s (8,204 of 8,234
  prompt tokens reused) against 193.3 s cold. After a server restart with auto-load, question 2: 10.3 s against 161.7 s
  cold, and the answer text is identical to the cold run's. The first live run found the cache routes answering 501
  because the server's engine wrapper hid the new interface (fixed in d515ea60).
- [x] 1.0 live (2026-12-12): Qwen4 Q4_K_M (default engine) with OpenTail Orca over stdio, files module rooted at
  docs/models, policy allowing only list and read (write denied and not offered). Asked to list the files, read qwen4.md
  and give the 8.2k decode speeds: Qwen4 called orca__docs_list (0.26 s) then orca__docs_read on qwen4.md (0.04 s,
  10,633 chars) and answered correctly (8.8 vs 9.5 tok/s). 135.7 s end to end, 9,056 prompt tokens of which 3,088 were
  reused across the tool steps.
- [x] 2.4 Tests: fake-engine contract tests; live: a long document, cache, restart the server, three questions;
  record save size, save time, load time and the first answer's latency against a cold re-read.
  - **Live result 2026-12-17 (Qwen4 Q4_K_M, 12 threads, batching mode, `OpenTail.Stingray__ContextSize=49152`,
    `STINGRAY_PREFIX_CACHE_MB=12288`, server host built from `2a4caa25`):** a 42,591-token document (a repo-doc excerpt
    with one planted line, QUARTZ-4417, at 60% depth). Save: prefill 1,082.8 s (cold read, about 39 tokens/s on average),
    write 2.7 s, file 2,083,640,219 bytes (about 49 KB per token). Question 1 on the same server: 9.0 s, 42,591 of 42,616 prompt
    tokens reused. After a restart the cache autoloaded (server ready in 5.2 s, `loaded: true`); questions 2 and 3: 8.5 s and
    5.4 s, reused 42,591 and 42,612 tokens. Answer, after restart: `QUARTZ-4417` (173 completion tokens, 26.5 s with the
    thinking included). Log: `F:\_stingray_live_caches\live40k.stgcache` (kept, 2.1 GB).
  - **Answers blank in the first three questions:** the check used `max_tokens` 40, and Qwen4's thinking used the whole
    budget. The cache matched in each case; the answer check needs a budget of about 900.
  - **Cold re-read against the cache:** 1,082.8 s prefill against 9.0 s and 8.5 s with the cache. The load time from
    a cold OS file cache is not measured (the file was still in the OS cache).
- [x] 2.5 Large-state check (live result 2026-12-17, below): `Qwen4ExpSequenceState.Export` uses one byte array, which caps a state at about 2 GB
  (around 37k tokens at the measured 53 KB per token). Chunked save and load are required (review 2026-12-12), not optional.
  - **Status 2026-12-17: code and unit tests done; the live check past the old cap is with 2.4.**
  - **Design (contracts):** a saved state is a `SavedStateBody` (engine): exactly `Length` bytes, written from a snapshot
    (`SnapshotKvState`, cheap: the QSA rows are shared and never change) or opened for reading (`OpenRead`). The byte
    layout is unchanged (version 1), so existing `.stgcache` files still load. Save: one pass hashes the state (SHA-256
    goes in the header, which precedes the state), a second writes it. Load: one pass verifies the checksum in 1 MiB
    chunks, then the engine streams the file through a bounded stream; a file replaced after the check is refused. The
    dense lane keeps byte arrays through default interface members.
  - **Evidence 2026-12-17:** `Qwen4ExpStateStreamingTests` 7 of 7 (synthetic state, no checkpoint; a streamed export
    allocates under 1% of a 16 MB state, and a mutation that builds a whole-state buffer fails that test). `SavedCacheFileStreamingTests`
    5 of 5. `CacheEndpointTests` 16 of 16. Tests.Server.Fast 796 total, 0 failed, 2 skipped; Tests.Sessions.Fast 147, 0 failed;
    Tests.ForwardPass.Fast 1333, 0 failed, 20 skipped; `Qwen4ExpStatePersistenceTests` (real checkpoint) 1 of 1 in 38 s.
  - **Past-cap live result (2026-12-17):** a 47,496-token document (the same excerpt pattern, planted line at 60%).
    The state is 2,315,984,099 bytes, above the old array limit (`Array.MaxLength`, 2,147,483,591). Save: prefill
    1,124.8 s, write 2.5 s. Restart: both caches (2.08 GB and 2.32 GB) autoloaded within 9.1 s on a fresh server. Answer
    after restart, same server type: `QUARTZ-4417`, 21.1 s, 47,496 of 47,521 prompt tokens reused, 126 completion tokens.
    The first server answered nothing for 20 minutes with a 900-token budget, and I stopped it; the cause is not found, and
    the 300-token request on a fresh server returned in 21 s. Recorded as open in the limits table.
  - **Open:** the cold-session path (`RetainedSequenceState`, `ColdSessionRuntime`) still writes whole states as bytes, so it
    keeps the same 2 GB cap (sessions lane, not saved caches). The import reads the file on the batcher thread, so a load
    blocks that model's batch for the read (once per load; decode is not touched).

## 3. Voice conversation

Goal: speak a question, hear Qwen4's answer.

- [x] 3.1 Measure the pieces first: transcription of a 10 s clip (Whisper and Parakeet) and speech for a 30-word answer
  (Kokoro), with Qwen4 loaded. Why: CPU time decides which engines give an acceptable turn.
  - **Standalone numbers, 2026-12-18 (`stingray.exe` Release CLI, no Qwen4 in memory; clip = the first 10 s of the local JFK
    sample, 16 kHz mono; `live-3-1-voice.log`, `live-3-1-voice2.log`, `live-3-1-parakeet.log`):**

    | Engine (file) | Size | Transcription or speech | Output |
    |---|---|---|---|
    | Whisper large-v3 (`whisper-large-v3.gguf`) | 2.88 GB | 26.5, 19.2, 18.7 s for the 10 s clip | exact text |
    | Whisper medium (`whisper-medium.gguf`) | 1.43 GB | 13.0, 10.9, 10.3 s | exact text, one comma |
    | Parakeet CTC 0.6B q4 (`parakeet-ctc-0.6b-q4_k.gguf`, via `stt -m parakeet`) | 0.36 GB | 1.6, 1.5, 1.4 s | lower case, no punctuation, last word "country" missing |
    | Kokoro 82M q8 (`kokoro-82m-q8_0.gguf`), 30 words, 9.95 s of audio | 0.13 GB | 11.7, 11.2, 11.2 s | 24 kHz mono 16-bit WAV |

    - **Routing finding:** `stingray transcribe` sends every GGUF to the Whisper loader, so Parakeet fails there with a
      tensor error. The variant-aware route is `stingray stt -m parakeet`.
    - **Open:** a 45-word text took 65 s for about 15 s of audio on the first attempt, and the 30-word text took 11 s. The
      difference is not explained; not investigated.
    - **With Qwen4 loaded (2026-12-18, `live-3-1-resident.log`):** the server with Qwen4 loaded by a one-token request (4.3 s;
      working set 7.2 GB, since the weights are memory-mapped and load on demand; 20 to 35 GB after real use), idle; then the same
      CLI timings: Whisper large-v3 17.6 to 19.1 s, Whisper medium 10.0 to 10.2 s, Parakeet 1.4 s, Kokoro 11.5 to 11.9 s. These
      match the standalone numbers within about a second. The voice route runs its stages one after another, so an idle resident
      model adds no contention to measure; contention with a running chat is the 7.7 case, measured there.
    - **Note:** the first resident run started the server without a request and found Qwen4 not loaded (working set 0.29 GB), so
      it was discarded and rerun with the load.
- [x] 3.2 `POST /v1/audio/chat` (multipart: audio, optional conversation id): transcribe, chat with Qwen4 (thinking off
  by default, short answers), synthesise, return the WAV plus the texts as JSON metadata. Why one route: one round trip
  for a voice client; the separate routes stay for clients that chain them themselves.
  - **Built 2026-12-18** (`Endpoints/AudioChatEndpoints.cs`, route registered with the audio routes; `AudioChatContractTests`
    4 of 4; `Tests.Server.Fast` 861 total, 0 failed, 2 skipped). The chat step runs the same `ExecuteChatAsync` as
    `/v1/chat/completions`; its response is captured and read back, so templates, thinking flags, collections and tools
    stay on one path.
  - **Decisions (AFK, recorded):** the response is JSON with `transcript`, `reply`, `audio_format` ("wav") and
    `audio_base64` (the WAV), not a bare WAV with headers. `ReplyMaxTokens` is 256. The reply's thinking is off. The voice is
    Kokoro's `af_heart`. Transcription uses the catalog's default (`whisper-base`, installed here by `stingray setup -t
    transcribe -y`), not the larger models measured in 3.1: speed over accuracy for a voice turn.
  - **Limits:** `conversation_id` is echoed, not kept. There is no history between turns; a multi-turn voice client needs
    the sessions route. Only WAV uploads, as the existing transcription route. No speech or no model returns 422 or 503;
    no chat turn runs then.
  - **Live, 2026-12-18 (`live-3-4-stages.log`; Qwen4 Q4_K_M resident, the 10 s JFK clip, whisper-base):** three runs of about
    102 s each: transcribe 0.97 to 2.34 s, reply 9.0 to 11.5 s, speak 90.6 to 92.4 s, for a reply of 22.1 s of audio. The
    spoken reply transcribes back as the reply (the word "country" comes out as "jontry").
  - **Correction:** the first live numbers for this route (11 s a turn, 23.9 s of audio, speech stage 0.2 s) were **wrong**. The
    route spoke with `new KokoroPipeline()`, which has no weights loaded, and the audio was garbled (it transcribed as "[Music]").
    The same bug was in `/v1/audio/speech`. Both now open Kokoro with the installed model and voice (`KokoroSpeech.Open`, as
    `stingray speak` does); a missing install is a 503 `model_not_installed`.
  - **Open, speed:** Kokoro takes about 4 times real time on a reply of this length (22 s of audio in about 91 s). The CLI's
    30-word run took 11 s for 10 s of audio, and its 45-word run took 65 s for about 15 s. The speech stage now dominates a turn.
    Performance is out of scope for this item (the owner's instruction), so it is recorded, not fixed.
  - **Tests:** the fake-engine tests (3.4) are built; see that item. Sentence-by-sentence speech (3.3) is not, so the reply is
    spoken only after the whole answer.
- [x] 3.3 Sentence-level streaming: synthesise each finished sentence while Qwen4 writes the next, so speech starts
  after the first sentence instead of the whole answer.
  - **Built 2026-12-18:** `POST /v1/audio/chat` with `stream=true` (multipart). The chat runs in its own task with
    `stream: true`, and its SSE output goes into a `SentenceTap` (`AudioChatStreaming.cs`), which splits the text into
    sentences as they complete. The route is the only writer of the client's response. Events: `transcript`, then one
    `sentence` per sentence (`index`, `text`, `audio_base64` WAV, `audio_seconds`) as each is spoken, then `done` (`reply`,
    `sentences`); `error` if speech fails mid-turn. A refused chat before any text keeps its status.
  - **Splitting rule:** `.`, `!` or `?` followed by whitespace ends a sentence, and closing quotes or brackets may sit between
    the mark and the space (`country."`). A blank line ends a paragraph. `3.5` does not split.
  - **Tests:** `AudioChatStreamingTests` 3 of 3: sentences across chunk boundaries, in order, each spoken once with the chat's
    voice; numbers do not split; a closing quote and a line break end a sentence. Mutation check: a splitter that never ends a
    sentence early fails the first two tests. `Tests.Server.Fast` 888 total, 0 failed, 2 skipped.
  - **Live, 2026-12-18 02:25 (`live-3-3-stream2.log`; Qwen4 loaded by the request, whisper-base, Kokoro):** transcript at 6.6 s;
    the first sentence is spoken and sent at 10.6 s (2.3 s of audio); the reply's six sentences finish at 33.5 s. The
    non-streamed route for the same question took about 100 s. (The first live attempt split the reply only at the end, which
    is what the closing-quote and blank-line rules fixed: its third "sentence" was 343 characters and came out at 85.7 s.)
  - **Open:** the first sentence waits for Qwen4's first tokens, which is most of the time to first audio (about 4 s here after the
    transcript). The Kokoro speed (about 4 times real time on long sentences, see 3.2) is the other limit.
- [x] 3.4 Tests: fake ASR, LLM and TTS; live: a recorded question, timings per stage.
  - **Built 2026-12-18:** the route takes its speech engines through `IVoiceEngines` (`VoiceEngines.cs`; the default is the
    catalog Whisper and `KokoroSpeech`). `AudioChatServiceTests` 3 of 3 with a fake transcription, a scripted chat and a fake
    speech engine: the transcript reaches the chat, the reply reaches the speech with voice `af_heart`, the answer carries both
    texts, the WAV and the stage timings; non-speech is 422 with no chat turn; a missing transcription model is 503 with nothing
    else run. Mutation check: speaking the transcript instead of the reply fails the test; restored and passing.
    `AudioChatContractTests` 11 of 11 (the level gate and the non-speech notes included), `KokoroSpeechTests` 1 of 1.
    `Tests.Server.Fast` 885 total, 0 failed, 2 skipped.
  - **Live timings:** see the 3.2 entry (the stage split: transcribe, reply, speak, and the speech stage dominates).

## 4. Branching conversations

Goal: from one point in a conversation, try several continuations without re-reading the shared part.

- [x] 4.1 Check what the sessions API's checkpoint, rollback and tree already do with a Qwen4 session (they were written
  for the dense lane). Why: build on it rather than beside it.
  - **Read 2026-12-17 (code, not yet live):**
    - **Sessions can start for Qwen4** in batching mode: `EnableSessions` with a `ContinuousBatchingEngine` creates a
      `HotSessionRuntime` (`InferenceEngineLoader.cs`, `BuildLoadedEngine`). The "dense lane only" refusal
      (`ForwardPassSelection.cs`, around line 373) checks flags the planner never sets (`SessionsPathSupported`,
      `BatchingSupported`, `IsConcreteCpuDensePass` keep their defaults of true), so it does not refuse Qwen4. Not yet tested
      live with `EnableSessions` on.
    - **Checkpoint** (`POST /v1/sessions/{id}/checkpoints`): a token cursor; it does not depend on the cache type.
    - **Rollback** (`POST .../rollback`): Qwen4's cache rewinds only to position 0 or to its one turn-start snapshot
      (`Qwen4ExpBatchedForwardPass.cs`, `CanRewindTo`). An older checkpoint returns 409 `session_rollback_conflict`. So
      rollback reaches the current turn boundary only.
    - **Tree** (`GET .../tree`): reads the session's tree; it does not depend on the cache.
    - **Fork already exists in the Sessions layer:** `HotSessionRuntime.Fork(parent, count)` (`Sessions/HotSession.cs`, line
      1018, inside `HotSessionRuntime`, which starts at line 815) branches through `CapturePrefix` and `ForkPrefix`, which
      Qwen4 implements as a state clone (`Qwen4ExpBatchedForwardPass.cs`, around line 88-98). No HTTP route exists (no `/fork`
      in `Server`). The comment at `SessionEndpoints.cs` line 61 is correct; the method does exist.
    - **Consequence for 4.2:** a fork from the current turn needs a route and a test, not new engine code. A fork from an
      older checkpoint is not available for Qwen4 (the same rollback limit). The clone cost is the fixed part (about 118 MB,
      `KvBytesPerToken` and fixed bytes from the Core test) plus about 57 KB per token of context, so about 570 MB at 8k
      (an estimate; the live fork timing in 4.3 measures it).
- [x] 4.2 `POST /v1/sessions/{id}/fork` (from the current turn or a checkpoint): a new session sharing the saved state
  (deep copy of the Qwen4 state, about 100 MB). Then the existing turn route runs each branch.
  - **Built and tested 2026-12-17:** `SessionEndpoints.Fork` (`POST /v1/sessions/{sessionId}/fork`, 201 with
    the branch's session, 404 for an unknown session, 409 `session_fork_conflict` when the parent is busy or its backend
    cannot fork). One branch per call; two branches are two calls. In multi-model mode the branch takes its own handle on
    the parent's model, so the model stays resident for it. **Not offered: a fork from an older checkpoint.** Qwen4 rewinds
    only to its turn start (see 4.1), so a checkpoint fork would be a rollback first, which changes the parent.
    **Tests:** `SessionForkTests` 2 of 2 (`Tests.Server.Fast`): an unknown session is 404, and each branch equals a cold run of
    its own history (the fake's next token depends on the whole history, and prompts tokenise per character, so the two
    continuations differ). **Mutation check:** the fake's fork made to return an empty history fails the equality test;
    restored and passing. `Tests.Server.Fast` 846 total, 0 failed, 2 skipped.
    **Not covered yet:** the multi-model branch (a second model handle per branch), and the 409 path with a backend that
    cannot fork.
- [x] 4.3 Tests: fork, two different turns, each equal to a cold run of the same history; live timing of a fork at 8k.
  - **Fast tests done 2026-12-17** (`SessionForkTests`, see 4.2). **Live done 2026-12-17:** timing and equality below.
  - **Live at 8k, 2026-12-17 22:51 (`live-4-3-fork8k.log`; Qwen4 Q4_K_M, sessions on, batching 2, context 16,384, 12 threads):**
    a parent session took a 25,000-character excerpt of the repo docs as its first turn (about 8k tokens by the 3.18 characters
    per token estimate; the real count was not read back). The turn took 156.7 s. **Fork: 0.04 s, 201 Created.** Each branch
    turn then took 2.7 s (16 tokens), so the branch did not re-read the excerpt. The branch and the parent, asked different
    questions, gave different answers.
    **Equality with a cold run of the same history (`live-4-3-cold8k.log`, 2026-12-17 23:00 to 23:03):** two cold sessions,
    each run as the excerpt turn then one question, sequentially. Cold A (excerpt, then question A) gave the same 16 tokens as
    the branch: **equal**. Cold B (excerpt, then question B) gave the same 16 tokens as the parent after the fork: **equal**.
    The excerpt turns took 155.3 s and 150.4 s; the second turns 2.5 s each.
    **Note:** the first attempt returned 404 on the fork. The copy of the server binary used there was built at 21:33, before
    the fork route existed. The run was repeated on the current build.

## 5. All-in-one local RAG

Related OpenTail repositories (read 2026-12-12): **OpenTail.Dolphin** already reads files, web pages, CSV, email, SQL,
drives and inboxes into normalised documents, and its Memory packages do governed retrieval (SQLite FTS5 keyword search,
a `Microsoft.Extensions.VectorData` backend that takes the caller's embedding model, `HybridRetriever` with rank fusion
and optional re-ranking). **OpenTail.Orca** is an MCP server that exposes modules (files, SQL, web, email, calendar ...)
with a per-call run / wait-for-a-person / deny policy. Both are under a proprietary commercial licence, so Stingray
must not take a package dependency on them ([licensing notes](../3-product-and-runtime/2026-12-12-licensing-notes.md)); the integration is over protocols: Stingray's `/v1/embeddings` and
`/v1/rerank` serve as Dolphin's embedding and re-ranking model, and Stingray's tool runtime (1.0) can call Orca's tools
as an MCP client. Item 5.2 (an in-server index) stays the small built-in option for users without Dolphin.

Goal: index documents and answer questions about them with Qwen4, in one server.

- [x] 5.1 Measured 2026-12-12 in one server with Qwen4 Q4_K_M (12 threads): embeddings with bge-m3 Q8_0
  (F:/_models, 1,024 dims): 164 chunks of 1,200 characters (73,793 tokens) in 108.3 s, about 680 tokens/s. Rerank with
  gte-reranker-modernbert-base f16 (H:/_models): 50 chunks in 21.1 s, then 18.3 s (about 2.7 chunks/s); server working set
  1.1 GB with Qwen4 memory-mapped. bge-reranker-v2-m3 GGUF (an XLM-RoBERTa cross-encoder) is not supported: it fell
  through to the bi-encoder path and ended the request with an empty 500; it now answers with a JSON error naming the
  cause and the supported kinds. Supporting XLM-RoBERTa cross-encoders is open (a bigger reranker family).
  Consequence for RAG: rerank about 20-30 candidates per question (about 10 s), not hundreds.
- [x] 5.2 A small in-server index: `POST /v1/collections/{name}/documents` (chunk, embed, store on disk),
  `POST /v1/collections/{name}/query` (embed, nearest chunks, rerank).
  - **Status 2026-12-17: endpoints built and tested with fake encoders; the live check with the real models is with 5.4.**
  - **Routes:** `POST /v1/collections/{name}/documents` (body `{"documents":[{"name","text"}]}`, creates the collection on
    first use); `POST /v1/collections/{name}/query` (body `{"query","top_k","top_n"}`); `GET /v1/collections`;
    `GET /v1/collections/{name}` (adds `document_names`); `DELETE /v1/collections/{name}`;
    `DELETE /v1/collections/{name}/documents/{document}` (catch-all, so names may contain `/`).
  - **Decisions (recorded, change any of them later):**
    - Models: the server's `STINGRAY_EMBEDDING_MODEL` and `STINGRAY_RERANK_MODEL`, the same settings `/v1/embeddings` and
      `/v1/rerank` use. No new environment variable.
    - Chunks of 1,200 characters with 150 overlap (the 5.1 measurement), never splitting a surrogate pair; whitespace-only
      chunks are dropped.
    - Query: the 50 nearest chunks by cosine (`top_k`, default 50), reranked to the best 5 (`top_n`). Without a reranker the
      answer says `"reranked": false` and carries cosine scores. The default was 20 until 2026-12-17: on the live check
      (ten questions, repo docs) 20 left the expected file out of the top 5 for one question (Q1, native context). The
      reranker ranked that file first once the pool was 200, and a retrieval-only sweep gave 9 of 10 at 20 and 10 of 10
      at 50. Reranking 50 costs about 18 s on this CPU (2.7 chunks/s).
    - A collection is bound to its embedding model (file name and size), dimensions and chunk settings. Adding documents
      or querying with another model answers 409; the check runs before any embedding time is spent.
    - File: `<name>.stcol` in `CollectionsDirectory`, or `_collections` beside the model. Binary layout, version 1, written
      whole to a temp file and moved into place; read whole on each request (the collections here are small).
    - Limits per request: 100 documents, 2,000 chunks, embeddings in batches of 32. Document names are labels: 1 to 256
      characters, no control characters.
    - Errors: 400 for bad input, 404 for a missing collection or document, 409 for a model or settings mismatch, 501 with
      the setting named when no embedding or reranking model is configured, 500 for a damaged file.
  - **Evidence 2026-12-17:** `CollectionChunkerTests` 4 of 4; `CollectionEndpointTests` 13 of 13 (ingest and query with the
    right document first, restart, model mismatch 409, replace, delete, names, no embedder 501, duplicate names, damaged
    file 500, embedder failure 501, batching). Mutation checks: breaking the model check fails the mismatch test; removing
    the surrogate guard fails the chunker test. Both restored. `Tests.Server.Fast` 813 total, 0 failed, 2 skipped.
  - **Not yet:** the query on the real models (bge-m3 and the reranker) and the chat use (5.3); the endpoints load each
    collection whole, which is fine for the sizes measured in 5.1 (164 chunks) but not for a library.
- [x] 5.3 Use from chat: `"stingray_collection": "name"` retrieves and inserts the top chunks with their sources before
  the answer. Why: the same opt-in pattern as 1 and 2.
  - **Status 2026-12-17: built and tested with fake encoders; the live check on Qwen4 is with 5.4.**
  - **Request:** `"stingray_collection": "<name>"` and optional `"stingray_collection_top_n"` (1 to 50, default 5). The
    query is the last user message's text (a multimodal message uses its text parts).
  - **What the model sees:** a system message inserted just before the last user message: "Answer the question from these
    excerpts of the collection '<name>'. When you use one, name its document in square brackets. If the excerpts do not
    answer the question, say so.", then each chunk as `[n] <document> (chunk <i>):` and its text. The excerpts come from
    the same query as `/v1/collections/{name}/query` (20 nearest, reranked to `top_n`).
  - **Response:** a non-streamed answer carries `"stingray_sources": [{collection, document, chunk_index, score}]`, which
    is empty when nothing matched. A request without the field is unchanged.
  - **Errors:** 404 for an unknown collection (no answer is made), 400 for a bad name, a `top_n` out of range, or no user
    text, 409 for a model mismatch, 501 when no embedding model is set.
  - **Limit:** a streamed answer does not carry `stingray_sources` yet; the excerpts still reach the model.
  - **Evidence 2026-12-17:** `CollectionChatTests` 6 of 6 (the excerpt comes before the question in the prompt; sources
    listed with the right collection and document; a request without the field is untouched; cosine scores without a
    reranker; unknown collection 404 with no answer made; `top_n` 0 is 400; no user text is 400). Mutation check: placing
    the excerpt after the question fails the ordering test; restored. `Tests.Server.Fast` 819 total, 0 failed, 2 skipped.
- [x] 5.4 Tests: contract tests with fake encoders; live: a folder of the repo's docs, ten questions, check answers
  cite the right files. **Done 2026-12-17 on a fresh set of ten (run 3, below). Closed with one recorded limit: the first set's
  chunk-level miss (run 2, Q7) is not fixed. A pool of 50 cannot reach that chunk; a larger pool or lexical match is the
  next step if it recurs on other questions.**
  - **Contract tests:** done with 5.2 and 5.3 (`CollectionEndpointTests` 13, `CollectionChatTests` 6, `CollectionChunkerTests` 4).
  - **Live setup:** Qwen4 Q4_K_M as chat, bge-m3 Q8_0 (`F:\_models\bge-m3-Q8_0.gguf`) for embeddings, gte-reranker-modernbert
    f16 (`H:\_models\gte-reranker-modernbert\...`) for rerank. Collection `repo-docs`: all 72 files in `docs/models` and
    `docs/reference`, 756,429 characters, 747 chunks, ingest 466 s. Chat with `stingray_collection`, `top_n` 5,
    `enable_thinking` false, `max_tokens` 300.
  - **Ten questions** (facts taken from the docs and checked by grep; the expected file is in brackets): native context
    length [qwen4.md]; the image and video input setting [qwen4.md]; disk per 1,000 tokens [qwen4.md]; the default disk
    budget [qwen4.md]; the MCP config setting [qwen4.md]; the status of `STINGRAY_COLLECTIONS_DIR` [env-var-inventory.md];
    the CPU threads in the server example [qwen4.md]; the setting for several conversations [qwen4.md]; what a cache
    records to check the model [qwen4.md]; the ModernBERT reranker file [embeddings-encoders.md].
  - **Run 1 (candidate pool 20):** retrieval 9 of 10 (Q1 missed the file). Answers: 7 clearly correct, 1 hedged, 2 wrong.
    The keyword check said 9 of 10, which was wrong for Q7: the answer contained "12" but denied there was a server example.
  - **Diagnosis:** the reranker only sees the 20 nearest chunks by cosine, and the right chunk was not among them. At a
    pool of 200 the reranker ranked the Q1 chunk first. Retrieval-only sweep: pool 20, 9 of 10; pool 50, 10 of 10. The
    default is now 50 (commit `45f33831`).
  - **Run 2 (pool 50):** retrieval 10 of 10 at file level. Answers: Q1 correct (1,048,576, cites qwen4.md); Q2, Q4, Q5,
    Q6, Q8, Q9, Q10 correct with the right file cited; Q3 partly right (it gives 55 MB per 1,000 tokens, which the page
    gives for the prefix-cache memory, and an estimate of 53 to 55 MB per 1,000 tokens from 455 MB for 8,204 tokens; it
    says the disk figure is not stated); Q7 wrong (retrieved qwen4.md, but the chunk with the server example is not
    among the top 5: at a pool of 200 it ranked first, so the cosine pool is still the limit for that chunk).
  - **Open:** Q7 is a chunk-level miss at pool 50. Options, not chosen yet: a larger pool (100 costs about 35 s of
    reranking per question), a lexical match on the setting names (names like `STINGRAY_CPU_THREADS` are exact strings),
    or smaller chunks. Before choosing, write ten fresh questions on other files, so the choice is not fitted to these
    ten. Closing 5.4 needs that second set run with the same checks.
  - **Keyword checks are weak** (a bare "12" or "50" passes). The answers were read by hand for these results.
  - **Run 3, fresh set of ten (pool 50, same collection, same chat settings), 2026-12-17 13:47 to 14:02:** questions on
    other files, facts checked by grep before the run: the BGE-M3 size [embeddings-encoders.md]; the bge-reranker-v2-m3
    size [embeddings-encoders.md]; the command that pulls a GGUF from Hugging Face [061-coverage-tooling.md]; the default
    `--ctx-size` [cli-option-inventory.md]; the default quantisation of `stingray pull` [061-coverage-tooling.md]; the gpt-oss
    weights format [gpt-oss.md]; the variable that keeps StrictSequential prefill as a control
    [adr-0002-hybrid-gdn-mtp-chunked-prefill.md]; the work not to delegate [delegating-to-a-smaller-model.md]; whether MTP
    is a numerical reason to disable prefill [adr-0002]; the gpt-oss admission date [gpt-oss.md].
    **Result: retrieval 10 of 10 at file level; all ten answers correct on reading, each citing the expected file.** One
    caveat: Q4 lists `--ctx-size` twice in the inventory (2048 as the default, and 0 as model default on another row), and the
    answer reports both. Retrieval took 14 to 24 s and each answer 56 to 86 s, with `enable_thinking` false.
  - **Open, not closed by run 3:** the chunk-level miss in run 2 (Q7: the server-example chunk outside the top 5 at a pool of
    50). The options listed above (larger pool, lexical match on setting names, smaller chunks) are still open, and the next
    fresh set should decide which one is needed.
  - **Pool sweep, 2026-12-18 (query only, same collection, `sweep-pool.log`, `sweep-q7-200.log`; no ingest, no chat).** Run 2's ten
    questions at pool 50 and pool 100, top 5. "File" = the expected file in the top 5; "answer chunk" = a top-5 chunk from that file
    containing the expected text.
    - Pool 50: file 10 of 10; answer chunk 9 of 10 (Q7 no), about 14 to 25 s per query.
    - Pool 100: file 10 of 10; answer chunk 9 of 10 (Q7 no), about 27 to 36 s per query. **Pool 100 does not fix Q7.**
    - Pool 200, Q7 only: answer chunk first (the qwen4.md chunk 2 holding `STINGRAY_CPU_THREADS=12`), 74 s. Works, but about four
      times the pool-50 latency, so a larger pool is not the default.
    - **The lexical option as written cannot fix Q7.** Q7 asks "How many CPU threads does the Qwen4 server example use?" and never
      names `STINGRAY_CPU_THREADS`; the answer is a `STINGRAY_CPU_THREADS=12` line in a bash block. A match on identifiers in the
      query finds nothing for it. A keyword-scored candidate pool (BM25 over the stored chunk text) could reach it, because the words
      "CPU" and "threads" are in the chunk. Selectivity was a concern: 11 of the repo's model and reference docs contain both words.
      **Built and measured below (2026-12-18): it reaches Q7, and the other questions did not move.**
    - Smaller chunks are not tested (they need a re-ingest).
    - **Keyword pool, built 2026-12-18 (features plan 5.4; commit with this entry).** `lexical_pool` on
      `POST /v1/collections/{name}/query` (and on chat's `stingray_collection`): BM25 over the stored chunk text adds up to that many
      chunks to the reranker's candidates, beside the nearest `top_k`. A keyword is a letter, digit or underscore run, lowercase, with
      stop words dropped; an identifier with underscores also counts as its parts (`STINGRAY_CPU_THREADS` gives `cpu` and `threads`).
      It applies only when a reranker orders the hits. `KeywordIndex` (BM25, k1 1.2, b 0.75) and `CollectionRetrieval.QueryAsync`.
      - **Measured** (`sweep-kw.log`; query only; top_k 50, top 5; keyword pool 0 against 20; ingest not repeated):
        - Run 2's ten questions: answer chunk in the top 5 **10 of 10** with the pool (9 of 10 without; Q7 now ranks 1st, 23.6 s).
          No other question changed rank. Average 17.1 s without the pool, 20.9 s with it.
        - A fresh ten (`fresh-1` to `fresh-10`, facts grep-checked in `docs/models`: Kokoro, Whisper, FLUX, Z-Image-Turbo,
          DeepSeek-OCR): answer chunk in the top 5 **10 of 10** both ways, with the same ranks (eight at 1st, two at 2nd). Average
          18.1 s without, 20.5 s with.
        - So the pool fixed the one measured chunk-level miss and changed no other ranking in 20 questions, at about 2 to 4 s more per
          query.
      - **Default chosen from these numbers: 20** (`DefaultLexicalPool`), on for the endpoint and for chat. `lexical_pool: 0` turns it
        off. The sample is 20 questions with one known miss; 20 is not tuned beyond the one measurement.
      - **Chat answers, measured 2026-12-18 (`chat-kw-answers.txt`, `chat-kw.log`; run 2's ten questions through
        `stingray_collection`, default pool 20, top_n 5, thinking off, max_tokens 300):** the source file is cited for 10 of 10 and the
        expected text is in the answer for 10 of 10, but the keyword check is weak, so each answer was also read. On reading, 10 of 10
        are correct. Q7 now answers 12 CPU threads from `qwen4.md` (run 2's chat answer was wrong). Q3 is partial, as in run 2 (it gives
        the 55 MB per 1,000 tokens prefix figure and about 53 MB per 1,000 tokens on disk, and says the disk figure is not stated).
        Q2's ffmpeg line and Q4's HTTP 507 are not checked against the docs. 60 to 83 s per answer.
      - **Not measured:** other collections; larger collections (the repo collection is 747 chunks); queries with no identifier at all,
        where BM25 finds little; chat with the pool off (the chat route has no field for it, so the comparison is against run 2's record).
      - **Tests:** `KeywordIndexTests` 5 of 5; `CollectionEndpointTests` 20 of 20 (the pool off gives the cosine answer; the field omitted
        uses the default; the pool adds the keyword chunk and the reranker picks it; no reranker means no change; 400 outside 0 to 50).
        `Tests.Server.Fast` 925 total, 0 failed, 2 skipped.
      - **Q7 is closed as a retrieval miss for this set.** The 5.4 limit above still stands for chunks that share no keyword with the
        question.

## 6. See and edit images

Goal: give Qwen4 a picture and an instruction; get an edited picture.

- [x] 6.1 Expose img2img on the server image route (`/v1/images/edits`, which answers 501 today): input image,
  prompt, strength; SDXL first (it has img2img), FLUX/Z-Image after checking their pipelines.
  - **Built 2026-12-18.** `POST /v1/images/edits` (multipart: `image` PNG or JPEG, `prompt`, optional `strength` 0 to 1,
    default 0.75, `seed`, `response_format` b64_json only, `n` 1 only). The picture is made at the input's own size, which must
    be 256 to 1536 on each side in multiples of 64 (the generation route's rule). No image model: 501; a non-SDXL checkpoint:
    501 (`EditAsync` is SDXL only; FLUX and Z-Image img2img are not wired, recorded as the open part of this item).
  - **Three bugs found and fixed on the way (all img2img had never produced an image before):**
    1. `VaeEncoder` skipped `quant_conv` (a 1x1 conv after `conv_out`). Both checkpoints have it.
    2. The shortcut key check tested the base name, so CompVis checkpoints (`nin_shortcut`) failed to load; fixed.
    3. `VaeEncoder` disposed the shared checkpoint it was given, so the denoising that followed read a closed file. All five
       img2img pipelines were affected. Fixed: the encoder closes only a loader it opened.
    4. The noise was `sigma_max` times too strong: `CreateInitialLatents` is already scaled by the largest sigma, and the
       img2img callers passed it to `CreateNoisyLatent`, which expects unit noise. Fixed with `CreateUnitNoise`, used by both
       img2img pipelines (SDXL and SD 1.5).
  - **Check:** a round trip (encode the bicycle picture, decode it with the SD 1.5 VAE) returned the bicycle, which is what
    isolated bug 4 to the noise, not the encoder. SD 1.5 via the CLI at strength 0.4 keeps the bicycle and the wall
    (`cli-sd15-s04b.png`).
  - **Live, SDXL-Turbo, 2026-12-18 (`live-6-1-s04.log`, `draw-edit-s04.png`):** the bicycle picture at strength 0.4 with "make
    it night, with the street lamps on and the sky dark blue": 84 s; the bicycle and the wall are kept, the picture is posterised
    and warm-lit, and it does not read as night at this strength. At 0.6 (`draw-edit-final.png`, 77 s) the scene changes into a
    street with lamps and an orange-red sky, and the bicycle is gone. **The "night" result is not achieved**; the edit works.
  - **Tests:** `OtherEndpointParameterTests` (the route's refusals, including a 1x1 PNG below the size rule), `ImgToImgNoiseTests`
    3 of 3 (unit variance; the start-sigma blend; the text-to-image noise is scaled, so it must not reach the blend).
- [x] 6.2 In chat (with 1): when the user attaches an image and asks for a change, Qwen4 (vision) writes the edit prompt
  and calls `edit_image`, which the server runs like `generate_image`.
  - **Unprompted, after the tool description was made explicit (2026-12-18 02:43, `live-6-2-unprompted2.log`):** with
    "make this picture look like night ... Use the tool to change it", Qwen4 called `builtin__edit_image` on its own, with
    "make it night, with the street lamps on" and strength 0.75 (89 s), and the answer carried the text and the picture. The
    earlier unprompted attempt, before the description change, did not call it. **Sample size is one run on each side**, so this
    is a single success, not a rate; the item is ticked on that result and should be rechecked over more runs.
  - **Built 2026-12-18:** the built-in source offers `builtin__edit_image` (prompt, strength 0 to 1, default 0.75) beside
    `generate_image` when an image model is set. The request's attached pictures (its `image_url` data URLs) are collected
    per request (`ImageAttachments.Input`, decoded by `ServerToolLoop.InputImages`); the tool edits the first one at its own
    size (256 to 1536, multiples of 64) with the 6.1 route's code, and the edit goes to the answer's content parts.
  - **Vision works:** one still picture in a chat turn, Qwen4 describes it correctly (the bicycle and the brick wall;
    `live-6-2-vision.log`, 40 s).
  - **Live, 2026-12-18 (`live-6-2-explicit.log`, `draw-edit-tool.png`):** with the instruction naming the tool, Qwen4 called
    `builtin__edit_image` with "make this picture look like night, with the street lamps on"; the edit took 86.5 s; the answer
    is text plus one image part, and the reply describes the night scene. **The picture kept no bicycle** at the default
    strength of 0.75, which is a strong edit. The model did not pass a strength.
  - **Not yet:** 0 of 1 unprompted attempts called the tool. With the request "make this picture look like night ... Use the
    tool", Qwen4 answered in text and invented a stock-photo link (`live-6-2-raw.log`, `raw-response.json`). The item stays open
    until the model calls the tool on its own.
  - **Limits:** the input picture has to reach the default engine (vision in batching mode is refused, 7.6), so this runs
    without `STINGRAY_MAX_BATCH`. Tests: `BuiltInImageSourceTests` 17 of 17 (the edit tool's refusals; the input picture
    extraction), `Tests.Server.Fast` 894 total, 0 failed, 2 skipped.
- [x] 6.3 Tests: route contract tests; live: a photo plus "make it night", record time and result.
  - **Done 2026-12-18:** the route contract tests (6.1) and the live run (84 s, the result as recorded under 6.1). The
    "night" result is weak at strength 0.4 and absent at 0.6; the item asks for the result, and that is what is recorded.

## 7. Qwen4 test matrices and long context (review 2026-12-12)

- [x] 7.1 Structured output: strict JSON schema (nested objects, enums, arrays), typed tool arguments, streamed tool
  calls, multi-step tool use; on chat, Anthropic and Responses, live on Qwen4.
  - **Status 2026-12-17: mostly built before this plan; not yet verified live.** What already exists: the JSON schema
    is compiled to a grammar that masks tokens (`JsonSchemaOutputConstraint`, `JsonSchemaGrammarCompiler`); the core tests
    cover required keys, ordered and unordered properties, nested objects, enums, arrays of objects, null, Unicode and
    escapes (`JsonSchemaGrammarMaskerTests` 22 and `JsonSchemaOutputConstraintTests` 15); the endpoint tests cover the
    response_format cases (`JsonSchemaResponseFormatEndpointTests`, 8); tool arguments are coerced to the schema's types
    (`ToolCallArgumentCoercion`); server tools run in a loop (`ServerToolLoop`); streamed tool arguments are behind
    `STINGRAY_STREAM_TOOL_ARGUMENTS`, off by default.
  - **Live on Qwen4, 2026-12-17 (greedy, one sample each, checked by parsing and validating the output, not by keyword):**
    - chat `response_format` json_schema (nested array of objects, enum, required keys): valid; title, year, enum genre
      and two cast items with name and role. (`live-7-1.log`)
    - chat tool call with an integer and a string argument: `{"seconds":90,"label":"tea"}`, integer 90. Not streamed.
    - chat streamed tool call with `STINGRAY_STREAM_TOOL_ARGUMENTS=1`: five argument fragments, joined into the same valid JSON.
  - **Responses had no structured output (found 2026-12-17).** Added `text.format` json_schema (`ResponsesStructuredOutput`):
    the schema compiles to the same grammar constraint chat uses. A schema with tools is refused with a 400 (not silently
    dropped), and so is a schema without a model vocabulary or without a schema. `json_object` adds no constraint, as on chat.
    Tests: `ResponsesStructuredOutputTests` 9 of 9.
  - **Found live and fixed: thinking on gives no output under a schema.** On the Responses route the first live call
    returned `output_tokens: 0` with an empty message (thinking is on by default for Qwen4, and the grammar allows only the
    opening of the JSON). **Decision:** schema output turns thinking off. On the Responses route, which has no per-request
    flag, the server decides. On chat, a request with no thinking flag is served with thinking off; an explicit
    `enable_thinking: true` (or a reasoning effort other than off) with a schema is refused with a 400 that says why.
    Chat with thinking on was not measured live (the fix was written from the Responses result and the chat tests cover the
    refusal). Live after the fix, Responses: valid JSON in 9.8 s, with the same checks as chat.
  - **Tests:** `Tests.Server.Fast` 828 total, 0 failed, 2 skipped. Mutation check: removing the constraint line on the
    Responses route fails the attach test; restored.
  - **Live on Qwen4, 2026-12-17, the remaining three (one greedy sample each):**
    - Anthropic `/v1/messages`, forced `tool_choice` on `set_timer`: a `tool_use` block with input
      `{"seconds":90,"label":"tea"}`, 90 an integer. Its tool arguments go through `ToolGrammarHelper` (schema-constrained).
    - Two-step tool use on chat: the tool call, then a `tool` message with the result, then the final answer "The timer for
      tea is set." (finish `stop`).
    - Responses with a function tool: a `function_call` with arguments `{"seconds":90,"label":"tea"}`, 90 an integer.
    (`live-7-1-tools.log`.)
  - **7.1 status:** each route, each path (schema, typed tool call, streamed tool call, two-step tool use, Responses schema and
    Responses tool) has one live pass on Qwen4. Each is a single greedy sample, not a rate. Server-side multi-step tool use
    (the MCP tool loop) was measured live earlier (commit `63dcb434`). Anthropic has no `response_format`; its structured
    output is the forced tool call.
- [x] 7.2 Reasoning effort xhigh/high/low/off switched between requests in one conversation (state stays exact), with
  streaming and tool calls.
  - **Status 2026-12-17: effort works live on Qwen4 without tools; xhigh needs a thinking cap; tool calls with effort not yet
    checked.** Infrastructure already existed: the template's accepted efforts are probed, and a requested value maps to the
    nearest accepted one (`ChatTemplate.NormalizeReasoningEffort`).
  - **Live, 2026-12-17 (greedy, one sample per row; reasoning tokens from `usage.completion_tokens_details`):**
    - Four turns in one conversation, effort low then high then off, then a streamed xhigh: 391, 400, 80, 240, all correct
      (`live-7-2.log`). The state carried across the effort changes.
    - One reasoning-heavy train question at each effort (answer 17:28): off 0 reasoning tokens; low 235; medium 387; high 387;
      xhigh did not finish (3,000 completion tokens, all reasoning, `finish_reason` length, no answer in 342 s).
      Medium and high gave identical output and counts, so the template seems to accept fewer levels and medium normalises
      to high (not checked in the template source).
    - Follow-up: xhigh with `max_thinking_tokens` 1500 gave the answer 17:28:14 with 1,500 reasoning tokens (`stop`), so the
      cap holds and the answer follows it.
    - `off` answers in the content, not in a thinking block: the reply bolded 17:25 first, then corrected to 17:28. The final
      answer was right; the first bold answer was not.
  - **Decision, open for the owner:** xhigh with no thinking cap can exhaust a 3,000-token budget without answering. Options:
    a default `max_thinking_tokens` for xhigh, or leave it to the client. Not changed yet; the client-side cap works.
  - **Tool calls with the effort switched, 2026-12-17 (`live-7-2-tools.log`, `live-7-2-stream.log`):** one conversation with
    a timer tool. Turn 1 at low: `{"seconds":90,"label":"tea"}`, reply after the tool result "Timer set for 90 seconds
    labeled tea". Turn 2 at high, same conversation: `{"seconds":30,"label":"egg"}`, reply correct. Turn 3 at low, streamed,
    `STINGRAY_STREAM_TOOL_ARGUMENTS` off: one fragment, valid JSON. Streamed at high with the switch on: five fragments,
    `{"seconds":45,"label":"toast"}`. Reasoning on these simple calls was 2 to 3 tokens.
  - **Note:** with the switch off (the default), a streamed tool call arrives as one fragment. The switch changes streaming
    granularity, not the arguments.
- [x] 7.3 Video input live check on a real clip (the route exists; needs ffmpeg).
  - **Live 2026-12-17 (Qwen4 Q4_K_M with `STINGRAY_MMPROJ` set; default engine; ffmpeg on PATH; greedy, `enable_thinking` false):**
    real footage from the local CogVideo examples (`examples/`, git-ignored), 6.1 s, 720×480 H.264, sent as a base64
    `video_url` data URL with one text question.
    - `train_running.mp4` (577 KB): "A red, white, and blue London Underground train ... at a platform". A
      mid-clip frame confirms it: the roundel and the platform are in view. Correct.
    - `kitten.mp4` (882 KB): "A black and white cat is walking towards the camera across a grassy field ... small white
      flowers." A mid-clip frame confirms the cat and the clover. Correct.
    - Time: 102 s and 115 s per clip (frame encoding and prefill; not decode).
    - `usage.prompt_tokens` was 36 for both clips, so the video frames are not counted in usage. This matches the image
      counting gap noted in `qwen4.md` (one token per image); a client cannot read the real prompt size from usage.
    - Working set after the two clips: 19.7 GB.
    - Log: `live-7-3-video.log`.
- [x] 7.4 Long context: 64k, 128k measured; 256k declined by owner 2026-12-17 (see the 128k notes below). 64k, 128k, 256k: prompt reading, decode, RAM, saved-state size, retrieval accuracy. Ceiling on
  this machine: at about 53 KB of state per token, 1M tokens needs about 53 GB beside the 31 GB model, more than 64 GB
  of RAM; the usable maximum here is estimated at 300-450k tokens (unmeasured). Not advertised beyond what 7.4 measures.
  - **64k measured 2026-12-17 (Qwen4 Q4_K_M, context 65,536, batching mode, 12 threads, one document of 63,239 tokens made
    from the repo docs with a planted code at 50% depth):**
    - Prompt reading (the save, which is the prefill): 1,770 s, about 36 tokens/s on average. The save then wrote the state.
    - Saved state: 3,061,694,682 bytes (2.85 GB), about 48 KB per token. Write 3.6 s.
    - RAM: working set 32.9 GB after the save, peak 37.5 GB during a cold re-read, 20.3 GB after a restart with the caches
      loaded. The model is memory-mapped, so these include the model pages.
    - Retrieval: the planted code was returned exactly (`ZEBRA-7731`) in every run (`live-7-4-64k*.log`).
    - Restart with the cache loaded, asked with the same thinking setting as the save: 17.2 s, 63,239 of 63,269 prompt tokens
      reused, 81 completion tokens (about 5 tokens/s including the suffix, a rough figure).
    - Two slow runs were cache misses, not decode: 1,806 s when the question's thinking flag differed from the save (the
      flag changes the rendered prefix), and 2,076 s when the question was sent before the autoloader had loaded the cache.
      **Finding (server):** a request does not wait for the cache autoloader, so a question sent during autoload silently
      re-reads the document (about 30 minutes at 63k). This is the likely cause of the open 900-token stall on the first
      server (its caches reported `loaded: false` when the question was sent). **Fixed 2026-12-17:** the chat, Responses and
      Anthropic routes wait (at most 10 minutes) for the startup autoload to finish (`SavedCacheStore.WaitForAutoLoadAsync`),
      so a cache still loading is in the engine before the request runs. Regression test
      `CacheEndpointTests.Chat_SentWhileTheStartupLoadRuns_WaitsForTheLoad` (mutation check: removing the wait fails it).
      Live, same day: the 63k question sent right after the server answered /v1/models took 33.2 s, reused 63,239 of 63,269
      tokens, and returned the code (`live-race-fix.log`).
    - **Owner decision 2026-12-17: stop at 128k.** No 256k measurement. The saved-state budget (50 GB by default) holds about
      1M tokens at 48 KB per token, but prefill runs at about 36 tokens per second on this CPU, so 128k is about 55 minutes and
      256k would be two to three hours. The 256k case is not claimed: the ceiling estimate (300-450k tokens) stays unmeasured,
      and nothing is advertised beyond what 128k measured.
    - **128k run started 2026-12-17 21:33** (a first attempt at 19:48 was stopped on request before its save finished, so nothing
      was written; this run uses a copy of the server binary) (Qwen4 Q4_K_M, context 131,072, batching mode, 12 threads, separate cache folder
      `F:\_stingray_live_caches_128k`): one document of about 380k characters from the repo docs (estimate 119.5k tokens at
      3.18 characters per token; the real count comes from the save), a new needle `KESTREL-2956` at 50% depth. It saves,
      asks once in the same process, restarts, and asks again with the cache loaded. Logs: `live-7-4-128k.log`,
      memory samples every two minutes in `mem-7-4-128k.csv`.
      - **Save, measured 2026-12-17 (`live-7-4-128k.log`):** 112,622 tokens (below the 119.5k estimate); prefill 4,050.9 s, about
        67.5 minutes, so about 27.8 tokens per second on average, slower than the 36 measured at 64k (attention cost grows with
        length); state 5,400,869,908 bytes (5.03 GB), about 47,970 bytes per token (the 64k figure was 48,411); write 13.7 s.
        Working set 32.1 GB after the save, peak 32.1 GB; free RAM fell to about 10 GB, with no paging seen.
      - **Mistake in the run script:** the save sent no `enable_thinking`, and the first question sent `false`. That changes the
        rendered prefix, so the question re-read all 112k tokens (as the 64k notes record for a flag mismatch). I stopped it after
        about 6 minutes, before it finished, and the same-process question has no result. The reload uses the flag the save used.
      - **Correction 2026-12-18:** the reload below is **not** a default-settings result. On the defaults of the build of
        2026-12-18 before the 7.5 change, the same file is refused: "would need 5150 MB, more than the prefix cache's 4096 MB"
        (`load128-*.log`), and the autoloader skips it with the newer caches. After the change it loads
        (`load128b-*.log`, see 7.5). The reload's own settings were not written down beyond "same settings as the save".
      - **Reload** (fresh server on the disk file `F:\_stingray_live_caches_128k\ctx128k.stgcache`, same settings as the save):
        started 2026-12-17 22:47. **Result:** the cache loaded in 9.5 s (5.47 GB working set after load); the question took 37.0 s,
        reused 112,622 of 112,653 prompt tokens, and returned `KESTREL-2956`, which is correct. Working set 20.1 GB, peak 20.1 GB
        (`live-7-4-128k-reload.log`, `mem-7-4-128k-reload.csv`). So 128k is measured: prefill 67.5 minutes once, then 37 s from a
        restart. The retrieval is the planted needle at 50% depth, one run; it is not a retrieval-accuracy study.
- [x] 7.5 One memory budget shared by Qwen4, the image model, speech models and saved states, instead of a limit per
  component.
  - **Done 2026-12-18** (the last two pieces; the earlier ones are below):
    - **Speech on the base:** the default transcription model (whisper-base, the voice route's model, 147,951,465 bytes) is a
      ledger companion `transcribe` when its file is installed (`InstalledWhisperPipelineProvider.ResidentBytes`). It is counted
      from the install, not from a load, so the budget does not depend on which request came first. Kokoro is **not** counted:
      it loads per call and is freed after it, so it holds no resident memory between requests.
      Live (`budget-live2-status.json`, batching, image model configured, `/status` `kv_token_budget`): **248,816** tokens, against
      **250,388** before this (image only). The drop is 1,572 tokens; the prediction from 147,951,465 bytes at 47,354 bytes per
      token is about 1,562, which agrees within the rounding of the bytes-per-token figure.
    - **Saved caches on the prefix budget:** the import refuses a saved state that does not fit the prefix cache (the check in
      `ContinuousBatchingEngine.ImportPrefixStateAsync`). **Found live 2026-12-18, before this change:** the 128k cache
      (`ctx128k`, 5,400,869,908 bytes) was **not loaded on the defaults**: the autoloader logged "would need 5150 MB, more than
      the prefix cache's 4096 MB", and skipped it and the newer caches with it. The earlier 128k reload is therefore not a
      default-settings result (its settings are not recorded). **Decision:** the derived prefix cap is raised to the size of the
      saved caches on disk (`SavedCacheStore.OnDiskBytes`, all `.stgcache` files in the cache folder, plus 1 MiB), still capped at
      what the base leaves after KV. KV is unchanged, so this is not an owner-visible KV change; it is more RAM allowed for retained
      prefixes, which is what a loaded saved state uses. Live after the change (`load128b-*.log`): `ctx128k` **loaded: true**, no
      refusal, `kv_token_budget` 322,073 (128k context; 1,572 below the 323,645 measured without Whisper, as above).
      Not rerun: a question against the reloaded cache under this build (the thinking flag of the save is not recorded, so a
      question would need the save's own settings to test the reuse).
    - **Tests:** `AutomaticMemoryBudgetTests` 23 of 23 (the raise, the cap at the base's room after KV, no caches → the rule,
      the MiB plan value, the byte sum of cache files only, zero without a folder), `ArchitectureCapabilitiesBaselineTests` 14 of 14,
      `Tests.Server.Fast` 903 total, 0 failed, 2 skipped.
    - **Decision, disk limit kept separate:** `STINGRAY_CACHE_MAX_GB` (default 50 GB) limits the saved caches on **disk**. It stays
      its own limit, because it is not memory; the RAM side of a saved cache is covered by the prefix budget above. The owner can
      change the 50 GB default; it is a setting.
    - **Still open, not part of 7.5:** a cache that fails to load blocks the newer caches too (the autoloader's current rule);
      whether that should change is a question for the owner.
  - **Read 2026-12-17.** Three findings:
    1. The image model (`ServerImageGenerator`, `STINGRAY_IMAGE_MODEL`) is loaded outside `ModelRuntimeManager`, so its
       weights are not in `ModelRuntimeStats`, `ResourceSnapshot` or the admission check, and nothing subtracts them from
       any budget. It stays loaded after its first request.
    2. The two automatic budgets each read **total** host memory (`GCMemoryInfo.TotalAvailableMemoryBytes`), not free
       memory, and do not see each other or what is already loaded: the KV admission cap is total/2 (`ContinuousBatchingEngine.cs`,
       `KvBudgetMb` 0), and the prefix cache is min(4 GiB, 8% of total) for qwen4exp (`RuntimeInstance.cs`, `PrefixCacheMb` null).
    3. Estimate, not measured: on this 63.3 GB host the KV cap is about 31.6 GB and the prefix cap 4 GiB, both ignoring the
       Qwen4 weights (31 GB mapped) and any image model (FLUX schnell about 6.3 GB by file size, plus its companions). The caps
       can therefore add up to more than the machine has. They are caps, not allocations, so this is a risk of over-commit,
       not a measured failure.
  - **Decision:** one host-wide ledger (`HostMemoryLedger`, server) holds the bytes of companion models loaded beside the
    chat model; the image model registers its checkpoint size on load (an estimate). The two automatic budgets are then
    derived from one base: total host memory minus the chat model's weight file minus the ledger. KV is half of that base,
    and the prefix cache is the existing rule (min(4 GiB, 8% of total)) capped at the rest of the base, so the two never add
    up to more than the base. The derived values are passed to the engine as explicit MiB. Behaviour change, owner-visible:
    on this host the automatic KV cap is now half of (total host memory − the chat weight file − companions).
    **Corrected 2026-12-17 (live, `live-7-5-budget.log`):** the chat weight file is **37.3 GB** (37,308,182,816 bytes), not the
    31 GB written earlier in this section; the host total is 67,967,451,136 bytes (63.3 GiB). Live, the KV token budget reported
    by `/status` was **323,645 tokens** with no image model, and **250,388** with `sd_xl_turbo_1.0_fp16.safetensors` configured
    (6,938,081,905 bytes by file size). The difference, 73,257 tokens, implies **47,354 bytes per token**; run A alone implies
    47,366. So the formula holds to 0.03%. The per-token figure of the checkpoint on this machine is therefore about 47.4 KB,
    which matches the 64k save (48,411 bytes per token); the 56,836 figure from the UD-IQ1_S Core test is a different file.
    Before this change the cap was total/2, which is about 716k tokens on this host. Now it is 324k without the image model and
    250k with it. 128k fits either way; 256k would fit only without the image model and only when nothing else is running.
    The admission check (`ContinuousBatchingEngine`, around line 1101) holds a request back only while another sequence is
    active or prefilling, so a lone 256k request is admitted; the cap only queues long requests behind other work.
    (The commit message of `7efe19a0` carries the earlier wrong numbers, 31 GB and 16.5 GB. It is unpushed; this note is the
    correction, since fixing the message would rewrite the commit.)
    Explicit settings still win and nothing changes when they are set. Speech models register here when they join the server.
    Not decided: a single `STINGRAY_MEMORY_BUDGET_MB` ceiling. The default is no ceiling; the owner can ask for one.
  - **Finding (found while wiring):** `STINGRAY_KV_BUDGET_MB` never reached the engine. `ContinuousBatchingEngine` has a
    `kvBudgetBytes` parameter, but `RuntimeInstance` never passed it, so the KV cap was always the engine's automatic
    total/2 whatever the setting said. Fixed in the same change (plan → `BatchingPlan.KvBudgetMb` → engine).
  - **Built 2026-12-17 (uncommitted at this writing):**
    - `AutomaticMemoryBudget` (Engine, `Planning/AutomaticMemoryBudget.cs`): `Derive` and `ResolveBatching`. An explicit KV
      setting wins (positive MiB, or negative unlimited). The explicit prefix setting wins. Otherwise, under continuous
      batching, KV is half the base (at least 1 MiB, because 0 means automatic to the engine) and the prefix is derived for
      qwen4exp only; other architectures keep the engine's 256 MiB default.
    - Inputs: `ExecutionRequest.ChatWeightBytes` (the chat model's file size, from the loader) and
      `CompanionReservedBytes` (from `HostMemoryLedger`, Server). The ledger is built on each engine load from configuration,
      not kept as a singleton: the image model loads on its first request, so its size is counted from `STINGRAY_IMAGE_MODEL`
      and the files its family needs beside it (`ServerImageGenerator.FootprintBytes`, an estimate by file size).
      Counting from configuration means the budgets already reflect the image model when the chat engine is built.
    - Tests: `AutomaticMemoryBudgetTests` 15 of 15 (the arithmetic by hand, the invariant over a grid, the ledger, the
      precedence rules, the image footprint for a missing file). `Tests.Server.Fast` 844 total, 0 failed, 2 skipped.
  - **Core baseline failure, fixed 2026-12-17.** The first full Core run (1,899 tests) had one failure:
    `ArchitectureCapabilitiesBaselineTests` counts architecture-id literals outside `Engine/Architectures/`. Two new
    literals `"qwen4exp"` were the cause: one in `HostMemoryEstimator` (from the preflight fix `08a15023`, already on `main`,
    so the baseline was red from that commit), and one in the new budget code. Both now read the descriptor:
    `ArchitectureDescriptor.RetainsWholeSequenceStates` (qwen4exp: true) and `PrefillChunkTokens` (qwen4exp: the chunk,
    which is `static readonly`, so reading it once is the same as before). The baseline class passes 14 of 14.
    The earlier 08a15023 push went out with this baseline red, which I should have caught before pushing.
  - **Live check done 2026-12-17** (numbers in the correction above): the KV token budget from `/status` matches the formula
    with and without the image companion.
  - **Superseded 2026-12-18:** the speech and saved-state pieces named here as open are built; see the entry above this line
    under 7.5 (the checkbox is ticked there).

- [x] 7.6 One mode for everything (found 2026-12-12): saved caches and the agent prefix reuse need batching mode
  (`STINGRAY_MAX_BATCH` >= 2), but image and video input refuse batching mode (`InferenceEngineLoader`: "Image input
  is not supported with continuous batching"). Today a user cannot have both. Either admit Qwen4 vision in batching
  mode or give the default engine saved caches; decide after reading both paths.
  - **Read 2026-12-17.** The refusal is in two places: `ForwardPassSelection` (the decision) and `InferenceEngineLoader`
    (the load). Vision feeds precomputed image embeddings into the default engine's prefill; the batching engine prefills
    token ids only, so admitting vision there is a new embedding path in the batcher (large). Saved caches need the batching
    engine's retained-prefix list, which the default engine does not have. A second conflict exists: the tool-argument grammar
    is unavailable under batching (`ServerCompatibilitySnapshot`), so typed tool arguments need the default engine too.
  - **Decision (owner order: information processing first, images last):** keep saved caches on batching; vision stays on
    the default engine. A server with both settings still refuses, now with a message that names both settings and the
    choice (`ForwardPassSelectionTests` 69 of 69). Vision in batching and caches on the default engine stay open, and the
    reopen condition is an owner decision on which feature must run together.
- [x] 7.7 CPU scheduling between Qwen4 and companion jobs: an image or speech job on the same cores slows chat; give
  interactive chat priority (or cap the companion's threads) and measure decode speed with an image job running.
  - **Read 2026-12-17.** The image route makes one image at a time "using every CPU thread" (`ServerImageGenerator`
    class doc). Diffusion runs its parallel loops on the .NET thread pool (`Parallel.For`, about 124 sites in 32 files under
    `OpenTail.Stingray.Diffusion`). Qwen4's CPU pool (`SpinParkWorkerPool`) keeps workers spinning between parallel regions,
    so a companion job and chat compete for the same cores, and the spinning costs more when the cores are shared. No
    thread-priority code exists in `src` (grep for `ThreadPriority`, `PriorityClass`: none).
  - **Decision:** measure before changing anything. Baseline: Qwen4 decode alone, same prompt, 3 runs. Then decode while an
    SDXL-Turbo image job runs (`sd_xl_turbo_1.0_fp16.safetensors`, on F:, needs `clip_tokenizer.json` beside it), 3 runs.
    Only then pick the lever: a cap on the companion's parallelism (one seam for the diffusion `Parallel.For` sites), or
    lower-priority companion threads. Keep the change only if decode with the image job is measurably closer to the baseline.
  - **Measured 2026-12-17 23:09 to 23:13 (`live-7-7-cpu.log`; Qwen4 chat with thinking off, 200 tokens, greedy; SDXL-Turbo fp16
    through the server's image route, 512×512, 4 steps; the same server for all runs):**
    - Baseline, chat alone: 7.60, 9.03 and 9.04 tokens per second (the first run includes warm-up); about 9.0 steady.
    - Chat with an image job started just before it: 6.84 tokens per second (image 63.1 s, chat ended 29.3 s in, so only part
      of the decode overlapped); 4.04 and 4.06 tokens per second with the image finishing at 46 to 47 s and the chat at 49 s
      (almost the whole decode overlapped).
    - **So a concurrent image job cuts chat decode by about 55% when it overlaps the whole decode**, measured here with no
      priority or cap in place. Peak working set 35.4 GB.
    - Thread-priority code in `src`: none before this measurement (grep for `ThreadPriority`, `PriorityClass`).
    - **Survey:** the diffusion code has 123 direct `Parallel.For`/`ForEach` calls in 32 files and no shared helper.
    - **Tried 1, a task's own scheduler: does not cap the loops.** A `ConcurrentExclusiveSchedulerPair` with 4 slots, with the
      image running on it, and a `Parallel.For` inside: peak concurrency measured 16, so `Parallel.For` uses the default
      scheduler, not the task's. Not kept.
    - **Tried 2, capping the thread pool at 4 workers while an image is made (`ThreadPoolCap`, removed): worse.** Chat
      2.96, 2.70 and 2.69 tokens per second (baseline about 9.0; uncapped with image 4.0), and the image took 85 to 90 s
      (uncapped 46 to 63 s). The chat batcher runs as a pool task (`ContinuousBatchingEngine`, `Task.Run(BatcherLoop)`), so
      starving the pool starves the decode. Not kept; the code is reverted and the tree matches `main`.
    - **Lever kept (2026-12-18): a cap on the diffusion loops' own concurrency.** `DiffusionParallel` (Diffusion assembly) wraps
      the 120 `Parallel.For`/`ForEach` calls (the other 3 are comments); its degree is 0 (no cap) by default, and
      `ServerImageGenerator` sets it to `STINGRAY_IMAGE_THREADS` for the length of one image (`DiffusionParallel.CapFor`). The
      pool's own limits are not touched, so the batcher keeps its thread.
    - **Measured, same host, three baseline runs and three with an SDXL-Turbo image job overlapping the chat decode**
      (`live-7-7-degree.log`, `live-7-7-degree2.log`):

      | Setting | Chat alone (tok/s) | Chat with image (tok/s) | Image (s) |
      |---|---|---|---|
      | Uncapped (earlier run) | about 9.0 | 4.04, 4.06 | 46, 47 |
      | Cap 4 | 8.1, 9.4, 9.4 | 6.4, 5.2, 5.1 | 63, 54, 54 |
      | Cap 2 (default) | 7.9, 9.4, 9.5 | 7.0, 5.9, 5.8 | 76, 66, 68 |

      The first image run in each set overlaps only part of the decode, so the second and third are the fair figures.
    - **Decision (AFK, recorded here):** default 2, because chat is the priority of this item. The image takes about 45% longer
      than uncapped at 2 (67 s against 46 s) and about 17% longer at 4. The setting is `STINGRAY_IMAGE_THREADS`; the owner can
      trade the other way.
    - **Tests:** `DiffusionParallelTests` 3, `ServerImageThreadsTests` 8, `Tests.Server.Fast` 857 total, 0 failed, 2 skipped.
      `Tests.Diffusion`: 601 run, 333 skipped (heavy, by default), 1 failed: `WanSpatialCoherenceDiagnosticTest`, which throws
      `Safetensors tensor not found: 'blocks.0.pos_embedding.embedding.weight'` in `UMT5Encoder`. Not caused by this change: the
      failing path (`UMT5Encoder.EncodeGpu` → `Wt` → `SafetensorsLoader.ReadF32`) has no changed code, and `UMT5Encoder.cs` has
      no `DiffusionParallel` calls. The checkpoint on disk lacks that tensor. Pushed as `4645c2da` on that basis; the test
      itself is still red and needs a correct checkpoint or a skip.

## Later (from the review, not scheduled)

- Music, sound-effect and video generation as tools (MusicGen, Wan, LTX-Video, HunyuanVideo exist; minutes per clip
  on this CPU).
- Voice beyond 3.x: streaming recognition, voice-activity turn detection, barge-in, voice choice, diarisation.
- Documents beyond text: PDF, Word, spreadsheets, OCR and tables, with page-level citations; reuse an existing OpenTail
  indexer if one is named (none found under C:\Git-Public on 2026-12-12).

## Owner decisions

- Default image model for chat drawing (1.4): FLUX.1-schnell (quality, about 2.5 min at 512x512) or SDXL-Turbo
  (speed, about 30 s). Until decided: a setting, default SDXL-Turbo (fast feedback), FLUX documented as the quality
  choice.
- Where saved caches live and how much disk they may use (2.3): default `models/_caches`, 50 GB, until decided.

## Limits found on 2026-12-17 (live checks, with the fix or the open question)

| Limit | Evidence | Status |
|---|---|---|
| Server context defaults to 8192 tokens | a 53,698-token document: "Session context limit exceeded ... maximum context limit (8192)" (commit `ba6c653b`) | set per run with `OpenTail.Stingray__ContextSize`; the default is still 8192 |
| The preflight refuses a 65,536 context on this 64 GB host | "estimated to need about 55.4 GiB of RAM for a CPU run" | **Fixed 2026-12-17.** The scout breakdown put 17 GiB of the 55.4 on prefill scratch sized to the whole context; Qwen4Exp prefills in 512-token chunks, so the estimate now uses one chunk for that family (other hybrid families unchanged). KV was already attention-only. Real-file test (`Qwen4PreflightRealFileTests`) allows 65,536 on the reported 63.3 GiB; the live run at 65,536 is part of 7.4 |
| The default prefix-cache budget did not keep a 42.6k-token state | 500 "The document's state was not kept: raise STINGRAY_PREFIX_CACHE_MB" after 1,060 s of prefill | `STINGRAY_PREFIX_CACHE_MB=12288` in the run; why the default (4 GiB) is short for 2.1 GB is not explained |
| Windows PowerShell 5.1 string bodies (the 641,159-byte request; the 162,904-byte one from pwsh 7 was accepted) | the 5.1 requests got 400 in 19 ms; the notes called the body empty | **Fixed 2026-12-18.** The body was never empty: the server sent a JSON error, and 5.1's `Invoke-WebRequest` does not fill `ErrorDetails`, so the script printed nothing. The cause is the client: 5.1 sends a string body without a charset, encoded as Latin-1, so any non-ASCII character is invalid UTF-8 and the reader failed at that string with a message about the value. The chat, saved-document, responses and Anthropic routes now read a body with no charset or a UTF-8 charset as UTF-8 and refuse other bytes with a message that names the encoding (`JsonRequestReader`). Live (`fix400-*.log` 5.1 reply): "The request body is not valid UTF-8 ...". Tests: `JsonRequestReaderTests` 11 of 11. The workaround for 5.1 is to send UTF-8 bytes, or use pwsh 7. |
| Prefill is slow at length | 42,591 tokens in 1,082.8 s, about 39 tokens/s on average | a save of a long document is a one-off cost of about 18 minutes |
| Saved state is about 49 KB per token | 2,083,640,219 bytes for 42,591 tokens | a 50 GB budget holds about 1M tokens in total |
| Saved state past the old array cap | 47,496 tokens, 2.32 GB: saved, autoloaded and answered live | resolved 2026-12-17 (2.5) |
| A 900-token answer on the 47k state did not finish in 20 minutes on one server; a fresh server answered 126 tokens in 21 s | the first server had two caches autoloaded during the question; CPU time kept rising | **Likely cause found and fixed 2026-12-17:** a question sent while the autoload was running re-read its whole document (about 30 minutes at 63k), which looks like the stall. Now requests wait for the load; the 63k case with 900 tokens answered in 33 s after start (`live-race-fix.log`). **Rerun 2026-12-17 23:05 and 23:08 on the 47k cache (`live46k`), with the cache loaded before the question and default thinking, as saved:** a short question gave 126 tokens in 21.7 s; a question that forces a long answer (`max_tokens` 900, finish `length`) took 132 s with 47,496 of 47,536 prompt tokens reused. So the stall does not reproduce once the cache is loaded first. The 900-token answer's content was **empty**: thinking used the whole budget. That is the separate thinking-budget issue (see the thinking row) and is not a stall. Logs: `live-900-repro.log`, `live-900-long.log` |
| Thinking uses the completion budget | `max_tokens` 40 gave empty answers; 300 and 900 gave the answer for short questions. On 2026-12-17 a 900-token request for a 200-item list (default thinking) used all 900 tokens and returned empty content | **Setting added 2026-12-18; the value is the owner's.** `STINGRAY_MAX_THINKING_TOKENS` is the server's default reasoning cap for a request that does not send `max_thinking_tokens`. Default `0` = unlimited, as before, so nothing changes until it is set. `ServerEnvironmentOverridesTests` checks it reaches the sampling defaults. Recommendation, not measured beyond one check (`xhigh` with 1,500 gave the answer with 1,500 reasoning tokens, 7.2): a cap such as 1,500 to 2,048 for chat, so a long answer keeps room for its content. Owner decision: the value. |
| Cold sessions still write whole states as bytes | `RetainedSequenceState`, `ColdSessionRuntime` (a single array is the limit: 2 GB) | **Fixed 2026-12-18.** Export writes the state as it streams out, in 32 MB packs (`KvChunkWriter`, `SnapshotKvBody`, the Qwen4 body streams), so no array holds it. Restore keeps the KV as a pack chain (`PackChainStateBody`), verifies every pack at restore (damage still fails there), and the next turn streams it into the cache (`ImportKvState(Stream, long)`). Tests: `StreamedKvBlocksTests` 5 of 5 and the existing cold persistence tests; `Tests.Sessions.Fast` 152 total, 0 failed; `Tests.Server.Fast` 914 total, 0 failed, 2 skipped. **Live (`live-streamed-cold2.log`, `F:\_stingray_live_sessions_streamed`):** Qwen4 with `STINGRAY_SESSION_DIR`; each session wrote 13 packs of 32 MB (0.78 GB in all); both answers equal the fork run, and the second turn of each (a restore from packs) took 4.8 s, against 2.4 s when the sessions stayed hot. Cost recorded: the packs are read on the batch thread at the next turn, the same class as the next row. An earlier note here said the 8k cold run exercised eviction; it did not, because the session directory could not be set from configuration (now `STINGRAY_SESSION_DIR`). |
| A load reads the file on the batch thread | `ImportPrefixStateAsync` opens the body on the batcher; a cold restore's KV is now read on the batcher at the next turn | **Decision 2026-12-18: accepted, not moved.** The alternative needs the cache created off the batcher, and the forward pass is not thread-safe, so the read would have to stay on the batcher or copy the state into memory (the 2 GB limit again). A saved-state load measured 9.5 s for 5.4 GB; a cold restore's second turn was about 2.4 s slower for 0.78 GB across both sessions. Load and restore are rare. Re-open if a batch-blocking measurement on a busy server shows it matters. |
| Decode is about 8 to 9 tokens/s | 173 completion tokens took about 20 s | not changed (performance is out of scope) |

## Not in this plan

- Image or video generation by Qwen4 itself (it is a text-output model).
- GPU work (none on this machine).
- Z-Image speed (302 s for the first 512x512 image on this CPU, load included): recorded, not tackled here.
