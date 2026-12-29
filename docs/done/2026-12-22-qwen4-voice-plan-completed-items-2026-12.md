# Completed items split from 2026-12-22-qwen4-voice-plan.md (2026-12-29)

Finished items moved word for word out of [../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md). Open items are in [the open work plan](../4-performance/2026-12-29-qwen4-open-work-plan.md). Each block notes the section it came from.

## Appended 2026-12-29 (from 2026-12-22-qwen4-voice-plan.md)

> from: 0. Listening with Parakeet v3

- [x] 0.1 Load `parakeet-tdt-0.6b-v3-q4_k.gguf` with the code that runs v2 (`ParakeetPipeline`, `ParakeetTdtDecoder`) and fix what differs. The
  differences: a larger vocabulary, and the encoder input must be scaled, which our code did not do. Check against CrispASR, or against clips with known text, in English and two other languages.

> from: 0. Listening with Parakeet v3

- [x] 0.2 Time it against whisper-base on the same clips (v3 three passes, Whisper two; v2 not timed again).

> from: 0. Listening with Parakeet v3

- [x] 0.3 Let the voice route and `/v1/audio/transcriptions` use it. Requests naming a Whisper model keep working unchanged.

> from: 0. Listening with Parakeet v3

- [x] 0.4 The voice route uses it when it is installed (`stingray setup parakeet-v3`), else whisper-base. Through the route's own engine a 2.4 s clip
  took 0.40 s once loaded. Not yet timed in a whole spoken question with Qwen4.

> from: 0. Listening with Parakeet v3

- [x] 0.5 Long recordings (2026-12-22): a recording over 30 s is cut at the quietest 200 ms in the last 10 s of each piece (`ParakeetSplitter`, no
  extra model). Up to 30 s nothing changes. Whisper already works in 30 s pieces.

  Why it was needed: read whole, encoder time grows with the square of the length (memory grows in line with it), and v3 leaves out whole stretches
  of speech. CrispASR on the same file does the same with its gap repair off (`CRISPASR_GAP_FILL=0`), and uses 30 s as its reliable window.

  Measured with v3 q4_k, `DOTNET_PROCESSOR_COUNT=4`, one run each, on four LibriSpeech clips repeated with 0.3 s between them. Peak is the process's
  peak working set. Word errors are against the clips' published text; "before" also counts "I'm" for "I am" (2 per repeat), "after" does not.

  | Length | Before: time, peak, word errors | After: time, peak, word errors |
  |---|---|---|
  | 65 s | 9 to 14 s, 1.74 GB, 71 of 189 | 8.1 s, 1.47 GB, 0 of 189 |
  | 3 min | 55 s, 2.43 GB, 349 of 534 | 29 s, 1.49 GB, 0 of 534 |
  | 5 min | 124 s, 3.21 GB, 585 of 879 | 42 s, 1.63 GB, 0 of 879 |
  | 20 min | not run | 145 s, 1.74 GB, 0 of 3519 |

  5 minutes with no added gaps also gave 0 errors (948 words). Not checked: recordings with no pauses or loud background noise, other languages
  over 30 s, and the CTC and v2 checkpoints over 30 s.

> from: 1. Heard sooner

- [x] Measure it: transcription, first sound, and each gap (section 5.5, five questions, two runs, 2026-12-22). Qwen4's first token and first
  sentence were not timed apart.

> from: 1. Heard sooner

- [x] Find out why Kokoro is about four times slower on long replies, and fix it if it can be fixed. Done 2026-12-22: its convolutions streamed whole
  rows of sound through memory once per weight, and a row outgrows the cache after about two seconds of speech. They now work in small blocks
  (`HifiGanKernels.Conv1dGemm`, shared with Piper, MeloTTS, MMS and XTTS). Work per second of speech, 6 threads, PC in use, last of three runs:

  | Speech | Before | After |
  |---|---|---|
  | 1.9 s | 0.82 | 0.39 |
  | 4.6 s | 0.93 | 0.43 |
  | 11.3 s | 1.05 | 0.42 |

  The factor of four itself was not reproduced; it was measured with Qwen4 running beside it (section 2).

> from: 1. Heard sooner

- [x] Keep the voice loaded between sentences? No: opening Kokoro takes 0.10 to 0.17 s of about 1.3 s per sentence, and it would hold about 436 MB
  (2026-12-22, six loads).

> from: 1. Heard sooner

- [x] Speak the answer to a typed question too: send `text` in place of `file` (2026-12-22).

> from: 2. Sharing the processor

- [x] Measure Qwen4's tokens per second and the voice's speed, alone and together, for Piper and Kokoro. Done 2026-12-23: Qwen4-35B-A3B Q4_K_M writing
  160 tokens, the voice speaking sentence after sentence beside it, two rounds per row, PC quiet:

  | Qwen4's threads | Qwen4 alone | with Piper | with Kokoro | Piper alone / with Qwen4 | Kokoro alone / with Qwen4 |
  |---|---|---|---|---|---|
  | 16 | 11.6 to 12.7 tok/s | 10.5, 10.6 | 9.5, 9.5 | 0.08, 0.09 / 0.15 | 0.36, 0.37 / 0.49, 0.50 |
  | 12 | 12.0 to 12.6 | 10.5, 10.5 | 10.0, 9.5 | 0.08, 0.09 / 0.15 | 0.36, 0.38 / 0.49, 0.56 |
  | 8 | 12.0 to 12.7 | 10.4, 10.6 | 9.5, 9.4 | 0.09, 0.10 / 0.15 | 0.38, 0.40 / 0.49, 0.50 |

  The voice columns are seconds of work per second of speech. MMS-TTS was not needed: both fit.

> from: 2. Sharing the processor

- [x] From those numbers choose the default voice engine and a thread cap for it (2026-12-23). **Kokoro stays the default, with no cap.** It needs half of
  real time beside Qwen4 and costs it about a quarter of its speed while it speaks; fewer threads for Qwen4 changed neither. Piper costs about a sixth
  and needs a third of the voice time, so it is the choice for a slower PC (`piper-lessac`).

> from: 3. A steady voice

- [x] Let the request choose the engine and voice; keep one voice for the whole answer. Done 2026-12-22: the voice name picks the engine (Kokoro
  voices whose file is installed, and `piper-lessac`), on `/v1/audio/chat`, `/v1/realtime` and the page `/voice`
  ([guide](../guides/voice-chat.md#choosing-a-voice)). Tested with stand-ins; Kokoro `af_heart` and Piper each spoke one sentence for real.
  Not tried: a second Kokoro voice (none installed here), the list on the page in a browser.

> from: 4. A conversation

- [x] Keep the history between turns for a `conversation_id`, so a follow-up question works (`VoiceConversations`, 2026-12-22). In memory only;
  forgotten after 30 minutes without a question, or when 64 newer conversations exist; at most 16,000 characters each; separate per API key.

> from: 4. A conversation

- [x] When the listener interrupts (closes the request), the turn ends and is remembered as far as it was sent; the next question waits for that.
  Tested with stand-ins for the models. The sentence being spoken at that moment is still finished first, because the voice cannot be stopped
  inside a sentence.

> from: 4. A conversation

- [x] Check both with Qwen4 and Kokoro, and time how long an interruption takes to free the processor. **Done 2026-12-25** on the real models: a typed question to `/v1/audio/chat`
  with `stream=true`, the connection closed at a chosen moment, then the server's processor time read every 0.05 s until it used less than half a core. Three runs each, PC quiet:

  | Hung up | Processor free after |
  |---|---|
  | 0.6 s after asking, Qwen4 reading | 0.15 / 0.15 s, the first time 1.16 s |
  | 2 s after asking, the first sentence being made | 0.92 / 0.97 / 1.02 s |
  | as the first sentence arrives | 0.15 / 0.15 / 0.20 s |
  | 0.7 s later | 0.10 / 0.10 / 0.20 s |
  | 1.5 s after the third sentence | 0.10 / 0.30 / 0.36 s |

  The second row is probably Kokoro finishing the sentence it has begun. Asked afterwards "What was I asking you about?", Qwen4 named the question, said that it had just begun with beating to
  windward when it was cut short, and offered to go on. Not worth making Kokoro stop inside a sentence.

> from: 5. A voice chat

- [x] 5.1 Notice when someone starts and stops talking, with the Silero VAD already in the engine. The length of silence that ends a turn is a setting.

> from: 5. A voice chat

- [x] 5.2 One connection that takes microphone sound in and sends speech out (a WebSocket route). Check the OpenAI Realtime message format in its
  documentation first and follow it where it fits, so existing clients can connect. `/v1/realtime`; no OpenAI client has been tried yet.

> from: 5. A voice chat

- [x] 5.3 Talking over the answer stops it: Qwen4 stops writing and the voice stops.

> from: 5. A voice chat

- [x] 5.4 A small page served by Stingray to try it from a browser: microphone, transcript, answer.

> from: 5. A voice chat

- [x] 5.6 **Answers of a length and style to be heard (2026-12-25).** `/v1/realtime` told the model that it is spoken aloud but not how long to be, and `/v1/audio/chat` told it nothing.
  Both now say "one to three short, plain sentences, and say more only when asked to", and `/v1/audio/chat` takes its own `instructions` as `/v1/realtime` did. Nine questions to
  Qwen4 Q4_K_M, temperature 0, thinking off, at most 256 tokens, one run each:

  | Told | Words in all | Time to write all nine | Cut off at the limit | With headings, bold marks or lists |
  |---|---|---|---|---|
  | nothing (`/v1/audio/chat` until now) | 1,420 | 171 s | 6 | 9 of 9 |
  | spoken aloud, short sentences (`/v1/realtime` until now) | 981 | 97 s | 2 | 0 |
  | **and one to three of them (now)** | **676** | **73 s** | 1 | 0 |

  Six everyday questions got 56 to 70 words, a bedtime story 67. "Explain in detail ... step by step" still got 204 and ran into the limit, which is the one cut off. Not listened to yet.
