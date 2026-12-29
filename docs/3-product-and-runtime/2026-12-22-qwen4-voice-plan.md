# Qwen4 with a voice

Owner, 2026-12-22: getting speech to work alongside Qwen4 is one of the things that set this project apart, and the three goals
below (1 to 3) belong on the roadmap. Added the same day at the owner's request: Parakeet v3 for listening (section 0) and a full voice chat (section 5). Tier 4 of the [current work](../00-current-work.md). Nothing here is started.

## Where it stands

`POST /v1/audio/chat` with `stream=true` already transcribes a WAV question, lets Qwen4 answer, and speaks and sends each sentence
while the next is being written (built 2026-12-18; [record, items 3.1 to 3.4](../done/2026-12-12-qwen4-features-plan.md)).

| Measured 2026-12-18 (one run) | Time after the request |
|---|---|
| Question transcribed (whisper-base) | 6.6 s |
| First sentence sent (2.3 s of speech, Kokoro) | 10.6 s |
| All six sentences sent | 33.5 s |

Limits, from the code (`AudioChatEndpoints.cs`) and that record:
- The voice is Kokoro's `af_heart` unless the request names another installed one (section 3); a reply has at most 256 tokens and no thinking.
- Only the voice route does this. `/v1/chat/completions` cannot speak its answer.
- Kokoro took about 4 times real time on long replies there, against 0.89 in the [league table](../../PerformanceLeague.md) (section 1).

## 0. Listening with Parakeet v3

Transcribing took 6.6 of the 10.6 seconds before the first sound, so this is the largest single part of the wait. Parakeet TDT 0.6B v3 covers 25
European languages and finds the language itself.

**Measured 2026-12-22** (13 clips, 6 threads, busy PC): clips of 2 to 4 s, the length of a spoken question, take 0.3 to 0.45 s against 1.4 to 1.5 s
for whisper-base; clips of 12 to 19 s take about the same. Wrong words: 17 of 415 against 67. This does not explain the 6.6 s above.

**Contracts this must satisfy**
- `IVoiceEngines.Transcribe(samples, sampleRate)` (`VoiceEngines.cs`): returns the text, and throws `TranscriptionModelUnavailableException` when no
  model is installed, which the route answers with 503.
- `IWhisperPipelineProvider` returns a `WhisperPipeline`, so Parakeet cannot be passed through it. The choice of model belongs in `CatalogVoiceEngines`
  for the voice route, and in a shared step for `/v1/audio/transcriptions`.
- `/v1/audio/translations` (speech to English text) stays with Whisper: Parakeet does not translate.
- The memory budget counts the listening model (`companions.Register("transcribe", ...)` in `InferenceEngineLoader.cs`).

- [x] 0.1 Load `parakeet-tdt-0.6b-v3-q4_k.gguf` with the code that runs v2 (`ParakeetPipeline`, `ParakeetTdtDecoder`) and fix what differs. The
  differences: a larger vocabulary, and the encoder input must be scaled, which our code did not do. Check against CrispASR, or against clips with known text, in English and two other languages.
- [x] 0.2 Time it against whisper-base on the same clips (v3 three passes, Whisper two; v2 not timed again).
- [x] 0.3 Let the voice route and `/v1/audio/transcriptions` use it. Requests naming a Whisper model keep working unchanged.
- [x] 0.4 The voice route uses it when it is installed (`stingray setup parakeet-v3`), else whisper-base. Through the route's own engine a 2.4 s clip
  took 0.40 s once loaded. Not yet timed in a whole spoken question with Qwen4.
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

## 1. Heard sooner

The figure that matters is the time from the end of the question to the first sound, then no gaps between sentences.

- [x] Measure it: transcription, first sound, and each gap (section 5.5, five questions, two runs, 2026-12-22). Qwen4's first token and first
  sentence were not timed apart.
- [x] Find out why Kokoro is about four times slower on long replies, and fix it if it can be fixed. Done 2026-12-22: its convolutions streamed whole
  rows of sound through memory once per weight, and a row outgrows the cache after about two seconds of speech. They now work in small blocks
  (`HifiGanKernels.Conv1dGemm`, shared with Piper, MeloTTS, MMS and XTTS). Work per second of speech, 6 threads, PC in use, last of three runs:

  | Speech | Before | After |
  |---|---|---|
  | 1.9 s | 0.82 | 0.39 |
  | 4.6 s | 0.93 | 0.43 |
  | 11.3 s | 1.05 | 0.42 |

  The factor of four itself was not reproduced; it was measured with Qwen4 running beside it (section 2).
- [ ] Try a shorter first piece (end at a comma or a set number of words) and check by ear that it still sounds natural. Built 2026-12-22, **not yet
  listened to**: the first piece, and only that one, may end at a comma, semicolon or colon once it has five words. On `/v1/realtime` the quiet that
  Kokoro leaves before the first word (0.3 s) is cut, and the quiet at that join, which had made the pause 0.8 s where the whole sentence has 0.34 s.
  Browser run with SmolLM2 1.7B, one run: first sound 3.9 s after a question with a long first sentence (5.8 s before) and 3.2 s with a short one
  (3.4 s); playback did not run dry between pieces. With Qwen4 this is open.
- [ ] Hear Phonon while it is still making the sentence: streaming is built per [the Phonon plan](2026-12-28-phonon-streaming-plan.md). The owner's ear check of that build is pending. On 2026-12-29 the owner liked Phonon ("100% awesome") but did not confirm it was the streaming build.
- [x] Keep the voice loaded between sentences? No: opening Kokoro takes 0.10 to 0.17 s of about 1.3 s per sentence, and it would hold about 436 MB
  (2026-12-22, six loads).
- [x] Speak the answer to a typed question too: send `text` in place of `file` (2026-12-22).

## 2. Sharing the processor

Qwen4 and the voice use the same cores, so either can starve the other.

- [x] Measure Qwen4's tokens per second and the voice's speed, alone and together, for Piper and Kokoro. Done 2026-12-23: Qwen4-35B-A3B Q4_K_M writing
  160 tokens, the voice speaking sentence after sentence beside it, two rounds per row, PC quiet:

  | Qwen4's threads | Qwen4 alone | with Piper | with Kokoro | Piper alone / with Qwen4 | Kokoro alone / with Qwen4 |
  |---|---|---|---|---|---|
  | 16 | 11.6 to 12.7 tok/s | 10.5, 10.6 | 9.5, 9.5 | 0.08, 0.09 / 0.15 | 0.36, 0.37 / 0.49, 0.50 |
  | 12 | 12.0 to 12.6 | 10.5, 10.5 | 10.0, 9.5 | 0.08, 0.09 / 0.15 | 0.36, 0.38 / 0.49, 0.56 |
  | 8 | 12.0 to 12.7 | 10.4, 10.6 | 9.5, 9.4 | 0.09, 0.10 / 0.15 | 0.38, 0.40 / 0.49, 0.50 |

  The voice columns are seconds of work per second of speech. MMS-TTS was not needed: both fit.
- [x] From those numbers choose the default voice engine and a thread cap for it (2026-12-23). **Kokoro stays the default, with no cap.** It needs half of
  real time beside Qwen4 and costs it about a quarter of its speed while it speaks; fewer threads for Qwen4 changed neither. Piper costs about a sixth
  and needs a third of the voice time, so it is the choice for a slower PC (`piper-lessac`).

## 3. A steady voice

Each sentence is a separate call to the speech engine, so the speaker must not depend on chance.

- [x] Let the request choose the engine and voice; keep one voice for the whole answer. Done 2026-12-22: the voice name picks the engine (Kokoro
  voices whose file is installed, and `piper-lessac`), on `/v1/audio/chat`, `/v1/realtime` and the page `/voice`
  ([guide](../guides/voice-chat.md#choosing-a-voice)). Tested with stand-ins; Kokoro `af_heart` and Piper each spoke one sentence for real.
  Not tried: a second Kokoro voice (none installed here), the list on the page in a browser.
- [ ] Check every engine offered here for a stable speaker between sentences, by ear and with a speaker-similarity score. **Scored 2026-12-23**
  (CAM++ speaker vectors, four different sentences each, mean likeness between sentences; other engines score at most 0.63 against these):
  the two offered here pass, Piper 0.90 and Kokoro 0.89. Of the others, Chatterbox 0.85, MeloTTS 0.83 and Orpheus 0.81 are steady too; Bark 0.53,
  QwenTTS 0.53 and OmniVoice 0.50 are not when no speaker is given. Not yet judged by ear.

## 4. A conversation

- [x] Keep the history between turns for a `conversation_id`, so a follow-up question works (`VoiceConversations`, 2026-12-22). In memory only;
  forgotten after 30 minutes without a question, or when 64 newer conversations exist; at most 16,000 characters each; separate per API key.
- [x] When the listener interrupts (closes the request), the turn ends and is remembered as far as it was sent; the next question waits for that.
  Tested with stand-ins for the models. The sentence being spoken at that moment is still finished first, because the voice cannot be stopped
  inside a sentence.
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

## 5. A voice chat

Talk, stop talking, and hear the answer, with no button and no file to upload. Needs 0.3 and section 4 first.

- [x] 5.1 Notice when someone starts and stops talking, with the Silero VAD already in the engine. The length of silence that ends a turn is a setting.
- [x] 5.2 One connection that takes microphone sound in and sends speech out (a WebSocket route). Check the OpenAI Realtime message format in its
  documentation first and follow it where it fits, so existing clients can connect. `/v1/realtime`; no OpenAI client has been tried yet.
- [x] 5.3 Talking over the answer stops it: Qwen4 stops writing and the voice stops.
- [x] 5.4 A small page served by Stingray to try it from a browser: microphone, transcript, answer.

Checked 2026-12-22 (`RealtimeVoiceTests`; and `/voice` in headless Chrome with a recording as the microphone, Silero, Parakeet v3 and Kokoro real,
SmolLM2 1.7B in place of Qwen4, 6 threads, PC in use, one run): both questions were heard, talking over the first answer dropped it, and the second
was spoken in full. From the end of the question to its transcript 1.0 s; to the first sound 8.5 s, most of it Kokoro making a 5 s first
sentence. With the faster Kokoro (section 1), second run: **5.8 s** for a long first sentence, **3.4 s** for a short one, and the answer stopped while
it was being spoken. Not checked: Qwen4, loudspeakers with echo, a person's voice, other browsers.

- [ ] 5.5 Measure from the end of speech to the first sound, five questions, and write it here. Done when it holds a five-turn conversation by ear.
  Measured 2026-12-22, **not yet listened to**: Qwen4, Parakeet v3 and Kokoro real, 12 threads, PC quiet, recorded questions sent in real time over
  `/v1/realtime`, the same five-question conversation twice (seconds after the server noticed the end of speech, which is 0.5 s of silence):

  | Question | Transcript | First sound, run 1 / 2 | Speech | Gaps in playback, run 1 / 2 |
  |---|---|---|---|---|
  | 1 | 2.3 / 0.8 | 9.6 (first use) / 4.3 | 49 s | 0.05 / 0.02 |
  | 2 | 0.8 / 0.7 | 4.4 / 4.4 | 45 s | none |
  | 3 | 0.8 / 0.8 | 5.3 / 5.3 | 43 s | 1.3 / 1.0 |
  | 4 | 0.7 / 0.8 | 3.7 / 3.7 | 54 s | 0.5 / 0.4 |
  | 5 | 0.8 / 0.8 | 5.8 / 5.2 | 13 s | none |

  Follow-up questions were answered from what was said before, and the last answer summed the conversation up. 3.3 s of gaps in 408 s of speech, so
  Kokoro with its default threads keeps ahead of playback beside Qwen4. The answers are long for speech (43 to 54 s, near the 256-token limit).
- [x] 5.6 **Answers of a length and style to be heard (2026-12-25).** `/v1/realtime` told the model that it is spoken aloud but not how long to be, and `/v1/audio/chat` told it nothing.
  Both now say "one to three short, plain sentences, and say more only when asked to", and `/v1/audio/chat` takes its own `instructions` as `/v1/realtime` did. Nine questions to
  Qwen4 Q4_K_M, temperature 0, thinking off, at most 256 tokens, one run each:

  | Told | Words in all | Time to write all nine | Cut off at the limit | With headings, bold marks or lists |
  |---|---|---|---|---|
  | nothing (`/v1/audio/chat` until now) | 1,420 | 171 s | 6 | 9 of 9 |
  | spoken aloud, short sentences (`/v1/realtime` until now) | 981 | 97 s | 2 | 0 |
  | **and one to three of them (now)** | **676** | **73 s** | 1 | 0 |

  Six everyday questions got 56 to 70 words, a bedtime story 67. "Explain in detail ... step by step" still got 204 and ran into the limit, which is the one cut off. Not listened to yet.

This replaces the unscheduled idea in the [levers plan](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md), section K.
