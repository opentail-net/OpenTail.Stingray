# Qwen4 with a voice

> Open items moved to [the open work plan](../4-performance/2026-12-29-qwen4-open-work-plan.md) on 2026-12-29. Closed items are in [the done file](../done/2026-12-22-qwen4-voice-plan-completed-items-2026-12.md). This file keeps the history and evidence.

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

## 1. Heard sooner

The figure that matters is the time from the end of the question to the first sound, then no gaps between sentences.

## 2. Sharing the processor

Qwen4 and the voice use the same cores, so either can starve the other.

## 3. A steady voice

Each sentence is a separate call to the speech engine, so the speaker must not depend on chance.

## 4. A conversation

## 5. A voice chat

Talk, stop talking, and hear the answer, with no button and no file to upload. Needs 0.3 and section 4 first.

Checked 2026-12-22 (`RealtimeVoiceTests`; and `/voice` in headless Chrome with a recording as the microphone, Silero, Parakeet v3 and Kokoro real,
SmolLM2 1.7B in place of Qwen4, 6 threads, PC in use, one run): both questions were heard, talking over the first answer dropped it, and the second
was spoken in full. From the end of the question to its transcript 1.0 s; to the first sound 8.5 s, most of it Kokoro making a 5 s first
sentence. With the faster Kokoro (section 1), second run: **5.8 s** for a long first sentence, **3.4 s** for a short one, and the answer stopped while
it was being spoken. Not checked: Qwen4, loudspeakers with echo, a person's voice, other browsers.

This replaces the unscheduled idea in the [levers plan](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md), section K.
