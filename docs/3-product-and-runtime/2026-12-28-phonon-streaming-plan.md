# Phonon speaks while it is still making the sentence

**State: streaming implemented, live timing and listening checks pending** (2026-12-28). **2026-12-29: the owner heard Phonon more than once and called it "100% awesome", but has not confirmed that this was the streaming build.** Item 6 (five turns, talking over an answer twice) is not recorded as done. The owner: "Make a plan for it. It may be worth it later." Phonon 31M is the owner's first choice of voice. Board card: OT-0204.
Part of [Qwen4 with a voice](2026-12-22-qwen4-voice-plan.md), section 1, "Heard sooner".

**Goal:** in the voice chat (`/voice`, `/v1/realtime`) the first sound of a sentence comes about 0.03 s after Phonon gets its text, instead of when the whole sentence is ready, and the voice stops almost at once
when someone talks over it.

## What it gains

Measured on 2026-12-28 by calling the native runtime directly, model loaded, Ryzen 7 5700G, the PC in use, three runs each:

| Text | Speech | First piece (80 ms of sound) | Whole sentence, as now |
|---|---|---|---|
| 4 characters | 1.3 s | 15 to 61 ms | 168 to 212 ms |
| 69 characters | 4.3 s | 24 to 37 ms | 497 to 549 ms |
| 194 characters | 10.4 s | 27 to 37 ms | 1,180 to 1,196 ms |

- **Up to about a second per answer, more for a very long first sentence.** The rest of the wait stays: with Kokoro the first sound came 3.7 to 5.8 s after the end of a question (voice plan 5.5), and turning the question
  into text and Qwen4's first sentence are part of that. How much each takes was never timed apart; step 0 does that. *If the voice turns out to be a small part, this plan is not worth building.*
- **Memory:** nothing to speak of; the model is loaded already.
- **Not measured:** all of this with Qwen4 at work beside it.

## What the runtime does (tested 2026-12-28)

- `ptts_speak` hands over sound through a callback, at 24 kHz, which is also the rate of the voice chat (`SpeechTurnDetector.Rate`), so nothing has to be resampled.
- The pieces grow: 80, 80, 240 and 800 ms, then 1,280 ms each. In nine runs none came later than playback needed it.
- **It can be stopped:** when the callback answers `false` at the third piece (0.2 s), the call returns 0.1 s later, and the next text is spoken normally. It reported more samples (11,520) than the pieces of a
  normal run up to there hold (9,600), so the check in `Generate` that both are equal may not be used for a stopped run.
- **The same seed does not give the same sound.** Two runs with seed 42 differed, although `TtsEngines.HonorsSeed` lists Phonon. So a test cannot compare a streamed run with a whole one, sample by sample.
- About 0.14 s of quiet comes before the first word and 0.6 s after the last.

## Contracts this must satisfy

| Contract | What it promises, and who relies on it | How the plan keeps it |
|---|---|---|
| `IVoiceEngines.Speak(text, voice)` | A whole WAV and its length. `/v1/audio/chat` uses it, and five test doubles implement the interface | Unchanged. A second method with a default body is added |
| `TtsEngineRegistry.Acquire` | A lock held for one generation. **It is a `Monitor`, so the thread that took it must release it** | The whole sentence is spoken on one thread, with a callback. No `await` between taking and releasing the lock, so no `IAsyncEnumerable` over the lease |
| `ITextToSpeechPipeline.GenerateStreamAsync` | Pieces of sound in order, for all engines. The server and the command line do not call it today | Phonon's may give smaller pieces than sentences; that is allowed ("clause/sentence" in its comment is widened) |
| `PhononPipeline.Generate` | Everything in one array; refuses speed, cloning and instructions; one call at a time (`_gate`) | Built on the new method, with the same checks in one place |
| The callback from native code | Must not throw and must not wait for the network | It copies the piece and puts it in a channel without a limit; one sentence is at most a few MB |
| `/v1/realtime` events | `output_audio_transcript.delta`, then `output_audio.delta` pieces, one voice for a whole answer. The page `voice.html` plays pieces of any length one after the other | Same events in the same order, only sooner and in other sizes |
| What was heard (`Spoken`, `Cut`) | A sentence counts as heard when it starts before the point where the listener stopped | The sentence is added with its first piece, and `Ms` grows with every piece |

## What the session does today, line by line (`RealtimeVoiceSession.AnswerAsync`)

| Today | With pieces |
|---|---|
| Speaks the whole sentence, then checks whether it is still wanted; a sentence no longer wanted is dropped | Checked at every piece: the callback answers `false`, the voice stops, the rest is dropped |
| Quiet before the first sentence is cut to 50 ms, where quiet is less than 1% of the loudest sample of the clip | The loudest sample is not known yet, so a fixed level is used; quiet pieces are held back until sound comes |
| Quiet after a piece that ends in a comma, semicolon or colon is cut to 50 ms | Quiet at the end is held back until more sound comes; at the end of the sentence 50 ms of it is sent |
| Other sentences keep the quiet at both ends | Unchanged |
| Sound goes out in pieces of half a second | A piece from the voice goes out at once; one longer than half a second is cut as today |
| `ToWavBytes` and back to samples | Not needed for a voice that gives pieces |
| Errors: a missing model is an error event, anything else fails the turn | The same: an error of the speaking thread is thrown again in the session. If pieces were already sent, the answer ends as `failed` |

## Steps

- [ ] **0. Is it worth it?** Five questions through `/v1/realtime` with Qwen4, Parakeet and Phonon as they are now, twice: the end of speech, the transcript, Qwen4's first sentence, the first sound. Kokoro on the same
  questions. *Why: it shows how much of the wait is the voice. Under about 0.3 s of it, stop here and write that down.*
- [x] **1. `PhononPipeline`:** `Speak(request, Func<float[], bool> piece)` hands on every piece and stops at `false`; `Generate` gathers what `Speak` gives. `GenerateStreamAsync` runs `Speak` on a thread of its own
  and reads from a channel; leaving the loop early stops the voice. *Why: one way through the native code, so that both have the same checks.*
- [x] **2. `IVoiceEngines`:** `void Speak(string text, string voice, Func<float[], bool> piece)`, 24 kHz mono. The default body calls the old `Speak` and gives the whole clip as one piece. `CatalogVoiceEngines`
  overrides it for Phonon only, inside its lease. *Why: Kokoro, Piper, NeuTTS and the test doubles stay as they are.*
- [x] **3. A small class for the quiet at both ends** (`QuietEnds`, no threads, no clock): pieces in, pieces out, with the rules of the table above. `WithoutPauses` for whole clips goes through it too, so there is one rule.
- [x] **4. `RealtimeVoiceSession`:** each sentence is spoken in one `Task.Run` into a channel; the loop sends what arrives. The task is awaited before the next sentence and before the turn ends. *Why: as with the chat task,
  nothing of the old turn may run when the next one starts, and the engine's lock must be free.*
- [ ] **5. Playback without gaps beside Qwen4.** Measure how late pieces come while Qwen4 writes. If one comes late, the first 240 ms are gathered before anything is sent. *Why: a gap in a word is worse than 0.1 s more
  waiting; without a measured gap this is not built.*
- [ ] **6. By ear:** the owner holds a conversation of five turns, talks over an answer twice, and says whether the joins can be heard.
- [ ] **7. Guide and status:** [voice chat](../guides/voice-chat.md) names Phonon (it is missing there today, with `STINGRAY_TTS_PHONON`), and `docs/STATUS.md` gets the measured times.

## Tests

- Without a model (`RealtimeVoiceTests`, `VoiceChoiceTests`): a voice that gives pieces sends its first piece before the sentence is finished; talking over it stops the voice inside a sentence, and only what was heard is
  remembered; the next answer starts after the old voice has stopped; an error after the first piece ends the answer as failed; a voice without pieces sends exactly what it sends today.
- `QuietEnds`: the same sound cut up in different ways gives the same result; all quiet; quiet in the middle stays.
- With the real model (`STINGRAY_TEST_PHONON_MODEL`): the first piece comes before a fifth of the whole time; stopping returns within half a second; the next text is whole; every word right by Whisper for a story of
  eight sentences spoken in pieces.
- The whole `Server.Fast` and `Audio.Fast` suites, and the real build.

## Left out on purpose

- `/v1/audio/chat` with `stream=true`: each event holds a whole WAV for a sentence, and clients rely on that.
- `/v1/audio/speech`: always answers with one WAV.
- Other voices. Fish Speech, Qwen3-TTS, XTTS and MMS have streaming of their own in the library, but the voice chat does not offer them. Kokoro and Piper make a sentence in one go.
- Bullshark: it has no spoken conversation.

## Risk

Medium, and all of it in step 4: threads, the lock and stopping at the right moment. The rest is small. What decides the effort is step 0 and step 5, which need Qwen4 in memory and real-time conversations.

## Implementation evidence

Native streaming, cancellation and model controls are implemented. Focused server tests and checkpoint-backed Phonon tests pass on Windows x64. The Qwen4 live timing comparison, playback gap measurement and owner listening check remain open. See [controls](../guides/phonon-controls.md).
