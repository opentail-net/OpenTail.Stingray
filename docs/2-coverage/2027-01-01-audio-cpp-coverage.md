# audio.cpp: what it covers beside us, and how popular the gap is

Written on 2027-01-01 at the owner's wish. Source: audio.cpp at `4b3ff2cc` (2026-12-31), its README and `docs/model_licenses.md`; downloads and likes from Hugging Face the same day. Nothing of theirs was run for this page.

## In short

- **audio.cpp is big and moves fast:** started on 2026-06-23, 5,262 stars, 1,294 changes since our copy of 5 September. Its README claims 191 model families. Its own model page had 13.1 million downloads in the last 30 days.
- **We have 33 of the 194 families in its tables.** They hold 56% of the downloads of all the original models (40.0 of 71.1 million), mostly Kokoro and Qwen3-TTS, and 45% of the likes (49 of 111 thousand).
- **Of the 161 we lack, 74 are little used** (under 10,000 downloads a month and under 300 likes). 31 have 500 likes or more.

| Kind | audio.cpp | Ours among them |
|---|---|---|
| Speech and conversation | 75 | 16 |
| Recognition and analysis | 65 | 10 |
| Conversion and cleaning | 31 | 1 |
| Music, video and editing | 23 | 6 |

Partly ours, counted as lacking: LFM3-Audio (we have LFM3-Omni), Fun-ASR-Nano (code is there, no STATUS row), MiniMax-H3 (we make its pictures only), CrisperWhisper (we run Whisper itself).

## The popular part of the gap

**Since built here (2027-01-01):** Chatterbox (the original), ZONOS3 Mini, Supertonic 3, Nemotron 3 Diarization and Cohere Transcribe 2 Nano ([plan and results](2027-01-01-popular-speech-models-plan.md)). Then Maya1, Kitten TTS Mini 0.8, Smart Turn v3, Phonon-2, NeuTTS Mini 1, Kale TTS 1 Base, Conformer-CTC Small and VoxCPM 1 ([the easy ports](2027-01-01-easiest-audio-cpp-ports-plan.md)). The rest of this page is the picture before that work.

Downloads are for the last 30 days. Likes are harder to inflate.

| Model | What it does | Downloads | Likes | Commercial use |
|---|---|---|---|---|
| Chatterbox, the original (we have Turbo only) | speech in 21 languages, voice copying | 4,737,966 | 2,018 | yes |
| Cohere Transcribe 2.0 and Nano | speech to text, word times | 136,874 | 2,397 | yes |
| Fish Drama 3 | speech, voice copying | 187,298 | 1,516 | with conditions |
| Haru | spoken conversation | 90,464 | 1,564 | yes |
| Supertonic 3 | small, fast speech in many languages | 238,636 | 1,082 | yes |
| IndexTTS 2 and 2.5 | speech with feeling, voice copying | 65,972 | 1,094 | with conditions |
| ZONOS3 Mini | speech, voice copying | 498,833 | 561 | yes |
| Nemotron 3.5 Transcribe 30B | speech to text, questions about sound | 89,917 | 1,055 | yes |
| Voice Isolator (Inworld) | removes noise around a voice | 111,121 | 925 | yes |
| Nemotron 3 Diarization | who speaks when | 204,170 | 849 | yes |
| GigaAM v3 and v4 | speech to text, strong in Russian | 348,767 | 727 | yes |
| TinyASR (Telegram) | very small speech to text, 23 languages | not counted | 3,743 | yes, under the GPL-3.0 |
| Pocket TTS (Kyutai) | very small speech | 1,497 | 3,395 | yes |

**Downloads that mislead:** MiniMax-H3 (7.3 million) is a video model first. Maya1's 592,230 are nearly all its sound decoder; the model itself has 11,579. WeSpeaker (4.1 million) is fetched as a part of other programs. VieNeu (3.7 million) has 150 likes.

## Whole kinds of work we do not have

Searched in `src` on 2027-01-01, nothing found: splitting songs into instruments, removing noise from speech, wake words. Who speaks when (diarization) we have only as part of VibeVoice ASR, which labels speakers in its text; there is no model for it alone. audio.cpp has several models for each.

## What we have and audio.cpp does not list

Orpheus, Bark, Dia, Parler, MeloTTS, MMS-TTS, Kyutai TTS 1.6B, CosyVoice 2, Paraformer, Wav2Vec2, Parakeet CTC, AudioGen.

## Suggested order, if any (not decided)

1. **Chatterbox, the original:** by far the most used, its licence allows commercial use, and we already run Turbo.
2. **Diarization (Nemotron 3):** would tell speakers apart for every transcription model we have, not only VibeVoice ASR.
3. **Supertonic 3 or Pocket TTS:** small voices that suit a processor.
4. **Cohere Transcribe 2.0:** the most liked newcomer for speech to text.
