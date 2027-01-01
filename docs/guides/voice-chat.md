# Guide: talk with a model

**You get:** a spoken conversation. Talk, stop, and hear the answer; talk over it and it stops.

**You need:** the server with a chat model, and three small models:

| For | Model | Get it |
|---|---|---|
| Hearing you | Parakeet v3 (418 MB), or whisper-base without it | `stingray setup parakeet-v3` |
| Speaking | Kokoro | `stingray setup speak` |
| Noticing when you stop talking | Silero VAD, `silero_vad.onnx` (2 MB) | put it in `models/`, or set `STINGRAY_SILERO_VAD_PATH` |
| Hearing whether you have finished or only pause (optional) | Smart Turn v3.2, `smart-turn-v3.2-f32.gguf` (32 MB, `audio-cpp/audio.cpp-gguf` on Hugging Face) | put it in `models/`, or set `STINGRAY_SMART_TURN_PATH` |

## From a browser

Start the server and open `http://127.0.0.1:8080/voice`. Press **Start talking** and allow the microphone. Browsers only allow a microphone on
`localhost` or over HTTPS, so from another device you need HTTPS in front. Headphones help: with loudspeakers the answer can be taken for you
talking.

## Choosing a voice

One voice speaks a whole answer. `GET /v1/audio/voices` lists the installed ones, the default first.

| Where | How |
|---|---|
| The page `/voice` | the list beside the button (shown when there are two or more voices) |
| `/v1/realtime` | `session.update` with `session.audio.output.voice`; it applies from the next answer |
| `/v1/audio/chat` | the form field `voice` |

A voice that is not installed is refused with the installed names: status 400 on `/v1/audio/chat`, an `error` event on `/v1/realtime`, where the
session keeps its voice. The default is `af_heart`; without Kokoro it is Piper.

**Adding a voice**

- **Kokoro:** each voice is a file named `kokoro-voice-<name>.gguf` in the folder that holds the Kokoro model (the model home,
  `%LOCALAPPDATA%\stingray\models` on Windows unless `STINGRAY_MODEL_HOME` is set). See what there is and fetch one:

  ```
  stingray pull -r cstr/kokoro-voices-GGUF --list
  stingray pull -r cstr/kokoro-voices-GGUF -q kokoro-voice-<name>.gguf -o <model home>
  ```

  Kokoro here reads English; voices made for other languages have not been tried.
- **Piper:** `stingray setup piper-lessac` installs one voice, listed as `piper-lessac`. The voice is for research use only; setup shows the terms.
- **NeuTTS 2E:** set `STINGRAY_TTS_NEUTTS` to its file before the server starts. It adds nine English speakers, `neutts-emily` to `neutts-mateo`. The model loads with the first
  sentence and stays loaded.
- **Phonon 31M:** set `STINGRAY_TTS_PHONON` to its `model.q8.gguf` before the server starts. Its own voice is listed as `phonon-default`. Every voice file in a folder `voices`
  beside the model is one more: `voices/Zoey.safetensors` is listed as `phonon-Zoey`. The makers publish 42 English ones (15 American, 15 British, 12 characters) in
  `gradium/phonon-voices`; the files there are named by an ID, so give each the name you want to call it by.

Bark and the other engines are not offered in a conversation: the answer is spoken one sentence at a time, and only voices that stay the same
between sentences belong there.

## From your own program

In your own ASP.NET app, set `"AllowedHosts": "localhost;127.0.0.1;[::1]"` (or your own host names) in `appsettings.json`, as Stingray's server does.
The connection refuses pages from other sites by comparing the page's address with the host it was called by, and that check is only as good as the
host names you accept.

`/v1/realtime` is a WebSocket that uses the message format of the OpenAI Realtime API, with 16-bit mono PCM at 24 kHz both ways.

| You send | What it does |
|---|---|
| `input_audio_buffer.append` | microphone sound, as it comes |
| `session.update` | `instructions`, the voice ([above](#choosing-a-voice)), and `turn_detection` (`threshold` 0.5, `prefix_padding_ms` 300, `silence_duration_ms` 500, `create_response`, `interrupt_response`), or `null` to decide the turns yourself. With Smart Turn installed, `turn_detection` can be `{"type": "semantic_vad", "eagerness": "auto"}`: a finished sentence ends the turn after 0.2 s of silence, an unfinished one is waited for, up to 2 s (`high`), 4 s (`medium`, `auto`) or 8 s (`low`). The page `/voice` uses it when it can |
| `input_audio_buffer.commit`, `response.create` | end the turn and ask for the answer, when turn detection is off |
| `conversation.item.create`, `response.create` | ask in writing |
| `conversation.item.truncate` | how much of the answer was played before it was cut off; the rest is forgotten |
| `response.cancel`, `input_audio_buffer.clear` | stop the answer; drop the sound collected so far |

It sends back the turn events, the transcript of what you said, and the answer as text and sound, sentence by sentence. Not supported: tools,
pictures, answers in text only and other sound formats. The OpenAI client libraries have not been tried.

For one question and one answer without a connection, use `POST /v1/audio/chat`: send a WAV as `file` or a typed question as `text`, `stream=true`
to get each sentence as it is ready, and the same `conversation_id` to go on with a conversation.

**How long and in what style it answers.** Both routes tell the model that it is heard: one to three short, plain sentences unless you ask for more, and no lists or markup.
Your own `instructions` take the place of that: a form field on `/v1/audio/chat`, `session.update` on `/v1/realtime`. Sent empty, the model gets none.

## Limits

- An answer is at most 256 tokens long and is given without thinking.
- The conversation is kept in memory and ends with the connection.
- The voice cannot stop inside a sentence. When you interrupt, nothing more is sent, but the sentence being made is finished first.
- A turn longer than two minutes is cut there.
- Pages from other websites are refused. Programs are not checked: like the rest of the server, this has no login
  ([before you expose it](serve-an-api.md#before-you-expose-it)).
## Streaming transcription with turn detection

Connect a WebSocket to `/v1/audio/transcriptions/stream`. Send binary messages containing whole little-endian signed 16-bit mono PCM samples at 24 kHz, up to 65,536 bytes per message. The server uses the installed Silero detector and the same preferred transcription model as voice chat. A missing detector returns HTTP 503.

The server sends JSON messages with a `type` field. `speech.started` and `speech.stopped` identify the turn and its audio time. `transcription.delta` contains a text segment and timestamps, and `transcription.completed` contains the combined text. Segment timing and latency depend on the recognizer. Parakeet uses two-second windows and Whisper uses thirty-second windows. Send the text message `finish` to flush the current turn and receive `session.finished` before closing. Errors are reported as `transcription.error` or `session.error`.
