# Guide: talk with a model

**You get:** a spoken conversation. Talk, stop, and hear the answer; talk over it and it stops.

**You need:** the server with a chat model, and three small models:

| For | Model | Get it |
|---|---|---|
| Hearing you | Parakeet v3 (418 MB), or whisper-base without it | `stingray setup parakeet-v3` |
| Speaking | Kokoro | `stingray setup speak` |
| Noticing when you stop talking | Silero VAD, `silero_vad.onnx` (2 MB) | put it in `models/`, or set `STINGRAY_SILERO_VAD_PATH` |

## From a browser

Start the server and open `http://127.0.0.1:8080/voice`. Press **Start talking** and allow the microphone. Browsers only allow a microphone on
`localhost` or over HTTPS, so from another device you need HTTPS in front. Headphones help: with loudspeakers the answer can be taken for you
talking.

## From your own program

`/v1/realtime` is a WebSocket that uses the message format of the OpenAI Realtime API, with 16-bit mono PCM at 24 kHz both ways.

| You send | What it does |
|---|---|
| `input_audio_buffer.append` | microphone sound, as it comes |
| `session.update` | `instructions`, the voice, and `turn_detection` (`threshold` 0.5, `prefix_padding_ms` 300, `silence_duration_ms` 500, `create_response`, `interrupt_response`), or `null` to decide the turns yourself |
| `input_audio_buffer.commit`, `response.create` | end the turn and ask for the answer, when turn detection is off |
| `conversation.item.create`, `response.create` | ask in writing |
| `conversation.item.truncate` | how much of the answer was played before it was cut off; the rest is forgotten |
| `response.cancel`, `input_audio_buffer.clear` | stop the answer; drop the sound collected so far |

It sends back the turn events, the transcript of what you said, and the answer as text and sound, sentence by sentence. Not supported: tools,
pictures, answers in text only, other sound formats and `semantic_vad`. The OpenAI client libraries have not been tried.

For one question and one answer without a connection, use `POST /v1/audio/chat`: send a WAV as `file` or a typed question as `text`, `stream=true`
to get each sentence as it is ready, and the same `conversation_id` to go on with a conversation.

## Limits

- An answer is at most 256 tokens long and is given without thinking.
- The conversation is kept in memory and ends with the connection.
- The voice cannot stop inside a sentence. When you interrupt, nothing more is sent, but the sentence being made is finished first.
- A turn longer than two minutes is cut there.
- Pages from other websites are refused. Programs are not checked: like the rest of the server, this has no login
  ([before you expose it](serve-an-api.md#before-you-expose-it)).
