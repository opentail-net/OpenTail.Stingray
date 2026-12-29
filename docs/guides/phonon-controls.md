# Phonon speech controls

Phonon 31M generates English speech at 24 kHz. The CLI and `/v1/audio/speech` support the same model controls. Defaults preserve the checkpoint's generation settings. A request without a seed receives a fresh random seed.

```powershell
stingray tts --engine phonon -m F:\_models\tts\phonon-31m-en -t "The next train leaves at twelve thirty." --voice default --duration-delta 0.3 --temperature 0.2 --seed 42 -o speech.wav
```

`--duration-delta` changes the model's duration conditioning. Negative values generally speak faster and positive values slower. Try `-0.3` and `0.3` first. The ordinary `--speed` multiplier is mapped to duration conditioning. The API accepts either speed or an explicit duration delta.

One local comparison on the English checkpoint, with seed 42, temperature 0.2 and inline decoding, produced 5.04 s at -0.3, 5.84 s at 0, and 7.28 s at +0.3 for the same two sentences. Results vary with text and runtime.

Other options include `--phonon-cfg` (1 disables guidance), `--phonon-chunk-tokens`, `--phonon-eos`, `--phonon-flow-steps` (1–16), `--phonon-min-frames`, `--phonon-max-frames`, `--phonon-no-sampling`, `--phonon-inline-decode`, and `--phonon-normalize en|none`. Frame limits apply per text chunk. Lower EOS thresholds can lengthen speech. Higher flow steps and guidance can increase computation. A seed is useful for comparisons, though identical audio is not guaranteed across runtimes or decoding modes.

Use `--phonon-voice-file PATH` to register a compatible `.safetensors` voice for that invocation. `--voice NAME` supplies the registration name, otherwise the file name is used. Voices already in the checkpoint's `voices` folder remain available by name. The installed 31M checkpoint has no speaker encoder weights for cloning from a WAV. Free-text emotion and pitch instructions are unavailable.

For HTTP requests, place settings in the `phonon` object.

```json
{"model":"phonon","input":"Hello there.","voice":"default","seed":42,"phonon":{"duration_delta":0.3,"temperature":0.2,"normalize_text":true}}
```

The response remains a WAV. The realtime voice route streams native PCM pieces for Phonon and stops generation when a response is cancelled. `PhononPipeline.GenerateStreamAsync` also exposes native pieces to .NET callers. Timing data is available through `LastTimings` after synthesis.
