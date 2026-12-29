# LFM3 audio references

`llama-reference.json` contains selected Q8 projector output rows and norms from
TensorSharp revision `bbf836269d45c4d3c405988fcce8beb1935a4c78`. The upstream
fixture records llama.cpp `d3c3e242c`, libmtmd on ggml-metal. The adapted
signal generators and reference data retain the BSD-3-Clause attribution in
`third_party/licenses/TensorSharp-BSD-3-Clause.txt`. The test checks the PCM
SHA-256 before comparing encoder rows.

## CPU transcription reference

Generate the local speech fixture with Windows PowerShell 5.1 and Microsoft
David Desktop installed:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tests/OpenTail.Stingray.Tests.Audio.Fast/Fixtures/Lfm3Audio/GenerateSyntheticSpeech.ps1
Get-FileHash "$env:TEMP\lfm3-synthetic-asr.wav" -Algorithm SHA256
```

The generated WAV is 16 kHz mono PCM16. The reference run's SHA-256 was
`07FDEACAA20312E9330D94995575F9FC0EEE333A071F6F8C8868D278E1350C96`.
Voice versions can change the waveform. The generated Microsoft voice audio
remains local and is not redistributed here.

The CPU-only llama.cpp build at `ce54623002ad98e7dca6620e43af2a5ca1086a73`
used `GGML_BLAS=OFF`, `GGML_CUDA=OFF` and `GGML_VULKAN=OFF`. With
`$llama` set to the Release binary directory, the command was:

```powershell
& "$llama\llama-mtmd-cli.exe" -m 'F:\_models\lfm3-omni-2b\LFM3-Omni-2B-Q4_K_M.gguf' --mmproj 'F:\_models\lfm3-omni-2b\mmproj-LFM3-Omni-2B-Q8_0.gguf' -ngl 0 --no-mmproj-offload --no-warmup -t 8 -c 2048 --jinja --temp 0 -n 64 -sys 'Perform ASR in English.' -p '<__media__>' --audio "$env:TEMP\lfm3-synthetic-asr.wav"
```

The system prompt is `Perform ASR in English.` and the user turn contains
only audio. The generated output was
`</think>The quick brown fox jumps over the lazy dog.`.

## Fixed-code waveform reference

`lfm3-waveform-reference.cpp` uses the pinned public mtmd generation API on
CPU, with a scheduler callback to capture `polar_out`. It generates six
deterministic code frames, crossing the 30-position waveform attention window.
It writes both one-call and per-code-frame polar and PCM outputs, including
the final ISTFT flush. The code formula is `(frame * 173 + codebook * 131 + 7) % 2016`.

From a Visual Studio Developer PowerShell, set `$src` to the pinned llama.cpp
checkout, `$build` to its CPU-only build directory and `$fixture` to this
directory. Example for the Visual Studio Release build

```powershell
cl /std:c++17 /EHsc /O2 "/I$src\include" "/I$src\ggml\include" "/I$src\tools\mtmd" "$fixture\lfm3-waveform-reference.cpp" "/Fe:$env:TEMP\lfm3-waveform-reference.exe" /link "/LIBPATH:$build\src\Release" "/LIBPATH:$build\ggml\src\Release" "/LIBPATH:$build\tools\mtmd\Release" llama.lib mtmd.lib ggml.lib ggml-base.lib
$env:PATH = "$build\bin\Release;$env:PATH"
& "$env:TEMP\lfm3-waveform-reference.exe" 'F:\_models\lfm3-omni-2b\LFM3-Omni-2B-Q4_K_M.gguf' 'F:\_models\lfm3-omni-2b\mmproj-LFM3-Omni-2B-Q8_0.gguf' "$env:TEMP\lfm3-waveform-ref"
$env:STINGRAY_LFM3_WAVEFORM_REFERENCE = "$env:TEMP\lfm3-waveform-ref"
dotnet run --project tests/OpenTail.Stingray.Tests.Audio.Fast --no-restore -- -class '*Lfm3WaveformReferenceTests'
```

The reference writes little-endian F32 files. Polar frames contain 641 log
magnitudes followed by 641 phases. PCM is mono at 24 kHz. The split outputs
are embedded as gzip resources for the test. The uncompressed SHA-256 values
are `58ef59b47e2f4dec4f8c0f30da9a801f1382eb4d6f487aaa2724cc867fd7768f`
for polar frames and `07ac24352a9ed3aec7b2b7e70918300737e90789cb1a3ef10b2c31c4d384fac0`
for PCM. The CPU comparison measured 1.23% relative RMS on polar frames and
3.78% on PCM. Reference whole and split output were bit-identical. Setting
`STINGRAY_LFM3_WAVEFORM_REFERENCE` also checks regenerated output against the
embedded data. The test skips when the projector is unavailable.

## Fixed-hidden depthformer reference

`lfm3-depthformer-reference.cpp` uses the same CPU-only mtmd API and writes
all-masked and alternating-known codebook logits plus fully-known feedback.
Hidden values are `((i * 17 % 101) - 50) / 100` for 2,048 positions.
Known codes are `(codebook * 131 + 7) % 2016`; masked codes are -1.
The three outputs are embedded as gzip-compressed little-endian F32.
The CPU comparison measured worst-codebook relative RMS of 3.97% and cosine
0.999250 for masked logits, 3.67% and 0.999358 for partial logits, and
bit-identical feedback.
Their uncompressed SHA-256 values are
`8b31b86ded8377008842189436e21a4d2a6d77de7c2916ae63679e1777de4397`
(masked logits), `2c45b42774ba4985ad920861d6bed577b4f5171c7836d2febccd4efee66004fc`
(partial logits), and `991db0b1203ca60419f60a02637bfa7e2c6023ba954477ce96525d34e24d05e1`
(feedback). Compile and run from Developer PowerShell as follows.

```powershell
cl /std:c++17 /EHsc /O2 "/I$src\include" "/I$src\ggml\include" "/I$src\tools\mtmd" "$fixture\lfm3-depthformer-reference.cpp" "/Fe:$env:TEMP\lfm3-depthformer-reference.exe" /link "/LIBPATH:$build\src\Release" "/LIBPATH:$build\ggml\src\Release" "/LIBPATH:$build\tools\mtmd\Release" llama.lib mtmd.lib ggml.lib ggml-base.lib
$env:PATH = "$build\bin\Release;$env:PATH"
& "$env:TEMP\lfm3-depthformer-reference.exe" 'F:\_models\lfm3-omni-2b\LFM3-Omni-2B-Q4_K_M.gguf' 'F:\_models\lfm3-omni-2b\mmproj-LFM3-Omni-2B-Q8_0.gguf' "$env:TEMP\lfm3-depthformer-ref"
dotnet run --project tests/OpenTail.Stingray.Tests.Audio.Fast --no-restore -- -class '*Lfm3DepthformerReferenceTests' -showLiveOutput
```

## Native TTS prompt and feedback hidden states

`lfm3-prompt-hidden-reference.cpp` uses the pinned CPU-only llama.cpp build
above with the Q4_K_M text checkpoint. It tokenizes the literal TTS prompt for
“Hello, world.” and saves the post-final-norm hidden state, then decodes one
synthetic embedding at the next position. Embedding values are
`((i * 17 % 101) - 50) / 100` for 2,048 positions. The 32 token IDs are
recorded in the managed test. Both hidden vectors are embedded as gzip F32.
The managed comparison measured 4.18% relative RMS and 0.999140 cosine for the prompt, and 3.40% and 0.999467 for feedback.
The uncompressed SHA-256 values are
`afc30a9f20670bb22e0facd009d2b4661b36e818cd5fc2256d50cbe43dd6a6f2`
(prompt) and `d1f952964e627282cff35b38fc656d1dd9dc4cb387e837332146686e9e9bd816`
(feedback). Build and run from Developer PowerShell using the same `$src`,
`$build`, and `$fixture` variables as above.

```powershell
cl /std:c++17 /EHsc /O2 "/I$src\include" "/I$src\ggml\include" "$fixture\lfm3-prompt-hidden-reference.cpp" "/Fe:$env:TEMP\lfm3-prompt-hidden-reference.exe" /link "/LIBPATH:$build\src\Release" "/LIBPATH:$build\ggml\src\Release" llama.lib ggml.lib ggml-base.lib
$env:PATH = "$build\bin\Release;$env:PATH"
& "$env:TEMP\lfm3-prompt-hidden-reference.exe" 'F:\_models\lfm3-omni-2b\LFM3-Omni-2B-Q4_K_M.gguf' "$env:TEMP\lfm3-prompt-hidden-reference"
dotnet run --project tests/OpenTail.Stingray.Tests.Audio.Fast --no-restore -- -class '*Lfm3PromptHiddenReferenceTests' -showLiveOutput
```
