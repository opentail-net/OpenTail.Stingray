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
magnitudes followed by 641 phases. PCM is mono at 24 kHz. The generated files
remain local. The test is skipped when the reference directory or projector
is unavailable.
