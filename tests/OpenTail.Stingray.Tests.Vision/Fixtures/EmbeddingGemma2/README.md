# EmbeddingGemma 2 image reference

The reference uses llama.cpp revision
`ce54623002ad98e7dca6620e43af2a5ca1086a73`, built with
`GGML_BLAS=OFF`, `GGML_CUDA=OFF` and `GGML_VULKAN=OFF`. It uses
eight CPU threads, no GPU layers, the public mtmd vision API and the mixed
llama batch API. The text and projector are the matching Unsloth
`embeddinggemma-2-GGUF` files at revision
`031f0d4b35536f69ab3509d4893c923264fcf253`.

- `embeddinggemma-2-Q8_0.gguf` SHA-256
  `6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc`
- `mmproj-Q8_0.gguf` SHA-256
  `90e7b0238009e2954f856f2081dcf7f35af026b64c765e98f4777053e1754460`

The synthetic RGB image is 480 × 432. Channel c at (x,y) is
`(x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255`.
The sequence is BOS, `title: none | text: `, image start, 90 projected
rows, image end, ` red and blue`, EOS. The reference reports 104 input
rows and 768 output values. The two gzip fixtures in the ForwardPass test
project contain little-endian F32 values.

- Projected SHA-256
  `7ed1a03b631d8c3f55c006415a74daf5cd288cc49f9c3ded3470970b9b542553`
- Pooled SHA-256
  `f126c4955052aff6cb554ebb554dcf73d1a2ce3429578a8c9a70b9840aaea30d`

The CPU comparison measured 3.8772% relative RMS and 0.999249 cosine
for projected rows, and 1.3704% and 0.999906 for the unnormalized pooled
vector. The tests require the pinned files and skip when unavailable.

From Developer PowerShell, with `$src` and `$build` pointing at the
pinned llama.cpp source and CPU build, and `$fixture` at this directory

```powershell
cl /std:c++17 /EHsc /O2 "/I$src\include" "/I$src\ggml\include" "/I$src\tools\mtmd" "$fixture\embeddinggemma2-image-reference.cpp" "/Fe:$env:TEMP\embeddinggemma2-image-reference.exe" /link "/LIBPATH:$build\src\Release" "/LIBPATH:$build\ggml\src\Release" "/LIBPATH:$build\tools\mtmd\Release" llama.lib mtmd.lib ggml.lib ggml-base.lib
$env:PATH = "$build\bin\Release;$env:PATH"
& "$env:TEMP\embeddinggemma2-image-reference.exe" "$modelDir\embeddinggemma-2-Q8_0.gguf" "$modelDir\mmproj-Q8_0.gguf" "$env:TEMP\embeddinggemma2-image-ref"
$env:STINGRAY_EMBEDDINGGEMMA2_IMAGE_DIR = $modelDir
dotnet run --project tests/OpenTail.Stingray.Tests.ForwardPass --no-restore -- -class '*GemmaEmbedding2ImageReferenceTests' -showLiveOutput
```

The CPU API is `GemmaEmbedding2ImagePipeline.Load(textPath, projectorPath)`.
Pass ordered `GemmaEmbedding2InputPart.Text` and `Image` records to
`Embed`. Images are tightly packed RGB24. The default image budget is
280 soft tokens, and the supported budgets are 70, 140, 280, 560 and 1120.
An image part can override its budget with `MaxTokens`. Pass a
`CancellationToken` to `Embed` to cancel between parts or before the text
encoder runs. An active CPU forward pass completes before cancellation is observed.
The pipeline returns a mean-pooled projected vector with optional
Matryoshka truncation and L2 normalization. Audio and video are outside
this lane.
