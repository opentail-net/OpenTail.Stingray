# Muse-Glimmer vision reference

The reference uses the public llama.cpp mtmd API at revision
`ce54623002ad98e7dca6620e43af2a5ca1086a73`. Build llama.cpp with
`GGML_BLAS=OFF`, `GGML_CUDA=OFF`, and `GGML_VULKAN=OFF`. The reference
sets GPU layers to zero, disables GPU use and warmup, and uses eight CPU
threads. The text model is loaded for vocabulary and architecture metadata only.

The synthetic image is 84 by 56 RGB pixels. For channel c at (x,y), the byte
is `(x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255`. The expected
result is six raster-order vectors of width 6,656 in little-endian F32.
This exercises image preprocessing, positional embeddings, 2D RoPE, the
vision transformer, pixel shuffle, and the projection MLP. A separate larger
grid is needed to exercise multiple sparse attention windows.

Build from a Visual Studio Developer PowerShell with `$src` pointing at the
pinned llama.cpp checkout, `$build` at its CPU-only build directory, and
`$fixture` at this directory.

```powershell
cl /std:c++17 /EHsc /O2 "/I$src\include" "/I$src\ggml\include" "/I$src\tools\mtmd" "$fixture\muse-glimmer-reference.cpp" "/Fe:$env:TEMP\muse-glimmer-reference.exe" /link "/LIBPATH:$build\src\Release" "/LIBPATH:$build\ggml\src\Release" "/LIBPATH:$build\tools\mtmd\Release" llama.lib mtmd.lib ggml.lib ggml-base.lib
$env:PATH = "$build\bin\Release;$env:PATH"
& "$env:TEMP\muse-glimmer-reference.exe" 'F:\_models\muse-glimmer-30b\Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf' 'F:\_models\muse-glimmer-30b\mmproj-Muse-Glimmer-30B-Q4_K_M.gguf' "$env:TEMP\muse-glimmer-ref"
```

Run the 1.5 variant with its matching text model and projector.

```powershell
& "$env:TEMP\muse-glimmer-reference.exe" 'F:\_models\muse-glimmer-1.5-30b\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf' 'F:\_models\muse-glimmer-1.5-30b\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf' "$env:TEMP\muse-glimmer-1.5-ref"
```

An optional fourth argument names a directory for intermediate tensor
captures. These include position addition, window permutation, pre-layernorm,
layers 0, 3 and 49, inverse permutation, pixel shuffle and projection.
The output fixtures are gzip-compressed in `TestData/MuseGlimmer`. Their
uncompressed SHA-256 values are `3220a583b9ac691baf110a3a5373387250d4e881a4de329cb877eba17ef7dabc`
for 30B and `38b9501986850237394757bc834f08cab1e5619c8e64886e3dff95d734b063cb`
for 1.5. Both reference runs produced six tokens of width 6,656.
The managed comparison can be run with

```powershell
dotnet run --project tests/OpenTail.Stingray.Tests.Vision --no-restore -- -class '*MuseGlimmerProjectorReferenceTests' -showLiveOutput
```

## Temporal pair

Pass `--video-pair` as the fourth argument to the reference executable with
the 1.5 text model and projector. This supplies two adjacent mergeable video
frames, 112 × 112 RGB24. The first frame uses the same channel formula above
and the second is its byte-wise inverse. The video path pools 2 × 2 patches
before the spatial merge, yielding four vectors of width 6,656.

```powershell
& "$env:TEMP\muse-glimmer-reference.exe" 'F:\_models\muse-glimmer-1.5-30b\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf' 'F:\_models\muse-glimmer-1.5-30b\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf' "$env:TEMP\muse-1.5-video-pair-ref" --video-pair
```

The uncompressed `muse-1.5-video-pair.f32.gz` SHA-256 is
`cb8980d775d55b9e60e9a969cc508f514300f056faf89347c301dad6d97e9feb`.
The managed comparison is in `MuseGlimmerVideoPairReferenceTests`.
