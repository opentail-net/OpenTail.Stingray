# Phonon native runtime

`ptts_ffi.dll` is built from [gradium-ai/xn-ptts](https://github.com/gradium-ai/xn-ptts) at commit `b1826d1aeb181fc85f134d3e78409ae0fd1b9e1e` (version 0.10.2).

The Windows x64 DLL was built with Rust's `x86-64-v3` CPU baseline using `cargo build --release --locked -p ptts-ffi`. This runtime code is offered under MIT or Apache-2.0. The corresponding license texts are next to this file. The Phonon 31M checkpoint remains a separately downloaded Apache-2.0 model and is not embedded in this DLL.

Rebuild it with `tools/build-phonon-native.ps1 -SourcePath <pinned xn-ptts checkout>`. The script checks the source commit, applies the portable CPU baseline, builds the native FFI, and places the resulting DLL in the audio project's Windows runtime folder. The C# project copies that DLL into application and test output folders.

The build script temporarily applies `stingray-options.patch` to the clean pinned checkout and reverses it after the build. The patch exposes CPU duration conditioning, guidance, chunk size, EOS and frame limits, flow steps and inline decoding through the C ABI. Build from a Visual Studio x64 developer shell with the Windows SDK and MSVC libraries available. See [Phonon controls](../../docs/guides/phonon-controls.md) for usage and limitations.

This bundled native artifact has been exercised through the Stingray C# wrapper on the Ryzen 7 5700G. Other Windows x64 hardware still needs broad compatibility testing. The x86-64-v3 baseline requires AVX2, FMA and F16C.
