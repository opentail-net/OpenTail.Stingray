
namespace OpenTail.Stingray.Cuda;

/// <summary>
/// The assembly's single <see cref="DllImportResolver"/> (only one may be registered
/// per assembly): handles NVRTC version probing and CUDA runtime/cuBLAS major-version
/// selection. Registered from the static constructors of both <see cref="NvrtcInterop"/>
/// and <see cref="CuBlasInterop"/> so it is in place before the first P/Invoke binds,
/// whichever interop class is touched first.
///
/// The runtime imports stay pinned to the CUDA 12 SONAMEs (<c>cudart64_12</c> /
/// <c>cublas64_12</c>). Resolution policy:
///   - <c>STINGRAY_CUDA13=1</c> prefers the CUDA 13 pair when both DLLs load (A/B knob —
///     every entry point we import exists unchanged in 13.x);
///   - otherwise CUDA 12 is used when present (default, matches the NVRTC the kernels
///     are JIT'd against; PTX is forward-compatible via the driver);
///   - when 12 is absent (CUDA-13-only toolkit installs), 13 loads as a fallback
///     instead of hard-failing model load.
/// cudart and cublas are decided as a PAIR so a mixed 12/13 process never occurs.
/// The imports carry the Windows names; on Linux the same libraries have other ones (<see cref="FileNames"/>).
/// </summary>
internal static class CudaLibraryResolver
{
    private static int s_registered;
    private static int s_runtimeMajor; // 0 = undecided; then 12 or 13

    internal static void Register()
    {
        if (Interlocked.Exchange(ref s_registered, 1) != 0) return;
        NativeLibrary.SetDllImportResolver(typeof(CudaLibraryResolver).Assembly, Resolve);
    }

    private static nint Resolve(string name, System.Reflection.Assembly asm, DllImportSearchPath? path)
    {
        if (name is "cudart64_12" or "cublas64_12" && DecideRuntimeMajor() == 13) name = name.Replace("_12", "_13");
        foreach (var file in FileNames(name, OperatingSystem.IsLinux()))
            if (NativeLibrary.TryLoad(file, out nint h)) return h;
        return nint.Zero;
    }

    /// <summary>
    /// The files that may hold a library the imports name, best first; empty for one that is not CUDA's. The names are those in NVIDIA's own packages
    /// (nvidia-cuda-runtime, nvidia-cublas and nvidia-cuda-nvrtc, 12.9 and 13.5, and 11.8 for NVRTC, read 2026-12-25), and the driver's.
    /// </summary>
    internal static string[] FileNames(string name, bool linux) => (name, linux) switch
    {
        ("nvrtc", false) => ["nvrtc64_120_0", "nvrtc64_130_0", "nvrtc64_112_0", "nvrtc64_11"],
        ("nvrtc", true) => ["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so.11.2"],
        ("nvcuda", true) => ["libcuda.so.1"],
        ("nvcuda" or "cudart64_12" or "cudart64_13" or "cublas64_12" or "cublas64_13", false) => [name],
        ("cudart64_12" or "cudart64_13" or "cublas64_12" or "cublas64_13", true) => [$"lib{name[..^5]}.so.{name[^2..]}"],
        _ => [],
    };

    private static int DecideRuntimeMajor()
    {
        int major = Volatile.Read(ref s_runtimeMajor);
        if (major != 0) return major;

        // Probe the preferred pair first and only fall back to the other major when it
        // is absent, so the unused version's DLLs are never pulled into the process
        // (TryLoad maps the library; cublas alone is hundreds of MB of image). Probe
        // handles are freed — the resolver reloads the chosen pair on demand, which is
        // a cheap refcount bump on the OS loader cache.
        bool prefer13 = Environment.GetEnvironmentVariable("STINGRAY_CUDA13") == "1";
        if (prefer13)
        {
            major = CanLoadPair("cudart64_13", "cublas64_13") ? 13 : 12;
        }
        else
        {
            major = CanLoadPair("cudart64_12", "cublas64_12") ? 12
                  : CanLoadPair("cudart64_13", "cublas64_13") ? 13
                  : 12; // neither loads — keep the pinned name so the standard load error surfaces
        }
        if (major == 13)
        {
            Console.Error.WriteLine("[OpenTail.Stingray] CUDA runtime: using version 13"
                + (prefer13 ? " (STINGRAY_CUDA13=1)" : " (CUDA 12 runtime not found)"));
        }
        Volatile.Write(ref s_runtimeMajor, major);
        return major;

        static bool CanLoadPair(string cudart, string cublas)
        {
            bool linux = OperatingSystem.IsLinux();
            if (!NativeLibrary.TryLoad(FileNames(cudart, linux)[0], out nint hRt)) return false;
            bool ok = NativeLibrary.TryLoad(FileNames(cublas, linux)[0], out nint hBlas);
            NativeLibrary.Free(hRt);
            if (ok) NativeLibrary.Free(hBlas);
            return ok;
        }
    }
}
