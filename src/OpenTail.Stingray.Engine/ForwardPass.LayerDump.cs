
namespace OpenTail.Stingray.Engine;

// Part of ForwardPass (see ForwardPass.cs for the type summary). Opt-in per-tensor dump for
// cross-engine comparison with llama.cpp's cb() tensor names (inp_scaled, attn_out-N, l_out-N,
// result_norm, result_output). Enabled only when STINGRAY_LAYER_DUMP_DIR names a directory.
// Diagnostic only: callers read values that are already computed, so no computed value changes.
internal static unsafe class LayerDump
{
    private static readonly string? s_dir = ReadDirectory();

    /// <summary>True when STINGRAY_LAYER_DUMP_DIR is set. Call sites test this before building any name or buffer.</summary>
    public static bool Enabled => s_dir is not null;

    private static string? ReadDirectory()
    {
        string? dir = Environment.GetEnvironmentVariable("STINGRAY_LAYER_DUMP_DIR");
        if (string.IsNullOrWhiteSpace(dir)) return null;
        System.IO.Directory.CreateDirectory(dir);
        return dir;
    }

    /// <summary>
    /// Writes <paramref name="rows"/> x <paramref name="width"/> float32 values (raw little-endian, token-major)
    /// to &lt;dir&gt;/&lt;name&gt;.bin. <paramref name="append"/> false truncates the file first, so a fresh prefill
    /// (startPos 0) replaces an earlier run's dump; chunked prefills append in position order.
    /// </summary>
    public static void Write(string name, float* data, int rows, int width, bool append)
    {
        if (s_dir is null) return;
        string path = System.IO.Path.Combine(s_dir, name + ".bin");
        using var fs = new System.IO.FileStream(path,
            append ? System.IO.FileMode.Append : System.IO.FileMode.Create,
            System.IO.FileAccess.Write, System.IO.FileShare.None);
        fs.Write(new ReadOnlySpan<byte>(data, checked(rows * width * sizeof(float))));
    }
}
