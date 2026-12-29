using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>Bounded local ffprobe/ffmpeg decoding for the LFM3 video lane.</summary>
internal static class Lfm3VideoDecoder
{
    internal readonly record struct Probe(int Frames, double Fps, int Width, int Height, bool HasAudio);

    internal static Lfm3VideoInput Decode(string path, string ffmpeg) =>
        DecodeAsync(path, ffmpeg).GetAwaiter().GetResult();

    private static async Task<Lfm3VideoInput> DecodeAsync(string path, string ffmpeg)
    {
        string ffprobe = FindProbe(ffmpeg) ?? throw new InvalidDataException("LFM3 video input requires ffprobe.");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(90));
        CancellationToken ct = timeout.Token;
        byte[] metadata = await ReadBytes(ffprobe, ["-v", "error", "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,nb_frames", "-of", "json", path], 1_048_576, ct);
        Probe probe = ParseProbe(metadata);
        var plan = Lfm3VideoPlan.Create(probe.Frames, probe.Fps, probe.Width, probe.Height, Lfm3VideoInput.MaxFrames);
        int frameBytes = checked(probe.Width * probe.Height * 3);
        string select = "select=" + string.Join("+", plan.FrameIndices.Select(i => $"eq(n\\,{i})"));
        var frames = await Run(ffmpeg, ["-v", "error", "-noautorotate", "-i", path, "-map", "0:v:0", "-an",
            "-vf", select, "-fps_mode", "passthrough", "-frames:v", plan.FrameIndices.Length.ToString(CultureInfo.InvariantCulture),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], async stream =>
        {
            var result = new List<byte[]>(plan.FrameIndices.Length);
            var buffer = new byte[frameBytes];
            for (int i = 0; i < plan.FrameIndices.Length; i++)
            {
                await stream.ReadExactlyAsync(buffer, ct);
                var frame = new Lfm3RgbImage(probe.Width, probe.Height, buffer);
                var resized = Lfm3ImageProcessor.Resize(frame, plan.Width, plan.Height);
                result.Add((byte[])resized.Rgb.Clone());
            }
            return result;
        }, ct);
        float[]? audio = null;
        if (probe.HasAudio)
        {
            string duration = (probe.Frames / probe.Fps).ToString("R", CultureInfo.InvariantCulture);
            byte[] pcm = await ReadBytes(ffmpeg, ["-v", "error", "-i", path, "-map", "0:a:0", "-vn",
                "-t", duration, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], 16000 * 30 * 4 + 4, ct);
            if (pcm.Length == 0 || pcm.Length % 4 != 0) throw new InvalidDataException("The video audio stream could not be decoded.");
            audio = new float[pcm.Length / 4];
            for (int i = 0; i < audio.Length; i++)
            {
                audio[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(pcm.AsSpan(i * 4, 4)));
                if (!float.IsFinite(audio[i])) throw new InvalidDataException("The video contains non-finite audio samples.");
            }
        }
        return new Lfm3VideoInput(probe.Frames, probe.Fps, probe.Width, probe.Height, frames, audio);
    }

    internal static Probe ParseProbe(byte[] json)
    {
        using var doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("streams", out var streams) || streams.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("The video has no streams.");
        JsonElement? video = null;
        bool audio = false;
        foreach (var stream in streams.EnumerateArray())
        {
            if (!stream.TryGetProperty("codec_type", out var type)) continue;
            if (type.GetString() == "video" && video is null) video = stream;
            if (type.GetString() == "audio") audio = true;
        }
        if (video is not { } v || !v.TryGetProperty("width", out var w) || !w.TryGetInt32(out int width) ||
            !v.TryGetProperty("height", out var h) || !h.TryGetInt32(out int height) ||
            !v.TryGetProperty("nb_frames", out var n) || !int.TryParse(n.ToString(), NumberStyles.None, CultureInfo.InvariantCulture, out int frames) ||
            !v.TryGetProperty("avg_frame_rate", out var rate) || !TryRate(rate.ToString(), out double fps) ||
            width < 1 || height < 1 || width > 1920 || height > 1080 || frames < 1 ||
            fps <= 0 || fps > 120 || frames / fps > 30)
            throw new InvalidDataException("LFM3 video requires known frame count/rate, at most 1920x1080, 120 fps and 30 seconds.");
        return new Probe(frames, fps, width, height, audio);
    }

    private static bool TryRate(string text, out double fps)
    {
        string[] parts = text.Split('/');
        fps = 0;
        if (parts.Length != 2 || !double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out double n) ||
            !double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double d) || d <= 0) return false;
        fps = n / d;
        return double.IsFinite(fps);
    }

    internal static string? FindProbe(string ffmpeg)
    {
        string? configured = Environment.GetEnvironmentVariable("STINGRAY_FFPROBE");
        if (!string.IsNullOrWhiteSpace(configured)) return File.Exists(configured) ? configured : null;
        string name = OperatingSystem.IsWindows() ? "ffprobe.exe" : "ffprobe";
        string sibling = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(ffmpeg))!, name);
        if (File.Exists(sibling)) return sibling;
        foreach (string dir in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator))
            if (!string.IsNullOrWhiteSpace(dir) && File.Exists(Path.Combine(dir, name))) return Path.Combine(dir, name);
        return null;
    }

    internal static Task<byte[]> ReadBytes(string exe, string[] args, int max, CancellationToken ct) =>
        Run(exe, args, async stream =>
        {
            using var output = new MemoryStream();
            byte[] buffer = new byte[8192];
            int n;
            while ((n = await stream.ReadAsync(buffer, ct)) > 0)
            {
                if (output.Length + n > max) throw new InvalidDataException("Decoded video data exceeds its limit.");
                output.Write(buffer, 0, n);
            }
            return output.ToArray();
        }, ct);

    internal static async Task<T> Run<T>(string exe, string[] args, Func<Stream, Task<T>> read, CancellationToken ct)
    {
        var start = new ProcessStartInfo(exe)
        {
            RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true
        };
        foreach (string arg in args) start.ArgumentList.Add(arg);
        using var process = Process.Start(start) ?? throw new InvalidOperationException("Could not start video decoder.");
        Task<string> error = process.StandardError.ReadToEndAsync(ct);
        try
        {
            T result = await read(process.StandardOutput.BaseStream);
            await process.WaitForExitAsync(ct);
            string message = await error;
            if (process.ExitCode != 0) throw new InvalidDataException("Video decoder failed: " + message.Trim());
            return result;
        }
        finally
        {
            if (!process.HasExited)
            {
                try { process.Kill(entireProcessTree: true); }
                catch (InvalidOperationException) { }
            }
        }
    }
}
