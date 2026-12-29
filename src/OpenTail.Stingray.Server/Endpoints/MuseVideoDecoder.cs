using System.Globalization;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>Decode bounded MP4 clips into the RGB frames used by Muse-Glimmer 1.5.</summary>
internal static class MuseVideoDecoder
{
    internal static MuseVideoInput Decode(string path, string ffmpeg) => DecodeAsync(path, ffmpeg).GetAwaiter().GetResult();

    private static async Task<MuseVideoInput> DecodeAsync(string path, string ffmpeg)
    {
        string ffprobe = Lfm3VideoDecoder.FindProbe(ffmpeg) ??
            throw new InvalidDataException("Muse-Glimmer video input requires ffprobe.");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(90));
        CancellationToken ct = timeout.Token;
        byte[] metadata = await Lfm3VideoDecoder.ReadBytes(ffprobe, ["-v", "error", "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,nb_frames", "-of", "json", path], 1_048_576, ct);
        var probe = Lfm3VideoDecoder.ParseProbe(metadata);
        var sample = MuseVideoFrames.Sample(probe.Frames, probe.Fps);
        var size = MuseGlimmerImageProcessor.ForVideo().ComputeTargetSize(probe.Width, probe.Height);
        int frameBytes = checked(probe.Width * probe.Height * 3);
        string select = "select=" + string.Join("+", sample.FrameIndices.Select(i => $"eq(n\\,{i})"));
        var frames = await Lfm3VideoDecoder.Run(ffmpeg, ["-v", "error", "-noautorotate", "-i", path, "-map", "0:v:0", "-an",
            "-vf", select, "-fps_mode", "passthrough", "-frames:v", sample.FrameIndices.Length.ToString(CultureInfo.InvariantCulture),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], async stream =>
        {
            var result = new List<byte[]>(sample.FrameIndices.Length);
            var buffer = new byte[frameBytes];
            for (int i = 0; i < sample.FrameIndices.Length; i++)
            {
                await stream.ReadExactlyAsync(buffer, ct);
                byte[] resized = MuseGlimmerLanczos.Resize(buffer, probe.Width, probe.Height, size.Width, size.Height);
                result.Add(ReferenceEquals(resized, buffer) ? (byte[])buffer.Clone() : resized);
            }
            return result;
        }, ct);
        return new MuseVideoInput(probe.Frames, probe.Fps, size.Width, size.Height, frames);
    }
}
