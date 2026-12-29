using System.Diagnostics;
using OpenTail.Stingray.Server.Endpoints;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class MuseVideoDecodeTests
{
    [Fact]
    public async Task SyntheticClipPreservesFrameOrderAndBuffers()
    {
        string? ffmpeg = FfmpegVideoFrameSource.Locate();
        Assert.SkipUnless(ffmpeg is not null && Lfm3VideoDecoder.FindProbe(ffmpeg) is not null, "ffmpeg and ffprobe required.");
        string dir = Path.Combine(Path.GetTempPath(), "stingray-muse-video-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "colors.mp4");
            var start = new ProcessStartInfo(ffmpeg!) { UseShellExecute = false, RedirectStandardError = true, CreateNoWindow = true };
            string[] args = ["-v", "error", "-f", "lavfi", "-i", "color=c=red:s=112x112:r=4:d=1",
                "-f", "lavfi", "-i", "color=c=blue:s=112x112:r=4:d=1",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "mpeg4", "-y", path];
            foreach (string arg in args) start.ArgumentList.Add(arg);
            using var process = Process.Start(start)!;
            Task<string> error = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
            await process.WaitForExitAsync(TestContext.Current.CancellationToken);
            Assert.True(process.ExitCode == 0, await error);
            var clip = MuseVideoDecoder.Decode(path, ffmpeg!);
            Assert.Equal((112, 112), (clip.Width, clip.Height));
            Assert.Equal(MuseVideoFrames.Sample(clip.SourceFrames, clip.SourceFps).FrameIndices.Length, clip.FramesRgb.Count);
            Assert.NotSame(clip.FramesRgb[0], clip.FramesRgb[^1]);
            Assert.True(clip.FramesRgb[0][0] > clip.FramesRgb[0][2]);
            Assert.True(clip.FramesRgb[^1][2] > clip.FramesRgb[^1][0]);
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
