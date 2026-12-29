using System.Diagnostics;
using OpenTail.Stingray.Server.Endpoints;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3VideoDecodeIntegrationTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SyntheticMp4_DecodesSampledFramesAndOptionalSoundtrack(bool withAudio)
    {
        string? ffmpeg = FfmpegVideoFrameSource.Locate();
        string probeName = OperatingSystem.IsWindows() ? "ffprobe.exe" : "ffprobe";
        string? sibling = ffmpeg is null ? null : Path.Combine(Path.GetDirectoryName(Path.GetFullPath(ffmpeg))!, probeName);
        bool hasProbe = sibling is not null && File.Exists(sibling) ||
            (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator)
                .Any(dir => !string.IsNullOrWhiteSpace(dir) && File.Exists(Path.Combine(dir, probeName))) ||
            File.Exists(Environment.GetEnvironmentVariable("STINGRAY_FFPROBE"));
        Assert.SkipUnless(ffmpeg is not null && hasProbe, "ffmpeg and ffprobe are required.");

        string dir = Path.Combine(Path.GetTempPath(), "lfm3-video-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string file = Path.Combine(dir, "synthetic.mp4");
            var start = new ProcessStartInfo(ffmpeg!)
            {
                UseShellExecute = false, RedirectStandardError = true, CreateNoWindow = true
            };
            string[] args = withAudio
                ? ["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=4:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", "-y", file]
                : ["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=4:duration=2",
                    "-c:v", "mpeg4", "-an", "-y", file];
            foreach (string arg in args) start.ArgumentList.Add(arg);
            using var process = Process.Start(start)!;
            Task<string> error = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
            await process.WaitForExitAsync(TestContext.Current.CancellationToken);
            Assert.True(process.ExitCode == 0, await error);

            var decoded = Lfm3VideoDecoder.Decode(file, ffmpeg!);
            Assert.Equal(8, decoded.SourceFrames);
            Assert.Equal(4, decoded.SourceFps, 6);
            Assert.Equal(4, decoded.FramesRgb.Count);
            Assert.All(decoded.FramesRgb, frame => Assert.NotEmpty(frame));
            if (withAudio)
            {
                Assert.NotNull(decoded.Soundtrack);
                Assert.Contains(decoded.Soundtrack!, sample => Math.Abs(sample) > 0.01f);
            }
            else Assert.Null(decoded.Soundtrack);
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
