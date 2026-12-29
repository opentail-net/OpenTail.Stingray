using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3VideoEndpointRealTests
{
    [Fact]
    public async Task RealLfm3_OrderedColorsAndSoundtrack_AnswersOverHttp()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_LFM3_VIDEO_HTTP") == "1",
            "Set STINGRAY_LFM3_VIDEO_HTTP=1 to run the real-model video acceptance test.");
        string? model = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        string? projector = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        string? ffmpeg = FfmpegVideoFrameSource.Locate();
        Assert.SkipUnless(model is not null && projector is not null && ffmpeg is not null,
            "LFM3 Q4, Q8 projector, ffmpeg and ffprobe are required.");

        string dir = Path.Combine(Path.GetTempPath(), "lfm3-video-http-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "red-blue.mp4");
            var start = new ProcessStartInfo(ffmpeg!)
            {
                UseShellExecute = false, RedirectStandardError = true, CreateNoWindow = true
            };
            string[] args = ["-v", "error", "-f", "lavfi", "-i", "color=c=red:s=128x128:r=4:d=2",
                "-f", "lavfi", "-i", "color=c=blue:s=128x128:r=4:d=2",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
                "-c:v", "mpeg4", "-c:a", "aac", "-shortest", "-y", path];
            foreach (string arg in args) start.ArgumentList.Add(arg);
            using var process = Process.Start(start)!;
            Task<string> error = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
            await process.WaitForExitAsync(TestContext.Current.CancellationToken);
            Assert.True(process.ExitCode == 0, await error);

            using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b =>
                b.ConfigureServices(s => s.Configure<OpenTailStingrayServerOptions>(o =>
                {
                    o.ModelPath = model;
                    o.MmprojPath = projector;
                    o.Backend = ServerBackend.Cpu;
                    o.NGpuLayers = 0;
                    o.MaxBatchSize = 1;
                    o.ContextSize = 2048;
                })));
            using var client = factory.CreateClient();
            client.Timeout = TimeSpan.FromMinutes(15);
            using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
            {
                model = "lfm3",
                messages = new[] { new { role = "user", content = new object[]
                {
                    new { type = "video_url", video_url = new { url = "data:video/mp4;base64," +
                        Convert.ToBase64String(File.ReadAllBytes(path)) } },
                    new { type = "text", text = "What color appears first, what color appears last, and what sound do you hear? Answer briefly." },
                } } },
                temperature = 0,
                max_tokens = 80,
                stream = false,
            }, TestContext.Current.CancellationToken);
            string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
            Assert.True(response.IsSuccessStatusCode, body);
            using var json = JsonDocument.Parse(body);
            string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
            int red = answer.IndexOf("red", StringComparison.OrdinalIgnoreCase);
            int blue = answer.IndexOf("blue", StringComparison.OrdinalIgnoreCase);
            Assert.True(red >= 0 && blue > red, answer);
            Assert.True(new[] { "tone", "beep", "buzz", "sine", "humming" }
                .Any(word => answer.Contains(word, StringComparison.OrdinalIgnoreCase)), answer);
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
