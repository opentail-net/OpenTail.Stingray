using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class MuseVideoEndpointTests
{
    [Fact]
    public async Task RealMuse15_AnswersOrderedVideoQuestion()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_MUSE_VIDEO_HTTP") == "1",
            "Set STINGRAY_MUSE_VIDEO_HTTP=1 to run the real-weight Muse-Glimmer 1.5 video test.");
        string? model = ModelLocator.FindDeep("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        string? projector = ModelLocator.FindDeep("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        string? ffmpeg = FfmpegVideoFrameSource.Locate();
        Assert.SkipUnless(model is not null && projector is not null && ffmpeg is not null, "Muse 1.5 and ffmpeg required.");
        string dir = Path.Combine(Path.GetTempPath(), "stingray-muse-http-" + Guid.NewGuid().ToString("N"));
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
            client.Timeout = TimeSpan.FromMinutes(30);
            using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
            {
                model = "muse-glimmer",
                messages = new[] { new { role = "user", content = new object[]
                {
                    new { type = "video_url", video_url = new { url = "data:video/mp4;base64," + Convert.ToBase64String(File.ReadAllBytes(path)) } },
                    new { type = "text", text = "What color appears first and what color appears last? Answer briefly." },
                } } },
                temperature = 0, enable_thinking = false, max_tokens = 24, stream = false,
            }, TestContext.Current.CancellationToken);
            string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
            Assert.True(response.IsSuccessStatusCode, body);
            using var json = JsonDocument.Parse(body);
            string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
            int red = answer.IndexOf("red", StringComparison.OrdinalIgnoreCase), blue = answer.IndexOf("blue", StringComparison.OrdinalIgnoreCase);
            Assert.True(red >= 0 && blue > red, body);
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
