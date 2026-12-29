using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3MixedMediaEndpointTests
{
    [Fact]
    public async Task RealLfm3_AudioThenImage_AnswersBothOverHttp()
    {
        string? model = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        string? projector = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(model is not null && projector is not null, "LFM3 Q4 and Q8 projector required.");

        using var wav = new MemoryStream();
        using (var writer = new BinaryWriter(wav, Encoding.ASCII, leaveOpen: true))
        {
            writer.Write("RIFF"u8); writer.Write(32036); writer.Write("WAVEfmt "u8);
            writer.Write(16); writer.Write((short)1); writer.Write((short)1);
            writer.Write(16000); writer.Write(32000); writer.Write((short)2); writer.Write((short)16);
            writer.Write("data"u8); writer.Write(32000);
            for (int i = 0; i < 16000; i++)
                writer.Write((short)Math.Round(12000 * Math.Sin(2 * Math.PI * 440 * i / 16000)));
        }
        string image = "data:image/png;base64," + Convert.ToBase64String(
            File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "TestData", "lfm3-red-blue.png")));
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b =>
            b.ConfigureServices(s => s.Configure<OpenTailStingrayServerOptions>(o =>
            {
                o.ModelPath = model;
                o.MmprojPath = projector;
                o.Backend = ServerBackend.Cpu;
                o.NGpuLayers = 0;
                o.MaxBatchSize = 1;
                o.ContextSize = 1024;
            })));
        using var client = factory.CreateClient();
        client.Timeout = TimeSpan.FromMinutes(10);
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "lfm3",
            messages = new[] { new { role = "user", content = new object[]
            {
                new { type = "input_audio", input_audio = new { data = Convert.ToBase64String(wav.ToArray()), format = "wav" } },
                new { type = "image_url", image_url = new { url = image } },
                new { type = "text", text = "What colors are visible and what sound do you hear? Answer briefly." },
            } } },
            temperature = 0,
            max_tokens = 64,
            stream = false,
        }, TestContext.Current.CancellationToken);
        string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(response.IsSuccessStatusCode, body);
        using var json = JsonDocument.Parse(body);
        string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        Assert.Contains("red", answer, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("blue", answer, StringComparison.OrdinalIgnoreCase);
        Assert.True(new[] { "tone", "beep", "buzz", "sound", "sine", "humming" }
            .Any(word => answer.Contains(word, StringComparison.OrdinalIgnoreCase)), answer);
        Assert.True(json.RootElement.GetProperty("usage").GetProperty("prompt_tokens").GetInt32() > 194, body);
    }
}
