using System.Net.Http.Json;
using System.Text.Json;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class MuseGlimmerVisionEndpointTests
{
    [Theory]
    [InlineData("Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf", "mmproj-Muse-Glimmer-30B-Q4_K_M.gguf")]
    [InlineData("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")]
    public async Task RealProjector_NamesRedAndBlueOverHttp(string modelName, string projectorName)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_MUSE_VISION_HTTP") == "1",
            "Set STINGRAY_MUSE_VISION_HTTP=1 to run the real-weight Muse vision test.");
        string? model = ModelLocator.FindDeep(modelName), projector = ModelLocator.FindDeep(projectorName);
        Assert.SkipUnless(model is not null && projector is not null, "Muse-Glimmer checkpoint and projector required.");
        byte[] image = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "TestData", "lfm3-red-blue.png"));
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
                new { type = "image_url", image_url = new { url = "data:image/png;base64," + Convert.ToBase64String(image) } },
                new { type = "text", text = "What colors are visible in the image? Answer briefly." },
            } } },
            temperature = 0,
            enable_thinking = false,
            max_tokens = 24,
            stream = false,
        }, TestContext.Current.CancellationToken);
        string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(response.IsSuccessStatusCode, body);
        using var json = JsonDocument.Parse(body);
        string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        Assert.True(answer.Contains("red", StringComparison.OrdinalIgnoreCase) &&
            answer.Contains("blue", StringComparison.OrdinalIgnoreCase), body);
    }
}
