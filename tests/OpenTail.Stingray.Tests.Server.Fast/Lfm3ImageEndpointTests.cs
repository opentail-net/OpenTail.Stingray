using System.Net.Http.Json;
using System.Text.Json;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3ImageEndpointTests
{
    [Fact]
    public async Task RealLfm3_ImageQuestion_UsesExpandedVisionTokens()
    {
        string? model = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        string? projector = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(model is not null && projector is not null, "LFM3 Q4 and Q8 projector required.");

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
        string image = "data:image/png;base64," + Convert.ToBase64String(
            File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "TestData", "lfm3-red-blue.png")));
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "lfm3",
            messages = new object[]
            {
                new { role = "system", content = "You are a helpful assistant" },
                new { role = "user", content = new object[]
                {
                    new { type = "image_url", image_url = new { url = image } },
                    new { type = "text", text = "What colors are visible? Answer in one short sentence." },
                } },
            },
            temperature = 0,
            max_tokens = 40,
            stream = false,
        }, TestContext.Current.CancellationToken);
        string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(response.IsSuccessStatusCode, body);
        using var json = JsonDocument.Parse(body);
        string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        Assert.Contains("red", answer, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("blue", answer, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(194, json.RootElement.GetProperty("usage").GetProperty("prompt_tokens").GetInt32());
    }
}
