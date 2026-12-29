using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3AudioEndpointRealTests
{
    private static WebApplicationFactory<Program> CreateFactory(string model, string projector) =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(b =>
            b.ConfigureServices(s => s.Configure<OpenTailStingrayServerOptions>(o =>
            {
                o.ModelPath = model;
                o.MmprojPath = projector;
                o.Backend = ServerBackend.Cpu;
                o.NGpuLayers = 0;
                o.MaxBatchSize = 1;
                o.ContextSize = 1024;
            })));

    [Fact]
    public async Task RealLfm3_SyntheticSpeech_IsTranscribedOverHttp()
    {
        // Generate locally with Fixtures/Lfm3Audio/GenerateSyntheticSpeech.ps1.
        string? audio = Environment.GetEnvironmentVariable("STINGRAY_LFM3_ASR_FIXTURE");
        string? model = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        string? projector = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(audio is not null && File.Exists(audio) && model is not null && projector is not null,
            "LFM3 checkpoints and STINGRAY_LFM3_ASR_FIXTURE are required.");

        using var factory = CreateFactory(model!, projector!);
        using var client = factory.CreateClient();
        client.Timeout = TimeSpan.FromMinutes(10);
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "lfm3",
            messages = new object[]
            {
                new { role = "system", content = "Perform ASR in English." },
                new { role = "user", content = new object[]
                {
                    new { type = "input_audio", input_audio = new { data = Convert.ToBase64String(File.ReadAllBytes(audio!)), format = "wav" } },
                } },
            },
            temperature = 0,
            max_tokens = 80,
            stream = false,
        }, TestContext.Current.CancellationToken);
        string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(response.IsSuccessStatusCode, body);
        using var json = JsonDocument.Parse(body);
        string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        // The pinned CPU llama.cpp reference returns this sentence for the locally generated clip.
        Assert.Contains("the quick brown fox jumps over the lazy dog", answer, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task RealLfm3_SyntheticTone_AnswersAudioQuestionOverHttp()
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
        byte[] bytes = wav.ToArray();
        Assert.Equal("1DD29FFA8BAFA67BAC25FAC193EEB912BDF12D720DA59A589F2CCF44458C7C36",
            Convert.ToHexString(SHA256.HashData(bytes)));
        using var factory = CreateFactory(model!, projector!);
        using var client = factory.CreateClient();
        client.Timeout = TimeSpan.FromMinutes(10);
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "lfm3",
            messages = new object[]
            {
                new { role = "user", content = new object[]
                {
                    new { type = "text", text = "Describe the sound in one short sentence." },
                    new { type = "input_audio", input_audio = new { data = Convert.ToBase64String(bytes), format = "wav" } },
                } },
            },
            temperature = 0,
            max_tokens = 64,
            stream = false,
        }, TestContext.Current.CancellationToken);
        string body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(response.IsSuccessStatusCode, body);
        using var json = JsonDocument.Parse(body);
        string answer = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        // The pinned llama.cpp CPU reference describes a sustained electronic tone.
        Assert.Contains("tone", answer, StringComparison.OrdinalIgnoreCase);
    }
}
