using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using OpenTail.Stingray.Server;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3AudioContentTests
{
    private static byte[] Wav(int sampleRate = 16000, short channels = 1)
    {
        using var stream = new MemoryStream();
        using var w = new BinaryWriter(stream);
        w.Write("RIFF"u8); w.Write(40); w.Write("WAVEfmt "u8); w.Write(16);
        w.Write((short)1); w.Write(channels); w.Write(sampleRate); w.Write(sampleRate * channels * 2);
        w.Write((short)(channels * 2)); w.Write((short)16); w.Write("data"u8); w.Write(4);
        w.Write((short)16384); w.Write((short)-16384);
        return stream.ToArray();
    }

    private static JsonElement Part(byte[] wav) => JsonSerializer.SerializeToElement(new
    {
        type = "input_audio", input_audio = new { format = "wav", data = Convert.ToBase64String(wav) }
    });

    [Fact]
    public void Wav_DecodesPcm16AndRejectsInvalidFormats()
    {
        Assert.Equal(new float[] { 0.5f, -0.5f }, AudioContent.FromPart(Part(Wav()), []));
        Assert.Throws<ImageContentException>(() => AudioContent.FromPart(Part(Wav(8000)), []));
        Assert.Throws<ImageContentException>(() => AudioContent.FromPart(Part(Wav(channels: 2)), []));
        Assert.Throws<ImageContentException>(() => AudioContent.FromPart(Part(Wav()[..^1]), []));
        Assert.Throws<ImageContentException>(() => AudioContent.FromPart(Part(Wav()), [[], [], [], []]));
    }

    [Fact]
    public void MalformedPayload_IsRejected()
    {
        var part = JsonSerializer.SerializeToElement(new { type = "input_audio", input_audio = new { format = "wav", data = "%%%" } });
        Assert.Throws<ImageContentException>(() => AudioContent.FromPart(part, []));
    }

    [Fact]
    public async Task AudioRequest_OnTextOnlyEngine_ReturnsBadRequest()
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b =>
            b.ConfigureServices(s =>
            {
                s.Configure<OpenTailStingrayServerOptions>(o => o.Architecture = "lfm3");
                s.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("lfm3", [(GenerateChunkKind.Text, "unreached")]));
            }));
        using var client = factory.CreateClient();
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "lfm3",
            messages = new[] { new { role = "user", content = new[] { Part(Wav()) } } },
            stream = false
        }, TestContext.Current.CancellationToken);
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("audio input", await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken), StringComparison.OrdinalIgnoreCase);
    }
}
