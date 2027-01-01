using System.Text.Json;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>The <c>speakers</c> field of <c>/v1/audio/transcriptions</c>: each segment gets the name of who says it. No model files: the recogniser and the speaker model are fakes.</summary>
public sealed class TranscriptionSpeakersTests
{
    private sealed class Recogniser : ISpeechToTextPipeline, IWhisperPipelineProvider
    {
        public string Architecture => "fake";
        public int SampleRate => 16000;
        public ISpeechToTextPipeline Create(string? model) => this;
        public SpeechToTextResult Transcribe(SpeechToTextRequest request) => new("Hello. Good morning. Hm.", "en", TimeSpan.FromSeconds(3),
        [
            new SpeechSegment { Id = 0, Start = TimeSpan.Zero, End = TimeSpan.FromSeconds(1), Text = "Hello." },
            new SpeechSegment { Id = 1, Start = TimeSpan.FromSeconds(1), End = TimeSpan.FromSeconds(2), Text = "Good morning." },
            new SpeechSegment { Id = 2, Start = TimeSpan.FromSeconds(2.6), End = TimeSpan.FromSeconds(3), Text = "Hm." },
        ]);
        public IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(IAsyncEnumerable<ReadOnlyMemory<float>> audioStream, SpeechToTextRequest baseRequest, CancellationToken ct = default) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private sealed class TwoPeople : ISpeakerDiarizer
    {
        public int Recordings, SampleRate;
        public IReadOnlyList<SpeakerTurn> Diarize(ReadOnlySpan<float> samples, int sampleRate, CancellationToken cancellation = default)
        {
            (Recordings, SampleRate) = (Recordings + 1, sampleRate);
            return [new(0, TimeSpan.Zero, TimeSpan.FromSeconds(1.2)), new(1, TimeSpan.FromSeconds(1.1), TimeSpan.FromSeconds(2))];
        }
        public void Dispose() { }
    }

    private static byte[] Wav()
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write("RIFF"u8); w.Write(36 + 16000); w.Write("WAVE"u8);
        w.Write("fmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1); w.Write(8000); w.Write(16000); w.Write((short)2); w.Write((short)16);
        w.Write("data"u8); w.Write(16000); w.Write(new byte[16000]);
        w.Flush();
        return ms.ToArray();
    }

    /// <param name="model">What STINGRAY_STT_SPEAKERS names.</param>
    private static async Task<(HttpStatusCode Status, string Body)> PostAsync(string? model, ISpeakerDiarizer diarizer, params (string Name, string Value)[] fields)
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("test-model"));
            s.AddSingleton<IWhisperPipelineProvider>(new Recogniser());
            s.AddSingleton(new SpeakerDiarizers(Options.Create(new OpenTailStingrayServerOptions { SpeakerModelPath = model }), _ => diarizer));
        }));
        using var client = factory.CreateClient();
        using var form = new MultipartFormDataContent { { new ByteArrayContent(Wav()), "file", "a.wav" } };
        foreach (var (name, value) in fields) form.Add(new StringContent(value), name);
        using var response = await client.PostAsync("/v1/audio/transcriptions", form);
        return (response.StatusCode, await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData("json")]
    [InlineData("verbose_json")]
    public async Task EachSegmentHasItsSpeaker_AndNoneWhereNobodyIsHeard(string format)
    {
        var people = new TwoPeople();
        var (status, body) = await PostAsync(typeof(TranscriptionSpeakersTests).Assembly.Location, people, ("speakers", "true"), ("response_format", format));
        Assert.Equal(HttpStatusCode.OK, status);
        using var doc = JsonDocument.Parse(body);
        Assert.Equal(["A", "B", null], doc.RootElement.GetProperty("segments").EnumerateArray().Select(segment => segment.TryGetProperty("speaker", out var name) ? name.GetString() : null));
        Assert.Equal((1, 8000), (people.Recordings, people.SampleRate));
    }

    [Fact]
    public async Task WithoutTheField_TheAnswerIsAsBefore()
    {
        var people = new TwoPeople();
        var (status, body) = await PostAsync(null, people, ("response_format", "verbose_json"));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.DoesNotContain("speaker", body);
        Assert.Equal(0, people.Recordings);
    }

    [Theory]
    [InlineData("srt", "false", "true")]
    [InlineData("json", "true", "true")]
    [InlineData("json", "false", "perhaps")]
    public async Task WhatCannotNameSpeakers_IsA400(string format, string stream, string speakers)
    {
        var (status, body) = await PostAsync(null, new TwoPeople(), ("response_format", format), ("stream", stream), ("speakers", speakers));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("speakers", body);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("C:/no/such/model.gguf")]
    public async Task WithoutTheModel_ItIsA503_ThatNamesTheSetting(string? model)
    {
        var (status, body) = await PostAsync(model, new TwoPeople(), ("speakers", "true"));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("STINGRAY_STT_SPEAKERS", body);
    }
}
