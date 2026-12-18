using System.Net.Http.Headers;
using System.Text;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Plan 3.2: the contract of <c>POST /v1/audio/chat</c> that does not need real speech models. The success path (transcript,
/// reply, spoken WAV) is checked live, because it needs the installed Whisper and Kokoro weights.
/// </summary>
public sealed class AudioChatContractTests : IDisposable
{
    private readonly List<WebApplicationFactory<Program>> _factories = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
    }

    [Fact]
    public async Task A_request_that_is_not_multipart_is_400()
    {
        var client = CreateClient();
        var resp = await client.PostAsync("/v1/audio/chat", new StringContent("{}", Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        Assert.Contains("multipart/form-data", await resp.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task A_multipart_request_without_a_file_is_400()
    {
        var client = CreateClient();
        using var form = new MultipartFormDataContent { { new StringContent("abc"), "conversation_id" } };
        var resp = await client.PostAsync("/v1/audio/chat", form);
        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        // The JSON encoder escapes the apostrophes, so check the words rather than the quoted name.
        Assert.Contains("is required", await resp.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task A_file_that_is_not_wav_is_400()
    {
        var client = CreateClient();
        using var form = new MultipartFormDataContent();
        var content = new ByteArrayContent(Encoding.ASCII.GetBytes("this is not audio at all"));
        content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        form.Add(content, "file", "clip.wav");
        var resp = await client.PostAsync("/v1/audio/chat", form);
        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        Assert.Contains("not a valid WAV", await resp.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task A_silent_wav_is_not_answered_as_speech()
    {
        // A silent clip is refused before any model runs (422 no_speech), so no chat turn runs and no reply is made up.
        var client = CreateClient();
        using var form = new MultipartFormDataContent();
        var content = new ByteArrayContent(SilentWav(seconds: 1, sampleRate: 16000));
        content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        form.Add(content, "file", "silence.wav");
        var resp = await client.PostAsync("/v1/audio/chat", form);
        var body = await resp.Content.ReadAsStringAsync();
        Assert.True(resp.StatusCode == HttpStatusCode.UnprocessableEntity, $"expected 422 no_speech, got {(int)resp.StatusCode}: {body}");
        Assert.Contains("no_speech", body);
        Assert.DoesNotContain("\"reply\"", body);
    }

    [Fact]
    public void Silence_is_below_the_level_gate_and_a_spoken_peak_is_above_it()
    {
        Assert.False(AudioChatEndpoints.HasSound(new float[16000]));
        Assert.False(AudioChatEndpoints.HasSound([0f, 0.001f, -0.0015f]));
        Assert.True(AudioChatEndpoints.HasSound([0f, 0.05f]));
    }

    [Theory]
    [InlineData("[BLANK_AUDIO]")]
    [InlineData("[Music] (silence) [ Silence ]")]
    [InlineData("   ")]
    [InlineData("")]
    public void A_transcript_of_only_non_speech_notes_has_no_speech(string transcript) =>
        Assert.False(AudioChatEndpoints.HasSpeech(transcript));

    [Theory]
    [InlineData("hello there")]
    [InlineData("[Music] and so my fellow Americans")]
    public void A_transcript_with_words_has_speech(string transcript) =>
        Assert.True(AudioChatEndpoints.HasSpeech(transcript));

    private HttpClient CreateClient()
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(builder => builder.ConfigureServices(services =>
                services.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("test-model"))));
        _factories.Add(factory);
        return factory.CreateClient();
    }

    /// <summary>A 16-bit mono PCM WAV of silence.</summary>
    private static byte[] SilentWav(int seconds, int sampleRate)
    {
        int dataBytes = seconds * sampleRate * 2;
        var bytes = new byte[44 + dataBytes];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(bytes, 0);
        BitConverter.GetBytes(36 + dataBytes).CopyTo(bytes, 4);
        Encoding.ASCII.GetBytes("WAVEfmt ").CopyTo(bytes, 8);
        BitConverter.GetBytes(16).CopyTo(bytes, 16);
        BitConverter.GetBytes((short)1).CopyTo(bytes, 20);
        BitConverter.GetBytes((short)1).CopyTo(bytes, 22);
        BitConverter.GetBytes(sampleRate).CopyTo(bytes, 24);
        BitConverter.GetBytes(sampleRate * 2).CopyTo(bytes, 28);
        BitConverter.GetBytes((short)2).CopyTo(bytes, 32);
        BitConverter.GetBytes((short)16).CopyTo(bytes, 34);
        Encoding.ASCII.GetBytes("data").CopyTo(bytes, 36);
        BitConverter.GetBytes(dataBytes).CopyTo(bytes, 40);
        return bytes;
    }
}
