using System.Net;
using System.Net.Http.Json;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Speech;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// <c>/v1/audio/speech</c> and <c>/v1/audio/engines</c> (features plan 8.x): the engine is named by <c>model</c>, an unknown name is
/// refused, a control the engine cannot use is refused, and an engine is loaded only from its configured checkpoint. The engines are
/// replaced by a fake factory, so no checkpoint is needed.
/// </summary>
public sealed class SpeechRouteTests : IDisposable
{
    private readonly List<WebApplicationFactory<Program>> _factories = [];
    private readonly List<string> _files = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
        foreach (var file in _files) if (File.Exists(file)) File.Delete(file);
    }

    /// <summary>A pipeline that records the last request and returns a short silence as its audio.</summary>
    private sealed class RecordingPipeline(RecordingFactory owner, string engine) : ITextToSpeechPipeline
    {
        public string Architecture => engine;
        public int DefaultSampleRate => 24000;

        public AudioGenerationResult Generate(AudioGenerationRequest request)
        {
            if (owner.Refusal is { } refusal) throw refusal;
            owner.Requests.Add((engine, request, request.ReferenceAudioPath is { } p && File.Exists(p)));
            return new AudioGenerationResult(new float[2400], 24000);
        }

        public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.CompletedTask;
            yield break;
        }

        public void Dispose() { }
    }

    private sealed class RecordingFactory : ITtsEngineFactory
    {
        public List<(string Engine, AudioGenerationRequest Request, bool ReferenceExisted)> Requests { get; } = [];
        public List<string> Loaded { get; } = [];
        public Exception? Refusal { get; set; }

        public ITextToSpeechPipeline Create(string engine, string modelPath, string? auxiliaryPath)
        {
            Loaded.Add(engine);
            return new RecordingPipeline(this, engine);
        }
    }

    private (HttpClient Client, RecordingFactory Factory) CreateClient(params (string Engine, string Path)[] configured)
    {
        var factory = new RecordingFactory();
        var app = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.Configure<OpenTailStingrayServerOptions>(o =>
            {
                foreach (var (engine, path) in configured) o.TtsModelPaths[engine] = path;
            });
            s.AddSingleton<ITtsEngineFactory>(factory);
        }));
        _factories.Add(app);
        return (app.CreateClient(), factory);
    }

    private string Checkpoint()
    {
        string path = Path.Combine(Path.GetTempPath(), "stingray-speech-test-" + Guid.NewGuid().ToString("N") + ".bin");
        File.WriteAllBytes(path, [1, 2, 3]);
        _files.Add(path);
        return path;
    }

    private static async Task<(HttpStatusCode Status, string Body)> Speak(HttpClient client, object body)
    {
        var response = await client.PostAsJsonAsync("/v1/audio/speech", body);
        return (response.StatusCode, await response.Content.ReadAsStringAsync());
    }

    /// <summary>The <c>message</c> of an error body. The JSON escapes apostrophes, so a test reads the value, not the raw text.</summary>
    private static string MessageOf(string body)
    {
        using var document = System.Text.Json.JsonDocument.Parse(body);
        return document.RootElement.GetProperty("message").GetString() ?? "";
    }

    [Fact]
    public async Task PhononControlsAreRefusedForOtherEnginesAndInvalidValues()
    {
        var (client, factory) = CreateClient();
        using (client)
        {
            var other = await Speak(client, new { model = "kokoro", input = "Hello.", phonon = new { temperature = 0.2 } });
            Assert.Equal(HttpStatusCode.BadRequest, other.Status);
            Assert.Contains("require the Phonon engine", MessageOf(other.Body));
            var invalid = await Speak(client, new { model = "phonon", input = "Hello.", phonon = new { flow_steps = 0 } });
            Assert.Equal(HttpStatusCode.BadRequest, invalid.Status);
            var conflict = await Speak(client, new { model = "phonon", input = "Hello.", speed = 1.2, phonon = new { duration_delta = 0.3 } });
            Assert.Equal(HttpStatusCode.BadRequest, conflict.Status);
        }
    }

    [Fact]
    public async Task An_unknown_model_is_refused_with_the_served_list_and_no_engine_is_loaded()
    {
        var (client, factory) = CreateClient();

        var (status, body) = await Speak(client, new { model = "no-such-engine", input = "Hello." });

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("Unknown speech model 'no-such-engine'", MessageOf(body), StringComparison.Ordinal);
        Assert.Contains("Served speech models:", MessageOf(body), StringComparison.Ordinal);
        Assert.Empty(factory.Loaded);
    }

    [Fact]
    public async Task A_known_engine_with_no_configured_checkpoint_is_503_and_names_the_variable()
    {
        var (client, factory) = CreateClient();

        var (status, body) = await Speak(client, new { model = "orpheus", input = "Hello." });

        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("model_not_installed", body, StringComparison.Ordinal);
        Assert.Contains("STINGRAY_TTS_ORPHEUS", body, StringComparison.Ordinal);
        Assert.Empty(factory.Loaded);
    }

    [Fact]
    public async Task A_configured_checkpoint_that_does_not_exist_is_503_not_a_placeholder_voice()
    {
        var (client, factory) = CreateClient(("orpheus", Path.Combine(Path.GetTempPath(), "missing-" + Guid.NewGuid().ToString("N") + ".gguf")));

        var (status, body) = await Speak(client, new { model = "orpheus", input = "Hello." });

        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("does not exist", body, StringComparison.Ordinal);
        Assert.Empty(factory.Loaded);
    }

    [Fact]
    public async Task The_named_engine_is_loaded_from_its_checkpoint_and_gets_its_default_voice()
    {
        var (client, factory) = CreateClient(("orpheus", Checkpoint()));

        var response = await client.PostAsJsonAsync("/v1/audio/speech", new { model = "orpheus", input = "Hello there." });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("audio/wav", response.Content.Headers.ContentType!.MediaType);
        var request = Assert.Single(factory.Requests);
        Assert.Equal("orpheus", request.Engine);
        Assert.Equal("tara", request.Request.Voice);
        Assert.Equal("Hello there.", request.Request.Text);
    }

    [Fact]
    public async Task A_voice_the_engine_refuses_is_400_with_its_message()
    {
        var (client, factory) = CreateClient(("kyutai", Checkpoint()));
        factory.Refusal = new ArgumentException("Kyutai TTS has no voice 'nobody'. Installed: a/one.wav.");

        var (status, body) = await Speak(client, new { model = "kyutai", input = "Hello.", voice = "nobody" });

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("has no voice 'nobody'", MessageOf(body), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_catalog_id_and_an_openai_default_name_resolve_to_their_engines()
    {
        var (client, factory) = CreateClient(("orpheus", Checkpoint()));

        Assert.Equal(HttpStatusCode.OK, (await Speak(client, new { model = "orpheus-tts", input = "One." })).Item1);
        Assert.Equal(HttpStatusCode.OK, (await Speak(client, new { model = "orpheus", input = "Two." })).Item1);
        Assert.Equal(2, factory.Requests.Count);
        Assert.All(factory.Requests, r => Assert.Equal("orpheus", r.Engine));
    }

    [Fact]
    public async Task Parler_takes_its_caption_from_instructions_and_from_the_voice_text_when_no_instructions_are_given()
    {
        var (client, factory) = CreateClient(("parler", Checkpoint()));

        await Speak(client, new { model = "parler", input = "Hi.", instructions = "A calm narrator, slow and low." });
        await Speak(client, new { model = "parler", input = "Hi.", voice = "A bright young voice." });

        Assert.Equal("A calm narrator, slow and low.", factory.Requests[0].Request.Instructions);
        Assert.Equal("A bright young voice.", factory.Requests[1].Request.Instructions);
        Assert.Equal("", factory.Requests[1].Request.Voice);
    }

    [Fact]
    public async Task QwenTts_forwards_custom_voice_and_style_instruction_separately()
    {
        var (client, factory) = CreateClient(("qwentts", Checkpoint()));

        var (status, _) = await Speak(client, new { model = "qwentts", input = "Hi.", voice = "Vivian", instructions = "Warm and measured." });

        Assert.Equal(HttpStatusCode.OK, status);
        var request = Assert.Single(factory.Requests).Request;
        Assert.Equal("Vivian", request.Voice);
        Assert.Equal("Warm and measured.", request.Instructions);
    }

    [Fact]
    public async Task A_reference_clip_reaches_the_engine_as_a_file_and_is_removed_after_the_request()
    {
        var (client, factory) = CreateClient(("f5tts", Checkpoint()));
        string clip = Convert.ToBase64String("RIFF0000WAVEfmt "u8.ToArray());

        var (status, _) = await Speak(client, new { model = "f5tts", input = "Hello.", reference_audio = clip, reference_text = "Reference words." });

        Assert.Equal(HttpStatusCode.OK, status);
        var request = Assert.Single(factory.Requests);
        Assert.True(request.ReferenceExisted, "the engine must find the reference clip while it generates");
        Assert.Equal("Reference words.", request.Request.ReferenceText);
        Assert.False(File.Exists(request.Request.ReferenceAudioPath), "the temporary reference clip is removed after the request");
    }

    [Fact]
    public async Task The_language_reaches_an_engine_that_takes_one()
    {
        var (client, factory) = CreateClient(("chatterbox", Checkpoint()));

        var (status, _) = await Speak(client, new { model = "chatterbox", input = "Guten Morgen.", language = "de" });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("de", Assert.Single(factory.Requests).Request.Language);
    }

    [Fact]
    public async Task F5_without_its_transcript_is_refused()
    {
        var (client, factory) = CreateClient(("f5tts", Checkpoint()));

        var (status, body) = await Speak(client, new { model = "f5tts", input = "Hello.", reference_audio = Convert.ToBase64String([1]) });

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("reference_text", MessageOf(body), StringComparison.Ordinal);
        Assert.Empty(factory.Loaded);
    }

    [Theory]
    [InlineData("piper", "{\"voice\":\"af_bella\"}", "'voice' is not supported by 'piper'")]
    [InlineData("orpheus", "{\"reference_audio\":\"AQID\"}", "'reference_audio' (voice cloning) is not supported by 'orpheus'")]
    [InlineData("chatterbox", "{\"speed\":1.5}", "'speed' is not supported by 'chatterbox'")]
    [InlineData("bark", "{\"language\":\"de\"}", "'language' is not supported by 'bark'")]
    [InlineData("kokoro", "{\"seed\":7}", "'seed' is not supported by 'kokoro'")]
    [InlineData("melo", "{\"instructions\":\"whisper\"}", "'instructions' is not supported by 'melo'")]
    [InlineData("xtts", "{}", "XTTS-v2 needs 'reference_audio'")]
    [InlineData("omnivoice", "{\"reference_audio\":\"AQID\"}", "'reference_audio' (voice cloning) is not supported by 'omnivoice'")]
    [InlineData("omnivoice", "{\"voice\":\"tara\"}", "'voice' is not supported by 'omnivoice'")]
    [InlineData("dia", "{\"voice\":\"af_heart\"}", "'voice' is not supported by 'dia'")]
    [InlineData("dia", "{\"speed\":1.5}", "'speed' is not supported by 'dia'")]
    [InlineData("kyutai", "{\"speed\":1.5}", "'speed' is not supported by 'kyutai'")]
    [InlineData("kyutai", "{\"reference_audio\":\"AQID\"}", "'reference_audio' (voice cloning) is not supported by 'kyutai'")]
    [InlineData("voxcpm2", "{\"voice\":\"tara\"}", "'voice' is not supported by 'voxcpm2'")]
    [InlineData("voxcpm2", "{\"speed\":1.5}", "'speed' is not supported by 'voxcpm2'")]
    [InlineData("neutts", "{\"speed\":1.5}", "'speed' is not supported by 'neutts'")]
    [InlineData("moss", "{\"instructions\":\"calm\"}", "'instructions' is not supported by 'moss'")]
    [InlineData("neutts", "{\"reference_audio\":\"UklGRg==\"}", "'reference_audio' (voice cloning) is not supported by 'neutts'")]
    [InlineData("dia", "{\"reference_audio\":\"AQID\"}", "'reference_audio' (voice cloning) is not supported by 'dia'")]
    public async Task A_control_the_engine_cannot_use_is_refused_before_anything_is_loaded(string engine, string extraJson, string message)
    {
        var (client, factory) = CreateClient((engine, Checkpoint()));
        var extra = System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, object>>(extraJson)!;
        var body = new Dictionary<string, object> { ["model"] = engine, ["input"] = "Hello." };
        foreach (var (key, value) in extra) body[key] = value;

        var (status, text) = await Speak(client, body);

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains(message, MessageOf(text), StringComparison.Ordinal);
        Assert.Empty(factory.Loaded);
    }

    [Fact]
    public void The_engine_list_takes_a_seed_exactly_where_the_engine_uses_one()
    {
        foreach (string engine in TtsEngines.CanonicalNames)
            Assert.True(TtsEngines.HonorsSeed(engine) == TtsEngineCatalog.For(engine).Seed, engine);
    }

    [Fact]
    public async Task The_engine_list_says_what_each_engine_takes_and_whether_its_checkpoint_is_configured()
    {
        string checkpoint = Checkpoint();
        var (client, _) = CreateClient(("f5tts", checkpoint));

        var engines = await client.GetFromJsonAsync<System.Text.Json.JsonElement>("/v1/audio/engines");

        var list = engines.EnumerateArray().ToDictionary(e => e.GetProperty("name").GetString()!, e => e);
        Assert.True(list["kokoro"].GetProperty("configured").GetBoolean());
        Assert.True(list["f5tts"].GetProperty("configured").GetBoolean());
        Assert.True(list["f5tts"].GetProperty("checkpoint_present").GetBoolean());
        Assert.True(list["f5tts"].GetProperty("reference_audio").GetBoolean());
        Assert.False(list["piper"].GetProperty("configured").GetBoolean());
        Assert.True(list["parler"].GetProperty("instructions").GetBoolean());
        Assert.True(list["qwentts"].GetProperty("named_voices").GetBoolean());
        Assert.True(list["qwentts"].GetProperty("instructions").GetBoolean());
        Assert.True(list["chatterbox"].GetProperty("reference_audio").GetBoolean());
        Assert.True(list["chatterbox"].GetProperty("language").GetBoolean());
    }
}
