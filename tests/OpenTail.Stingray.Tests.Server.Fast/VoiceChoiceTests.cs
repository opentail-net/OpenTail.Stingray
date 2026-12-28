using System.Text;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Speech;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Which voices are installed, and choosing one on the routes, with stand-ins for the models.</summary>
public sealed class VoiceChoiceTests
{
    private sealed class Voices(params string[] installed) : IVoiceEngines
    {
        public List<string> Spoken { get; } = [];
        public int Transcriptions;

        public IReadOnlyList<string> InstalledVoices => installed;

        public string Transcribe(float[] samples, int sampleRate)
        {
            Transcriptions++;
            return "heard words";
        }

        public VoiceClip Speak(string text, string voice)
        {
            Spoken.Add(voice);
            return new VoiceClip(WavWriter.ToWavBytes(new float[2400], 24000), 0.1);
        }
    }

    private static WebApplicationFactory<Program> Server(IVoiceEngines voices) =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("test-model") { Steps = [[(GenerateChunkKind.Text, "First one. Second one.")]] });
            s.AddSingleton(voices);
        }));

    private static async Task<(HttpStatusCode Status, string Body)> AskAsync(IVoiceEngines voices, string? voice, bool stream = false)
    {
        using var factory = Server(voices);
        using var client = factory.CreateClient();
        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(WavWriter.ToWavBytes([.. Enumerable.Repeat(0.3f, 2400)], 24000)), "file", "q.wav" },
        };
        if (voice is not null) form.Add(new StringContent(voice, Encoding.UTF8), "voice");
        if (stream) form.Add(new StringContent("true"), "stream");
        using var response = await client.PostAsync("/v1/audio/chat", form);
        return (response.StatusCode, await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData(false, null, "af_heart")]
    [InlineData(false, "", "af_heart")]
    [InlineData(false, "bf_emma", "bf_emma")]
    [InlineData(true, "bf_emma", "bf_emma")]
    [InlineData(true, "piper-lessac", "piper-lessac")]
    public async Task AudioChat_SpeaksTheWholeAnswerWithTheChosenVoice(bool stream, string? asked, string used)
    {
        var voices = new Voices("af_heart", "bf_emma", "piper-lessac");
        var (status, body) = await AskAsync(voices, asked, stream);
        Assert.True(status == HttpStatusCode.OK, body);
        Assert.NotEmpty(voices.Spoken);
        Assert.All(voices.Spoken, voice => Assert.Equal(used, voice));
    }

    [Theory]
    [InlineData("af_nobody")]
    [InlineData("AF_HEART")]
    [InlineData("../../secret")]
    [InlineData("af_heart\\..\\x")]
    public async Task AudioChat_RefusesAVoiceThatIsNotInstalled_BeforeAnyModelRuns(string asked)
    {
        var voices = new Voices("af_heart", "piper-lessac");
        var (status, body) = await AskAsync(voices, asked);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("Installed voices: af_heart, piper-lessac.", body);
        Assert.Empty(voices.Spoken);
        Assert.Equal(0, voices.Transcriptions);
    }

    [Fact]
    public async Task AudioChat_WithoutKokoro_UsesPiper_AndSaysWhatToInstallWhenThereIsNoVoice()
    {
        var piper = new Voices("piper-lessac");
        var (status, body) = await AskAsync(piper, null);
        Assert.True(status == HttpStatusCode.OK, body);
        Assert.Equal(["piper-lessac"], piper.Spoken);

        (status, body) = await AskAsync(new Voices(), "af_bella");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("stingray setup", body);
    }

    [Fact]
    public async Task TheVoiceList_IsServed_TheDefaultFirst()
    {
        using var factory = Server(new Voices("af_heart", "piper-lessac"));
        using var client = factory.CreateClient();
        Assert.Equal("""{"voices":["af_heart","piper-lessac"]}""", await client.GetStringAsync("/v1/audio/voices"));
    }

    [Fact]
    public void Installed_AreTheKokoroFilesBesideTheModel_AndPiper()
    {
        var folder = Directory.CreateTempSubdirectory("stingray-voices-");
        try
        {
            string Touch(string name)
            {
                string path = Path.Combine(folder.FullName, name);
                File.WriteAllBytes(path, []);
                return path;
            }
            string kokoro = Touch("kokoro-82m-q8_0.gguf");
            Assert.Empty(VoiceChoice.Installed(kokoro, null));
            foreach (string name in new[] { "bf_emma", "af_heart", "af_bella", "Not A Voice", "af.old" }) Touch($"kokoro-voice-{name}.gguf");
            Touch("kokoro-voice-af_sky.gguf.part");

            Assert.Equal(["af_heart", "af_bella", "bf_emma", "piper-lessac"], VoiceChoice.Installed(kokoro, "piper.onnx"));
            Assert.Equal(["piper-lessac"], VoiceChoice.Installed(null, "piper.onnx"));
            Assert.Empty(VoiceChoice.Installed(null, null));
        }
        finally { folder.Delete(recursive: true); }
    }

    private sealed class SpeechModel : ITtsEngineFactory, ITextToSpeechPipeline
    {
        public List<string> Did { get; } = [];
        public string Architecture => "stand-in";
        public int DefaultSampleRate => 24000;
        public ITextToSpeechPipeline Create(string engine, string modelPath, string? auxiliaryPath) { Did.Add("load " + engine); return this; }
        public AudioGenerationResult Generate(AudioGenerationRequest request) { Did.Add($"{request.Voice}: {request.Text}"); return new AudioGenerationResult(new float[2400], 24000); }
        public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) => throw new NotSupportedException();
        public void Dispose() { }
    }

    [Fact]
    public void NeuTts_BringsItsSpeakers_OnceItsCheckpointIsSet_AndStaysLoadedBetweenSentences()
    {
        string file = Path.GetTempFileName();
        try
        {
            var model = new SpeechModel();
            var options = new OpenTailStingrayServerOptions();
            using var registry = new TtsEngineRegistry(model, Options.Create(options));
            var voices = new CatalogVoiceEngines(null!, registry);
            Assert.DoesNotContain("neutts-emily", voices.InstalledVoices);
            options.TtsModelPaths["neutts"] = file + ".missing";
            Assert.DoesNotContain("neutts-emily", voices.InstalledVoices);
            options.TtsModelPaths["neutts"] = file;
            Assert.Contains("neutts-emily", voices.InstalledVoices);
            Assert.Contains("neutts-steven", voices.InstalledVoices);

            Assert.Equal(0.1, voices.Speak("One.", "neutts-paul").Seconds, 3);
            voices.Speak("Two.", "neutts-paul");
            Assert.Equal(["load neutts", "paul: One.", "paul: Two."], model.Did);
        }
        finally { File.Delete(file); }
    }

    [Fact]
    public void Phonon_IsListedAndTheInstalledPipelineStaysLoaded()
    {
        var folder = Directory.CreateTempSubdirectory("stingray-phonon-");
        string model = Path.Combine(folder.FullName, "model.q8.gguf");
        File.WriteAllBytes(model, []);
        File.WriteAllBytes(Path.Combine(folder.CreateSubdirectory("voices").FullName, "Zoey.safetensors"), []);
        try
        {
            var factory = new SpeechModel();
            var options = new OpenTailStingrayServerOptions();
            options.TtsModelPaths["phonon"] = model;
            using var registry = new TtsEngineRegistry(factory, Options.Create(options));
            var voices = new CatalogVoiceEngines(null!, registry);

            Assert.Equal(["phonon-default", "phonon-Zoey"], voices.InstalledVoices.Where(voice => voice.StartsWith("phonon-", StringComparison.Ordinal)));
            Assert.Equal(0.1, voices.Speak("First.", "phonon-default").Seconds, 3);
            Assert.Equal(0.1, voices.Speak("Second.", "phonon-Zoey").Seconds, 3);
            Assert.Equal(["load phonon", "default: First.", "Zoey: Second."], factory.Did);
        }
        finally { folder.Delete(recursive: true); }
    }

    [Theory]
    [InlineData("../secret")]
    [InlineData("x\\..\\..\\secret")]
    [InlineData("af_heart\n")]
    [InlineData("")]
    public void Kokoro_NeverMakesAFileNameOfAnOddVoiceName(string voice)
    {
        var refused = Assert.Throws<SpeechModelUnavailableException>(() => KokoroSpeech.Open(voice));
        Assert.Contains("not a voice name", refused.Message);
    }
}
