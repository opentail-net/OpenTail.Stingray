using OpenTail.Stingray.Audio.PersonaPlex;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Kyutai;

/// <summary>
/// Kyutai TTS end to end (stages S1 to S6): text to entries, the generation loop, and Mimi decoding with the same frame
/// cropping as <c>TTSModel.simple_generate</c>. Registered as the speech engine <c>kyutai</c> (CLI <c>-e kyutai</c>, server
/// <c>STINGRAY_TTS_KYUTAI</c>). Evidence: docs/3-product-and-runtime/2026-12-18-kyutai-tts-plan.md.
/// </summary>
public sealed class KyutaiTtsPipeline : ITextToSpeechPipeline
{
    public const int SampleRate = 24000;
    public const int SamplesPerFrame = 1920;   // 24 kHz at 12.5 frames per second
    public const int DefaultSeed = 1;
    public const string VoiceSuffix = ".1e68beda@240.safetensors";   // of this checkpoint's voice files in kyutai/tts-voices
    public const string VoicesFolder = "voices";
    public const float DefaultCfgCoef = 2.0f;  // simple_generate's default, distilled into the cfg conditioner

    private readonly SentencePieceUnigram _tokenizer;
    private readonly KyutaiLm _lm;
    private readonly KyutaiTtsGenerator _generator;
    private readonly MimiCodecDecoderWeights _mimi;
    private readonly IDisposable[] _owned;
    private readonly string _voicesRoot;
    private (string Path, KyutaiLm.CrossSource Source)? _lastVoice;

    public string Architecture => "Kyutai TTS";
    public int DefaultSampleRate => SampleRate;

    private KyutaiTtsPipeline(SentencePieceUnigram tokenizer, KyutaiLm lm, KyutaiDepformer depformer, MimiCodecDecoderWeights mimi, IDisposable[] owned, string voicesRoot)
    {
        _voicesRoot = voicesRoot;
        _tokenizer = tokenizer;
        _lm = lm;
        _generator = new KyutaiTtsGenerator(lm, depformer);
        _mimi = mimi;
        _owned = owned;
    }

    /// <summary>
    /// Loads a Kyutai TTS checkpoint folder: <c>dsm_tts_1e68beda@240.safetensors</c>, <c>tokenizer-e351c8d8-checkpoint125.safetensors</c>
    /// (Mimi) and <c>tokenizer_spm_8k_en_fr_audio.model</c>. Voices are files of <c>kyutai/tts-voices</c> for this checkpoint,
    /// kept under <c>voices</c> in the same folder at their path in that repository.
    /// </summary>
    public static KyutaiTtsPipeline Load(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        string dsm = Path.Combine(directory, "dsm_tts_1e68beda@240.safetensors");
        string mimiPath = Path.Combine(directory, "tokenizer-e351c8d8-checkpoint125.safetensors");
        string spmPath = Path.Combine(directory, "tokenizer_spm_8k_en_fr_audio.model");
        foreach (string p in new[] { dsm, mimiPath, spmPath })
            if (!File.Exists(p)) throw new FileNotFoundException("Kyutai TTS file not found.", p);

        var tokenizer = SentencePieceUnigram.Load(File.ReadAllBytes(spmPath));
        SafetensorsLoader lmLoader = SafetensorsLoader.Open(dsm);
        SafetensorsLoader mimiLoader = SafetensorsLoader.Open(mimiPath);
        try
        {
            var lm = KyutaiLm.Load(lmLoader.ReadF32, lmLoader.Contains);
            var depformer = KyutaiDepformer.Load(lmLoader.ReadF32, lmLoader.Contains);
            var mimi = MimiCodecDecoderWeights.Load(mimiLoader.ReadF32, prefix: "", activeCodebooks: KyutaiArchitecture.AudioCodebooks);
            return new KyutaiTtsPipeline(tokenizer, lm, depformer, mimi, [lmLoader, mimiLoader], Path.Combine(directory, VoicesFolder));
        }
        catch
        {
            lmLoader.Dispose();
            mimiLoader.Dispose();
            throw;
        }
    }

    /// <summary>The voices installed under <paramref name="voicesRoot"/>, as repository paths without the checkpoint suffix, in ordinal order.</summary>
    internal static string[] InstalledVoices(string voicesRoot)
    {
        if (!Directory.Exists(voicesRoot)) return [];
        string[] names = [.. Directory.EnumerateFiles(voicesRoot, "*" + VoiceSuffix, SearchOption.AllDirectories)
            .Select(f => Path.GetRelativePath(voicesRoot, f).Replace('\\', '/')[..^VoiceSuffix.Length])];
        Array.Sort(names, StringComparer.Ordinal);
        return names;
    }

    /// <summary>
    /// The file of a named voice: the repository path, with or without <c>.wav</c> (for example <c>alba-mackenna/casual</c>). Empty,
    /// or the request default <c>af_heart</c> (a Kokoro name), means the first installed voice. The name is matched against the
    /// installed files and never used to build a path, so it cannot reach outside the folder. An unknown name is refused.
    /// </summary>
    internal static string ResolveVoice(string voicesRoot, string? voice)
    {
        string[] installed = InstalledVoices(voicesRoot);
        if (installed.Length == 0)
            throw new FileNotFoundException($"Kyutai TTS needs a voice file: put one from huggingface.co/kyutai/tts-voices (*{VoiceSuffix}) under '{voicesRoot}'.");
        string wanted = (voice ?? string.Empty).Trim();
        string? name = wanted.Length == 0 || wanted == "af_heart"
            ? installed[0]
            : installed.FirstOrDefault(n => n.Equals(wanted, StringComparison.OrdinalIgnoreCase)
                || n.Equals(wanted + ".wav", StringComparison.OrdinalIgnoreCase));
        if (name is null)
            throw new ArgumentException($"Kyutai TTS has no voice '{wanted}'. Installed: {string.Join(", ", installed.Take(20))}{(installed.Length > 20 ? ", ..." : "")}.");
        return Path.Combine(voicesRoot, name.Replace('/', Path.DirectorySeparatorChar) + VoiceSuffix);
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Speed != 1.0f)
            throw new NotSupportedException("Kyutai TTS has no speed control; use a speed of 1.0.");
        if (string.IsNullOrWhiteSpace(request.Text))
            return new AudioGenerationResult([], SampleRate);
        string voice = ResolveVoice(_voicesRoot, request.Voice);
        var (samples, _) = Synthesize(request.Text, voice, new Random(request.Seed ?? DefaultSeed));
        var result = new AudioGenerationResult(samples, SampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
            result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) =>
        TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    /// <summary>
    /// Reads a voice file (<c>speaker_wavs</c>, shape [1, 512, frames], channels first) into the [frames, 512] row-major layout
    /// the LM expects.
    /// </summary>
    public static float[] LoadVoiceFrames(string voicePath, out int frames)
    {
        using var loader = SafetensorsLoader.Open(voicePath);
        if (!loader.Contains("speaker_wavs")) throw new InvalidDataException("Voice file has no speaker_wavs tensor.");
        int[] shape = loader.GetShape("speaker_wavs");
        if (shape.Length != 3 || shape[0] != 1 || shape[1] != KyutaiArchitecture.SpeakerDim)
            throw new InvalidDataException($"Unexpected speaker_wavs shape [{string.Join(", ", shape)}].");
        frames = shape[2];
        float[] channelsFirst = loader.ReadF32("speaker_wavs");
        var rowMajor = new float[frames * KyutaiArchitecture.SpeakerDim];
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < KyutaiArchitecture.SpeakerDim; c++)
                rowMajor[t * KyutaiArchitecture.SpeakerDim + c] = channelsFirst[c * frames + t];
        return rowMajor;
    }

    /// <summary>Synthesizes one text with one voice file. The output is mono 24 kHz float PCM.</summary>
    public (float[] Samples, KyutaiTtsResult Result) Synthesize(string text, string voicePath, Random rng, float cfgCoef = DefaultCfgCoef)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        ArgumentNullException.ThrowIfNull(rng);
        int cfgIndex = (int)Math.Round((cfgCoef - 1.0f) / 0.5f);
        if (MathF.Abs(1.0f + cfgIndex * 0.5f - cfgCoef) > 1e-3f || cfgIndex < 0 || cfgIndex > 6)
            throw new ArgumentOutOfRangeException(nameof(cfgCoef), cfgCoef, "CFG must be 1.0 to 4.0 in 0.5 steps.");

        var clock = System.Diagnostics.Stopwatch.StartNew();
        // Preparing a voice costs as much as several frames and depends on the voice file alone, so the last one is kept.
        if (_lastVoice is not { } kept || kept.Path != voicePath)
        {
            float[] voice = LoadVoiceFrames(voicePath, out int voiceFrames);
            _lastVoice = kept = (voicePath, _lm.PrepareCrossSource(voice, voiceFrames));
        }
        var cross = kept.Source;
        double voiceMs = clock.Elapsed.TotalMilliseconds;
        float[] cond = _lm.ConditionSum(cfgIndex);
        List<KyutaiEntry> entries = KyutaiScript.ToEntries(_tokenizer, text);
        KyutaiTtsResult result = _generator.Generate(entries, cond, cross, rng);
        clock.Restart();
        float[] samples = Decode(result);
        if (Environment.GetEnvironmentVariable("STINGRAY_TTS_KYUTAI_TRACE") == "1")
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"[kyutai] frames={result.Frames.Count} voice={voiceMs:F0} ms lm={_generator.LmMs:F0} ms depformer={_generator.DepformerMs:F0} ms mimi={clock.Elapsed.TotalMilliseconds:F0} ms"));
        return (samples, result);
    }

    /// <summary>
    /// The reference's audio assembly: frames from <see cref="KyutaiTtsConstants.DelaySteps"/> on are decoded, the first two
    /// decoded frames are dropped, and the audio stops after <c>end_step</c> decoded frames.
    /// </summary>
    internal float[] Decode(KyutaiTtsResult result)
    {
        int skip = KyutaiTtsConstants.DelaySteps;
        if (result.Frames.Count <= skip) return [];
        var codes = new int[result.Frames.Count - skip][];
        for (int i = 0; i < codes.Length; i++)
        {
            int[] frame = result.Frames[skip + i];
            codes[i] = frame[1..];   // drop the text channel
        }
        float[] all = MimiCodecDecoder.Decode(_mimi, codes);
        int decodedFrames = all.Length / SamplesPerFrame;
        // pcms_timewise[2:][0:end_step]: decoded frames 2 onward, at most end_step of them.
        int blocks = Math.Max(0, decodedFrames - 2);
        if (result.EndStep is int end) blocks = Math.Min(blocks, end);
        var samples = new float[blocks * SamplesPerFrame];
        Array.Copy(all, 2 * SamplesPerFrame, samples, 0, samples.Length);
        return samples;
    }

    public void Dispose()
    {
        foreach (IDisposable d in _owned) d.Dispose();
    }
}
