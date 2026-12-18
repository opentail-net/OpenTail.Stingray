using OpenTail.Stingray.Audio.Parler;

namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// Dia 1.6B text-to-speech as one <see cref="ITextToSpeechPipeline"/>. Speaker tags in the text (<c>[S1]</c>, <c>[S2]</c>)
/// select the speakers. Audio is 44.1 kHz, decoded from nine DAC codebooks.
/// <para>
/// STATUS 2026-12-18: ported, NOT VERIFIED. The network matches the reference line by line, but the generated speech is not
/// intelligible (Whisper hears no speech) and EOS is never reached. Per the project's rule for unverified families this
/// class is not registered as a speech engine (no server route, no CLI engine name, no README or STATUS row). The evidence
/// and the open list are in docs/reference/tts-uncovered-candidates.md.
/// </para>
/// <para>
/// The generation loop follows <c>nari-labs/dia</c> <c>Dia.generate</c> with its defaults: guidance 3.0, temperature 1.2,
/// top-p 0.95, top-k 45, and at most <see cref="MaxTokens"/> frames (3072, the reference's limit). Each frame is one step of
/// the autoregressive decoder. A frame is about 1/86 s of audio.
/// </para>
/// <para>
/// Two things are not in the port yet: audio-prompt conditioning (voice cloning from a clip), and the speed control (Dia has
/// none, so <see cref="AudioGenerationRequest.Speed"/> must be 1.0). The named voice and <see cref="AudioGenerationRequest.Instructions"/>
/// are ignored.
/// </para>
/// </summary>
public sealed class DiaPipeline : ITextToSpeechPipeline
{
    public const int SampleRate = 44100;
    public const float DefaultCfgScale = 3.0f;
    public const float DefaultTemperature = 1.2f;
    public const float DefaultTopP = 0.95f;
    public const int DefaultTopK = 45;
    public const int DefaultMaxTokens = 3072;
    public const int DefaultSeed = 1;

    private readonly DiaNetwork _network;
    private readonly DacWeights _dac;
    private readonly IDisposable[] _owned;

    private DiaPipeline(DiaNetwork network, DacWeights dac, IDisposable[] owned)
    {
        _network = network;
        _dac = dac;
        _owned = owned;
    }

    public string Architecture => "Dia";
    public int DefaultSampleRate => SampleRate;

    /// <summary>Maximum number of audio frames to generate (see <see cref="DefaultMaxTokens"/>).</summary>
    public int MaxTokens { get; set; } = DefaultMaxTokens;

    /// <summary>Guidance scale for the classifier-free guidance (the reference default is 3.0).</summary>
    public float CfgScale { get; set; } = DefaultCfgScale;

    /// <summary>
    /// Loads a Dia checkpoint folder (<c>model-0000x-of-00002.safetensors</c> with its index) and the DAC decoder.
    /// <paramref name="dacSafetensorsPath"/> is a safetensors file holding the descript 44 kHz codec under the
    /// <c>audio_encoder.*</c> names, such as <c>parler-tts-mini-v1.safetensors</c>. It is the same codec network Dia uses.
    /// </summary>
    public static DiaPipeline Load(string modelDirectory, string dacSafetensorsPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(dacSafetensorsPath);
        if (!Directory.Exists(modelDirectory))
            throw new DirectoryNotFoundException($"Dia checkpoint folder not found: {modelDirectory}");
        if (!File.Exists(dacSafetensorsPath))
            throw new FileNotFoundException("Dia needs a DAC decoder file (for example parler-tts-mini-v1.safetensors).", dacSafetensorsPath);

        SafetensorsLoader model = SafetensorsLoader.OpenDirectory(modelDirectory);
        SafetensorsLoader dacLoader = SafetensorsLoader.Open(dacSafetensorsPath);
        try
        {
            var network = new DiaNetwork(model.ReadF32, model.Contains);
            var dac = new DacWeights(dacLoader);
            return new DiaPipeline(network, dac, [model, dacLoader]);
        }
        catch
        {
            model.Dispose();
            dacLoader.Dispose();
            throw;
        }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Speed != 1.0f)
            throw new NotSupportedException("Dia has no speed control; use a speed of 1.0.");

        int[] ids = DiaTokenizer.Encode(request.Text ?? string.Empty);
        if (ids.Length == 0)
            return new AudioGenerationResult([], SampleRate);

        var rng = new Random(request.Seed ?? DefaultSeed);
        int[][]? codes = Synthesize(ids, rng);
        if (codes is null || codes[0].Length == 0)
            return new AudioGenerationResult([], SampleRate);

        float[] wav = DacDecoder.Decode(_dac, codes);
        var result = new AudioGenerationResult(wav, SampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
            result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) =>
        TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    /// <summary>
    /// The reference's generation loop. Returns the codebooks as [9][frames], or null when nothing was generated. The loop is
    /// the one in <c>Dia.generate</c>: a delayed BOS prefill, then one frame per step, a countdown of
    /// <see cref="DiaArchitecture.MaxDelay"/> steps once EOS or the length limit is reached, and finally a revert of the
    /// delay pattern.
    /// </summary>
    internal int[][]? Synthesize(int[] textIds, Random rng)
    {
        const int C = DiaArchitecture.Channels;
        const int MaxDelay = DiaArchitecture.MaxDelay;
        int[] delay = DiaArchitecture.DelayPattern;
        int maxTokens = MaxTokens;

        float[][] encoded = _network.EncodeText(textIds);
        DiaNetwork.CrossCache cross = _network.PrecomputeCross(encoded, textIds.Length);
        DiaNetwork.DecodeState state = _network.NewDecodeState(maxTokens, cross);

        // The generated frames, pre-filled with -1 (unset).
        var gen = new int[maxTokens + 1][];
        for (int t = 0; t < gen.Length; t++)
        {
            gen[t] = new int[C];
            Array.Fill(gen[t], -1);
        }

        // Prefill with no audio prompt: a BOS in frame 0 becomes a delayed BOS on each channel, up to its delay.
        // Frames 0..MaxDelay-1 are set; channel c shows BOS for t <= delay[c], and -1 after that.
        const int prefillStep = 1;
        for (int t = 0; t < MaxDelay; t++)
            for (int c = 0; c < C; c++)
                gen[t][c] = t <= delay[c] ? DiaArchitecture.BosToken : -1;

        int decStep = 0;
        int countdown = -1;
        int finished = -1;
        bool eosDetected = false;
        bool bosOver = false;

        while (decStep < maxTokens)
        {
            if (countdown == 0) break;

            int current = decStep + 1;
            int[] tokens = gen[decStep];
            float[] logits = _network.DecodeStep(tokens, decStep, state);
            int[] pred = DiaSampler.SampleFrame(logits, rng, CfgScale, DefaultTemperature, DefaultTopP, DefaultTopK);

            // Trigger the end: EOS in channel 0, or the length limit.
            bool trigger = false;
            if (countdown != 0)
            {
                bool isEos = !eosDetected && pred[0] == DiaArchitecture.EosToken;
                bool isMax = current >= maxTokens - MaxDelay;
                trigger = isEos || isMax;
            }
            eosDetected |= trigger;
            if (trigger && countdown < 0)
            {
                countdown = MaxDelay;
                finished = current;
            }

            // While counting down, channel c gets EOS at its own delay step and PAD after it.
            if (countdown > 0)
            {
                int stepAfterEos = MaxDelay - countdown;
                for (int c = 0; c < C; c++)
                {
                    if (stepAfterEos == delay[c]) pred[c] = DiaArchitecture.EosToken;
                    else if (stepAfterEos > delay[c]) pred[c] = DiaArchitecture.PadToken;
                }
                countdown--;
            }

            if (!bosOver)
                bosOver = decStep - prefillStep > MaxDelay;

            // Until the BOS region has passed, a prediction only fills slots that are still unset.
            bool applyMask = !bosOver;
            for (int c = 0; c < C; c++)
            {
                if (!applyMask || gen[current][c] == -1)
                    gen[current][c] = pred[c];
            }
            decStep++;
        }

        int finalStep = decStep + 1;
        if (finished == -1)
            finished = finalStep - MaxDelay;
        int length = Math.Max(0, finished - prefillStep);
        if (length == 0)
            return null;

        // Revert the delay: codebook c, frame t is the delayed frame t + delay[c] (clamped). Keep the first `length` frames.
        int total = length + MaxDelay;
        var codes = new int[C][];
        for (int c = 0; c < C; c++)
        {
            codes[c] = new int[length];
            for (int t = 0; t < length; t++)
            {
                int src = Math.Min(t + delay[c], total - 1);
                int v = gen[prefillStep + src][c];
                // Codes outside 0..1023 (EOS, PAD, BOS) become 0.
                codes[c][t] = v < 0 || v > 1023 ? 0 : v;
            }
        }
        return codes;
    }

    public void Dispose()
    {
        foreach (IDisposable owned in _owned) owned.Dispose();
    }
}
