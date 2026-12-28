using System.Runtime.CompilerServices;
using OpenTail.Stingray.Audio.Parler;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// Dia 1.6B text-to-speech as one <see cref="ITextToSpeechPipeline"/>. Speaker tags in the text (<c>[S1]</c>, <c>[S2]</c>)
/// select the speakers. Audio is 44.1 kHz, decoded from nine DAC codebooks.
/// <para>
/// STATUS 2026-12-19: verified and registered as the speech engine <c>dia</c> (CLI <c>-e dia</c>, server <c>STINGRAY_TTS_DIA</c>).
/// The network and the DAC decoder match transformers' reference. The model reads dialogue with <c>[S1]</c>/<c>[S2]</c> tags; text without them is said by <c>[S1]</c>. The evidence is in
/// docs/reference/tts-uncovered-candidates.md (Dia section).
/// </para>
/// <para>
/// The generation loop follows <c>nari-labs/dia</c> <c>Dia.generate</c> with this checkpoint's own <c>generation_config.json</c>: guidance 3.0, top-p 0.90, top-k 50, and at most
/// <see cref="MaxTokens"/> frames (3072, the reference's limit). Each frame is one step of the autoregressive decoder. A frame is about 1/86 s of audio. Its temperature, 1.8, is kept for pauses
/// only (<see cref="DiaPause"/>); speech is drawn at <see cref="DefaultTemperature"/>.
/// </para>
/// <para>
/// Every request goes on from <see cref="DiaVoice.Standard"/>, so the two speakers are always the same people and a short line comes out as speech. Not in the port yet: copying a voice from a
/// clip, which needs the codec's encoder. Dia has no speed control, so <see cref="AudioGenerationRequest.Speed"/> must be 1.0. The named voice and
/// <see cref="AudioGenerationRequest.Instructions"/> are ignored.
/// </para>
/// </summary>
public sealed class DiaPipeline : ITextToSpeechPipeline
{
    public const int SampleRate = 44100;
    public const float DefaultCfgScale = 3.0f;
    /// <summary>For speech. With the checkpoint's 1.8 the voice wobbles: its pitch strays by 15.6 cents from one hundredth of a second to the next, now by 10.8 (2026-12-27).</summary>
    public const float DefaultTemperature = 1.3f;
    public const float DefaultTopP = 0.90f;
    public const int DefaultTopK = 50;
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

    /// <summary>How freely each sound is drawn (<see cref="DefaultTemperature"/>).</summary>
    public float Temperature { get; set; } = DefaultTemperature;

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

    /// <summary>The voice that a request goes on from; null leaves the model to make up its speakers, as the reference does.</summary>
    internal DiaVoice? Voice { get; set; } = DiaVoice.Standard;

    /// <summary>Characters said in one go, about 15 seconds. The makers advise 5 to 20.</summary>
    private const int LongestPiece = 240;

    /// <summary>A piece whose speech does not end is drawn again this many times at most.</summary>
    private const int Draws = 3;

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var result = new AudioGenerationResult([.. Say(request).SelectMany(sound => sound)], SampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
            result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One piece at a time, by the same speakers.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (float[] sound in Say(request))
        {
            yield return sound;
            await Task.Yield();
            ct.ThrowIfCancellationRequested();
        }
    }

    private IEnumerable<float[]> Say(AudioGenerationRequest request)
    {
        if (request.Speed != 1.0f)
            throw new NotSupportedException("Dia has no speed control; use a speed of 1.0.");
        var rng = new Random(request.Seed ?? DefaultSeed);
        foreach (string piece in Pieces(request.Text ?? string.Empty, LongestPiece))
        {
            int[] ids = DiaTokenizer.Encode(Voice is null ? piece : $"{Voice.Text} {piece}");
            (int[][] Codes, bool Ended)? speech = null;
            for (int draw = 0; draw < Draws && speech is not { Ended: true }; draw++)
                speech = Synthesize(ids, rng, Voice?.Codes ?? [], Math.Min(MaxTokens, MostFrames(piece)));
            if (speech is { } said) yield return Unhurried(SpeechLevel.Trim(Decode(said.Codes), SampleRate), piece);
        }
    }

    /// <summary>The pace of calm speech, in characters a second, and the most that a line is slowed towards it, 12 %.</summary>
    private const float CalmPace = 17f, MostSlowing = 1 / 0.88f;

    /// <summary>
    /// Dia hurries: most lines come at 19 to 24 characters a second, where Kokoro says them at 17 to 19. Those are made slower at the same pitch; what has a normal pace stays as it is.
    /// The owner chose 12 % by ear (2026-12-28).
    /// </summary>
    internal static float[] Unhurried(float[] speech, string piece)
    {
        const float silence = 0.5f; // about what SpeechLevel.Trim leaves around the words
        int characters = Unspoken.Replace(piece, "").Trim().Length;
        float seconds = speech.Length / (float)SampleRate - silence;
        return seconds <= 0 ? speech : SpeechPace.Stretch(speech, SampleRate, Math.Clamp(characters / seconds / CalmPace, 1f, MostSlowing));
    }

    /// <summary>The speakers' tags and sounds such as <c>(laughs)</c>.</summary>
    private static readonly Regex Unspoken = new(@"\[S\d\]|\([^)]*\)", RegexOptions.Compiled);

    /// <summary>The sound of codes, [codebook][frame].</summary>
    internal float[] Decode(int[][] codes) => DacDecoder.Decode(_dac, codes);

    /// <summary>
    /// The text in pieces of at most <paramref name="longest"/> characters, each as the model was trained on it: it begins with a speaker's tag, <c>[S1]</c> when the text names nobody, and ends
    /// with the other speaker's, which tells the model that the last words are over.
    /// </summary>
    internal static IEnumerable<string> Pieces(string text, int longest)
    {
        if (string.IsNullOrWhiteSpace(text)) yield break;
        string speaker = First;
        foreach (string part in TtsStreamingHelper.SplitToFit(text, piece => piece.Length <= longest))
        {
            string piece = part.StartsWith(First, StringComparison.Ordinal) || part.StartsWith(Second, StringComparison.Ordinal) ? part : $"{speaker} {part}";
            speaker = piece.LastIndexOf(First, StringComparison.Ordinal) > piece.LastIndexOf(Second, StringComparison.Ordinal) ? First : Second;
            yield return piece.EndsWith(speaker, StringComparison.Ordinal) ? piece : $"{piece} {(speaker == First ? Second : First)}";
        }
    }

    private const string First = "[S1]", Second = "[S2]";

    /// <summary>More frames than anybody needs to say <paramref name="text"/>: 8 characters a second and 3 seconds more. Speech that has not ended by then has gone wrong.</summary>
    internal static int MostFrames(string text) => (int)((text.Length / 8f + 3) * FramesPerSecond);

    private const float FramesPerSecond = SampleRate / 512f;

    /// <summary>
    /// The reference's generation loop. Returns the codebooks as [9][frames], or null when nothing was generated. The loop is
    /// the one in <c>Dia.generate</c>: a delayed BOS prefill, then one frame per step, a countdown of
    /// <see cref="DiaArchitecture.MaxDelay"/> steps once EOS or the length limit is reached, and finally a revert of the
    /// delay pattern.
    /// </summary>
    /// <param name="voice">Speech to go on from, [frame][codebook]; the text then starts with the words of it. It is not part of the result.</param>
    /// <param name="mostFrames">The longest speech to make.</param>
    internal (int[][] Codes, bool Ended)? Synthesize(int[] textIds, Random rng, int[][] voice, int mostFrames)
    {
        const int C = DiaArchitecture.Channels;
        const int MaxDelay = DiaArchitecture.MaxDelay;
        int[] delay = DiaArchitecture.DelayPattern;
        int maxTokens = Math.Min(DefaultMaxTokens, voice.Length + mostFrames + MaxDelay);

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

        // The start: a BOS in frame 0, then the voice's frames, each channel later by its delay. What follows them stays unset.
        int prefillStep = voice.Length + 1;
        for (int t = 0; t < voice.Length + MaxDelay; t++)
            for (int c = 0; c < C; c++)
                gen[t][c] = t <= delay[c] ? DiaArchitecture.BosToken : t - delay[c] <= voice.Length ? voice[t - delay[c] - 1][c] : -1;

        int decStep = prefillStep - 1;
        if (decStep > 0) _network.Decode(gen.AsSpan(0, decStep), 0, state);
        int countdown = -1;
        int finished = -1;
        bool eosDetected = false, ended = false;
        bool bosOver = false;
        int quiet = DiaPause.AtTheEnd(voice);

        while (decStep < maxTokens)
        {
            if (countdown == 0) break;

            int current = decStep + 1;
            int[] tokens = gen[decStep];
            float[] logits = _network.DecodeStep(tokens, decStep, state);
            int[] pred = DiaSampler.SampleFrame(logits, rng, CfgScale, DiaPause.TemperatureAfter(quiet, Temperature), DefaultTopP, DefaultTopK);
            quiet = DiaPause.Count(quiet, pred[0]);
            if (quiet > DiaPause.Lost && countdown < 0) break;

            // Trigger the end: EOS in channel 0, or the length limit.
            bool trigger = false;
            if (countdown != 0)
            {
                bool isEos = !eosDetected && pred[0] == DiaArchitecture.EosToken;
                bool isMax = current >= maxTokens - MaxDelay;
                trigger = isEos || isMax;
                ended |= isEos;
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
        return (codes, ended);
    }

    public void Dispose()
    {
        foreach (IDisposable owned in _owned) owned.Dispose();
    }
}
