
namespace OpenTail.Stingray.Audio.F5TTS;

/// <summary>
/// End-to-end Flow-Matching Diffusion Transformer (DiT) Text-to-Speech pipeline with Voice Cloning.
///
/// When constructed with a real `.safetensors` weights file (see <see cref="Load"/>), the text
/// encoding + DiT + flow-matching ODE stages are real and weight-driven (verified against the
/// real PyTorch reference, see tests/OpenTail.Stingray.Tests.Audio/F5DiTModelTests.cs). The
/// Vocos vocoder stage (mel -&gt; waveform) is ALSO real when a Vocos weights file is found
/// (`models/vocos-mel-24khz.safetensors`, converted from `charactr/vocos-mel-24khz`'s
/// `pytorch_model.bin` -- see <see cref="VocosWeights"/>'s class doc; verified against the real
/// PyTorch reference, see tests/OpenTail.Stingray.Tests.Audio/VocosVocoderTests.cs); falls back
/// to the original procedural placeholder (`F5VocosVocoder`) if that file isn't present.
/// See docs/audio-review-progress.md's F5-TTS section for the full status.
/// </summary>
public sealed class F5TtsPipeline : ITextToSpeechPipeline
{
    public string Architecture => "F5-TTS";
    public int DefaultSampleRate => 24000;

    private readonly F5MelExtractor _melExtractor;
    private readonly F5TextEncoder _textEncoder;
    private readonly F5VocosVocoder _vocoder;
    private readonly F5TtsWeights? _weights;
    private readonly F5Tokenizer? _tokenizer;
    private readonly VocosWeights? _vocosWeights;
    private readonly F5GpuModel? _gpu;

    public F5TtsPipeline(
        F5MelExtractor? melExtractor = null,
        F5TextEncoder? textEncoder = null,
        F5VocosVocoder? vocoder = null,
        F5TtsWeights? weights = null,
        F5Tokenizer? tokenizer = null,
        VocosWeights? vocosWeights = null,
        Core.IComputeBackend? backend = null)
    {
        _weights = weights;
        _tokenizer = tokenizer;
        _vocosWeights = vocosWeights;
        _melExtractor = melExtractor ?? new F5MelExtractor();
        _textEncoder = textEncoder ?? new F5TextEncoder();
        _vocoder = vocoder ?? new F5VocosVocoder();
        _gpu = weights is null ? null : F5GpuModel.For(backend, weights);
    }

    /// <summary>
    /// Loads a real F5-TTS pipeline directly from a safetensors model file. `vocabPath` defaults
    /// to `models/f5tts_vocab.txt` next to the weights file if not given (falls back to the fake
    /// text path if neither is found, same as the no-weights constructor). `vocosPath` defaults
    /// to `models/vocos-mel-24khz.safetensors` next to the weights file if not given (falls back
    /// to the fake vocoder if not found). <paramref name="backend"/>, when it is a graphics card,
    /// runs the network; the mel extractor and the Vocos vocoder stay on the processor.
    /// </summary>
    public static F5TtsPipeline Load(string safetensorsPath, string? vocabPath = null, string? vocosPath = null, Core.IComputeBackend? backend = null)
    {
        if (string.IsNullOrWhiteSpace(safetensorsPath) || !File.Exists(safetensorsPath))
            throw new FileNotFoundException($"F5-TTS model file not found: {safetensorsPath}");

        var weights = new F5TtsWeights(safetensorsPath);
        var melExtractor = new F5MelExtractor();
        var textEncoder = new F5TextEncoder();
        var vocoder = new F5VocosVocoder();

        string modelDir = Path.GetDirectoryName(safetensorsPath) ?? ".";
        string resolvedVocabPath = vocabPath ?? Path.Combine(modelDir, "f5tts_vocab.txt");
        F5Tokenizer? tokenizer = File.Exists(resolvedVocabPath) ? new F5Tokenizer(resolvedVocabPath) : null;

        string resolvedVocosPath = vocosPath ?? Path.Combine(modelDir, "vocos-mel-24khz.safetensors");
        VocosWeights? vocosWeights = File.Exists(resolvedVocosPath) ? new VocosWeights(resolvedVocosPath) : null;

        return new F5TtsPipeline(melExtractor, textEncoder, vocoder, weights, tokenizer, vocosWeights, backend);
    }

    /// <summary>
    /// Synthesizes text into 24kHz speech with optional reference audio voice cloning.
    /// </summary>
    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            return new AudioGenerationResult([], DefaultSampleRate);
        }

        // 1. The clip to copy
        float[] refMel = [];
        string refText = "";
        float softer = 1f;
        if (!string.IsNullOrEmpty(request.ReferenceAudioPath) && File.Exists(request.ReferenceAudioPath))
        {
            float[] refPcm = LoadPcmFromWav(request.ReferenceAudioPath);
            softer = RaiseQuietReference(refPcm); // before the trim, whose fixed level cuts into quiet speech
            refMel = _melExtractor.ExtractMel(TrimSilenceEdges(refPcm, DefaultSampleRate));
            refText = request.ReferenceText ?? "";
            if (refText.Length > 0 && !refText.EndsWith(' ')) refText += " ";
        }
        int refFrames = refMel.Length / F5MelExtractor.NumMels;
        if (refFrames > LongestReference)
            throw new ArgumentException($"The voice clip has {refFrames * F5VocosVocoder.HopLength / DefaultSampleRate} s of speech. F5-TTS takes at most {LongestReference * F5VocosVocoder.HopLength / DefaultSampleRate} s; 5 to 10 s is best.");

        // 2. The text, in pieces that fit beside the clip (the reference's chunk_text)
        float speed = Math.Max(0.2f, request.Speed);
        var pieces = TtsStreamingHelper.SplitToFit(request.Text, piece => refFrames + SpeechFrames(piece, refFrames, refText, speed) <= MostFrames);
        float[] audio = [.. pieces.SelectMany(piece => SpeechLevel.End(Say(piece, refMel, refText, speed, request), DefaultSampleRate))];
        TensorPrimitives.Multiply(audio, softer, audio);

        // Peak normalization with -0.5 dBFS headroom (0.95 peak target) to eliminate clipping / volume topping out.
        WavWriter.NormalizePeakInPlace(audio, threshold: 0.95f, targetPeak: 0.95f);

        var result = new AudioGenerationResult(audio, DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
        {
            result.SaveWav(request.OutputPath);
        }

        return result;
    }

    /// <summary>Frames of the clip and the speech together, about 22 s, as in the reference's <c>infer_process</c>.</summary>
    private const int MostFrames = 2048;

    /// <summary>The longest clip that leaves two seconds for speech.</summary>
    private const int LongestReference = MostFrames - 188;

    /// <summary>
    /// Raises a quiet clip to the average level at which the reference copies a voice (<c>target_rms</c> in <c>utils_infer.py</c>), and returns what turns the speech down again.
    /// That is by as much, but by half at most: otherwise the voice of a very quiet clip could hardly be heard.
    /// </summary>
    internal static float RaiseQuietReference(Span<float> pcm)
    {
        const float target = 0.1f;
        float level = pcm.IsEmpty ? 0f : MathF.Sqrt(TensorPrimitives.SumOfSquares(pcm) / pcm.Length);
        if (level is <= 1e-5f or >= target) return 1f;
        TensorPrimitives.Multiply(pcm, target / level, pcm);
        return MathF.Max(level / target, 0.5f);
    }

    /// <summary>
    /// Frames that <paramref name="text"/> takes. Real reference formula (utils_infer.py's infer_batch_process): ref_audio_len / ref_text_len * gen_text_len / speed, which scales the length
    /// by the clip's own speaking pace (frames per UTF-8 byte of its transcript). A fixed pace cut off word endings like "-ing" of slower speakers. Without a transcript it is 14 bytes a second.
    /// </summary>
    internal static int SpeechFrames(string text, int refFrames, string refText, float speed)
    {
        int bytes = Encoding.UTF8.GetByteCount(text);
        if (refFrames > 0 && refText.Length > 0) return (int)(refFrames / (float)Encoding.UTF8.GetByteCount(refText) * bytes / speed);
        return (int)(Math.Max(1.0f, bytes / 14.0f) / speed * (24000 / 256.0f));
    }

    /// <summary>The speech of one piece, without the clip in front of it.</summary>
    private float[] Say(string text, float[] refMel, string refText, float speed, AudioGenerationRequest request)
    {
        int refFrames = refMel.Length / F5MelExtractor.NumMels;
        int totalFrames = Math.Clamp(refFrames + SpeechFrames(text, refFrames, refText, speed), 32, MostFrames);
        var condMel = new float[totalFrames * F5MelExtractor.NumMels];
        refMel.AsSpan(0, Math.Min(refMel.Length, condMel.Length)).CopyTo(condMel);

        float[] generatedMel;
        if (_weights is not null && _tokenizer is not null)
        {
            int[] tokens = _tokenizer.Encode(refText + text);
            generatedMel = F5FlowMatchingOde.Solve(_weights, condMel, tokens, totalFrames, request.Steps ?? F5FlowMatchingOde.DefaultSteps, seed: request.Seed ?? 42, gpu: _gpu);
        }
        else
        {
            // Fake/placeholder path (no real weights or vocab file) -- old procedural DiT stand-in.
            float[] textFeatures = _textEncoder.Encode(refText + text, totalFrames);
            generatedMel = FakeSolveFlowMatchingOde(condMel, textFeatures, totalFrames);
        }

        int from = refFrames < totalFrames ? refFrames : 0;
        float[] targetMel = generatedMel[(from * F5MelExtractor.NumMels)..];
        return _vocosWeights is not null
            ? VocosVocoder.Decode(_vocosWeights, targetMel, totalFrames - from)
            : _vocoder.Synthesize(targetMel, totalFrames - from);
    }

    /// <summary>
    /// Synthesizes text in streaming fashion, yielding clause/sentence audio waveforms as they are generated.
    /// </summary>
    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default)
        => TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    /// <summary>
    /// Fake/placeholder flow-matching ODE + DiT stand-in (no real weights) -- kept so parameterless
    /// callers (e.g. Fast tests) still get a valid, fast, non-real waveform. This is the original
    /// procedural implementation that used to live in F5DiTModel.cs before that class was rewritten
    /// to be the real weight-driven port (see docs/audio-review-progress.md's F5-TTS section).
    /// </summary>
    private static float[] FakeSolveFlowMatchingOde(float[] condMel, float[] textFeatures, int numFrames, int odeSteps = 8, float cfgStrength = 2.0f, int seed = 42)
    {
        const int inChannels = 100, hiddenDim = 1024;
        var rng = new Random(seed);
        var x = new float[numFrames * inChannels];
        for (int i = 0; i < x.Length; i++)
        {
            float u1 = 1.0f - (float)rng.NextDouble();
            float u2 = 1.0f - (float)rng.NextDouble();
            x[i] = MathF.Sqrt(-2.0f * MathF.Log(u1)) * MathF.Cos(2.0f * MathF.PI * u2);
        }

        var nullCond = new float[condMel.Length];
        var nullText = new float[textFeatures.Length];
        float dt = 1.0f / odeSteps;

        for (int step = 0; step < odeSteps; step++)
        {
            float t = (float)step / odeSteps;
            var vCond = FakeForwardVelocity(x, condMel, textFeatures, t, numFrames, inChannels, hiddenDim);
            var vUncond = FakeForwardVelocity(x, nullCond, nullText, t, numFrames, inChannels, hiddenDim);
            for (int i = 0; i < x.Length; i++)
            {
                float v = vUncond[i] + cfgStrength * (vCond[i] - vUncond[i]);
                x[i] += dt * v;
            }
        }
        return x;
    }

    private static float[] FakeForwardVelocity(float[] x, float[] cond, float[] text, float timestep, int numFrames, int inChannels, int hiddenDim)
    {
        var h = new float[numFrames * hiddenDim];
        for (int f = 0; f < numFrames; f++)
        {
            int offX = f * inChannels;
            int offH = f * hiddenDim;
            for (int d = 0; d < hiddenDim; d++)
            {
                int idxX = d % inChannels;
                int idxText = (d + 37) % F5TextEncoder.TextDim;
                float sum = (offX + idxX < x.Length) ? x[offX + idxX] * 0.5f : 0f;
                sum += (offX + idxX < cond.Length) ? cond[offX + idxX] * 0.3f : 0f;
                int offText = f * F5TextEncoder.TextDim;
                sum += (offText + idxText < text.Length) ? text[offText + idxText] * 0.4f : 0f;
                h[offH + d] = sum;
            }
        }

        float tPhase = timestep * MathF.PI;
        var velocity = new float[numFrames * inChannels];
        for (int f = 0; f < numFrames; f++)
        {
            int offH = f * hiddenDim;
            int offV = f * inChannels;
            for (int c = 0; c < inChannels; c++)
            {
                float val = 0f;
                for (int d = 0; d < 8; d++) val += h[offH + c * 8 + d] * 0.125f;
                velocity[offV + c] = val * MathF.Cos(tPhase);
            }
        }
        return velocity;
    }

    private static float[] LoadPcmFromWav(string wavPath)
    {
        try
        {
            var (samples, sr, _) = WavReader.ReadWav(wavPath);
            if (sr != 24000)
                samples = AudioResampler.Resample(samples, sr, 24000);
            return samples;
        }
        catch
        {
            return new float[24000]; // 1s fallback silence
        }
    }

    /// <summary>Real `remove_silence_edges` (`utils_infer.py`): trims leading/trailing silence
    /// below -42dBFS, then appends exactly 50ms of silence at the end (real
    /// `remove_silence_edges(aseg) + AudioSegment.silent(duration=50)` in
    /// `preprocess_ref_audio_text`). Without this, the raw reference clip's own recorded
    /// leading/trailing pauses get baked directly into the conditioning prefix, and generation
    /// naturally continues whatever pause was at the end of the reference before starting the new
    /// text -- reported as "a long pause at the start" of generated output.</summary>
    private static float[] TrimSilenceEdges(float[] pcm, int sr)
    {
        if (pcm.Length == 0) return pcm;

        const float thresholdDbfs = -42f;
        float threshold = MathF.Pow(10f, thresholdDbfs / 20f);

        int start = 0;
        while (start < pcm.Length && MathF.Abs(pcm[start]) < threshold) start++;
        if (start == pcm.Length) return pcm; // fully silent clip -- leave as-is rather than emit nothing

        int end = pcm.Length - 1;
        while (end > start && MathF.Abs(pcm[end]) < threshold) end--;

        int trimmedLen = end - start + 1;
        int trailingSilenceSamples = sr / 20; // 50ms
        var result = new float[trimmedLen + trailingSilenceSamples];
        Array.Copy(pcm, start, result, 0, trimmedLen);
        return result;
    }

    public void Dispose()
    {
        _gpu?.Dispose();
        _weights?.Dispose();
        _vocosWeights?.Dispose();
    }
}
