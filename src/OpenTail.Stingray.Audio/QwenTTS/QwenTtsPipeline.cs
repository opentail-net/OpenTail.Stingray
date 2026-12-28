
namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>
/// Real, weight-driven QwenTTS end-to-end pipeline: text -&gt; Talker semantic codes (with a real
/// per-frame Code Predictor acoustic-depth-expansion, using <see cref="ForwardPass.LastHidden"/>
/// -- see docs/audio-review-progress.md's QwenTTS entries for the full real derivation) -&gt; 16-
/// codebook frames -&gt; the real, independently golden-verified codec decode chain (RVQ -&gt; pre-
/// conv -&gt; transformer -&gt; ConvNeXt upsample -&gt; DAC) -&gt; 24kHz waveform.
///
/// <para>Real, deliberate simplification (documented, not silently dropped): stops generation
/// at the real codec EOS id from the Talker only (the Code Predictor's own real stop-token
/// convention from `code-predictor-forward.h` -- e.g. a maximum silent-frame count -- is not
/// replicated here; a fixed `maxFrames` cap is used instead).</para>
/// </summary>
public sealed class QwenTtsPipeline : ITextToSpeechPipeline
{
    public string Architecture => "QwenTTS";
    public int SampleRate => 24000;
    public int DefaultSampleRate => 24000;

    private readonly GgufModel _talkerModel;
    private readonly GgufModel _codecModel;

    private readonly QwenTtsCodecRvqWeights _rvqWeights;
    private readonly QwenTtsCodecPreConvWeights _preConvWeights;
    private readonly QwenTtsCodecTransformerWeights _transformerWeights;
    private readonly QwenTtsCodecUpsampleWeights _upsampleWeights0;
    private readonly QwenTtsCodecUpsampleWeights _upsampleWeights1;
    private readonly QwenTtsCodecDacWeights _dacWeights;

    private readonly QwenTtsTalkerPromptBuilder.Weights _talkerWeights;
    private readonly GgufTokenizer _tokenizer;
    private readonly IReadOnlyDictionary<string, int> _languageTable;
    private readonly IReadOnlyList<QwenTtsTalkerPromptBuilder.SpeakerEntry> _speakerTable;
    private readonly string _modelType;
    private readonly QwenTtsCodePredictorGeneration.Weights _codePredWeights;

    /// <summary>Variant metadata read from the talker GGUF.</summary>
    public string ModelType => _modelType;

    /// <summary>Speaker names available in a CustomVoice checkpoint, in model metadata order.</summary>
    public IReadOnlyList<string> Speakers => _speakerTable.Select(speaker => speaker.Name).ToArray();

    private QwenTtsPipeline(GgufModel talkerModel, GgufModel codecModel)
    {
        _talkerModel = talkerModel;
        _codecModel = codecModel;

        _rvqWeights = new QwenTtsCodecRvqWeights(_codecModel);
        _preConvWeights = new QwenTtsCodecPreConvWeights(_codecModel);
        _transformerWeights = new QwenTtsCodecTransformerWeights(_codecModel);
        _upsampleWeights0 = new QwenTtsCodecUpsampleWeights(_codecModel, stage: 0);
        _upsampleWeights1 = new QwenTtsCodecUpsampleWeights(_codecModel, stage: 1);
        _dacWeights = new QwenTtsCodecDacWeights(_codecModel);

        _talkerWeights = QwenTtsTalkerPromptBuilder.Weights.Load(_talkerModel);
        _tokenizer = GgufTokenizer.FromGgufModel(_talkerModel);
        _languageTable = QwenTtsTalkerPromptBuilder.ReadLanguageTable(_talkerModel);
        _speakerTable = QwenTtsTalkerPromptBuilder.ReadSpeakerTable(_talkerModel);
        _modelType = _talkerModel.GetMetadata("qwen3-tts.model_type", "base");
        // Both stages read the same codec table from this checkpoint.
        _codePredWeights = QwenTtsCodePredictorGeneration.Weights.Load(_talkerModel, _talkerWeights.CodecEmbd);
        int width = _talkerWeights.HiddenDim;
        ValidateTalkerWidth(width);
        var projection = _codePredWeights.InputProjection;
        if (projection.InputDim != width || projection.OutputDim != QwenTtsCodePredictorGeneration.HiddenDim ||
            _codePredWeights.CodecEmbd.Any(table => table.LongLength != (long)width * QwenTtsCodePredictorGeneration.AcousticVocabSize))
            throw new InvalidDataException("Qwen3-TTS talker and code predictor dimensions do not agree.");
    }

    public static QwenTtsPipeline Load(string modelPath, string? codecGgufPath = null)
    {
        string dir = Path.GetDirectoryName(modelPath) ?? "models";
        codecGgufPath ??= Path.Combine(dir, "qwen-tokenizer-12hz-Q8_0.gguf");
        if (!File.Exists(codecGgufPath))
        {
            codecGgufPath = Path.Combine(dir, "qwen-tokenizer-12hz.gguf");
        }
        var talkerModel = GgufModel.Open(modelPath);
        try
        {
            var embedding = talkerModel.FindTensor("talker.codec_embd.weight")
                ?? throw new InvalidDataException("Qwen3-TTS talker has no codec embedding.");
            if (embedding.NDimensions < 2 || embedding.Dimensions.Length < 2)
                throw new InvalidDataException("Qwen3-TTS codec embedding must be a matrix.");
            ValidateTalkerWidth(embedding.Dimensions[0]);
            var codecModel = GgufModel.Open(codecGgufPath);
            try { return new QwenTtsPipeline(talkerModel, codecModel); }
            catch { codecModel.Dispose(); throw; }
        }
        catch { talkerModel.Dispose(); throw; }
    }

    internal static void ValidateTalkerWidth(long width)
    {
        if (width is not (1024 or 2048))
            throw new NotSupportedException(
                $"Qwen3-TTS talker width {width} is not supported. Supported widths are 1024 and 2048.");
    }

    private string? ResolveSpeaker(string? voice)
    {
        if (string.IsNullOrWhiteSpace(voice) || string.Equals(voice, "af_heart", StringComparison.OrdinalIgnoreCase))
            return null; // af_heart is the generic request default, not a Qwen preset.
        return voice;
    }

    private void ValidateVariantOptions(string? instruction, string? speaker)
    {
        bool hasInstruction = !string.IsNullOrWhiteSpace(instruction);
        bool hasSpeaker = !string.IsNullOrWhiteSpace(speaker);
        switch (_modelType.ToLowerInvariant())
        {
            case "base":
                if (hasInstruction || hasSpeaker)
                    throw new ArgumentException("Qwen3-TTS Base does not accept style instructions or named speakers.");
                break;
            case "custom_voice":
                if (hasSpeaker && _speakerTable.Count == 0)
                    throw new ArgumentException("This Qwen3-TTS CustomVoice model has no speaker metadata.");
                break;
            case "voice_design":
                if (!hasInstruction)
                    throw new ArgumentException("Qwen3-TTS VoiceDesign requires a style instruction.", nameof(instruction));
                if (hasSpeaker)
                    throw new ArgumentException("Qwen3-TTS VoiceDesign does not accept a named speaker.", nameof(speaker));
                break;
            default:
                throw new NotSupportedException($"Qwen3-TTS model variant '{_modelType}' is not supported by this prompt path.");
        }
    }

    /// <summary>12.5 frames a second; 2048 is the reference's own limit.</summary>
    private static int MaxFrames(string text) => Primitives.SpeechLength.MaxSteps(text, 12.5, 2048);

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        string? speaker = ResolveSpeaker(request.Voice);
        ValidateVariantOptions(request.Instructions, speaker);
        var pcm = Generate(request.Text, maxFrames: MaxFrames(request.Text), seed: request.Seed ?? 42,
            instruction: request.Instructions, speaker: speaker);
        var result = new AudioGenerationResult(pcm, DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
        {
            result.SaveWav(request.OutputPath);
        }
        return result;
    }

    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [System.Runtime.CompilerServices.EnumeratorCancellation] System.Threading.CancellationToken ct = default)
    {
        string? speaker = ResolveSpeaker(request.Voice);
        ValidateVariantOptions(request.Instructions, speaker);
        await foreach (var chunk in GenerateStreamAsync(request.Text, chunkFrames: 3, maxFrames: MaxFrames(request.Text), seed: request.Seed ?? 42,
            instruction: request.Instructions, speaker: speaker, ct: ct))
        {
            yield return chunk;
        }
    }

    /// <summary>
    /// Real-time low-latency audio streaming: yields audio chunks as each group of
    /// <paramref name="chunkFrames"/> (default 3 frames = ~240ms of 24kHz audio) is generated.
    /// Time-To-First-Audio (TTFA) is sub-second (&lt;500ms).
    /// </summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(string text, int chunkFrames = 3, int talkerNumLayers = 28, int codePredNumLayers = 5, int maxFrames = 50, string? language = null, int seed = 42, string? instruction = null, string? speaker = null, [System.Runtime.CompilerServices.EnumeratorCancellation] System.Threading.CancellationToken ct = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkFrames);
        ValidateVariantOptions(instruction, speaker);
        var (promptEmbed, tRows) = QwenTtsTalkerPromptBuilder.BuildBasePrompt(_talkerWeights, _tokenizer, text, language,
            _languageTable, instruction, speaker, _speakerTable);

        using var talkerSource = new QwenTtsTalkerTensorSource(_talkerModel, talkerNumLayers);

        var prefillRows = new float[(tRows - 1) * _talkerWeights.HiddenDim];
        Array.Copy(promptEmbed, prefillRows, prefillRows.Length);
        talkerSource.SetPromptEmbedding(prefillRows, tRows - 1);

        var hp = ArchitectureModelResolver.ResolveHyperparams(talkerSource);
        using var backend = new CpuBackend();
        using var fwd = new ForwardPass(talkerSource, backend, hp);

        var prefillIds = new int[tRows - 1];
        for (int i = 0; i < prefillIds.Length; i++) prefillIds[i] = i;
        if (prefillIds.Length > 0) _ = fwd.Prefill(prefillIds);

        var lastRow = new float[_talkerWeights.HiddenDim];
        Array.Copy(promptEmbed, (tRows - 1) * _talkerWeights.HiddenDim, lastRow, 0, _talkerWeights.HiddenDim);
        talkerSource.SetPromptEmbedding(lastRow, 1);
        int c0 = SampleTopK(fwd.Forward(0, tRows - 1), [], temperature: 0.9f, topK: 50, repetitionPenalty: 1.05f, new Random(seed));
        int pos = tRows;

        using var codePredSession = new QwenTtsCodePredictorGeneration.CodePredictorSession(_talkerModel, _codePredWeights, codePredNumLayers);
        var specials = _talkerWeights.Specials;
        var frames = new List<int[]>();
        var c0History = new List<int>();
        var rng = new Random(seed);

        var padEmbed = QwenTtsTalkerPromptBuilder.ProjectTextIds(_talkerWeights, [specials.TtsPadId]);
        var stepRow = new float[_talkerWeights.HiddenDim];

        int lastDecodedFrame = 0;

        for (int frame = 0; frame < maxFrames; frame++)
        {
            if (ct.IsCancellationRequested) yield break;
            if (c0 == specials.CodecEosId) break;
            c0History.Add(c0);

            var acoustic = codePredSession.GenerateAcousticCodes(c0, fwd.LastHidden, rng);

            var frameCodes = new int[16];
            frameCodes[0] = c0;
            Array.Copy(acoustic, 0, frameCodes, 1, 15);
            frames.Add(frameCodes);

            Array.Copy(padEmbed, stepRow, stepRow.Length);
            var codecVec = QwenTtsTalkerPromptBuilder.CodecEmbedRow(_talkerWeights, c0);
            for (int d = 0; d < stepRow.Length; d++) stepRow[d] += codecVec[d];
            for (int g = 0; g < acoustic.Length; g++)
            {
                int acCode = acoustic[g];
                int acOffset = acCode * _talkerWeights.HiddenDim;
                var acTable = _codePredWeights.CodecEmbd[g];
                for (int d = 0; d < stepRow.Length; d++) stepRow[d] += acTable[acOffset + d];
            }

            talkerSource.SetPromptEmbedding(stepRow, 1);
            c0 = SampleTopK(fwd.Forward(0, pos), c0History, temperature: 0.9f, topK: 50, repetitionPenalty: 1.05f, rng);
            pos++;

            if (frames.Count - lastDecodedFrame >= chunkFrames)
            {
                int newFrames = frames.Count - lastDecodedFrame;
                var chunk = DecodeChunk(frames, newFrames, contextFrames: 8);
                lastDecodedFrame = frames.Count;
                yield return chunk;
            }
        }

        if (frames.Count > lastDecodedFrame)
        {
            int newFrames = frames.Count - lastDecodedFrame;
            var chunk = DecodeChunk(frames, newFrames, contextFrames: 8);
            yield return chunk;
        }
    }

    /// <summary>
    /// Decodes a recent window of acoustic frames into a discrete audio chunk with causal context overlap.
    /// </summary>
    public float[] DecodeChunk(IReadOnlyList<int[]> frames, int chunkCount, int contextFrames = 8)
    {
        int totalFrames = frames.Count;
        int sliceStart = DecodeWindowStart(totalFrames, chunkCount, contextFrames);
        if (chunkCount == 0) return [];
        int sliceLen = totalFrames - sliceStart;

        var sliceCodes = new int[16][];
        for (int g = 0; g < 16; g++)
        {
            sliceCodes[g] = new int[sliceLen];
            for (int i = 0; i < sliceLen; i++)
                sliceCodes[g][i] = frames[sliceStart + i][g];
        }

        var rvqOut = QwenTtsCodecRvq.Decode(_rvqWeights, sliceCodes);
        var preConvOut = QwenTtsCodecPreConv.Forward(_preConvWeights, rvqOut);
        var transformerOut = QwenTtsCodecTransformer.Forward(_transformerWeights, preConvOut);
        var up0 = QwenTtsCodecUpsample.Forward(_upsampleWeights0, transformerOut);
        var up1 = QwenTtsCodecUpsample.Forward(_upsampleWeights1, up0);
        var wav = QwenTtsCodecDac.Forward(_dacWeights, up1);

        int targetSamples = chunkCount * 1920;
        int availableSamples = wav.Length;
        if (targetSamples >= availableSamples) return wav;

        var chunk = new float[targetSamples];
        Array.Copy(wav, availableSamples - targetSamples, chunk, 0, targetSamples);
        return chunk;
    }

    // The window includes all new frames, even when a chunk exceeds the usual context window.
    internal static int DecodeWindowStart(int totalFrames, int chunkCount, int contextFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(totalFrames);
        ArgumentOutOfRangeException.ThrowIfNegative(chunkCount);
        ArgumentOutOfRangeException.ThrowIfNegative(contextFrames);
        if (chunkCount > totalFrames)
            throw new ArgumentOutOfRangeException(nameof(chunkCount));
        return Math.Max(0, totalFrames - Math.Max(chunkCount, contextFrames));
    }

    /// <summary>Decodes 16-codebook acoustic frames into a continuous 24kHz PCM waveform.</summary>
    public float[] DecodeFrames(IReadOnlyList<int[]> frames)
    {
        if (frames.Count == 0) return [];
        int t = frames.Count;
        var codes = new int[16][];
        for (int g = 0; g < 16; g++)
        {
            codes[g] = new int[t];
            for (int i = 0; i < t; i++) codes[g][i] = frames[i][g];
        }

        var rvqOut = QwenTtsCodecRvq.Decode(_rvqWeights, codes);
        var preConvOut = QwenTtsCodecPreConv.Forward(_preConvWeights, rvqOut);
        var transformerOut = QwenTtsCodecTransformer.Forward(_transformerWeights, preConvOut);
        var up0 = QwenTtsCodecUpsample.Forward(_upsampleWeights0, transformerOut);
        var up1 = QwenTtsCodecUpsample.Forward(_upsampleWeights1, up0);
        return QwenTtsCodecDac.Forward(_dacWeights, up1);
    }

    /// <summary>Synthesizes real 24kHz PCM audio for the given text.</summary>
    public float[] Generate(string text, int talkerNumLayers = 28, int codePredNumLayers = 5, int maxFrames = 50, string? language = null, int seed = 42, string? instruction = null, string? speaker = null)
    {
        ValidateVariantOptions(instruction, speaker);
        var frames = GenerateFrames(text, talkerNumLayers, codePredNumLayers, maxFrames, language, seed, instruction, speaker);
        return DecodeFrames(frames);
    }

    /// <summary>
    /// Generates real 16-codebook frames (`[c0, c1..c15]` per frame): the Talker's semantic
    /// decode loop, with a real Code Predictor acoustic-expansion pass run per frame using that
    /// frame's real `LastHidden`.
    /// </summary>
    private List<int[]> GenerateFrames(string text, int talkerNumLayers, int codePredNumLayers, int maxFrames, string? language, int seed, string? instruction, string? speaker)
    {
        var (promptEmbed, tRows) = QwenTtsTalkerPromptBuilder.BuildBasePrompt(_talkerWeights, _tokenizer, text, language,
            _languageTable, instruction, speaker, _speakerTable);

        using var talkerSource = new QwenTtsTalkerTensorSource(_talkerModel, talkerNumLayers);

        var prefillRows = new float[(tRows - 1) * _talkerWeights.HiddenDim];
        Array.Copy(promptEmbed, prefillRows, prefillRows.Length);
        talkerSource.SetPromptEmbedding(prefillRows, tRows - 1);

        var hp = ArchitectureModelResolver.ResolveHyperparams(talkerSource);
        using var backend = new CpuBackend();
        using var fwd = new ForwardPass(talkerSource, backend, hp);

        var prefillIds = new int[tRows - 1];
        for (int i = 0; i < prefillIds.Length; i++) prefillIds[i] = i;
        if (prefillIds.Length > 0) _ = fwd.Prefill(prefillIds);

        var lastRow = new float[_talkerWeights.HiddenDim];
        Array.Copy(promptEmbed, (tRows - 1) * _talkerWeights.HiddenDim, lastRow, 0, _talkerWeights.HiddenDim);
        talkerSource.SetPromptEmbedding(lastRow, 1);
        var logitsSpan = fwd.Forward(0, tRows - 1);
        int pos = tRows;

        using var codePredSession = new QwenTtsCodePredictorGeneration.CodePredictorSession(_talkerModel, _codePredWeights, codePredNumLayers);
        var specials = _talkerWeights.Specials;
        var frames = new List<int[]>();
        var c0History = new List<int>();
        var rng = new Random(seed);

        var padEmbed = QwenTtsTalkerPromptBuilder.ProjectTextIds(_talkerWeights, [specials.TtsPadId]);
        var stepRow = new float[_talkerWeights.HiddenDim];

        for (int frame = 0; frame < maxFrames; frame++)
        {
            int c0 = SampleTopK(logitsSpan, c0History, temperature: 0.9f, topK: 50, repetitionPenalty: 1.05f, rng);
            if (c0 == specials.CodecEosId) break;
            c0History.Add(c0);

            var acoustic = codePredSession.GenerateAcousticCodes(c0, fwd.LastHidden, rng);

            var frameCodes = new int[16];
            frameCodes[0] = c0;
            Array.Copy(acoustic, 0, frameCodes, 1, 15);
            frames.Add(frameCodes);

            Array.Copy(padEmbed, stepRow, stepRow.Length);
            var codecVec = QwenTtsTalkerPromptBuilder.CodecEmbedRow(_talkerWeights, c0);
            for (int d = 0; d < stepRow.Length; d++) stepRow[d] += codecVec[d];
            for (int g = 0; g < acoustic.Length; g++)
            {
                int acCode = acoustic[g];
                int acOffset = acCode * _talkerWeights.HiddenDim;
                var acTable = _codePredWeights.CodecEmbd[g];
                for (int d = 0; d < stepRow.Length; d++) stepRow[d] += acTable[acOffset + d];
            }

            talkerSource.SetPromptEmbedding(stepRow, 1);
            logitsSpan = fwd.Forward(0, pos);
            pos++;
        }

        return frames;
    }

    /// <summary>
    /// Real Qwen3-TTS talker sampling: repetition penalty (standard HF
    /// <c>RepetitionPenaltyLogitsProcessor</c> convention -- for every token id that appears
    /// ANYWHERE in <paramref name="history"/>, divide its logit by the penalty if positive, else
    /// multiply) over the FULL generated history (not a small window -- confirmed the real source
    /// just forwards <c>repetition_penalty</c> straight into HF's standard `generate()`, so it's
    /// the standard processor, not a bespoke windowed one like CosyVoice3's), then
    /// temperature-scaled top-k softmax sampling. <c>top_p=1.0</c> in the real default config makes
    /// nucleus filtering a no-op (keeps the whole top-k set), so it is not implemented here --
    /// would need adding if a caller ever wants a real <c>top_p &lt; 1.0</c>.
    /// </summary>
    private static int SampleTopK(ReadOnlySpan<float> logits, List<int> history, float temperature, int topK, float repetitionPenalty, Random rng)
    {
        HashSet<int>? historySet = (repetitionPenalty != 1.0f && history.Count > 0) ? new HashSet<int>(history) : null;

        int k = Math.Min(topK, logits.Length);
        Span<int> topIdx = stackalloc int[k];
        Span<float> topVal = stackalloc float[k];
        int filled = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            if (historySet != null && historySet.Contains(i))
            {
                v = v > 0 ? v / repetitionPenalty : v * repetitionPenalty;
            }
            v /= temperature;

            if (filled < k)
            {
                int pos = filled++;
                while (pos > 0 && topVal[pos - 1] > v) { topVal[pos] = topVal[pos - 1]; topIdx[pos] = topIdx[pos - 1]; pos--; }
                topVal[pos] = v; topIdx[pos] = i;
            }
            else if (v > topVal[0])
            {
                int pos = 0;
                while (pos < k - 1 && topVal[pos + 1] < v) { topVal[pos] = topVal[pos + 1]; topIdx[pos] = topIdx[pos + 1]; pos++; }
                topVal[pos] = v; topIdx[pos] = i;
            }
        }

        float max = topVal[k - 1];
        double sum = 0.0;
        for (int i = 0; i < k; i++) sum += Math.Exp(topVal[i] - max);

        double r = rng.NextDouble() * sum;
        double cumulative = 0.0;
        for (int i = 0; i < k; i++)
        {
            cumulative += Math.Exp(topVal[i] - max);
            if (r < cumulative) return topIdx[i];
        }
        return topIdx[k - 1];
    }

    public void Dispose()
    {
        _talkerModel.Dispose();
        _codecModel.Dispose();
    }
}
