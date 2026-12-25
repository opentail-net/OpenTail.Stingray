using OpenTail.Stingray.Audio.Vad;

namespace OpenTail.Stingray.Audio.Whisper;

/// <summary>
/// Native end-to-end Speech-to-Text (ASR) and Speech Translation pipeline for OpenAI Whisper (Tiny, Base, Small, Medium, Large-v1/v2/v3, Large-v3-Turbo).
/// Supports Silero VAD silence pruning, timestamp decoding, and chunked execution.
/// </summary>
public sealed class WhisperPipeline : ISpeechToTextPipeline
{
    public const int ChunkSamples = 16000 * 30; // 30 seconds = 480,000 samples

    public string Architecture => _config.IsV3
        ? _config.TextLayer switch
        {
            4 => "OpenAI-Whisper-Large-V3-Turbo",
            2 => "Distil-Whisper-Large-V3",
            _ => "OpenAI-Whisper-Large-V3"
        }
        : "OpenAI-Whisper";
    public int SampleRate => 16000;

    private readonly WhisperConfig _config;
    private readonly WhisperMelExtractor _melExtractor;
    private readonly WhisperTokenizer _tokenizer;
    private readonly WhisperEncoder _encoder;
    private readonly WhisperDecoder _decoder;
    private SileroVad? _vad;

    public WhisperConfig Config => _config;

    public WhisperPipeline(
        WhisperConfig? config = null,
        WhisperMelExtractor? melExtractor = null,
        WhisperTokenizer? tokenizer = null,
        WhisperEncoder? encoder = null,
        WhisperDecoder? decoder = null,
        SileroVad? vad = null)
    {
        _config = config ?? WhisperConfig.Tiny;
        _melExtractor = melExtractor ?? new WhisperMelExtractor(_config.NumMels);
        _tokenizer = tokenizer ?? (_config.IsV3 ? WhisperTokenizer.CreateV3() : new WhisperTokenizer());
        _encoder = encoder ?? new WhisperEncoder(_config);
        _decoder = decoder ?? new WhisperDecoder(_config);
        _vad = vad; // resolved lazily on first VAD use (real weights required)
    }

    /// <summary>
    /// Loads a real Whisper model from a whisper.cpp GGML binary file (.bin) with full weights, config, and vocabulary.
    /// </summary>
    public static WhisperPipeline Load(string ggmlModelPath, SileroVad? vad = null)
    {
        if (string.IsNullOrWhiteSpace(ggmlModelPath) || !File.Exists(ggmlModelPath))
            throw new FileNotFoundException($"Whisper GGML model not found: {ggmlModelPath}");

        var ggml = WhisperGgmlModel.Load(ggmlModelPath);
        return FromModel(ggml, vad);
    }

    /// <summary>
    /// Loads a real Whisper model from a real GGUF file (produced by
    /// <c>scratch-llamacpp-ref/whisper_ggml_to_gguf.py</c>, a lossless repackaging of the same
    /// whisper.cpp ggml weights into a genuine GGUF container -- see
    /// <see cref="WhisperGgmlModel.LoadFromGguf"/> for why this project self-converts rather than
    /// consuming a third-party "whisper gguf" release).
    /// </summary>
    public static WhisperPipeline LoadFromGguf(string ggufModelPath, SileroVad? vad = null)
    {
        if (string.IsNullOrWhiteSpace(ggufModelPath) || !File.Exists(ggufModelPath))
            throw new FileNotFoundException($"Whisper GGUF model not found: {ggufModelPath}");

        var ggml = WhisperGgmlModel.LoadFromGguf(ggufModelPath);
        return FromModel(ggml, vad);
    }

    /// <summary>
    /// Loads a real Whisper model from the canonical Hugging Face `openai/whisper-*`
    /// Safetensors distribution (`config.json`/`model.safetensors`/`vocab.json` in
    /// <paramref name="checkpointDir"/>) -- the actual format `transformers`' `
    /// WhisperForConditionalGeneration.from_pretrained()` loads, confirmed against real HF repo
    /// file listings before implementing (see <see cref="WhisperGgmlModel.LoadFromSafetensors"/>).
    /// </summary>
    public static WhisperPipeline LoadFromSafetensors(string checkpointDir, SileroVad? vad = null)
    {
        if (string.IsNullOrWhiteSpace(checkpointDir) || !Directory.Exists(checkpointDir))
            throw new DirectoryNotFoundException($"Whisper Safetensors checkpoint directory not found: {checkpointDir}");

        var ggml = WhisperGgmlModel.LoadFromSafetensors(checkpointDir);
        return FromModel(ggml, vad);
    }

    /// <summary>A pipeline over already-parsed whisper.cpp weights. The weights are only read, so one <see cref="WhisperGgmlModel"/> can back many pipelines;
    /// each pipeline has its own encoder work buffers and must not be shared between concurrent requests.</summary>
    public static WhisperPipeline FromGgmlModel(WhisperGgmlModel ggml, SileroVad? vad = null) => FromModel(ggml, vad);

    private static WhisperPipeline FromModel(WhisperGgmlModel ggml, SileroVad? vad)
    {
        var config = ggml.ToConfig();
        var melExtractor = new WhisperMelExtractor(config.NumMels);
        var tokenizer = WhisperTokenizer.FromGgml(ggml);
        var encoderWeights = new WhisperEncoderWeights(ggml);
        var decoderWeights = new WhisperDecoderWeights(ggml);
        var encoder = new WhisperEncoder(config, encoderWeights);
        var decoder = new WhisperDecoder(config, decoderWeights);

        return new WhisperPipeline(config, melExtractor, tokenizer, encoder, decoder, vad);
    }

    /// <summary>
    /// Creates a pre-configured Whisper Large-v3 pipeline (128 mels, 1280 dim, 32 enc layers, 32 dec layers, 100 languages).
    /// </summary>
    public static WhisperPipeline CreateLargeV3(
        WhisperMelExtractor? melExtractor = null,
        WhisperTokenizer? tokenizer = null,
        SileroVad? vad = null)
    {
        var config = WhisperConfig.LargeV3;
        return new WhisperPipeline(
            config: config,
            melExtractor: melExtractor,
            tokenizer: tokenizer ?? WhisperTokenizer.CreateV3(),
            vad: vad);
    }

    /// <summary>
    /// Creates a pre-configured Whisper Large-v3-Turbo pipeline (128 mels, 1280 dim, 32 enc layers, 4 dec layers, 100 languages).
    /// </summary>
    public static WhisperPipeline CreateLargeV3Turbo(
        WhisperMelExtractor? melExtractor = null,
        WhisperTokenizer? tokenizer = null,
        SileroVad? vad = null)
    {
        var config = WhisperConfig.LargeV3Turbo;
        return new WhisperPipeline(
            config: config,
            melExtractor: melExtractor,
            tokenizer: tokenizer ?? WhisperTokenizer.CreateV3(),
            vad: vad);
    }

    /// <summary>
    /// Creates a pre-configured Distil-Whisper Large-v3 pipeline (128 mels, 1280 dim, 32 enc layers, 2 dec layers, 100 languages).
    /// </summary>
    public static WhisperPipeline CreateDistilLargeV3(
        WhisperMelExtractor? melExtractor = null,
        WhisperTokenizer? tokenizer = null,
        SileroVad? vad = null)
    {
        var config = WhisperConfig.DistilLargeV3;
        return new WhisperPipeline(
            config: config,
            melExtractor: melExtractor,
            tokenizer: tokenizer ?? WhisperTokenizer.CreateV3(),
            vad: vad);
    }

    /// <summary>
    /// Transcribes or translates audio samples into text with timestamps and segment breakdown.
    /// </summary>
    public SpeechToTextResult Transcribe(SpeechToTextRequest request)
    {
        if (request.AudioSamples == null || request.AudioSamples.Length == 0)
        {
            return new SpeechToTextResult(string.Empty, request.Language ?? "en", TimeSpan.Zero, []);
        }

        var samples = request.AudioSamples;
        if (request.SampleRate != SampleRate && request.SampleRate > 0)
        {
            samples = AudioResampler.Resample(samples, request.SampleRate, SampleRate);
        }
        int totalSamples = samples.Length;
        var allSegments = new List<SpeechSegment>();
        var fullTextBuilder = new StringBuilder();

        // If VAD is enabled, detect speech boundaries first
        if (request.UseVad)
        {
            _vad ??= SileroVad.TryLoadDefault() ?? throw new InvalidOperationException(
                "UseVad requires Silero VAD weights: put silero_vad.onnx under models/ or set STINGRAY_SILERO_VAD_PATH.");
            var speechSegments = _vad.DetectSegments(samples);
            if (speechSegments.Count == 0)
            {
                return new SpeechToTextResult(string.Empty, request.Language ?? "en", TimeSpan.FromSeconds((double)totalSamples / SampleRate), []);
            }

            foreach (var chunk in speechSegments)
            {
                int startIdx = chunk.StartSample;
                int endIdx = Math.Min(totalSamples, chunk.EndSample);
                if (endIdx <= startIdx) continue;

                ProcessSpan(samples.AsSpan(startIdx, endIdx - startIdx), TimeSpan.FromSeconds(chunk.StartSeconds), request, allSegments, fullTextBuilder);
            }
        }
        else
        {
            ProcessSpan(samples, TimeSpan.Zero, request, allSegments, fullTextBuilder);
        }

        return new SpeechToTextResult(
            text: fullTextBuilder.ToString().Trim(),
            language: request.Language ?? "en",
            duration: TimeSpan.FromSeconds((double)totalSamples / SampleRate),
            segments: allSegments);
    }

    private const int TimestampSamples = 320;             // one step of a timestamp token: 0.02 s
    private const int ShortestSamples = 1600;             // 0.1 s: what is left at the end and not worth a window
    private const float TemperatureStep = 0.2f;
    private const float LowestAverageLogProb = -1f;       // below it a window is tried again
    private const float LowestEntropy = 2.4f;             // of the last 32 tokens; below it they repeat themselves
    private const float NoSpeechAbove = 0.6f;

    /// <summary>What one try at a window gave. <paramref name="Consumed"/>: how many samples of the window are done.</summary>
    private readonly record struct WindowTry(List<int> Tokens, float AverageLogProb, bool Repeats, int Consumed);

    /// <summary>
    /// Windows of 30 seconds. With timestamps, the next window starts where the last whole sentence of this one ended, so that no sentence is cut at an edge;
    /// without them there is nothing to go by and it starts 30 seconds later. As whisper.cpp's <c>whisper_full</c>.
    /// </summary>
    private void ProcessSpan(ReadOnlySpan<float> samples, TimeSpan start, SpeechToTextRequest request, List<SpeechSegment> allSegments, StringBuilder fullTextBuilder)
    {
        for (int offset = 0; offset == 0 || samples.Length - offset > ShortestSamples;)
        {
            var window = samples.Slice(offset, Math.Min(ChunkSamples, samples.Length - offset));
            offset += ProcessWindow(window, start + TimeSpan.FromSeconds((double)offset / SampleRate), request, allSegments, fullTextBuilder);
        }
    }

    /// <summary>Writes down one window and returns how many of its samples are done.</summary>
    private int ProcessWindow(ReadOnlySpan<float> window, TimeSpan start, SpeechToTextRequest request, List<SpeechSegment> allSegments, StringBuilder fullTextBuilder)
    {
        float[] mel = _melExtractor.ExtractMel(window, padTo30Seconds: true);
        float[] audioFeatures = _encoder.Forward(mel, mel.Length / _config.NumMels);
        int audioFrames = audioFeatures.Length / _config.AudioState;

        int[] prompt = _tokenizer.BuildInitialPrompt(request.Language, request.Task, request.EnableTimestamps);
        var cache = new WhisperKvCache(_config.TextLayer, _config.TextCtx, _config.TextState);
        _decoder.PrimeCrossAttention(cache, audioFeatures, audioFrames);
        for (int i = 0; i < prompt.Length - 1; i++)
            _decoder.ForwardStep(prompt[i], i, cache, audioFeatures, audioFrames);
        float[] first = _decoder.ForwardStep(prompt[^1], prompt.Length - 1, cache, audioFeatures, audioFrames);
        float noSpeech = _tokenizer.NoSpeechToken < first.Length ? MathF.Exp(LogProb(first, _tokenizer.NoSpeechToken)) : 0f;

        // A window whose words are unlikely, or repeat themselves, is tried again at a higher temperature; the sound is not read again.
        WindowTry? best = null;
        var random = new Random(0);   // the same recording gives the same text
        for (float temperature = request.Temperature; ; temperature += TemperatureStep)
        {
            var attempt = DecodeWindow((float[])first.Clone(), prompt.Length, window.Length, temperature, random, request.EnableTimestamps, cache, audioFeatures, audioFrames);
            if (best is not { } b || (b.Repeats, -b.AverageLogProb).CompareTo((attempt.Repeats, -attempt.AverageLogProb)) > 0) best = attempt;
            bool good = !attempt.Repeats && (attempt.AverageLogProb >= LowestAverageLogProb || noSpeech >= NoSpeechAbove);
            if (good || temperature + TemperatureStep > 1f + 1e-4f) break;
        }

        var (tokens, averageLogProb, _, consumed) = best.Value;
        if (noSpeech > NoSpeechAbove && averageLogProb < LowestAverageLogProb) return consumed;   // nobody speaks

        var (text, segments) = _tokenizer.DecodeWithTimestamps(tokens.ToArray(), start);
        if (!string.IsNullOrWhiteSpace(text))
        {
            if (fullTextBuilder.Length > 0) fullTextBuilder.Append(' ');
            fullTextBuilder.Append(text);
        }
        foreach (var seg in segments) allSegments.Add(seg with { Id = allSegments.Count });
        return consumed;
    }

    /// <summary>One try at a window, from the logits after the prompt. The cache is written from <paramref name="position"/> on, so a later try starts over by itself.</summary>
    private WindowTry DecodeWindow(
        float[] logits, int position, int windowSamples, float temperature, Random random, bool timestamps,
        WhisperKvCache cache, float[] audioFeatures, int audioFrames)
    {
        int maxTokens = Math.Min(_config.TextCtx / 2 - 4, _config.TextCtx - position);
        var tokens = new List<int>();
        var logProbs = new List<float>();
        int kept = 0;              // tokens up to the last timestamp: what follows it belongs to the next window
        int reached = 0;           // that timestamp, in steps of 0.02 s
        bool ended = false;

        while (true)
        {
            if (temperature > 0f)
                for (int i = 0; i < logits.Length; i++) logits[i] /= temperature;
            _tokenizer.ApplySamplingFilters(logits, tokens.Count == 0, tokens.Count > 0 ? tokens[^1] : null, tokens.Count > 1 ? tokens[^2] : null);
            _tokenizer.ApplyTimestampRules(logits, timestamps, tokens.Count == 0, reached);

            int token = SampleNextToken(logits, temperature, random);
            tokens.Add(token);
            logProbs.Add(LogProb(logits, token));

            if (timestamps && token > _tokenizer.TimestampBegin && _tokenizer.IsTimestampToken(token))
            {
                reached = token - _tokenizer.TimestampBegin;
                kept = tokens.Count;
            }
            ended = token == WhisperTokenizer.EndOfText || (kept > 0 && reached * TimestampSamples + ShortestSamples >= windowSamples);
            if (ended || tokens.Count == maxTokens) break;
            logits = _decoder.ForwardStep(token, position + tokens.Count - 1, cache, audioFeatures, audioFrames);
        }

        bool whole = !timestamps || kept == 0;
        bool stuck = !ended && (whole || reached * TimestampSamples < ChunkSamples / 2);
        if (whole) kept = tokens.Count;
        tokens.RemoveRange(kept, tokens.Count - kept);
        logProbs.RemoveRange(kept, logProbs.Count - kept);

        // One timestamp alone at the end, not the pair that opens the next sentence: nothing more is said in this window.
        bool closed = tokens.Count > 1 && !_tokenizer.IsTimestampToken(tokens[^2]);
        int consumed = whole || closed ? windowSamples : Math.Min(windowSamples, reached * TimestampSamples);
        return new WindowTry(tokens, logProbs.Average(), stuck || (tokens.Count > 32 && Entropy(tokens) < LowestEntropy), consumed);
    }

    /// <summary>Of the last 32 tokens: low when a few of them come again and again.</summary>
    internal static float Entropy(List<int> tokens)
    {
        int n = Math.Min(32, tokens.Count);
        float entropy = 0f;
        foreach (var same in tokens.TakeLast(n).CountBy(t => t))
        {
            float p = (float)same.Value / n;
            entropy -= p * MathF.Log(p);
        }
        return entropy;
    }

    internal static float LogProb(ReadOnlySpan<float> logits, int token)
    {
        float max = TensorPrimitives.Max(logits), sum = 0f;
        foreach (float l in logits) sum += MathF.Exp(l - max);
        return logits[token] - max - MathF.Log(sum);
    }

    private static int SampleNextToken(float[] logits, float temperature, Random random)
    {
        if (temperature <= 0.0f)
        {
            // Greedy argmax
            int bestIdx = 0;
            float maxVal = logits[0];
            for (int i = 1; i < logits.Length; i++)
            {
                if (logits[i] > maxVal)
                {
                    maxVal = logits[i];
                    bestIdx = i;
                }
            }
            return bestIdx;
        }

        // Scaled softmax sampling
        float maxL = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > maxL) maxL = logits[i];
        }

        float sumExp = 0f;
        var probs = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            float p = MathF.Exp(logits[i] - maxL);   // the caller has divided by the temperature
            probs[i] = p;
            sumExp += p;
        }

        float r = (float)random.NextDouble() * sumExp;
        float accum = 0f;
        for (int i = 0; i < probs.Length; i++)
        {
            accum += probs[i];
            if (accum >= r && probs[i] > 0f) return i;
        }

        return probs.Length - 1;
    }

    public async IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(
        IAsyncEnumerable<ReadOnlyMemory<float>> audioStream,
        SpeechToTextRequest baseRequest,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var buffer = new List<float>();
        TimeSpan timeOffset = TimeSpan.Zero;

        await foreach (var chunk in audioStream.WithCancellation(ct))
        {
            buffer.AddRange(chunk.ToArray());

            if (buffer.Count >= ChunkSamples)
            {
                var req = baseRequest with { AudioSamples = buffer.ToArray() };
                var result = Transcribe(req);

                foreach (var seg in result.Segments)
                {
                    yield return seg with { Start = seg.Start + timeOffset, End = seg.End + timeOffset };
                }

                timeOffset += TimeSpan.FromSeconds((double)ChunkSamples / SampleRate);
                buffer.RemoveRange(0, ChunkSamples);
            }
        }

        if (buffer.Count > 0)
        {
            var req = baseRequest with { AudioSamples = buffer.ToArray() };
            var result = Transcribe(req);

            foreach (var seg in result.Segments)
            {
                yield return seg with { Start = seg.Start + timeOffset, End = seg.End + timeOffset };
            }
        }
    }

    public void Dispose() { }
}
