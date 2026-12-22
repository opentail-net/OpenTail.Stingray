
namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>
/// Native NVIDIA NeMo Parakeet ASR (FastConformer CTC / TDT 16kHz speech recognition) pipeline.
/// </summary>
public sealed class ParakeetPipeline : ISpeechToTextPipeline
{
    public string Architecture => "NVIDIA-NeMo-Parakeet-ASR";
    public int SampleRate => 16000;

    private readonly ParakeetMelExtractor _melExtractor;
    private readonly ParakeetTokenizer _tokenizer;
    private readonly ParakeetCtcDecoder _decoder;
    private readonly ParakeetWeights? _weights;
    private readonly bool _ownsWeights = true;

    /// <summary>The language when the request names none: English, except for the multilingual v3, which finds it but does not report it.</summary>
    private string UnstatedLanguage => _weights is { Multilingual: true } ? "" : "en";

    public ParakeetPipeline(
        ParakeetMelExtractor? melExtractor = null,
        ParakeetTokenizer? tokenizer = null,
        ParakeetCtcDecoder? decoder = null,
        ParakeetWeights? weights = null)
    {
        _weights = weights;
        _melExtractor = melExtractor ?? new ParakeetMelExtractor();
        _tokenizer = tokenizer ?? new ParakeetTokenizer();
        _decoder = decoder ?? new ParakeetCtcDecoder(_tokenizer, weights);
    }

    /// <summary>
    /// Loads a real Parakeet ASR pipeline directly from a GGUF model file.
    /// </summary>
    public static ParakeetPipeline Load(string ggufPath)
    {
        if (string.IsNullOrWhiteSpace(ggufPath) || !File.Exists(ggufPath))
            throw new FileNotFoundException($"Parakeet GGUF model not found: {ggufPath}");

        return new ParakeetPipeline(new ParakeetWeights(ggufPath), ownsWeights: true);
    }

    /// <summary>A pipeline over weights that others use too; disposing it leaves them loaded. Nothing in them changes, so requests can run side by side.</summary>
    public static ParakeetPipeline FromSharedWeights(ParakeetWeights weights) => new(weights, ownsWeights: false);

    private ParakeetPipeline(ParakeetWeights weights, bool ownsWeights)
        : this(ParakeetMelExtractor.FromWeights(weights), ParakeetTokenizer.FromGguf(weights.Model), null, weights) => _ownsWeights = ownsWeights;

    /// <summary>
    /// Transcribes 16kHz audio samples into text with timestamps and speech segments.
    /// </summary>
    public SpeechToTextResult Transcribe(SpeechToTextRequest request)
    {
        if (request.AudioSamples == null || request.AudioSamples.Length == 0)
        {
            return new SpeechToTextResult(string.Empty, request.Language ?? UnstatedLanguage, TimeSpan.Zero, []);
        }

        // Resample to 16kHz if needed
        float[] pcm16k = request.AudioSamples;
        if (request.SampleRate != SampleRate)
        {
            pcm16k = ResampleTo16k(request.AudioSamples, request.SampleRate);
        }

        TimeSpan totalDuration = TimeSpan.FromSeconds((double)pcm16k.Length / SampleRate);

        // A recording up to one piece long is read whole. A longer one is cut at quiet places (see ParakeetSplitter).
        var pieces = ParakeetSplitter.Split(pcm16k);
        var texts = new List<string>();
        var segments = new List<SpeechSegment>();
        for (int i = 0; i < pieces.Count; i++)
        {
            request.Cancellation.ThrowIfCancellationRequested();
            var (start, length) = pieces[i];
            var (text, pieceSegments) = TranscribePiece(pcm16k.AsSpan(start, length));
            if (text.Length > 0) texts.Add(text);
            var offset = TimeSpan.FromSeconds((double)start / SampleRate);
            foreach (var segment in pieceSegments)
                segments.Add(segment with { Id = segments.Count, Start = segment.Start + offset, End = segment.End + offset });
            if (pieces.Count > 1) request.Progress?.Invoke(i + 1, pieces.Count);
        }

        return new SpeechToTextResult(
            text: string.Join(' ', texts),
            language: request.Language ?? UnstatedLanguage,
            duration: totalDuration,
            segments: segments);
    }

    private (string Text, IReadOnlyList<SpeechSegment> Segments) TranscribePiece(ReadOnlySpan<float> pcm16k)
    {
        // 1. Extract 80-channel Log-Mel Spectrogram
        float[] mel = _melExtractor.ExtractMel(pcm16k);
        int inMelFrames = mel.Length / _melExtractor.MelCount;

        if (inMelFrames == 0)
            return (string.Empty, []);

        if (_weights == null)
            throw new InvalidOperationException("ParakeetPipeline requires real GGUF weights (use ParakeetPipeline.Load) -- no procedural fallback exists for the FastConformer encoder.");

        // 2. FastConformer Acoustic Encoding (8x subsampling + conformer blocks + CTC head when present)
        var (hidden, ctcLogits, numConformerFrames) = ParakeetConformerEncoder.Forward(_weights, mel, inMelFrames);

        // 3. Greedy decoding: TDT transducer when the checkpoint has one (no CTC head), otherwise CTC collapse.
        var (fullText, _, segments) = ctcLogits is null
            ? new ParakeetTdtDecoder(_tokenizer, _weights).DecodeGreedy(hidden, numConformerFrames, TimeSpan.Zero)
            : _decoder.DecodeGreedy(
                ctcLogits: ctcLogits,
                numFrames: numConformerFrames,
                timeOffset: TimeSpan.Zero);

        return (fullText, segments);
    }

    /// <summary>
    /// Transcribes real-time streaming audio chunks asynchronously.
    /// </summary>
    public async IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(
        IAsyncEnumerable<ReadOnlyMemory<float>> audioStream,
        SpeechToTextRequest baseRequest,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var buffer = new List<float>();
        int chunkFrames = SampleRate * 2; // 2-second streaming chunks
        TimeSpan timeOffset = TimeSpan.Zero;

        await foreach (var chunk in audioStream.WithCancellation(ct))
        {
            buffer.AddRange(chunk.ToArray());
            if (buffer.Count >= chunkFrames)
            {
                var req = baseRequest with { AudioSamples = buffer.ToArray() };
                var res = Transcribe(req);
                foreach (var seg in res.Segments)
                {
                    yield return seg with { Start = seg.Start + timeOffset, End = seg.End + timeOffset };
                }
                timeOffset += TimeSpan.FromSeconds((double)chunkFrames / SampleRate);
                buffer.RemoveRange(0, chunkFrames);
            }
        }

        if (buffer.Count > 0)
        {
            var req = baseRequest with { AudioSamples = buffer.ToArray() };
            var res = Transcribe(req);
            foreach (var seg in res.Segments)
            {
                yield return seg with { Start = seg.Start + timeOffset, End = seg.End + timeOffset };
            }
        }
    }

    private static float[] ResampleTo16k(float[] input, int srcRate)
    {
        if (srcRate == 16000 || input.Length == 0) return input;
        return AudioResampler.Resample(input, srcRate, 16000);
    }

    public void Dispose()
    {
        if (_ownsWeights) _weights?.Dispose();
    }
}
