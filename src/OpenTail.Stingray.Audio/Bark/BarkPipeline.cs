using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// Bark text-to-speech (suno/bark-small, MIT) end to end: BERT WordPiece text, then the semantic, coarse and fine GPT
/// stages with the checkpoint's own sampling settings (generation_config.json), then the EnCodec 24 kHz decoder.
/// Each stage follows the Hugging Face BarkModel.generate code step by step; the golden tests check the stages against a
/// reference run on the reference's own tokens. Sampling uses a seeded <see cref="Random"/>, so a seed gives repeatable
/// audio here, but not the same tokens as torch's sampler.
/// </summary>
public sealed class BarkPipeline : ITextToSpeechPipeline
{
    // Constants from the checkpoint's generation_config.json.
    /// <summary>Most text tokens one call takes (the reference's max_input_semantic_length). Longer text is refused, not cut.</summary>
    public const int MaxTextTokens = 256;
    private const int DefaultSeed = 0;
    private const int TextEncodingOffset = 10048;
    private const int TextPadToken = 129595;
    private const int SemanticInferToken = 129599;
    private const int SemanticEosToken = 10000;         // also the semantic pad
    private const int SemanticVocab = 10000;
    private const int SemanticMaxNewTokens = 768;
    private const float SemanticTemperature = 0.7f;
    private const int SemanticTopK = 50;
    private const double SemanticRateHz = 49.9;
    private const double CoarseRateHz = 75;
    private const int CoarseCodebooks = 2;             // n_coarse_codebooks
    private const int CoarseSemanticPad = 12048;
    private const int CoarseInferToken = 12050;
    private const int CoarseInputLength = 256;         // max_coarse_input_length
    private const int CoarseHistory = 630;             // max_coarse_history
    private const int CoarseWindow = 60;               // sliding_window_len
    private const float CoarseTemperature = 0.7f;
    private const int CoarseTopK = 50;
    private const float FineTemperature = 0.5f;

    private readonly BertWordPieceTokenizer _tokenizer;
    private readonly BarkCausalGpt _semantic;
    private readonly BarkCausalGpt _coarse;
    private readonly BarkFineModel _fine;
    private readonly EncodecDecoderWeights _codec;

    /// <summary>The codec weights, exposed to the benchmark (BarkPerfBenchmarkTests) for per-stage timing.</summary>
    internal EncodecDecoderWeights CodecWeights => _codec;

    private BarkPipeline(BertWordPieceTokenizer tokenizer, BarkCausalGpt semantic, BarkCausalGpt coarse, BarkFineModel fine, EncodecDecoderWeights codec)
    {
        _tokenizer = tokenizer;
        _semantic = semantic;
        _coarse = coarse;
        _fine = fine;
        _codec = codec;
    }

    /// <summary>Loads the checkpoint (pytorch_model.bin) and vocab.txt from a suno/bark-small directory.</summary>
    public static BarkPipeline Load(string dir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(dir);
        var tensors = TorchCheckpointReader.Read(Path.Combine(dir, "pytorch_model.bin"));
        float[] Read(string name) => tensors[name].Data;
        bool Has(string name) => tensors.ContainsKey(name);
        return new BarkPipeline(
            BertWordPieceTokenizer.LoadVocabFile(Path.Combine(dir, "vocab.txt"), doLowerCase: false, tokenizeChineseChars: true),
            BarkCausalGpt.Load(Read, Has, "semantic.", BarkArchitecture.SemanticInputVocab, BarkArchitecture.SemanticOutputVocab),
            BarkCausalGpt.Load(Read, Has, "coarse_acoustics.", BarkArchitecture.CoarseInputVocab, BarkArchitecture.CoarseOutputVocab),
            BarkFineModel.Load(Read, Has),
            BarkCodec.Load(tensors));
    }

    /// <summary>Speech for <paramref name="text"/> as mono float PCM at 24 kHz. The same seed gives the same audio.</summary>
    public float[] Synthesize(string text, int seed)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var rng = new Random(seed);
        int[] semantic = GenerateSemantic(text, rng);
        int[] coarse = GenerateCoarse(semantic, rng);
        int[][] fine = GenerateFine(coarse, rng);
        return BarkCodec.Decode(_codec, fine);
    }

    /// <summary>The speech engine entry point. Seed null uses the default seed (0), so output is repeatable by default.</summary>
    public string Architecture => "Bark";
    public int DefaultSampleRate => BarkCodec.SampleRate;

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text))
            return new AudioGenerationResult([], BarkCodec.SampleRate);
        var result = new AudioGenerationResult(Synthesize(request.Text, request.Seed ?? DefaultSeed), BarkCodec.SampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
            result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) =>
        TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    /// <summary>Nothing unmanaged is held: the checkpoint arrays are managed memory.</summary>
    public void Dispose()
    {
    }

    /// <summary>Text to semantic tokens: the prompt is text and history embeddings summed per position, then the infer token.</summary>
    internal int[] GenerateSemantic(string text, Random rng)
    {
        List<int> ids = _tokenizer.EncodeIds(text);
        if (ids.Count > MaxTextTokens)
            throw new ArgumentException($"Bark takes at most {MaxTextTokens} text tokens per call; this text has {ids.Count}. Split it into sentences.", nameof(text));
        var positions = new int[MaxTextTokens];
        for (int i = 0; i < MaxTextTokens; i++)
            positions[i] = i < ids.Count ? ids[i] + TextEncodingOffset : TextPadToken;

        // Prompt: per position the text embedding plus the history embedding (the no-speaker pad block), then the infer token.
        // One batched prefill, not a step per position.
        const int D = BarkArchitecture.Hidden;
        var st = _semantic.NewState();
        float[] textEmb = _semantic.TokenEmbeddings(positions);
        float[] history = _semantic.TokenEmbeddings([SemanticEosToken]);
        var prompt = new float[(MaxTextTokens + 1) * D];
        for (int i = 0; i < MaxTextTokens; i++)
            for (int j = 0; j < D; j++) prompt[i * D + j] = textEmb[i * D + j] + history[j];
        _semantic.TokenEmbeddings([SemanticInferToken]).CopyTo(prompt, MaxTextTokens * D);
        float[] logits = _semantic.Prefill(prompt, st);
        var output = new List<int>();
        for (int i = 0; i < SemanticMaxNewTokens && st.Position < BarkArchitecture.BlockSize; i++)
        {
            // The semantic vocabulary is 0..9999 plus the EOS/pad id 10000; the ids above it are suppressed.
            int token = SampleFrom(logits, 0, SemanticVocab + 1, SemanticTemperature, SemanticTopK, rng);
            output.Add(token);
            if (token == SemanticEosToken) break;
            logits = _semantic.Step(token, st);
        }
        return output.ToArray();
    }

    /// <summary>Semantic to coarse tokens: sliding windows of 60 with up to 630 earlier coarse tokens as history.</summary>
    internal int[] GenerateCoarse(int[] semantic, Random rng)
    {
        double ratio = CoarseRateHz / SemanticRateHz * CoarseCodebooks;   // coarse tokens per semantic token
        int maxSemanticHistory = (int)Math.Floor(CoarseHistory / ratio);
        var semanticMasked = semantic.Select(t => t == SemanticEosToken ? CoarseSemanticPad : t).ToArray();
        int nonPad = semanticMasked.Count(t => t != CoarseSemanticPad);
        int outLen = (int)Math.Round(Math.Floor(nonPad * ratio / CoarseCodebooks) * CoarseCodebooks, MidpointRounding.ToEven);

        var coarse = new List<int>(outLen);
        int total = 0;
        while (total < outLen)
        {
            int semanticIdx = (int)Math.Round(total / ratio, MidpointRounding.ToEven);
            var prompt = new List<int>(CoarseInputLength + 1 + CoarseHistory);
            for (int i = Math.Max(0, semanticIdx - maxSemanticHistory); i < semanticMasked.Length && prompt.Count < CoarseInputLength; i++)
                prompt.Add(semanticMasked[i]);
            while (prompt.Count < CoarseInputLength) prompt.Add(CoarseSemanticPad);
            prompt.Add(CoarseInferToken);
            for (int i = Math.Max(0, coarse.Count - CoarseHistory); i < coarse.Count; i++) prompt.Add(coarse[i]);

            var st = _coarse.NewState();
            float[] logits = _coarse.Prefill(_coarse.TokenEmbeddings(prompt.ToArray()), st);

            int n = Math.Min(CoarseWindow, outLen - total);
            for (int j = 0; j < n; j++)
            {
                // Alternating codebooks: even steps draw codebook 0 (ids 10000..11023), odd steps codebook 1 (11024..12095).
                bool first = j % 2 == 0;
                int lo = first ? SemanticVocab : SemanticVocab + BarkCodec.CodebookSize;
                int hi = first ? SemanticVocab + BarkCodec.CodebookSize : BarkArchitecture.CoarseOutputVocab;
                int token = SampleFrom(logits, lo, hi, CoarseTemperature, CoarseTopK, rng);
                coarse.Add(token);
                total++;
                if (j + 1 < n) logits = _coarse.Step(token, st);
            }
        }
        return coarse.ToArray();
    }

    /// <summary>Coarse to fine codes: one 1024-frame window, codebooks 2..7 sampled in order, each conditioned on the others.</summary>
    internal int[][] GenerateFine(int[] coarse, Random rng)
    {
        int frames = coarse.Length / CoarseCodebooks;
        const int window = BarkArchitecture.BlockSize;
        const int pad = BarkCodec.CodebookSize;
        var buffer = new int[window][];   // [frame][8]
        for (int f = 0; f < window; f++)
        {
            buffer[f] = new int[BarkCodec.Codebooks];
            for (int c = 0; c < BarkCodec.Codebooks; c++)
                buffer[f][c] = c < CoarseCodebooks && f < frames ? (coarse[f * CoarseCodebooks + c] - SemanticVocab) % BarkCodec.CodebookSize : pad;
        }

        // The reference samples every frame of the window, including the pad frames past the clip, and those samples
        // feed the non-causal attention of the later codebooks. The same is done here.
        for (int k = CoarseCodebooks; k < BarkCodec.Codebooks; k++)
        {
            float[][] logits = _fine.Logits(buffer, k);
            for (int f = 0; f < window; f++)
                buffer[f][k] = SampleFrom(logits[f], 0, BarkCodec.CodebookSize, FineTemperature, topK: 0, rng: rng);
        }

        var codes = new int[BarkCodec.Codebooks][];
        for (int c = 0; c < codes.Length; c++)
        {
            codes[c] = new int[frames];
            for (int f = 0; f < frames; f++) codes[c][f] = buffer[f][c];
        }
        return codes;
    }

    /// <summary>Samples an index in [lo, hi) with temperature and optional top-k, as torch's multinomial over the kept logits.</summary>
    private static int SampleFrom(float[] logits, int lo, int hi, float temperature, int topK, Random rng)
    {
        var candidates = new int[hi - lo];
        for (int i = 0; i < candidates.Length; i++) candidates[i] = lo + i;
        if (topK > 0 && topK < candidates.Length)
        {
            Array.Sort(candidates, (a, b) => logits[b].CompareTo(logits[a]));
            Array.Resize(ref candidates, topK);
        }

        double max = double.NegativeInfinity;
        foreach (int c in candidates) max = Math.Max(max, logits[c] / temperature);
        var weights = new double[candidates.Length];
        double total = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            weights[i] = Math.Exp(logits[candidates[i]] / temperature - max);
            total += weights[i];
        }
        double r = rng.NextDouble() * total;
        double acc = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            acc += weights[i];
            if (r < acc) return candidates[i];
        }
        return candidates[^1];
    }

}
