using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// Bark text-to-speech (suno/bark-small, MIT) end to end: BERT WordPiece text, then the semantic, coarse and fine GPT
/// stages with the checkpoint's own sampling settings (generation_config.json), then the EnCodec 24 kHz decoder.
/// Each stage follows the Hugging Face BarkModel.generate code step by step; the golden tests check the stages against a
/// reference run on the reference's own tokens. Sampling uses a seeded <see cref="Random"/>, so a seed gives repeatable
/// audio here, but not the same tokens as torch's sampler. A speaker preset (<see cref="BarkVoicePreset"/>) conditions every
/// stage on its history, as the reference's <c>history_prompt</c> does; without one the stages run unprompted.
/// </summary>
public sealed class BarkPipeline : ITextToSpeechPipeline
{
    // Constants from the checkpoint's generation_config.json.
    /// <summary>Most text tokens the model reads at once (the reference's max_input_semantic_length). Longer text is said in pieces.</summary>
    public const int MaxTextTokens = 256;
    private const int DefaultSeed = 0;
    /// <summary>
    /// Characters that are said in one go. The model has room for 15 seconds, and it does not say when a text is too long for that: 524 characters came out as 12.7 seconds with half of the
    /// words missing and a proper end (2026-12-26).
    /// </summary>
    private const int LongestWhole = 200;
    /// <summary>Characters to say at once when a text has to be cut, about 8 seconds of speech, and the length below which a piece is not cut again.</summary>
    private const int PieceLength = 110, ShortestPiece = 20;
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
    private const int MaxFineHistory = 512;            // max_fine_history_length

    // Coarse tokens per semantic token, and the semantic frames of history that fit the coarse window (as the reference computes them).
    private static readonly double SemanticToCoarseRatio = CoarseRateHz / SemanticRateHz * CoarseCodebooks;
    private static readonly int MaxSemanticHistory = (int)Math.Floor(CoarseHistory / SemanticToCoarseRatio);

    private readonly BertWordPieceTokenizer _tokenizer;
    private readonly BarkCausalGpt _semantic;
    private readonly BarkCausalGpt _coarse;
    private readonly BarkFineModel _fine;
    private readonly EncodecDecoderWeights _codec;
    private readonly F5TTS.VocosWeights? _vocos;
    private readonly string _speakers;

    /// <summary>The codec weights, exposed to the benchmark (BarkPerfBenchmarkTests) for per-stage timing.</summary>
    internal EncodecDecoderWeights CodecWeights => _codec;

    private BarkPipeline(BertWordPieceTokenizer tokenizer, BarkCausalGpt semantic, BarkCausalGpt coarse, BarkFineModel fine, EncodecDecoderWeights codec, F5TTS.VocosWeights? vocos, string speakers)
    {
        _vocos = vocos;
        _speakers = speakers;
        _tokenizer = tokenizer;
        _semantic = semantic;
        _coarse = coarse;
        _fine = fine;
        _codec = codec;
    }

    /// <summary>
    /// Where a second decoder for the same codes is looked for in the checkpoint's folder: <c>pytorch_model.bin</c> (40 MB, MIT) of huggingface.co/charactr/vocos-encodec-24khz. Bark's own
    /// decoder leaves a buzz in the voice, like a robot's; from the same codes this one gave 4.28 of 5 for naturalness against 3.80, and a steadier pitch in 4 clips of 4 (2026-12-27).
    /// </summary>
    internal const string VocosFile = "vocos-encodec-24khz/pytorch_model.bin";

    /// <summary>Loads the checkpoint (pytorch_model.bin) and vocab.txt from a suno/bark-small directory, and <see cref="VocosFile"/> if it is there.</summary>
    public static BarkPipeline Load(string dir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(dir);
        using var checkpoint = TorchCheckpointReader.Open(Path.Combine(dir, "pytorch_model.bin"));
        float[] Read(string name) => checkpoint.Tensor(name).Data;
        bool Has(string name) => checkpoint.Contains(name);
        return new BarkPipeline(
            BertWordPieceTokenizer.LoadVocabFile(Path.Combine(dir, "vocab.txt"), doLowerCase: false, tokenizeChineseChars: true),
            BarkCausalGpt.Load(Read, Has, "semantic.", BarkArchitecture.SemanticInputVocab, BarkArchitecture.SemanticOutputVocab),
            BarkCausalGpt.Load(Read, Has, "coarse_acoustics.", BarkArchitecture.CoarseInputVocab, BarkArchitecture.CoarseOutputVocab),
            BarkFineModel.Load(Read, Has),
            BarkCodec.Load(checkpoint.Names.Where(name => name.StartsWith("codec_model.", StringComparison.Ordinal)).ToDictionary(name => name, checkpoint.Tensor)),
            File.Exists(Path.Combine(dir, VocosFile)) ? F5TTS.VocosWeights.ForEncodecCodes(Path.Combine(dir, VocosFile)) : null,
            Environment.GetEnvironmentVariable(BarkVoicePreset.PresetsFolderVariable) is { Length: > 0 } folder ? folder : Path.Combine(dir, "speaker_embeddings"));
    }

    /// <summary>
    /// Speech for <paramref name="text"/> as mono float PCM at 24 kHz. The same seed gives the same audio. A <paramref name="voice"/>
    /// (a speaker preset) conditions every stage on its history; null is the unprompted voice. A text too long for the model, which speaks at most
    /// 15 seconds at a time, is said in pieces (<see cref="SayPieces"/>).
    /// </summary>
    public float[] Synthesize(string text, int seed, BarkVoicePreset? voice = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var rng = new Random(seed);
        if (text.Length <= LongestWhole && Fits(text))
        {
            int[] semantic = GenerateSemantic(text, rng, voice);
            if (IsWhole(semantic)) return Speak(semantic, rng, voice).Samples;
            rng = new Random(seed); // cut off: again, in pieces
        }
        var pieces = TtsStreamingHelper.SplitToFit(text, piece => piece.Length <= PieceLength && Fits(piece));
        return [.. SayPieces(pieces, voice, (piece, speaker) => GenerateSemantic(piece, rng, speaker), (semantic, speaker) => Speak(semantic, rng, speaker)).SelectMany(s => s)];
    }

    private bool Fits(string text) => _tokenizer.EncodeIds(text).Count <= MaxTextTokens;

    /// <summary>The model ends what it has finished saying with a token of its own. Without it, it ran out of room (768 tokens, about 15 seconds) and the rest of the text is missing.</summary>
    internal static bool IsWhole(int[] semantic) => semantic.Length > 0 && semantic[^1] == SemanticEosToken;

    private (float[] Samples, BarkVoicePreset? Speaker) Speak(int[] semantic, Random rng, BarkVoicePreset? voice)
    {
        int[] coarse = GenerateCoarse(semantic, rng, voice);
        int[][] fine = GenerateFine(coarse, rng, voice);
        return (SpeechLevel.Trim(Decode(fine), BarkCodec.SampleRate), BarkVoicePreset.FromSpeech(semantic, fine));
    }

    /// <summary>The sound of the eight rows of codes.</summary>
    internal float[] Decode(int[][] fine) => _vocos is null ? BarkCodec.Decode(_codec, fine) : F5TTS.VocosVocoder.DecodeCodes(_vocos, fine);

    /// <summary>
    /// Says a text piece by piece, with a quarter of a second of silence between them, as suno's notebook on long texts does. Without a preset the speaker of the first piece says the
    /// others too. A piece that turns out too long is said again in smaller ones.
    /// </summary>
    internal static IEnumerable<float[]> SayPieces(IEnumerable<string> pieces, BarkVoicePreset? voice,
        Func<string, BarkVoicePreset?, int[]> think, Func<int[], BarkVoicePreset?, (float[] Samples, BarkVoicePreset? Speaker)> speak)
    {
        bool first = true;
        foreach (string piece in pieces)
        {
            var parts = new Stack<string>([piece]);
            while (parts.TryPop(out string? part))
            {
                int[] semantic = think(part, voice);
                if (!IsWhole(semantic) && part.Length > ShortestPiece)
                {
                    foreach (string smaller in TtsStreamingHelper.SplitToFit(part, p => p.Length <= part.Length * 2 / 3).AsEnumerable().Reverse()) parts.Push(smaller);
                    continue;
                }
                var (samples, speaker) = speak(semantic, voice);
                if (samples.Length == 0) continue;
                yield return first ? samples : [.. new float[BarkCodec.SampleRate / 4], .. samples];
                first = false;
                voice ??= speaker;
            }
        }
    }

    /// <summary>The speech engine entry point. Seed null uses the default seed (0), so output is repeatable by default.</summary>
    public string Architecture => "Bark";
    public int DefaultSampleRate => BarkCodec.SampleRate;

    /// <summary>
    /// Generates speech. The request's <c>Voice</c> names a speaker preset (<see cref="BarkVoicePreset.Choose"/>) in the checkpoint's <c>speaker_embeddings</c> folder, or in the one that
    /// <c>STINGRAY_TTS_BARK_VOICES</c> names.
    /// </summary>
    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text))
            return new AudioGenerationResult([], BarkCodec.SampleRate);
        BarkVoicePreset? voice = BarkVoicePreset.Choose(request.Voice, _speakers);
        var result = new AudioGenerationResult(Synthesize(request.Text, request.Seed ?? DefaultSeed, voice), BarkCodec.SampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
            result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One sentence at a time, all by the same speaker.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(request.Text)) yield break;
        var rng = new Random(request.Seed ?? DefaultSeed);
        var pieces = TtsStreamingHelper.Sentences(request.Text).SelectMany(s => TtsStreamingHelper.SplitToFit(s, Fits));
        foreach (float[] samples in SayPieces(pieces, BarkVoicePreset.Choose(request.Voice, _speakers),
                     (piece, speaker) => { ct.ThrowIfCancellationRequested(); return GenerateSemantic(piece, rng, speaker); }, (semantic, speaker) => Speak(semantic, rng, speaker)))
        {
            yield return samples;
            await Task.Yield();
        }
    }

    /// <summary>Nothing unmanaged is held: the checkpoint arrays are managed memory.</summary>
    public void Dispose() => _vocos?.Dispose();

    /// <summary>
    /// Text to semantic tokens: the prompt is text and history embeddings summed per position, then the infer token.
    /// The history is the voice's last 256 semantic tokens, or the pad id everywhere without a voice (as BarkSemanticModel.generate).
    /// </summary>
    internal int[] GenerateSemantic(string text, Random rng, BarkVoicePreset? voice = null)
    {
        List<int> ids = _tokenizer.EncodeIds(text);
        if (ids.Count > MaxTextTokens)
            throw new ArgumentException($"Bark takes at most {MaxTextTokens} text tokens per call; this text has {ids.Count}. Split it into sentences.", nameof(text));
        var positions = new int[MaxTextTokens];
        for (int i = 0; i < MaxTextTokens; i++)
            positions[i] = i < ids.Count ? ids[i] + TextEncodingOffset : TextPadToken;

        // Prompt: per position the text embedding plus the history embedding, then the infer token. One batched prefill, not a step per position.
        const int D = BarkArchitecture.Hidden;
        var st = _semantic.NewState();
        float[] textEmb = _semantic.TokenEmbeddings(positions);
        float[] history = _semantic.TokenEmbeddings(SemanticHistoryTokens(voice));
        var prompt = new float[(MaxTextTokens + 1) * D];
        for (int i = 0; i < MaxTextTokens * D; i++) prompt[i] = textEmb[i] + history[i];
        _semantic.TokenEmbeddings([SemanticInferToken]).CopyTo(prompt, MaxTextTokens * D);
        // The semantic vocabulary is 0..9999 plus the EOS/pad id 10000; the ids above it are suppressed.
        Range vocabulary = ..(SemanticVocab + 1);
        float[] logits = _semantic.Prefill(prompt, st, vocabulary);
        var output = new List<int>();
        for (int i = 0; i < SemanticMaxNewTokens && st.Position < BarkArchitecture.BlockSize; i++)
        {
            int token = SampleFrom(logits, SemanticTemperature, SemanticTopK, rng);
            output.Add(token);
            if (token == SemanticEosToken) break;
            logits = _semantic.Step(token, st, vocabulary);
        }
        return output.ToArray();
    }

    /// <summary>
    /// Semantic to coarse tokens: sliding windows of 60 with up to 630 earlier coarse tokens as history. With a voice the semantic
    /// history precedes the semantic tokens and the coarse history precedes the output, as in BarkCoarseModel.generate; only the
    /// new coarse tokens are returned.
    /// </summary>
    internal int[] GenerateCoarse(int[] semantic, Random rng, BarkVoicePreset? voice = null)
    {
        int[] semanticMasked = MaskSemanticPad(semantic);
        int nonPad = semanticMasked.Count(t => t != CoarseSemanticPad);
        int outLen = (int)Math.Round(Math.Floor(nonPad * SemanticToCoarseRatio / CoarseCodebooks) * CoarseCodebooks, MidpointRounding.ToEven);

        (int[] histSemantic, int[] histCoarse) = CoarseHistoryTokens(voice);
        int[] semanticAll = [.. histSemantic, .. semanticMasked];
        var coarse = new List<int>(histCoarse.Length + outLen);
        coarse.AddRange(histCoarse);
        // Alternating codebooks: even steps draw codebook 0 (ids 10000..11023), odd steps codebook 1 (11024..12095).
        Range[] books = [SemanticVocab..(SemanticVocab + BarkCodec.CodebookSize), (SemanticVocab + BarkCodec.CodebookSize)..BarkArchitecture.CoarseOutputVocab];
        var st = _coarse.NewState();
        var read = new List<int>(); // what st has read
        int total = 0;
        while (total < outLen)
        {
            int semanticIdx = histSemantic.Length + (int)Math.Round(total / SemanticToCoarseRatio, MidpointRounding.ToEven);
            int[] prompt = CoarseWindowPrompt(semanticAll, semanticIdx, coarse);

            // Until the window begins to slide, its prompt is what was read before and the last token drawn: no need to read it all again.
            float[] logits;
            if (read.Count == prompt.Length - 1 && prompt.AsSpan(0, read.Count).SequenceEqual(CollectionsMarshal.AsSpan(read))) logits = _coarse.Step(prompt[^1], st, books[0]);
            else
            {
                st = _coarse.NewState();
                logits = _coarse.Prefill(_coarse.TokenEmbeddings(prompt), st, books[0]);
                read.Clear();
            }
            read.AddRange(prompt.AsSpan(read.Count));

            int n = Math.Min(CoarseWindow, outLen - total);
            for (int j = 0; j < n; j++)
            {
                int token = books[j % 2].Start.Value + SampleFrom(logits, CoarseTemperature, CoarseTopK, rng);
                coarse.Add(token);
                total++;
                if (j + 1 == n) break;
                logits = _coarse.Step(token, st, books[(j + 1) % 2]);
                read.Add(token);
            }
        }
        return coarse.GetRange(histCoarse.Length, coarse.Count - histCoarse.Length).ToArray();
    }

    /// <summary>
    /// Coarse to fine codes, as BarkFineModel.generate: the input frames (history first, see <see cref="FineInputFrames"/>) are
    /// filled by sliding 1024-frame windows. Each window samples codebooks 2..7 in order, each conditioned on the others, from the
    /// first frame that the window is responsible for. Returns the codes of the new frames only.
    /// </summary>
    internal int[][] GenerateFine(int[] coarse, Random rng, BarkVoicePreset? voice = null)
    {
        int frames = coarse.Length / CoarseCodebooks;
        const int window = BarkArchitecture.BlockSize;
        int[][] input = FineInputFrames(voice, coarse, out int history);

        // The reference's window count: one loop for a clip that fits, more for longer ones (its "fine_input" is overwritten
        // in place, so a frame can be sampled by two windows; the later one wins, as in the reference).
        int loops = Math.Max(0, (int)Math.Ceiling((frames - (window - history)) / (double)MaxFineHistory)) + 1;
        for (int n = 0; n < loops; n++)
        {
            int start = Math.Min(n * MaxFineHistory, input.Length - window);
            int fill = Math.Min(history + n * MaxFineHistory, input.Length - MaxFineHistory);
            int rel = fill - start;
            // The window's rows are the input's own rows, so a sample is visible to the next codebook's logits (the reference's view).
            var buffer = new int[window][];
            for (int b = 0; b < window; b++) buffer[b] = input[start + b];
            // The reference samples every frame from rel on, including the pad frames past the clip, and those samples
            // feed the non-causal attention of the later codebooks. The same is done here.
            for (int k = CoarseCodebooks; k < BarkCodec.Codebooks; k++)
            {
                float[][] logits = _fine.Logits(buffer, k, from: rel);
                for (int b = rel; b < window; b++)
                    buffer[b][k] = SampleFrom(logits[b - rel].AsSpan(0, BarkCodec.CodebookSize), FineTemperature, topK: 0, rng: rng);
            }
        }

        var codes = new int[BarkCodec.Codebooks][];
        for (int c = 0; c < codes.Length; c++)
        {
            codes[c] = new int[frames];
            for (int f = 0; f < frames; f++) codes[c][f] = input[history + f][c];
        }
        return codes;
    }

    /// <summary>
    /// The semantic history row for the 256 text positions: the voice's last 256 semantic tokens, right-padded with the pad id
    /// (10000). Without a voice every entry is the pad id, as the reference's <c>torch.full</c> makes it.
    /// </summary>
    internal static int[] SemanticHistoryTokens(BarkVoicePreset? voice)
    {
        var history = new int[MaxTextTokens];
        Array.Fill(history, SemanticEosToken);
        if (voice is null) return history;
        int[] prompt = voice.Semantic;
        int take = Math.Min(MaxTextTokens, prompt.Length);
        Array.Copy(prompt, prompt.Length - take, history, 0, take);
        return history;
    }

    /// <summary>
    /// The coarse stage's histories, as BarkCoarseModel.preprocess_histories builds them (codebook size 1024): the coarse prompt
    /// flattened with the codebooks interleaved, codebook c offset by c * 1024 and the semantic vocabulary, and both histories
    /// trimmed to the same span of semantic frames. The last two coarse history tokens are dropped, as the reference does.
    /// Both are empty without a voice.
    /// </summary>
    internal static (int[] Semantic, int[] Coarse) CoarseHistoryTokens(BarkVoicePreset? voice)
    {
        if (voice is null) return ([], []);
        int[] semanticPrompt = voice.Semantic;
        int frames = voice.Coarse[0].Length;
        var flat = new int[CoarseCodebooks * frames];
        for (int f = 0; f < frames; f++)
            for (int c = 0; c < CoarseCodebooks; c++)
                flat[f * CoarseCodebooks + c] = voice.Coarse[c][f] + c * BarkCodec.CodebookSize + SemanticVocab;

        int nSemantic = Math.Min(
            Math.Min(MaxSemanticHistory, semanticPrompt.Length - semanticPrompt.Length % 2),
            (int)Math.Floor(flat.Length / SemanticToCoarseRatio));
        int nCoarse = (int)Math.Round(nSemantic * SemanticToCoarseRatio, MidpointRounding.ToEven);
        int[] semantic = PythonTail(semanticPrompt, nSemantic);
        int[] coarse = PythonTail(flat, nCoarse);
        return (semantic, coarse[..Math.Max(0, coarse.Length - 2)]);
    }

    /// <summary>
    /// One coarse window's prompt, as BarkCoarseModel.generate builds it: up to 256 semantic tokens from max_semantic_history before
    /// the window (padded with the coarse semantic pad), the infer token, then the last 630 coarse tokens so far (history included).
    /// </summary>
    internal static int[] CoarseWindowPrompt(int[] semanticAll, int semanticIdx, List<int> coarse)
    {
        var prompt = new int[CoarseInputLength + 1 + Math.Min(CoarseHistory, coarse.Count)];
        int start = Math.Max(0, semanticIdx - MaxSemanticHistory);
        int p = 0;
        for (int i = 0; i < CoarseInputLength; i++)
            prompt[p++] = start + i < semanticAll.Length ? semanticAll[start + i] : CoarseSemanticPad;
        prompt[p++] = CoarseInferToken;
        for (int i = Math.Max(0, coarse.Count - CoarseHistory); i < coarse.Count; i++) prompt[p++] = coarse[i];
        return prompt;
    }

    /// <summary>The semantic tokens with the EOS/pad id replaced by the coarse stage's semantic pad.</summary>
    internal static int[] MaskSemanticPad(int[] semantic) =>
        semantic.Select(t => t == SemanticEosToken ? CoarseSemanticPad : t).ToArray();

    /// <summary>
    /// The fine model's input before its windows, as BarkFineModel.generate builds it: the last 512 frames of the voice's fine
    /// prompt (all eight codebooks), then one frame per coarse frame (codebooks 0 and 1 from the coarse tokens, the rest pad 1024),
    /// then pad frames up to at least 1024 rows. <paramref name="history"/> is the number of history frames at the front.
    /// </summary>
    internal static int[][] FineInputFrames(BarkVoicePreset? voice, int[] coarse, out int history)
    {
        int frames = coarse.Length / CoarseCodebooks;
        history = voice is null ? 0 : Math.Min(MaxFineHistory, voice.Fine[0].Length);
        int length = Math.Max(history + frames, BarkArchitecture.BlockSize);
        var rows = new int[length][];
        for (int i = 0; i < length; i++)
        {
            rows[i] = new int[BarkCodec.Codebooks];
            Array.Fill(rows[i], BarkCodec.CodebookSize);
        }
        if (voice is not null)
        {
            int tail = voice.Fine[0].Length - history;
            for (int i = 0; i < history; i++)
                for (int c = 0; c < BarkCodec.Codebooks; c++)
                    rows[i][c] = voice.Fine[c][tail + i];
        }
        for (int f = 0; f < frames; f++)
            for (int c = 0; c < CoarseCodebooks; c++)
                rows[history + f][c] = (coarse[f * CoarseCodebooks + c] - SemanticVocab) % BarkCodec.CodebookSize;
        return rows;
    }

    /// <summary>x[-n:] as Python slices it: n = 0 gives the whole array, the reference's quirk, kept so the edge matches HF.</summary>
    private static int[] PythonTail(int[] x, int n) => n == 0 ? x : x[Math.Max(0, x.Length - n)..];

    /// <summary>Samples an index with temperature and optional top-k (the likeliest first), as torch's multinomial over the kept logits.</summary>
    internal static int SampleFrom(ReadOnlySpan<float> logits, float temperature, int topK, Random rng)
    {
        int[] candidates;
        if (topK > 0 && topK < logits.Length)
        {
            // The queue holds the best so far, the least of them on top: one comparison for most of the ten thousand.
            var best = new PriorityQueue<int, float>(topK);
            for (int i = 0; i < topK; i++) best.Enqueue(i, logits[i]);
            best.TryPeek(out _, out float least);
            for (int i = topK; i < logits.Length; i++)
                if (logits[i] > least)
                {
                    best.EnqueueDequeue(i, logits[i]);
                    best.TryPeek(out _, out least);
                }
            candidates = new int[topK];
            for (int i = topK - 1; i >= 0; i--) candidates[i] = best.Dequeue();
        }
        else candidates = [.. Enumerable.Range(0, logits.Length)];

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
