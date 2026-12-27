namespace OpenTail.Stingray.Audio.VoxtralRealtime;

/// <summary>
/// Voxtral Realtime's text decoder (see <see cref="VoxtralTextDecoderWeights"/>): a Mistral GQA decoder (RoPE with halves, no QK-norm, SwiGLU, RMSNorm) with an AdaLN-Zero-style gate for the delay
/// on the MLP branch. The sound's embeddings are added to those of the words, not put in their place.
/// </summary>
public static class VoxtralTextDecoder
{
    private const int Hidden = VoxtralTextDecoderWeights.HiddenSize, Heads = VoxtralTextDecoderWeights.NumHeads, KvHeads = VoxtralTextDecoderWeights.NumKvHeads,
        HeadDim = VoxtralTextDecoderWeights.HeadDim, Intermediate = VoxtralTextDecoderWeights.IntermediateSize;

    /// <summary>Up to this many rows are steps of writing, not the reading of a prompt.</summary>
    private const int WritingRows = 8;

    /// <summary>The keys and values of what the decoder has read, and what stays the same for a whole recording.</summary>
    public sealed class KvCache
    {
        internal HeadKvCache[] Layers { get; }
        internal float[][] Gates { get; }

        internal KvCache(VoxtralTextDecoderWeights w, int numDelayTokens, int capacity)
        {
            Layers = [.. w.Layers.Select(_ => new HeadKvCache(KvHeads, HeadDim, capacity, Heads))];
            var time = TimeEmbedding(numDelayTokens);
            Gates = [.. w.Layers.Select(layer => Gate(time, layer))];
        }

        /// <summary>Positions read.</summary>
        public int Count => Layers[0].Count;

        /// <summary>Forgets every position from <paramref name="count"/> on.</summary>
        public void Truncate(int count)
        {
            foreach (var layer in Layers) layer.Truncate(count);
        }
    }

    /// <summary>Reads a text with the sound of its first positions ([positions][3072]). Returns the logits after every position.</summary>
    public static float[][] Forward(VoxtralTextDecoderWeights w, int[] tokenIds, float[][] audioEmbeddings, int numDelayTokens) =>
        PrefillWithCache(w, tokenIds, audioEmbeddings, numDelayTokens).Logits;

    /// <summary>As <see cref="Forward"/>, with the state to go on from.</summary>
    public static (float[][] Logits, KvCache Cache) PrefillWithCache(VoxtralTextDecoderWeights w, int[] tokenIds, float[][] audioEmbeddings, int numDelayTokens)
    {
        var cache = new KvCache(w, numDelayTokens, tokenIds.Length + 256);
        return (Run(w, cache, tokenIds, audioEmbeddings), cache);
    }

    /// <summary>Reads one word at <paramref name="position"/>, which must be the next one, with its sound if there is any left. Returns the logits after it.</summary>
    public static float[] Step(VoxtralTextDecoderWeights w, KvCache cache, int tokenId, float[]? audioEmbedding, int position)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(position, cache.Count);
        return Run(w, cache, [tokenId], audioEmbedding is null ? [] : [audioEmbedding])[0];
    }

    /// <summary>Reads the next words, every weight once for all of them. Returns the logits after each; they are the same numbers that single steps give.</summary>
    public static float[][] Run(VoxtralTextDecoderWeights w, KvCache cache, ReadOnlySpan<int> tokens, ReadOnlySpan<float[]> audio)
    {
        using var writing = SimdKernels.ForWriting(tokens.Length <= WritingRows);
        int rows = tokens.Length;
        var x = new float[rows * Hidden];
        for (int t = 0; t < rows; t++)
        {
            Span<float> row = x.AsSpan(t * Hidden, Hidden);
            w.ReadWord(tokens[t], row);
            if (t < audio.Length) TensorPrimitives.Add(row, audio[t], row);
        }
        var turn = Turns(cache.Count, rows);
        var normed = new float[rows * Hidden];
        for (int l = 0; l < w.Layers.Length; l++)
        {
            var layer = w.Layers[l];
            Norm(x, normed, layer.InputNorm);
            TensorPrimitives.Add(x, Attention(normed, rows, layer, cache.Layers[l], turn), x);
            Norm(x, normed, layer.PostNorm);
            for (int t = 0; t < rows; t++) TensorPrimitives.Multiply(normed.AsSpan(t * Hidden, Hidden), cache.Gates[l], normed.AsSpan(t * Hidden, Hidden));
            TensorPrimitives.Add(x, Mlp(normed, rows, layer), x);
        }
        Norm(x, normed, w.NormWeight);
        const int Vocab = VoxtralTextDecoderWeights.VocabSize;
        var logits = Linear(Quantized(normed, Hidden), rows, w.EmbedTokensWeightQ8_0, Hidden, Vocab);
        return rows == 1 ? [logits] : [.. Enumerable.Range(0, rows).Select(t => logits.AsSpan(t * Vocab, Vocab).ToArray())];
    }

    /// <summary>The delay as a wave of each frequency (base 10000), first the cosines, then the sines.</summary>
    private static float[] TimeEmbedding(int numDelayTokens)
    {
        var values = new float[Hidden];
        const int Half = Hidden / 2;
        for (int i = 0; i < Half; i++)
        {
            double value = numDelayTokens * Math.Exp(-Math.Log(10000.0) * i / Half);
            values[i] = (float)Math.Cos(value);
            values[i + Half] = (float)Math.Sin(value);
        }
        return values;
    }

    /// <summary>1 + Linear(32 to hidden)(GELU(Linear(hidden to 32)(time))), the same for every position.</summary>
    private static float[] Gate(float[] time, VoxtralTextLayerWeights layer)
    {
        const int Small = VoxtralTextDecoderWeights.AdaHiddenDim;
        var small = Linear(Quantized(time, Hidden), 1, layer.Ada1Weight, Hidden, Small);
        ErfGelu.InPlace(small);
        var gate = Linear(Quantized(small, Small), 1, layer.Ada2Weight, Small, Hidden);
        TensorPrimitives.Add(gate, 1f, gate);
        return gate;
    }

    private static float[] Attention(float[] x, int rows, VoxtralTextLayerWeights l, HeadKvCache cache, (float[] Cos, float[] Sin) turn)
    {
        const int QDim = Heads * HeadDim, KvDim = KvHeads * HeadDim;
        byte[] xq = Quantized(x, Hidden);
        float[] q = Linear(xq, rows, l.QWeight, Hidden, QDim), k = Linear(xq, rows, l.KWeight, Hidden, KvDim), v = Linear(xq, rows, l.VWeight, Hidden, KvDim);
        var context = new float[rows * QDim];
        for (int t = 0; t < rows; t++)
        {
            Turn(q.AsSpan(t * QDim, QDim), turn, t);
            Turn(k.AsSpan(t * KvDim, KvDim), turn, t);
            cache.Append(k.AsSpan(t * KvDim, KvDim), v.AsSpan(t * KvDim, KvDim));
            cache.Attend(q, context, t * QDim);
        }
        return Linear(Quantized(context, QDim), rows, l.OWeight, QDim, Hidden);
    }

    /// <summary>cos and sin of position * theta^(-2i / HeadDim) for the next positions, [rows, HeadDim / 2].</summary>
    private static (float[] Cos, float[] Sin) Turns(int from, int rows)
    {
        const int Half = HeadDim / 2;
        float[] cos = new float[rows * Half], sin = new float[rows * Half];
        for (int i = 0; i < Half; i++)
        {
            float frequency = MathF.Pow(VoxtralTextDecoderWeights.RopeTheta, -2f * i / HeadDim);
            for (int t = 0; t < rows; t++) (sin[t * Half + i], cos[t * Half + i]) = MathF.SinCos((from + t) * frequency);
        }
        return (cos, sin);
    }

    /// <summary>GGML's NEOX kind of RoPE: value i of a head turns with value i + HeadDim / 2.</summary>
    private static void Turn(Span<float> heads, (float[] Cos, float[] Sin) turn, int row)
    {
        const int Half = HeadDim / 2;
        ReadOnlySpan<float> cos = turn.Cos.AsSpan(row * Half, Half), sin = turn.Sin.AsSpan(row * Half, Half);
        for (; heads.Length > 0; heads = heads[HeadDim..])
        {
            Span<float> first = heads[..Half], second = heads.Slice(Half, Half);
            for (int i = 0; i < Half; i++)
            {
                float a = first[i], b = second[i];
                first[i] = a * cos[i] - b * sin[i];
                second[i] = a * sin[i] + b * cos[i];
            }
        }
    }

    private static float[] Mlp(float[] x, int rows, VoxtralTextLayerWeights l)
    {
        byte[] xq = Quantized(x, Hidden);
        float[] gate = Linear(xq, rows, l.GateWeight, Hidden, Intermediate), up = Linear(xq, rows, l.UpWeight, Hidden, Intermediate);
        SimdKernels.SiluInPlace(gate);
        TensorPrimitives.Multiply(gate, up, gate);
        return Linear(Quantized(gate, Intermediate), rows, l.DownWeight, Intermediate, Hidden);
    }

    private static void Norm(float[] x, float[] to, float[] weight)
    {
        for (int at = 0; at < x.Length; at += Hidden)
        {
            ReadOnlySpan<float> row = x.AsSpan(at, Hidden);
            Span<float> made = to.AsSpan(at, Hidden);
            float scale = (float)(1.0 / Math.Sqrt((double)TensorPrimitives.SumOfSquares(row) / Hidden + VoxtralTextDecoderWeights.RmsNormEps));
            TensorPrimitives.Multiply(row, weight, made);
            TensorPrimitives.Multiply(made, scale, made);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe byte[] Quantized(float[] rows, int width)
    {
        int count = rows.Length / width, stride = SimdKernels.Q8_0ScratchBytes(width);
        var quantized = new byte[count * stride];
        fixed (float* x = rows)
        fixed (byte* to = quantized)
            for (int t = 0; t < count; t++) SimdKernels.QuantizeRowToQ8_0(x + (long)t * width, width, to + (long)t * stride);
        return quantized;
    }

    // Not inlined: the pinned regions must stay in this frame while the threads run (see DenseKernels.LinearBatchedNoBias).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe float[] Linear(byte[] quantized, int rows, byte[] weight, int inDim, int outDim)
    {
        var output = new float[rows * outDim];
        fixed (byte* x = quantized, w = weight)
        fixed (float* y = output)
            Q8_0BatchedLinear.MatMul(w, outDim, inDim, x, rows, null, y, outDim);
        return output;
    }
}
