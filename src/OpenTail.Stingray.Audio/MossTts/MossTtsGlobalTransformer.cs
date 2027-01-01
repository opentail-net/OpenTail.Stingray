namespace OpenTail.Stingray.Audio.MossTts;

/// <summary>
/// One input row for MOSS-TTS-Nano's global transformer: a text-token id plus this frame's 16 RVQ
/// audio-codebook token ids (or <see cref="MossTtsGlobalTransformerWeights.AudioPadTokenId"/> for a
/// codebook not present at this row -- e.g. every row of the text-only prompt). Mirrors the packed
/// `row_width = n_vq + 1` layout `global_transformer.cpp`'s `Graph::run` reads from.
/// </summary>
public readonly struct MossTtsGlobalRow(int textId, int[] audioIds)
{
    public int TextId { get; } = textId;
    public int[] AudioIds { get; } = audioIds; // length == NumCodebooks
}

/// <summary>What a transformer of MOSS-TTS-Nano has read so far: the keys and values of every layer, [position, HiddenDim], and the position table.</summary>
public sealed class MossTtsGlobalKvCache
{
    private const int Dim = MossTtsGlobalTransformerWeights.HiddenDim;

    public int Capacity { get; }
    public int Length { get; internal set; }
    internal float[][] Keys { get; }
    internal float[][] Values { get; }
    internal CodecTransformerKernels.Rope Rope { get; }

    public MossTtsGlobalKvCache(int maxCapacity = 512, int numLayers = MossTtsGlobalTransformerWeights.NumLayers)
    {
        Capacity = maxCapacity;
        Keys = [.. Enumerable.Range(0, numLayers).Select(_ => new float[maxCapacity * Dim])];
        Values = [.. Enumerable.Range(0, numLayers).Select(_ => new float[maxCapacity * Dim])];
        Rope = new CodecTransformerKernels.Rope(maxCapacity, MossTtsGlobalTransformerWeights.HeadDim, MossTtsGlobalTransformerWeights.RopeBase, interleaved: true);
    }
}

/// <summary>
/// Native C# port of MOSS-TTS-Nano's global transformer forward pass, from
/// `examples/audio.cpp/src/models/moss/moss_tts_nano/global_transformer.cpp`'s `transformer_layer`/
/// `Graph` constructor (not guessed). Real per-row input embedding: the text embedding for that
/// row's text token, PLUS the sum of all 16 audio-codebook embeddings whose id is not the pad
/// sentinel at that row (matches the reference's `emb * mask` accumulation into `hidden`) -- text
/// and audio tokens for the same row are summed, not concatenated, matching the "text row" vs.
/// "audio frame row" structure MOSS-TTS-Nano's real prompt layout uses. Real per-layer math:
/// pre-LN GPT2 block with fused QKV (`c_attn`), adjacent-pair RoPE (`GGML_ROPE_TYPE_NORMAL`) on Q/K
/// only (not V), scaled dot-product causal self-attention, `c_proj` output projection, a second
/// pre-LN MLP block (`fc_in` -&gt; `gelu_new` -&gt; `fc_out`), both with residual adds. Only the LAST
/// row's post-final-LayerNorm hidden state is needed by callers (matches the reference's
/// `Graph::run`, which returns only the final row).
/// </summary>
public static class MossTtsGlobalTransformer
{
    private const int Dim = MossTtsGlobalTransformerWeights.HiddenDim;

    /// <summary>The input of one row: the text embedding and the embeddings of the audio codes that are present.</summary>
    private static void EmbedInputRow(MossTtsGlobalTransformerWeights w, MossTtsGlobalRow row, Span<float> into)
    {
        w.TextEmbedding.Row(row.TextId).CopyTo(into);
        for (int q = 0; q < MossTtsGlobalTransformerWeights.NumCodebooks; q++)
        {
            int id = row.AudioIds[q];
            if (id != MossTtsGlobalTransformerWeights.AudioPadTokenId) TensorPrimitives.Add(into, w.AudioEmbeddings[q].AsSpan(id * Dim, Dim), into);
        }
    }

    private static float[] Embed(MossTtsGlobalTransformerWeights w, IReadOnlyList<MossTtsGlobalRow> rows)
    {
        var x = new float[rows.Count * Dim];
        for (int i = 0; i < rows.Count; i++) EmbedInputRow(w, rows[i], x.AsSpan(i * Dim, Dim));
        return x;
    }

    /// <summary>Reads <paramref name="rows"/> after what <paramref name="cache"/> holds, and returns the hidden state of the last.</summary>
    public static float[] Forward(MossTtsGlobalTransformerWeights w, IReadOnlyList<MossTtsGlobalRow> rows, MossTtsGlobalKvCache cache) =>
        Forward(Embed(w, rows), rows.Count, w.Layers, w.FinalNormWeight, w.FinalNormBias, cache)[^Dim..];

    /// <summary>
    /// The transformer of both networks: <paramref name="x"/> [rows, HiddenDim], which is used up, goes through the layers after what the cache holds; returned are the
    /// normed hidden states of the rows. Same math per layer in `global_transformer.cpp` and `local_frame_decoder.cpp`.
    /// </summary>
    internal static float[] Forward(float[] x, int rows, IReadOnlyList<MossTtsGlobalTransformerLayerWeights> layers, float[] finalNormWeight, float[] finalNormBias, MossTtsGlobalKvCache cache)
    {
        const int heads = MossTtsGlobalTransformerWeights.NumHeads, headDim = MossTtsGlobalTransformerWeights.HeadDim, wide = MossTtsGlobalTransformerWeights.IntermediateDim;
        const float eps = MossTtsGlobalTransformerWeights.LayerNormEps;
        int first = cache.Length, seen = first + rows;
        if (seen > cache.Capacity) throw new InvalidOperationException($"MOSS-TTS-Nano: {seen} rows do not fit a cache of {cache.Capacity}.");

        using var writing = SimdKernels.ForWriting(rows == 1);
        float[] normed = new float[rows * Dim], qkv = new float[rows * 3 * Dim], q = new float[rows * Dim], context = new float[rows * Dim], up = new float[rows * wide], result = new float[rows * Dim];
        for (int l = 0; l < layers.Count; l++)
        {
            var layer = layers[l];
            RowKernels.LayerNormRows(x, normed, rows, Dim, layer.Ln1Weight, layer.Ln1Bias, eps);
            Linear(layer.CAttn, layer.CAttnBias, normed, qkv, rows);
            Span<float> k = cache.Keys[l].AsSpan(0, seen * Dim), v = cache.Values[l].AsSpan(0, seen * Dim);
            for (int i = 0; i < rows; i++)
            {
                var row = qkv.AsSpan(i * 3 * Dim, 3 * Dim);
                row[..Dim].CopyTo(q.AsSpan(i * Dim));
                row.Slice(Dim, Dim).CopyTo(k[((first + i) * Dim)..]);
                row[(2 * Dim)..].CopyTo(v[((first + i) * Dim)..]);
            }
            cache.Rope.Apply(q, rows, heads, first);
            cache.Rope.Apply(k[(first * Dim)..], rows, heads, first);
            PackedAttention.Run(q, k, v, context, rows, seen, heads, headDim, range: rows == 1 ? null : i => (0, first + i + 1));
            Linear(layer.CProj, layer.CProjBias, context, result, rows);
            TensorPrimitives.Add(x, result, x);

            RowKernels.LayerNormRows(x, normed, rows, Dim, layer.Ln2Weight, layer.Ln2Bias, eps);
            Linear(layer.FcIn, layer.FcInBias, normed, up, rows);
            if (rows == 1) SimdKernels.GeluInPlace(up);
            else SimdKernels.ParallelForCapped(0, rows, i => SimdKernels.GeluInPlace(up.AsSpan(i * wide, wide)));
            Linear(layer.FcOut, layer.FcOutBias, up, result, rows);
            TensorPrimitives.Add(x, result, x);
        }
        cache.Length = seen;
        RowKernels.LayerNormRows(x, normed, rows, Dim, finalNormWeight, finalNormBias, eps);
        return normed;
    }

    /// <summary>Every row's hidden state, not only the last one's.</summary>
    public static float[][] ForwardAll(MossTtsGlobalTransformerWeights w, IReadOnlyList<MossTtsGlobalRow> rows) =>
        [.. Forward(Embed(w, rows), rows.Count, w.Layers, w.FinalNormWeight, w.FinalNormBias, new MossTtsGlobalKvCache(rows.Count)).Chunk(Dim)];

    private static void Linear(DenseMatrix weight, float[] bias, float[] x, float[] y, int rows)
    {
        weight.ApplyRows(x, y, rows);
        for (int i = 0; i < rows; i++)
        {
            var row = y.AsSpan(i * bias.Length, bias.Length);
            TensorPrimitives.Add(row, bias, row);
        }
    }
}
