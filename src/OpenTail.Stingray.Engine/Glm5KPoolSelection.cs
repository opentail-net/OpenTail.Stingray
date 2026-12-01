namespace OpenTail.Stingray.Engine;

/// <summary>
/// GLM-5 K-pool top-k selection, the pool-level counterpart of the DeepSeek-V3.2 lightning indexer. Reference:
/// ExLlamaV3 <c>_indexer_topk_kpool</c> and <c>dsa_indexer_scores</c> (<c>examples/ExLlamaV3</c>), with compress_rate
/// equal to kpool.
///
/// <para>Per query at position <c>qPos</c>: only the complete pools are scored, <c>(qPos + 1) / kpool</c> of them.
/// The score of a pool is <c>sum_h w[h] * relu(q[h] . k_pool) * scale</c>, with <c>scale = headDim^-0.5 * numHeads^-0.5</c>
/// and the head weights <c>w</c> taken raw from the indexer's weight projection. The top <c>topK / kpool</c> pools are
/// kept. The query's incomplete pool, the visible tokens after the last complete pool, is appended as raw tokens when
/// the tail is enabled.</para>
///
/// <para>GLM-5 indexer keys and queries have no RoPE (the reference builds this family with no rope settings).
/// Pooled keys are not replicated per head, unlike the DeepSeek-V3.2 path, so memory per query is O(pools * numHeads).</para>
/// </summary>
internal static class Glm5KPoolSelection
{
    /// <summary>Complete pools visible to a query at <paramref name="qPos"/>: the reference causal bound.</summary>
    public static int CompletePools(int qPos, int kpool) => (qPos + 1) / kpool;

    /// <summary>
    /// The raw tail tokens of a query at <paramref name="qPos"/>: the visible tokens after the last complete pool
    /// (<c>vis % kpool</c> of them, with <c>vis = qPos + 1</c>). Empty when the tail is disabled or the pool is complete.
    /// </summary>
    public static int[] TailTokens(int qPos, int kpool, bool tailEnabled)
    {
        if (!tailEnabled || kpool <= 1) return [];
        int vis = qPos + 1;
        int count = vis % kpool;
        int start = vis - count;
        var tail = new int[count];
        for (int i = 0; i < count; i++) tail[i] = start + i;
        return tail;
    }

    /// <summary>
    /// Indices of the top <paramref name="topKPools"/> pools (ascending), scored by the reference formula.
    /// <paramref name="q"/> is the indexer query, <c>[numHeads * headDim]</c>. <paramref name="pooledKeys"/> holds the
    /// complete pools' keys, each <c>[headDim]</c>. <paramref name="rawWeights"/> is <c>[numHeads]</c>, before scaling.
    /// </summary>
    public static int[] SelectPools(ReadOnlySpan<float> q, IReadOnlyList<float[]> pooledKeys, ReadOnlySpan<float> rawWeights,
        int numHeads, int headDim, int topKPools)
    {
        int pools = pooledKeys.Count;
        if (pools == 0 || topKPools <= 0) return [];

        int[] chosen = DeepSeek4Graph.SelectTopKIndices(ScorePools(q, pooledKeys, rawWeights, numHeads, headDim),
            Math.Min(topKPools, pools));
        Array.Sort(chosen);
        return chosen;
    }

    /// <summary>
    /// The score of each complete pool: <c>sum_h w[h] * relu(q[h] . k_pool) * headDim^-0.5 * numHeads^-0.5</c>.
    /// Same inputs as <see cref="SelectPools"/>.
    /// </summary>
    public static float[] ScorePools(ReadOnlySpan<float> q, IReadOnlyList<float[]> pooledKeys, ReadOnlySpan<float> rawWeights,
        int numHeads, int headDim)
    {
        int pools = pooledKeys.Count;
        float scale = MathF.Pow(headDim, -0.5f) * MathF.Pow(numHeads, -0.5f);
        var scores = new float[pools];
        for (int p = 0; p < pools; p++)
        {
            ReadOnlySpan<float> key = pooledKeys[p];
            float score = 0f;
            for (int h = 0; h < numHeads; h++)
            {
                ReadOnlySpan<float> qh = q.Slice(h * headDim, headDim);
                float dot = 0f;
                for (int d = 0; d < headDim; d++) dot += qh[d] * key[d];
                score += MathF.Max(0f, dot) * rawWeights[h] * scale;
            }
            scores[p] = score;
        }
        return scores;
    }
}
