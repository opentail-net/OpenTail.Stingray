namespace OpenTail.Stingray.Audio.Whisper;

/// <summary>
/// Lightweight per-sequence Key/Value cache for OpenAI Whisper decoder self-attention layers.
/// Enables $O(1)$ per-token decode step complexity instead of $O(N^2)$ prefix recalculation.
/// </summary>
public sealed class WhisperKvCache
{
    /// <summary>[layer][MaxCtx * DModel], used only by a decoder without weights; made when first asked for.</summary>
    public float[][] Keys => _keys ??= NewRows();
    public float[][] Values => _values ??= NewRows();
    public int MaxCtx { get; }
    public int DModel { get; }
    public int Position { get; set; }

    /// <summary>
    /// Cross-attention Keys/Values projected once from the audio encoder output per layer.
    /// Encoder output is fixed for the whole utterance, so these are computed a single time
    /// (see <see cref="WhisperDecoder.PrimeCrossAttention"/>) and reused across every decode step,
    /// instead of re-projecting all audio frames on every generated token.
    /// </summary>
    internal HeadKvCache[]? Cross { get; private set; }
    public int CrossFrames { get; private set; }

    /// <summary>The self-attention of a decoder with weights, one per layer.</summary>
    internal HeadKvCache?[] Self { get; }

    private float[][]? _keys, _values;

    public WhisperKvCache(int nLayers, int maxCtx, int dModel)
    {
        MaxCtx = maxCtx;
        DModel = dModel;
        Self = new HeadKvCache?[nLayers];
        Position = 0;
    }

    /// <summary>
    /// Resets the cached token position to 0. Cross-attention cache is left intact since it
    /// only depends on the (unchanged) audio encoder output.
    /// </summary>
    public void Reset()
    {
        Position = 0;
    }

    internal void SetCrossAttentionCache(HeadKvCache[] cross, int audioFrames)
    {
        Cross = cross;
        CrossFrames = audioFrames;
    }

    private float[][] NewRows()
    {
        var rows = new float[Self.Length][];
        for (int l = 0; l < rows.Length; l++) rows[l] = new float[MaxCtx * DModel];
        return rows;
    }
}
