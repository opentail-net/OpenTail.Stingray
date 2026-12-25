using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

// Hyperparameters and CPU kernels of the "qwen4exp" architecture (Qwen 3.8 Flash Next and Qwen4-35B-A3B): gated
// residual, PLE n-gram block, Qwen Sparse Attention and M-RoPE. Ported from llama.cpp (src/models/qwen4exp.cpp, commit
// bed0a8566) and TensorSharp's Models/Qwen4Exp. The "Alpha" in the file name is historical: the architecture is
// admitted (Qwen4ExpArchitecture.cs; docs/models/qwen4.md). Layer and expert counts come from the GGUF metadata.

/// <summary>
/// Qwen4Exp-specific hyperparameters read from GGUF metadata, mirroring
/// <c>llama_model_qwen4exp::load_arch_hparams</c> (qwen4exp.cpp:26-170).
/// </summary>
public sealed record Qwen4ExpHyperparams
{
    public int EmbedDim { get; init; } = 2560;
    public int NumHeads { get; init; } = 32;
    public int NumHeadsKv { get; init; } = 8;
    public int HeadDim { get; init; } = 128;
    public int NumLayer { get; init; } = 48;
    public int VocabSize { get; init; } = 152064;
    public int ContextLength { get; init; } = 4096;

    public int NumLayerNextn { get; init; }
    public int ExpertFeedForwardLength { get; init; }
    public int ExpertSharedFeedForwardLength { get; init; }

    /// <summary>Routed expert count (<c>expert_count</c>); 0 means "no routed experts" (synthetic fixtures only).</summary>
    public int ExpertCount { get; init; }
    public int ExpertUsedCount { get; init; } = 10;

    /// <summary>Routed-weight scale (<c>expert_weights_scale</c>); 0 = unscaled, as in llama.cpp's build_moe_ffn.</summary>
    public float ExpertWeightsScale { get; init; }
    public float RmsNormEps { get; init; } = 1e-6f;
    public int RopeDim { get; init; }
    public float RopeTheta { get; init; } = 10000000.0f;
    public IReadOnlyList<int>? RopeDimensionSections { get; init; }
    public int SsmConvKernel { get; init; }
    public int SsmInnerSize { get; init; }
    public int SsmStateSize { get; init; }
    public int SsmDtRank { get; init; }
    public int SsmGroupCount { get; init; }
    public int HyperConnectionCount { get; init; } = 4;
    public int HyperConnectionLowRank { get; init; } = 320;
    public int IndexerHeadCount { get; init; }
    public int IndexerKeyLength { get; init; }
    public int IndexerTopK { get; init; }
    public int IndexerKPool { get; init; }
    public IReadOnlyList<int>? CompressRatios { get; init; }
    public IReadOnlyList<int>? PleLayers { get; init; }
    public int PleNgramSize { get; init; }
    public int PleHeadsPerNgram { get; init; }
    public int PleConvKernel { get; init; }
    public int PleEosTokenId { get; init; }
    public int PleImageTokenId { get; init; }
    public int PleEmbeddingLengthPerLayer { get; init; }
    public IReadOnlyList<ulong>? PleLayerMultipliers { get; init; }
    public IReadOnlyList<uint>? PleHeadOffsets { get; init; }
    public IReadOnlyList<uint>? PleHeadVocabSizes { get; init; }
    public int FullAttentionInterval { get; init; } = 4;
    public IReadOnlyList<bool>? RecurrentLayers { get; init; }

    /// <summary>Whether layer <paramref name="layerIndex"/> is a recurrent (GDN) linear attention layer.</summary>
    public bool IsRecurrentLayer(int layerIndex)
    {
        if (RecurrentLayers != null && layerIndex < RecurrentLayers.Count)
        {
            return RecurrentLayers[layerIndex];
        }
        return (layerIndex + 1) % FullAttentionInterval != 0;
    }

    /// <summary>Whether layer <paramref name="layerIndex"/> has the PLE block injected.</summary>
    public bool IsPleLayer(int layerIndex)
    {
        if (PleLayers == null) return false;
        for (int i = 0; i < PleLayers.Count; i++)
        {
            if (PleLayers[i] == layerIndex) return true;
        }
        return false;
    }

    /// <summary>
    /// Reads <c>qwen4exp</c> metadata keys per <c>load_arch_hparams</c> (qwen4exp.cpp:26-170).
    /// </summary>
    public static Qwen4ExpHyperparams FromMetadata(IReadOnlyDictionary<string, object> metadata, int totalLayers)
    {
        const string arch = "qwen4exp";

        // Fail loud on RoPE scaling this port does not model (previously neither read nor refused).
        string? ropeScalingType = metadata.TryGetValue($"{arch}.rope.scaling.type", out var rst) ? rst?.ToString() : null;
        float ropeScalingFactor = GetFloat(metadata, $"{arch}.rope.scaling.factor", 1f);
        if ((ropeScalingType is not null && ropeScalingType is not ("none" or "linear" or ""))
            || (ropeScalingFactor != 0f && Math.Abs(ropeScalingFactor - 1f) > 1e-6f))
            throw new InvalidOperationException(
                $"qwen4exp rope.scaling (type='{ropeScalingType}', factor={ropeScalingFactor}) is not implemented; refusing to load rather than silently ignoring it.");

        var compressRatios = GetIntArray(metadata, $"{arch}.attention.compress_ratios")
            ?? GetIntArray(metadata, $"{arch}.attention.compress_ratio");
        // Per-layer ratios collapse to one pool size in this port; differing positive
        // ratios would silently change pooling, so refuse them by name.
        if (compressRatios is not null)
        {
            int firstPositive = compressRatios.FirstOrDefault(r => r > 0);
            if (compressRatios.Any(r => r > 0 && r != firstPositive))
                throw new InvalidOperationException(
                    $"qwen4exp attention.compress_ratios has differing positive values [{string.Join(",", compressRatios)}]; only a single pool size is implemented.");
        }

        int kpool = 0;
        if (compressRatios != null)
        {
            for (int i = 0; i < compressRatios.Count; i++)
            {
                int r = compressRatios[i];
                if (r > 0)
                {
                    kpool = r;
                    break;
                }
            }
        }

        var pleLayers = GetIntArray(metadata, $"{arch}.ple.layers");
        int pleNgramSize = GetInt(metadata, $"{arch}.ple.ngram_size");
        int pleHeadsPerNgram = GetInt(metadata, $"{arch}.ple.heads_per_ngram");
        int pleConvKernel = GetInt(metadata, $"{arch}.ple.conv_kernel");
        int pleEosTokenId = GetInt(metadata, $"{arch}.ple.eos_token_id");
        int pleImageTokenId = GetInt(metadata, $"{arch}.ple.image_token_id", pleEosTokenId);
        int pleEmbPerLayer = GetIntEither(metadata, $"{arch}.embedding_length_per_layer_input", $"{arch}.embedding_length_per_layer");

        var pleMultipliers = GetUlongArray(metadata, $"{arch}.ple.layer_multipliers");
        var pleOffsets = GetUintArray(metadata, $"{arch}.ple.head_offsets");
        var pleVocabSizes = GetUintArray(metadata, $"{arch}.ple.head_vocab_sizes");

        var recrLayers = GetBoolArray(metadata, $"{arch}.attention.recurrent_layers");
        int fullAttnInterval = GetInt(metadata, $"{arch}.full_attention_interval", 4);
        if (fullAttnInterval <= 0) fullAttnInterval = 4;

        return new Qwen4ExpHyperparams
        {
            EmbedDim = GetInt(metadata, $"{arch}.embedding_length", GetInt(metadata, "general.embedding_length", 2560)),
            NumHeads = GetInt(metadata, $"{arch}.attention.head_count", 32),
            NumHeadsKv = GetInt(metadata, $"{arch}.attention.head_count_kv", 8),
            HeadDim = GetInt(metadata, $"{arch}.attention.key_length", 128),
            NumLayer = totalLayers > 0 ? totalLayers : GetInt(metadata, $"{arch}.block_count", 48),
            VocabSize = GetInt(metadata, $"{arch}.vocab_size", 152064),
            ContextLength = GetInt(metadata, $"{arch}.context_length", 4096),

            NumLayerNextn = GetInt(metadata, $"{arch}.nextn_predict_layers"),
            ExpertFeedForwardLength = GetInt(metadata, $"{arch}.expert_feed_forward_length", 640),
            ExpertSharedFeedForwardLength = GetInt(metadata, $"{arch}.expert_shared_feed_forward_length"),
            ExpertCount = GetInt(metadata, $"{arch}.expert_count"),
            ExpertUsedCount = GetInt(metadata, $"{arch}.expert_used_count", 10),
            ExpertWeightsScale = GetFloat(metadata, $"{arch}.expert_weights_scale"),
            RmsNormEps = GetFloat(metadata, $"{arch}.attention.layer_norm_rms_epsilon", 1e-6f),
            RopeDim = GetInt(metadata, $"{arch}.rope.dimension_count",
                Math.Max(1, (int)(GetInt(metadata, $"{arch}.attention.key_length", 128) * GetFloat(metadata, $"{arch}.rope.partial_rotary_factor", 0.25f)))),
            RopeTheta = GetFloat(metadata, $"{arch}.rope.freq_base", 10000000.0f),
            RopeDimensionSections = GetIntArray(metadata, $"{arch}.rope.dimension_sections"),
            SsmConvKernel = GetInt(metadata, $"{arch}.ssm.conv_kernel", 4),
            SsmInnerSize = GetInt(metadata, $"{arch}.ssm.inner_size"),
            SsmStateSize = GetInt(metadata, $"{arch}.ssm.state_size", 128),
            SsmDtRank = GetInt(metadata, $"{arch}.ssm.time_step_rank"),
            SsmGroupCount = GetInt(metadata, $"{arch}.ssm.group_count"),
            HyperConnectionCount = GetInt(metadata, $"{arch}.hyper_connection.count", 4),
            HyperConnectionLowRank = GetInt(metadata, $"{arch}.hyper_connection.low_rank", 320),
            IndexerHeadCount = GetIntEither(metadata, $"{arch}.attention.indexer.head_count", $"{arch}.attention.indexer_head_count"),
            IndexerKeyLength = GetIntEither(metadata, $"{arch}.attention.indexer.key_length", $"{arch}.attention.indexer_key_length"),
            IndexerTopK = GetIntEither(metadata, $"{arch}.attention.indexer.top_k", $"{arch}.attention.indexer_top_k"),
            IndexerKPool = kpool,
            CompressRatios = compressRatios,
            PleLayers = pleLayers,
            PleNgramSize = pleNgramSize,
            PleHeadsPerNgram = pleHeadsPerNgram,
            PleConvKernel = pleConvKernel,
            PleEosTokenId = pleEosTokenId,
            PleImageTokenId = pleImageTokenId,
            PleEmbeddingLengthPerLayer = pleEmbPerLayer,
            PleLayerMultipliers = pleMultipliers,
            PleHeadOffsets = pleOffsets,
            PleHeadVocabSizes = pleVocabSizes,
            FullAttentionInterval = fullAttnInterval,
            RecurrentLayers = recrLayers,
        };
    }

    private static int GetInt(IReadOnlyDictionary<string, object> m, string key, int fallback = 0)
    {
        if (!m.TryGetValue(key, out var v)) return fallback;
        if (v is System.Collections.IList list) return list.Count > 0 ? Convert.ToInt32(list[0], System.Globalization.CultureInfo.InvariantCulture) : fallback;
        return Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture);
    }

    // Newer llama.cpp key names (dotted, e.g. attention.indexer.top_k) win; the older underscore names are the fallback.
    private static int GetIntEither(IReadOnlyDictionary<string, object> m, string newerKey, string olderKey) =>
        m.ContainsKey(newerKey) ? GetInt(m, newerKey) : GetInt(m, olderKey);

    private static float GetFloat(IReadOnlyDictionary<string, object> m, string key, float fallback = 0f) =>
        m.TryGetValue(key, out var v) ? Convert.ToSingle(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;

    private static IReadOnlyList<int>? GetIntArray(IReadOnlyDictionary<string, object> m, string key)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case IReadOnlyList<int> rl: return rl;
            case System.Collections.IList list:
            {
                var result = new int[list.Count];
                for (int i = 0; i < list.Count; i++) result[i] = Convert.ToInt32(list[i], System.Globalization.CultureInfo.InvariantCulture);
                return result;
            }
            default: return null;
        }
    }

    private static IReadOnlyList<bool>? GetBoolArray(IReadOnlyDictionary<string, object> m, string key)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case IReadOnlyList<bool> rl: return rl;
            case System.Collections.IList list:
            {
                var result = new bool[list.Count];
                for (int i = 0; i < list.Count; i++) result[i] = Convert.ToBoolean(list[i], System.Globalization.CultureInfo.InvariantCulture);
                return result;
            }
            default: return null;
        }
    }

    private static IReadOnlyList<uint>? GetUintArray(IReadOnlyDictionary<string, object> m, string key)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case IReadOnlyList<uint> rl: return rl;
            case System.Collections.IList list:
            {
                var result = new uint[list.Count];
                for (int i = 0; i < list.Count; i++) result[i] = Convert.ToUInt32(list[i], System.Globalization.CultureInfo.InvariantCulture);
                return result;
            }
            default: return null;
        }
    }

    private static IReadOnlyList<ulong>? GetUlongArray(IReadOnlyDictionary<string, object> m, string key)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case IReadOnlyList<ulong> rl: return rl;
            case System.Collections.IList list:
            {
                var result = new ulong[list.Count];
                for (int i = 0; i < list.Count; i++) result[i] = Convert.ToUInt64(list[i], System.Globalization.CultureInfo.InvariantCulture);
                return result;
            }
            default: return null;
        }
    }
}

/// <summary>
/// Implements Qwen4Exp's GatedResidual Hyper-Connections:
/// <c>build_hc_mix</c> and <c>build_hc_combine</c> (qwen4exp.cpp:314-398).
/// </summary>
public static class Qwen4ExpGatedResidual
{
    // Where the time of a mix on stored weights goes, for the profile (STINGRAY_Q4E_PROFILE=1).
    internal static readonly bool Timed = Environment.GetEnvironmentVariable("STINGRAY_Q4E_PROFILE") == "1";
    internal static readonly long[] PartTicks = new long[4];
    internal const int NormPart = 0, DownPart = 1, UpPart = 2, CollapsePart = 3;

    private static void AddPart(int part, ref long since)
    {
        if (!Timed) return;
        long now = Stopwatch.GetTimestamp();
        PartTicks[part] += now - since;
        since = now;
    }

    /// <summary>
    /// Performs grouped RMSNorm, low-rank bottleneck gating, stream averaging, and injection weight projection
    /// for a single token across <paramref name="hc"/> parallel residual streams.
    /// Ports <c>llama_model_qwen4exp::graph::build_hc_mix</c> (qwen4exp.cpp:314-368).
    /// </summary>
    /// <param name="x">Input 4-stream residual buffer of length <c>hc * embedDim</c>.</param>
    /// <param name="wNorm">Grouped RMSNorm gamma weights of length <c>hc * embedDim</c> (shape [embedDim, hc]).</param>
    /// <param name="wDown">Down projection weights of shape [hcLowRank, hc * embedDim] (row-major).</param>
    /// <param name="wUp">Up projection weights of shape [hc * embedDim, hcLowRank] (row-major).</param>
    /// <param name="wInject">Optional injection weights of shape [hc, hc * embedDim] (row-major). Can be empty for head norm.</param>
    /// <param name="mixed">Output span of length <c>embedDim</c> receiving the collapsed block input.</param>
    /// <param name="inject">Output span of length <c>hc</c> receiving per-stream injection weights (if wInject is provided).</param>
    /// <param name="hc">Number of parallel streams (typically 4).</param>
    /// <param name="embedDim">Hidden dimension per stream (e.g. 2560).</param>
    /// <param name="hcLowRank">Low-rank bottleneck rank (typically 320).</param>
    /// <param name="eps">RMSNorm epsilon.</param>
    // llama.cpp rounds the input of Q8_0 matmuls to the Q8 grid (Phase 0.2: HC mix 1.08% -> 0.005%).
    private const bool RoundActivations = true;

    /// <summary>Rounds each 32-wide block to the int8 grid (d = amax/127), as llama.cpp's Q8_1 activation does.</summary>
    public static void RoundToQ8Blocks(Span<float> x)
    {
        for (int b = 0; b < x.Length; b += 32)
        {
            int n = Math.Min(32, x.Length - b);
            float amax = 0f;
            for (int i = 0; i < n; i++) amax = MathF.Max(amax, MathF.Abs(x[b + i]));
            if (amax == 0f) continue;
            float d = amax / 127f;
            float inv = 1f / d;
            for (int i = 0; i < n; i++)
                x[b + i] = MathF.Round(x[b + i] * inv, MidpointRounding.AwayFromZero) * d;
        }
    }

    public static void Mix(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> wNorm,
        ReadOnlySpan<float> wDown,
        ReadOnlySpan<float> wUp,
        ReadOnlySpan<float> wInject,
        Span<float> mixed,
        Span<float> inject,
        int hc,
        int embedDim,
        int hcLowRank,
        float eps)
    {
        int hcDim = hc * embedDim;
        Span<float> xn = stackalloc float[hcDim <= 1024 ? hcDim : 0];
        float[]? rentedXn = null;
        if (xn.IsEmpty)
        {
            rentedXn = System.Buffers.ArrayPool<float>.Shared.Rent(hcDim);
            xn = rentedXn.AsSpan(0, hcDim);
        }

        try
        {
            // 1. Grouped RMSNorm: each stream c in [0, hc-1] is independently normalized over embedDim,
            // then elementwise multiplied by wNorm[c * embedDim .. (c+1)*embedDim - 1].
            GroupedNorm(x, wNorm, xn, hc, embedDim, eps);

            // 2. Low-rank bottleneck down-projection: lo = SiLU(wDown * xn * (1.0f / hc))
            Span<float> lo = stackalloc float[hcLowRank <= 512 ? hcLowRank : 0];
            float[]? rentedLo = null;
            float[]? rentedRounded = null;
            if (lo.IsEmpty)
            {
                rentedLo = System.Buffers.ArrayPool<float>.Shared.Rent(hcLowRank);
                lo = rentedLo.AsSpan(0, hcLowRank);
            }

            try
            {
                float invHc = 1.0f / hc;
                // Experiment (Phase 0.2): llama.cpp feeds Q8_0 matmuls a Q8_1-rounded activation.
                ReadOnlySpan<float> matIn = xn;
                if (RoundActivations)
                {
                    rentedRounded = System.Buffers.ArrayPool<float>.Shared.Rent(hcDim);
                    var rounded = rentedRounded.AsSpan(0, hcDim);
                    xn.CopyTo(rounded);
                    RoundToQ8Blocks(rounded);
                    matIn = rounded;
                }
                DownProject(wDown, matIn, lo, hcLowRank, hcDim, invHc);

                if (RoundActivations) RoundToQ8Blocks(lo);

                // 3. Up-projection: gate = wUp * lo (shape [hcDim])
                // Gating: gated = xn * sigmoid(gate)
                // Collapse: mixed[i] = (1 / hc) * sum_c gated[c, i]
                if (mixed.Length > embedDim) mixed.Slice(embedDim).Clear();
                UpProjectAndCollapse(wUp, lo, xn, mixed, hc, embedDim, hcLowRank, invHc);

                // 4. Injection weights projection: inject = wInject * xn (shape [hc])
                if (!wInject.IsEmpty && !inject.IsEmpty)
                {
                    for (int c = 0; c < hc; c++)
                    {
                        var injRow = wInject.Slice(c * hcDim, hcDim);
                        inject[c] = TensorPrimitives.Dot(injRow, matIn);
                    }
                }
            }
            finally
            {
                if (rentedLo != null) System.Buffers.ArrayPool<float>.Shared.Return(rentedLo);
                if (rentedRounded != null) System.Buffers.ArrayPool<float>.Shared.Return(rentedRounded);
            }
        }
        finally
        {
            if (rentedXn != null) System.Buffers.ArrayPool<float>.Shared.Return(rentedXn);
        }
    }

    /// <summary>Grouped RMSNorm of the HC mix: each stream normalised over embedDim, then scaled by its gamma slice.</summary>
    public static void GroupedNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> wNorm, Span<float> xn, int hc, int embedDim, float eps)
    {
        for (int c = 0; c < hc; c++)
        {
            var xc = x.Slice(c * embedDim, embedDim);
            var wc = wNorm.Slice(c * embedDim, embedDim);
            var xnc = xn.Slice(c * embedDim, embedDim);

            float sumSq = TensorPrimitives.SumOfSquares(xc);
            float invRms = 1.0f / MathF.Sqrt(sumSq / embedDim + eps);

            TensorPrimitives.Multiply(xc, invRms, xnc);
            TensorPrimitives.Multiply(xnc, wc, xnc);
        }
    }

    /// <summary>
    /// The HC mix on the stored weights (Q8_0 or BF16), with the activation rounded as ggml does for that weight type:
    /// Q8_0 blocks for Q8_0 (inside <see cref="SimdKernels.MatVecQ8_0"/>), BF16 for BF16. Reads 2-4x fewer bytes than
    /// <see cref="Mix"/>, which works on F32 copies of the weights. <paramref name="inject"/> is the raw dot, as in Mix.
    /// Scratch: <paramref name="xn"/> and <paramref name="gate"/> hc*embedDim, <paramref name="lo"/> hcLowRank,
    /// <paramref name="rounded"/> hc*embedDim.
    /// </summary>
    public static unsafe void MixStored(
        ReadOnlySpan<float> x, ReadOnlySpan<float> wNorm,
        byte* down, DType downType, byte* up, DType upType, byte* inj, DType injType,
        Span<float> mixed, Span<float> inject, int hc, int embedDim, int hcLowRank, float eps,
        Span<float> xn, Span<float> lo, Span<float> gate, Span<float> rounded)
    {
        int hcDim = hc * embedDim;
        long since = Timed ? Stopwatch.GetTimestamp() : 0;
        GroupedNorm(x, wNorm, xn, hc, embedDim, eps);
        AddPart(NormPart, ref since);

        // The newer layout stores [down ; inject] rows in one tensor. When inject directly follows down, one matvec over
        // hcLowRank + hc rows replaces a parallel 256-row one plus a serial 4-row one that quantised xn a second time.
        // Each row's dot is unchanged. lo must then hold hcLowRank + hc floats.
        bool fused = inj != null && !inject.IsEmpty && injType == downType && lo.Length >= hcLowRank + hc
            && inj == down + (long)hcLowRank * StoredRowBytes(downType, hcDim);
        if (fused)
        {
            StoredMatVec(down, downType, xn, lo.Slice(0, hcLowRank + hc), hcLowRank + hc, hcDim, rounded);
            lo.Slice(hcLowRank, hc).CopyTo(inject);
        }
        else
        {
            StoredMatVec(down, downType, xn, lo.Slice(0, hcLowRank), hcLowRank, hcDim, rounded);
        }
        float invHc = 1.0f / hc;
        ScaledSiluInPlace(lo.Slice(0, hcLowRank), invHc);
        AddPart(DownPart, ref since);

        StoredMatVec(up, upType, lo.Slice(0, hcLowRank), gate.Slice(0, hcDim), hcDim, hcLowRank, rounded);
        AddPart(UpPart, ref since);
        if (mixed.Length > embedDim) mixed.Slice(embedDim).Clear();
        GatedCollapse(xn, gate, mixed, hc, embedDim, invHc);
        AddPart(CollapsePart, ref since);

        if (!fused && inj != null && !inject.IsEmpty)
            StoredMatVec(inj, injType, xn, inject.Slice(0, hc), hc, hcDim, rounded);
    }

    private static int StoredRowBytes(DType type, int cols) => type == DType.BFloat16 ? cols * 2 : cols / 32 * 34;

    /// <summary>
    /// <see cref="MixStored"/> for <paramref name="tokens"/> tokens at once, bit-identical to calling it per token: the
    /// same activation rounding and the same per-row dot kernels (<see cref="MultiTokenMatVec"/>), each weight block read
    /// once for all tokens. Buffers are token-major: x, xn, gate and rounded hold tokens*hc*embedDim, lo tokens*hcLowRank,
    /// mixed tokens*embedDim, inject tokens*hc.
    /// </summary>
    /// <param name="inFloat">Leave the inputs of the products with Q8_0 weights in float: faster, but no longer bit-identical.</param>
    public static unsafe void MixStoredMulti(
        float[] x, ReadOnlySpan<float> wNorm,
        byte* down, DType downType, byte* up, DType upType, byte* inj, DType injType,
        float[] mixed, float[]? inject, int tokens, int hc, int embedDim, int hcLowRank, float eps,
        float[] xn, float[] lo, float[] gate, float[] rounded, bool inFloat = false)
    {
        int hcDim = hc * embedDim;
        // Per-token stages run as one parallel pass over the tokens (not one dispatch per token); each token's arithmetic
        // is the serial code's, so results are unchanged.
        long since = Timed ? Stopwatch.GetTimestamp() : 0;
        float[] wn = wNorm.ToArray();
        Parallel.For(0, tokens, t =>
            GroupedNorm(x.AsSpan(t * hcDim, hcDim), wn, xn.AsSpan(t * hcDim, hcDim), hc, embedDim, eps));
        AddPart(NormPart, ref since);

        // [down ; inject] stored as one tensor: one matvec over hcLowRank + hc rows, as MixStored does per token.
        bool fused = inj != null && inject != null && injType == downType
            && inj == down + (long)hcLowRank * StoredRowBytes(downType, hcDim);
        if (fused)
        {
            int r2 = hcLowRank + hc;
            var both = new float[tokens * r2];
            StoredMatVecMulti(down, downType, xn, both, tokens, r2, hcDim, rounded, inFloat);
            Parallel.For(0, tokens, t =>
            {
                both.AsSpan(t * r2, hcLowRank).CopyTo(lo.AsSpan(t * hcLowRank, hcLowRank));
                both.AsSpan(t * r2 + hcLowRank, hc).CopyTo(inject!.AsSpan(t * hc, hc));
            });
        }
        else
            StoredMatVecMulti(down, downType, xn, lo, tokens, hcLowRank, hcDim, rounded, inFloat);
        float invHc = 1.0f / hc;
        Parallel.For(0, tokens, t => ScaledSiluInPlace(lo.AsSpan(t * hcLowRank, hcLowRank), invHc));
        AddPart(DownPart, ref since);

        StoredMatVecMulti(up, upType, lo, gate, tokens, hcDim, hcLowRank, rounded, inFloat);
        AddPart(UpPart, ref since);
        if (tokens < SimdKernels.CpuThreads)
        {
            // Fewer tokens than threads (verify blocks): one pass over pieces of all tokens' rows, so no thread idles. Every
            // output is the same expression in the same order either way.
            int piece = Math.Max(64, embedDim * tokens / (2 * SimdKernels.CpuThreads) + 15 & ~15);
            int pieces = (embedDim + piece - 1) / piece;
            Parallel.For(0, tokens * pieces, j =>
            {
                int t = j / pieces, from = (j - t * pieces) * piece;
                GatedCollapseRange(xn.AsSpan(t * hcDim, hcDim), gate.AsSpan(t * hcDim, hcDim), mixed.AsSpan(t * embedDim, embedDim),
                    hc, embedDim, invHc, from, Math.Min(embedDim, from + piece));
            });
        }
        else
        {
            Parallel.For(0, tokens, t =>
                GatedCollapseSerial(xn.AsSpan(t * hcDim, hcDim), gate.AsSpan(t * hcDim, hcDim), mixed.AsSpan(t * embedDim, embedDim), hc, embedDim, invHc));
        }
        AddPart(CollapsePart, ref since);

        if (!fused && inj != null && inject != null)
            StoredMatVecMulti(inj, injType, xn, inject, tokens, hc, hcDim, rounded, inFloat);
    }

    /// <summary>lo[r] = SiLU(lo[r] * invHc), the low-rank activation of the HC mix.</summary>
    private static void ScaledSiluInPlace(Span<float> lo, float invHc)
    {
        for (int r = 0; r < lo.Length; r++)
        {
            float dot = lo[r] * invHc;
            lo[r] = dot * (1.0f / (1.0f + MathF.Exp(-dot)));
        }
    }

    /// <summary><see cref="GatedCollapse"/> on the calling thread, for callers that parallelise over tokens.</summary>
    private static void GatedCollapseSerial(ReadOnlySpan<float> xn, ReadOnlySpan<float> gate, Span<float> mixed, int hc, int embedDim, float invHc) =>
        GatedCollapseRange(xn, gate, mixed, hc, embedDim, invHc, 0, embedDim);

    private static void GatedCollapseRange(ReadOnlySpan<float> xn, ReadOnlySpan<float> gate, Span<float> mixed, int hc, int embedDim, float invHc,
        int from, int to)
    {
        for (int i = from; i < to; i++)
        {
            float acc = 0f;
            for (int c = 0; c < hc; c++)
            {
                int k = c * embedDim + i;
                acc += xn[k] * (1.0f / (1.0f + MathF.Exp(-gate[k]))) * invHc;
            }
            mixed[i] = acc;
        }
    }

    /// <summary>
    /// mixed[i] = sum over streams c (in order) of xn[c, i] * sigmoid(gate[c, i]) * invHc. Split over i across threads
    /// (hc * embedDim exps per call, 80 calls per decode token); each output is computed exactly as serially.
    /// </summary>
    private static unsafe void GatedCollapse(ReadOnlySpan<float> xn, ReadOnlySpan<float> gate, Span<float> mixed, int hc, int embedDim, float invHc)
    {
        fixed (float* pxn = xn, pg = gate, pm = mixed)
        {
            float* x = pxn, g = pg, m = pm;
            ParallelRows(embedDim, (i0, i1) =>
            {
                for (int i = i0; i < i1; i++)
                {
                    float acc = 0f;
                    for (int c = 0; c < hc; c++)
                    {
                        int k = c * embedDim + i;
                        acc += x[k] * (1.0f / (1.0f + MathF.Exp(-g[k]))) * invHc;
                    }
                    m[i] = acc;
                }
            });
        }
    }

    private static unsafe void StoredMatVecMulti(byte* w, DType type, float[] input, float[] output, int tokens, int rows, int cols, float[] scratch, bool inFloat)
    {
        fixed (float* pOut = output)
        {
            if (type == DType.BFloat16)
            {
                Parallel.For(0, tokens, t =>
                {
                    for (int i = t * cols, e = i + cols; i < e; i++) scratch[i] = RoundToBf16(input[i]);
                });
                fixed (float* pIn = scratch) MultiTokenMatVec.MatVec(pOut, w, pIn, tokens, rows, cols, type);
            }
            else
            {
                fixed (float* pIn = input)
                    if (inFloat && PackedSgemmF32.CanGemmQuant(type, cols)) PackedSgemmF32.GemmQuant(pOut, pIn, w, type, tokens, rows, cols);
                    else MultiTokenMatVec.MatVec(pOut, w, pIn, tokens, rows, cols, type);
            }
        }
    }

    /// <summary>True when <see cref="MixStored"/> handles this weight type.</summary>
    public static bool IsStoredMixType(DType t) => t is DType.Q8_0 or DType.BFloat16;

    private static unsafe void StoredMatVec(byte* w, DType type, ReadOnlySpan<float> input, Span<float> output, int rows, int cols, Span<float> scratch)
    {
        fixed (float* pOut = output)
        {
            if (type == DType.BFloat16)
            {
                // ggml converts the activation to BF16 for a BF16 matmul (vec_dot_type), round to nearest even.
                var r = scratch.Slice(0, cols);
                for (int i = 0; i < cols; i++) r[i] = RoundToBf16(input[i]);
                fixed (float* pIn = r) SimdKernels.MatVecBF16(pOut, w, pIn, rows, cols);
            }
            else
            {
                fixed (float* pIn = input) SimdKernels.MatVecQ8_0(pOut, w, pIn, rows, cols);
            }
        }
    }

    /// <summary>fp32 -> bf16 -> fp32 with ggml_compute_fp32_to_bf16's rounding (nearest even, NaN kept quiet).</summary>
    public static float RoundToBf16(float f)
    {
        uint u = BitConverter.SingleToUInt32Bits(f);
        if ((u & 0x7fffffff) > 0x7f800000) return BitConverter.UInt32BitsToSingle(((u >> 16) | 64) << 16);
        uint h = (u + (0x7fff + ((u >> 16) & 1))) >> 16;
        return BitConverter.UInt32BitsToSingle(h << 16);
    }

    private const int MinRowsPerBlock = 32;

    /// <summary>
    /// lo[r] = SiLU(dot(wDown[r], x) * invHc). Rows are split across threads; each row is the same single
    /// <see cref="TensorPrimitives.Dot(ReadOnlySpan{float}, ReadOnlySpan{float})"/> as a serial loop, so results are
    /// bit-identical to it. Decode spent ~60 ms per token in the serial HC mixes (2026-12-10 profile).
    /// </summary>
    private static unsafe void DownProject(ReadOnlySpan<float> wDown, ReadOnlySpan<float> x, Span<float> lo, int rows, int cols, float invHc)
    {
        fixed (float* pw = wDown, px = x, plo = lo)
        {
            float* w = pw, xi = px, o = plo;
            ParallelRows(rows, (r0, r1) =>
            {
                var xs = new ReadOnlySpan<float>(xi, cols);
                for (int r = r0; r < r1; r++)
                {
                    float dot = TensorPrimitives.Dot(new ReadOnlySpan<float>(w + (long)r * cols, cols), xs) * invHc;
                    // SiLU(dot) = dot * sigmoid(dot)
                    float sig = 1.0f / (1.0f + MathF.Exp(-dot));
                    o[r] = dot * sig;
                }
            });
        }
    }

    /// <summary>
    /// mixed[i] = sum over streams c (in order 0..hc-1) of xn[c, i] * sigmoid(dot(wUp[c, i], lo)) * invHc. Split over i,
    /// with the stream loop inside, so each output adds its terms in the same order as the serial loop did.
    /// </summary>
    private static unsafe void UpProjectAndCollapse(
        ReadOnlySpan<float> wUp, ReadOnlySpan<float> lo, ReadOnlySpan<float> xn, Span<float> mixed,
        int hc, int embedDim, int hcLowRank, float invHc)
    {
        fixed (float* pw = wUp, plo = lo, pxn = xn, pm = mixed)
        {
            float* w = pw, l = plo, xv = pxn, m = pm;
            ParallelRows(embedDim, (i0, i1) =>
            {
                var los = new ReadOnlySpan<float>(l, hcLowRank);
                for (int i = i0; i < i1; i++)
                {
                    float acc = 0f;
                    for (int c = 0; c < hc; c++)
                    {
                        int k = c * embedDim + i;
                        float gVal = TensorPrimitives.Dot(new ReadOnlySpan<float>(w + (long)k * hcLowRank, hcLowRank), los);
                        float sig = 1.0f / (1.0f + MathF.Exp(-gVal));
                        float gated = xv[k] * sig;
                        acc += gated * invHc;
                    }
                    m[i] = acc;
                }
            });
        }
    }

    private static void ParallelRows(int rows, Action<int, int> body)
    {
        int blocks = Math.Min(Math.Max(1, rows / MinRowsPerBlock), Math.Max(1, SimdKernels.CpuThreads * 4));
        if (blocks <= 1) { body(0, rows); return; }
        int chunk = (rows + blocks - 1) / blocks;
        SimdKernels.ParallelForCapped(0, (rows + chunk - 1) / chunk, b => body(b * chunk, Math.Min(rows, (b + 1) * chunk)));
    }

    /// <summary>
    /// Combines the sub-block output into the multi-stream residual with 2*sigmoid learned per-stream injection.
    /// Ports <c>llama_model_qwen4exp::graph::build_hc_combine</c> (qwen4exp.cpp:370-398).
    /// </summary>
    /// <param name="residual">4-stream residual buffer of length <c>hc * embedDim</c>, updated in place.</param>
    /// <param name="blockOut">Output from token mixer (attention/GDN) or MoE of length <c>embedDim</c>.</param>
    /// <param name="inject">Per-stream injection weights of length <c>hc</c>.</param>
    /// <param name="hc">Number of streams (4).</param>
    /// <param name="embedDim">Hidden dimension per stream (2560).</param>
    public static void Combine(
        Span<float> residual,
        ReadOnlySpan<float> blockOut,
        ReadOnlySpan<float> inject,
        int hc,
        int embedDim)
    {
        float invHc = 1.0f / hc;
        for (int c = 0; c < hc; c++)
        {
            // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
            float w = 2.0f / (1.0f + MathF.Exp(-inject[c] * invHc));
            var streamResidual = residual.Slice(c * embedDim, embedDim);
            int i = 0;
            if (System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated)
            {
                // Multiply, then add, per element (no FMA): the same two roundings as the scalar loop.
                var wv = System.Runtime.Intrinsics.Vector256.Create(w);
                ref float r0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(streamResidual);
                ref float b0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(blockOut);
                for (; i + 8 <= embedDim; i += 8)
                {
                    var prod = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref b0, (nuint)i) * wv;
                    (System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r0, (nuint)i) + prod).StoreUnsafe(ref r0, (nuint)i);
                }
            }
            for (; i < embedDim; i++)
            {
                streamResidual[i] += blockOut[i] * w;
            }
        }
    }
}

/// <summary>
/// Implements Qwen4Exp's Per-Layer Embedding (PLE) n-gram block:
/// signed-sqrt query-key gating, broadcast value norm, and dilated depthwise causal 1D conv.
/// Ports <c>llama_model_qwen4exp::graph::build_ple</c> (qwen4exp.cpp:1390-1478).
/// </summary>
public static class Qwen4ExpPle
{
    /// <summary>
    /// Computes the per-stream signed square root dot-product gate:
    /// <c>s = sum(key * query) / sqrt(embedDim); gate = sigmoid(sgn(s) * sqrt(|s|))</c>.
    /// (qwen4exp.cpp:1410-1416).
    /// </summary>
    public static void ComputePleGate(
        ReadOnlySpan<float> key,
        ReadOnlySpan<float> query,
        Span<float> gate,
        int hc,
        int embedDim)
    {
        float invSqrtD = 1.0f / MathF.Sqrt(embedDim);
        for (int c = 0; c < hc; c++)
        {
            var kc = key.Slice(c * embedDim, embedDim);
            var qc = query.Slice(c * embedDim, embedDim);
            float dot = TensorPrimitives.Dot(kc, qc) * invSqrtD;
            float mag = MathF.Sqrt(Math.Max(MathF.Abs(dot), 1e-6f));
            float sgn = dot >= 0 ? 1.0f : -1.0f;
            float gVal = sgn * mag;
            gate[c] = 1.0f / (1.0f + MathF.Exp(-gVal));
        }
    }

    /// <summary>
    /// Applies grouped RMSNorm to a [hc * embedDim] vector with weights [embedDim, hc].
    /// </summary>
    public static void GroupedRmsNorm(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        Span<float> output,
        int hc,
        int embedDim,
        float eps)
    {
        for (int c = 0; c < hc; c++)
        {
            var inSlice = input.Slice(c * embedDim, embedDim);
            var wSlice = weight.Slice(c * embedDim, embedDim);
            var outSlice = output.Slice(c * embedDim, embedDim);

            float sumSq = TensorPrimitives.SumOfSquares(inSlice);
            float invRms = 1.0f / MathF.Sqrt(sumSq / embedDim + eps);

            TensorPrimitives.Multiply(inSlice, invRms, outSlice);
            TensorPrimitives.Multiply(outSlice, wSlice, outSlice);
        }
    }

    /// <summary>
    /// Executes a single dilated causal step over the depthwise 1D conv buffer:
    /// <c>conv_out = SiLU(sum_k history(t - (kern-1-k)*dilation) * w_k)</c>.
    /// (qwen4exp.cpp:1430-1474).
    /// </summary>
    /// <summary>
    /// GGUF stores ple_conv1d.weight as [channel][tap] (tap innermost). StepDilatedConv reads [tap][channel].
    /// </summary>
    public static void TransposeConvWeights(ReadOnlySpan<float> src, int channels, int kernelSize, Span<float> dst)
    {
        for (int c = 0; c < channels; c++)
            for (int k = 0; k < kernelSize; k++)
                dst[k * channels + c] = src[c * kernelSize + k];
    }

    public static void StepDilatedConv(
        ReadOnlySpan<float> historyBuffer,
        ReadOnlySpan<float> convWeights,
        Span<float> convOut,
        int hcDim,
        int kernelSize,
        int dilation,
        int totalHistorySlots)
    {
        // totalHistorySlots >= (kernelSize - 1) * dilation + 1 (the current token is at index totalHistorySlots - 1)
        int hist = (kernelSize - 1) * dilation;
        convOut.Clear();

        for (int k = 0; k < kernelSize; k++)
        {
            int tapOffset = hist - (kernelSize - 1 - k) * dilation;
            var pastSlot = historyBuffer.Slice(tapOffset * hcDim, hcDim);
            var wk = convWeights.Slice(k * hcDim, hcDim);

            for (int i = 0; i < hcDim; i++)
            {
                convOut[i] += pastSlot[i] * wk[i];
            }
        }

        // SiLU activation: x * sigmoid(x)
        for (int i = 0; i < hcDim; i++)
        {
            float v = convOut[i];
            convOut[i] = v / (1.0f + MathF.Exp(-v));
        }
    }
}

/// <summary>
/// Implements QSA (Qwen Sparse Attention) indexer key pooling, scoring, top-k block selection,
/// and gated Q projection (qwen4exp.cpp:744-844, 960-1030).
/// </summary>
public static class Qwen4ExpQsa
{
    /// <summary>
    /// Pools <paramref name="kpool"/> consecutive raw indexer keys by their arithmetic mean,
    /// applies RMSNorm, and prepares the pooled key vector for indexer scoring.
    /// (qwen4exp.cpp:777-785).
    /// </summary>
    public static void PoolIndexerKeys(
        ReadOnlySpan<float> blockKeys,
        ReadOnlySpan<float> normWeight,
        Span<float> pooledKey,
        int kpool,
        int idxDim,
        float eps)
    {
        pooledKey.Clear();
        float invKpool = 1.0f / kpool;

        for (int i = 0; i < kpool; i++)
        {
            var key_i = blockKeys.Slice(i * idxDim, idxDim);
            for (int d = 0; d < idxDim; d++)
            {
                pooledKey[d] += key_i[d] * invKpool;
            }
        }

        // RMSNorm
        float sumSq = TensorPrimitives.SumOfSquares(pooledKey);
        float invRms = 1.0f / MathF.Sqrt(sumSq / idxDim + eps);
        TensorPrimitives.Multiply(pooledKey, invRms, pooledKey);
        TensorPrimitives.Multiply(pooledKey, normWeight, pooledKey);
    }

    /// <summary>
    /// Computes the unweighted multi-head indexer score for a single query token against one pooled block:
    /// <c>score = (1 / sqrt(idxDim)) * sum_h ReLU(Q_h . K_pool)</c>.
    /// (qwen4exp.cpp:815-827).
    /// </summary>
    public static float ComputeBlockScore(
        ReadOnlySpan<float> queryMultiHead,
        ReadOnlySpan<float> pooledKey,
        int numIndexerHeads,
        int idxDim)
    {
        float scoreSum = 0f;
        float invSqrtD = 1.0f / MathF.Sqrt(idxDim);

        for (int h = 0; h < numIndexerHeads; h++)
        {
            var qh = queryMultiHead.Slice(h * idxDim, idxDim);
            float dot = TensorPrimitives.Dot(qh, pooledKey);
            if (dot > 0f) scoreSum += dot;
        }

        return scoreSum * invSqrtD;
    }

    /// <summary>
    /// Splits the interleaved Q projection [q | gate] per head, applying RMSNorm to Q and exposing the gate.
    /// (qwen4exp.cpp:967-994).
    /// </summary>
    public static void SplitAndNormQGated(
        ReadOnlySpan<float> qFull,
        ReadOnlySpan<float> qNormWeight,
        Span<float> qOut,
        Span<float> gateOut,
        int numHeads,
        int headDim,
        float eps)
    {
        int doubleHeadDim = headDim * 2;
        for (int h = 0; h < numHeads; h++)
        {
            var src = qFull.Slice(h * doubleHeadDim, doubleHeadDim);
            var qHead = src.Slice(0, headDim);
            var gHead = src.Slice(headDim, headDim);

            var qDst = qOut.Slice(h * headDim, headDim);
            var gDst = gateOut.Slice(h * headDim, headDim);

            // RMSNorm on Q
            float sumSq = TensorPrimitives.SumOfSquares(qHead);
            float invRms = 1.0f / MathF.Sqrt(sumSq / headDim + eps);
            TensorPrimitives.Multiply(qHead, invRms, qDst);
            TensorPrimitives.Multiply(qDst, qNormWeight, qDst);

            gHead.CopyTo(gDst);
        }
    }

    /// <summary>
    /// Applies the sigmoid gate to the multi-head attention output:
    /// <c>attnOut = attnOut * sigmoid(gate)</c>.
    /// (qwen4exp.cpp:1025-1030).
    /// </summary>
    public static void ApplyAttentionGate(Span<float> attnOut, ReadOnlySpan<float> gate)
    {
        for (int i = 0; i < attnOut.Length; i++)
        {
            float sig = 1.0f / (1.0f + MathF.Exp(-gate[i]));
            attnOut[i] *= sig;
        }
    }

    /// <summary>
    /// Selects the <paramref name="topKPoolCount"/> highest-scoring pool blocks and writes their indices, in ascending
    /// order, to <paramref name="selectedPoolIndices"/>; returns how many were written. The caller only uses the set.
    /// <para>
    /// The set is exactly the one <see cref="SelectTopKPoolsBySelectionSort"/> picks. That selection sort made
    /// topKPoolCount passes over every pool, per token and per QSA layer: 512 passes over 8,192 pools at 33k context,
    /// most of the long-context prompt time (2026-12-11). Here the cut score comes from one sort of a copy; every pool
    /// above it is in, and when the pools equal to it all fit, they are in too. Only when ties straddle the cut, or a
    /// score is NaN, does the old selection run, because which tied pools it keeps depends on its swap order.
    /// </para>
    /// </summary>
    public static int SelectTopKPools(
        ReadOnlySpan<float> poolScores,
        int topKPoolCount,
        Span<int> selectedPoolIndices)
    {
        int totalPools = poolScores.Length;
        if (totalPools == 0) return 0;
        if (totalPools <= topKPoolCount)
        {
            for (int i = 0; i < totalPools; i++) selectedPoolIndices[i] = i;
            return totalPools;
        }

        float[] sorted = System.Buffers.ArrayPool<float>.Shared.Rent(totalPools);
        try
        {
            var copy = sorted.AsSpan(0, totalPools);
            poolScores.CopyTo(copy);
            for (int i = 0; i < totalPools; i++)
                if (float.IsNaN(copy[i])) return SelectTopKPoolsBySelectionSort(poolScores, topKPoolCount, selectedPoolIndices);
            copy.Sort();
            float cut = copy[totalPools - topKPoolCount];

            int above = 0, at = 0;
            for (int i = 0; i < totalPools; i++)
            {
                float s = poolScores[i];
                if (s > cut) above++;
                else if (s == cut) at++;
            }
            if (above + at != topKPoolCount)
                return SelectTopKPoolsBySelectionSort(poolScores, topKPoolCount, selectedPoolIndices);

            int n = 0;
            for (int i = 0; i < totalPools; i++)
                if (poolScores[i] >= cut) selectedPoolIndices[n++] = i;
            return n;
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(sorted);
        }
    }

    /// <summary>
    /// The original top-k selection: a partial selection sort (strict greater-than, first maximum wins, swap into
    /// place). Kept as the reference for <see cref="SelectTopKPools"/> and as its path when ties straddle the cut.
    /// </summary>
    public static int SelectTopKPoolsBySelectionSort(
        ReadOnlySpan<float> poolScores,
        int topKPoolCount,
        Span<int> selectedPoolIndices)
    {
        int totalPools = poolScores.Length;
        if (totalPools == 0) return 0;
        if (totalPools <= topKPoolCount)
        {
            for (int i = 0; i < totalPools; i++) selectedPoolIndices[i] = i;
            return totalPools;
        }

        // Partial selection: pick topKPoolCount highest scores
        int[] indexArray = System.Buffers.ArrayPool<int>.Shared.Rent(totalPools);
        Span<int> indices = indexArray.AsSpan(0, totalPools);
        for (int i = 0; i < totalPools; i++) indices[i] = i;

        // Simple selection sort for topK
        for (int i = 0; i < topKPoolCount; i++)
        {
            int maxIdx = i;
            float maxScore = poolScores[indices[i]];
            for (int j = i + 1; j < totalPools; j++)
            {
                float s = poolScores[indices[j]];
                if (s > maxScore)
                {
                    maxScore = s;
                    maxIdx = j;
                }
            }
            if (maxIdx != i)
            {
                (indices[i], indices[maxIdx]) = (indices[maxIdx], indices[i]);
            }
            selectedPoolIndices[i] = indices[i];
        }

        System.Buffers.ArrayPool<int>.Shared.Return(indexArray);
        return topKPoolCount;
    }
}

/// <summary>
/// 4-section IMRoPE (Interleaved M-RoPE) rotary embeddings for Qwen4Exp QSA and indexer.
/// Integrates with Stingray's partial NEOX RoPE kernels and avoids cyclic section wrapping.
/// </summary>
public static class Qwen4ExpRope
{
    /// <summary>
    /// Computes which M-RoPE section (0, 1, 2, or 3) corresponds to dimension pair <paramref name="pair"/>.
    /// Section 3 or any pair beyond the section sum is unrotated (position 0 / identity).
    /// </summary>
    public static int GetMropeComponent(int pair, IReadOnlyList<int>? sections)
    {
        if (sections == null || sections.Count == 0) return 0;
        int s0 = sections[0];
        int s1 = sections.Count > 1 ? sections[1] : 0;
        int s2 = sections.Count > 2 ? sections[2] : 0;
        int s3 = sections.Count > 3 ? sections[3] : 0;
        int total = s0 + s1 + s2 + s3;
        if (total <= 0) return 0;
        if (pair >= total) return 3; // Beyond section boundary: strictly unrotated!

        int sector = pair;
        if (sector % 3 == 1 && sector < 3 * s1) return 1;
        if (sector % 3 == 2 && sector < 3 * s2) return 2;
        if (sector % 3 == 0 && sector < 3 * s0) return 0;
        return 3;
    }

    /// <summary>
    /// Applies 4-section IMRoPE rotation to <paramref name="vec"/> in place.
    /// Rotates only the first <paramref name="ropeDim"/> dimensions using SimdKernels.ApplyRoPECachedNeoxPartial.
    /// </summary>
    public static unsafe void ApplyImRope(
        Span<float> vec,
        int pos,
        int numHeads,
        int headDim,
        IReadOnlyList<int>? sections,
        int ropeDim = 0,
        float ropeTheta = 10000000.0f)
        => ApplyImRope(vec, pos, pos, pos, numHeads, headDim, sections, ropeDim, ropeTheta);

    /// <summary>
    /// IMRoPE with one position per M-RoPE component: <paramref name="posT"/> for section 0 (time),
    /// <paramref name="posY"/> for section 1 (row), <paramref name="posX"/> for section 2 (column). Section 3 is unrotated.
    /// Text tokens pass the same value for all three, which gives the single-position result.
    /// </summary>
    public static unsafe void ApplyImRope(
        Span<float> vec,
        int posT,
        int posY,
        int posX,
        int numHeads,
        int headDim,
        IReadOnlyList<int>? sections,
        int ropeDim = 0,
        float ropeTheta = 10000000.0f)
    {
        if (headDim <= 0 || (headDim & 1) != 0) return;
        if (ropeDim <= 0 || ropeDim > headDim) ropeDim = headDim;
        int halfRope = ropeDim / 2;

        Span<float> cosTab = stackalloc float[halfRope];
        Span<float> sinTab = stackalloc float[halfRope];

        for (int i = 0; i < halfRope; i++)
        {
            int comp = GetMropeComponent(i, sections);
            float p = comp switch
            {
                0 => posT,
                1 => posY,
                2 => posX,
                _ => 0f // component 3 / unrotated
            };
            float angle = p * MathF.Pow(ropeTheta, -2f * i / ropeDim);
            cosTab[i] = MathF.Cos(angle);
            sinTab[i] = MathF.Sin(angle);
        }

        fixed (float* pVec = vec, pCos = cosTab, pSin = sinTab)
        {
            if (ropeDim < headDim)
            {
                SimdKernels.ApplyRoPECachedNeoxPartial(pVec, pCos, pSin, numHeads, headDim, ropeDim);
            }
            else
            {
                SimdKernels.ApplyRoPECachedNeox(pVec, pCos, pSin, numHeads, headDim);
            }
        }
    }
}

/// <summary>
/// Maintains token sequence history and computes multi-head PLE n-gram table row indices.
/// Heads are partitioned by n-gram length (n = 2 .. ngramSize).
/// Missing predecessors before sequence start or cut off by intervening EOS tokens pad to eosTokenId.
/// </summary>
public sealed class Qwen4ExpPleHasher
{
    private readonly int _ngramSize;
    private readonly int _headsPerNgram;
    private readonly int _eosTokenId;
    private readonly ulong[] _multipliers;
    private readonly uint[] _headOffsets;
    private readonly uint[] _headVocabSizes;
    private readonly List<int> _tokenHistory = new();

    public Qwen4ExpPleHasher(Qwen4ExpHyperparams hp)
    {
        _ngramSize = hp.PleNgramSize > 0 ? hp.PleNgramSize : 3;
        _eosTokenId = hp.PleEosTokenId;
        _multipliers = hp.PleLayerMultipliers != null ? hp.PleLayerMultipliers.ToArray() : [1UL, 10007UL, 1000003UL];
        _headOffsets = hp.PleHeadOffsets != null ? hp.PleHeadOffsets.ToArray() : [0U];
        _headVocabSizes = hp.PleHeadVocabSizes != null ? hp.PleHeadVocabSizes.ToArray() : [65536U];

        int totalHeads = _headOffsets.Length;
        int numNgramGroups = Math.Max(1, _ngramSize - 1);
        _headsPerNgram = hp.PleHeadsPerNgram > 0 ? hp.PleHeadsPerNgram : totalHeads / numNgramGroups;
        if (_headsPerNgram <= 0) _headsPerNgram = totalHeads;
    }

    public int NumHeads => _headOffsets.Length;
    public int NgramSize => _ngramSize;
    public int HeadsPerNgram => _headsPerNgram;
    public int EosTokenId => _eosTokenId;

    public void PushToken(int token)
    {
        _tokenHistory.Add(token);
    }

    public void PushTokens(ReadOnlySpan<int> tokens)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            _tokenHistory.Add(tokens[i]);
        }
    }

    public void Reset() => _tokenHistory.Clear();

    /// <summary>Tokens in the history. Each one costs an int in every copy of this hasher.</summary>
    public int HistoryLength => _tokenHistory.Count;

    /// <summary>The token history, oldest first (saved with a sequence's state).</summary>
    internal IReadOnlyList<int> History => _tokenHistory;

    private Qwen4ExpPleHasher(Qwen4ExpPleHasher source)
    {
        _ngramSize = source._ngramSize;
        _headsPerNgram = source._headsPerNgram;
        _eosTokenId = source._eosTokenId;
        _multipliers = source._multipliers;   // immutable tables, shared
        _headOffsets = source._headOffsets;
        _headVocabSizes = source._headVocabSizes;
        _tokenHistory.AddRange(source._tokenHistory);
    }

    /// <summary>Copy with its own token history; the constant tables are shared.</summary>
    public Qwen4ExpPleHasher Clone() => new(this);

    /// <summary>
    /// Computes row indices in the PLE table for each head at the current token position.
    /// Heads are partitioned by n-gram length (n = 2 .. ngramSize).
    /// </summary>
    public void ComputeRowIndices(Span<long> outRowIndices)
    {
        int totalHeads = _headOffsets.Length;
        int histLen = _tokenHistory.Count;
        int t = histLen - 1;

        int currentTok = t >= 0 ? _tokenHistory[t] : _eosTokenId;

        for (int n = 2; n <= _ngramSize; n++)
        {
            int baseHead = (n - 2) * _headsPerNgram;
            if (baseHead >= totalHeads) break;
            int countInGroup = Math.Min(_headsPerNgram, totalHeads - baseHead);

            ulong hash = 0;
            bool truncatedByEos = false;

            for (int k = 0; k < n; k++)
            {
                ulong tokVal;
                if (k == 0)
                {
                    tokVal = (ulong)currentTok;
                }
                else
                {
                    int predIdx = t - k;
                    if (predIdx < 0 || truncatedByEos)
                    {
                        tokVal = (ulong)_eosTokenId;
                    }
                    else
                    {
                        int predTok = _tokenHistory[predIdx];
                        if (predTok == _eosTokenId)
                        {
                            truncatedByEos = true;
                        }
                        tokVal = (ulong)predTok;
                    }
                }

                ulong mult = k < _multipliers.Length ? _multipliers[k] : 1UL;
                ulong prod = unchecked(tokVal * mult);
                hash = k == 0 ? prod : (hash ^ prod);
            }

            for (int i = 0; i < countInGroup; i++)
            {
                int h = baseHead + i;
                uint vocabSize = h < _headVocabSizes.Length && _headVocabSizes[h] > 0 ? _headVocabSizes[h] : 65536U;
                uint offset = h < _headOffsets.Length ? _headOffsets[h] : 0U;
                long row = offset + (long)(hash % vocabSize);
                outRowIndices[h] = row;
            }
        }
    }
}

