using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Shared qwen4exp forward pass for Qwen4 and Qwen 3.8 Flash Next checkpoints.
/// Layer counts, attention layout, expert counts and PLE configuration are read from
/// checkpoint metadata. Qwen4-35B-A3B uses 40 layers and 256 experts.
/// CPU/GGUF execution has checkpoint coverage. SafeTensors and Vulkan paths remain
/// experimental pending the validation tracked in the Qwen4 open work plan.
/// </summary>
public sealed unsafe partial class Qwen4ExpForwardPass : IForwardPass, IConversationStateHost
{
    private readonly IModelTensorSource _model;
    private readonly Qwen4RepackedGateCache? _repackedGates;
    private readonly Qwen4ExpHyperparams _hp;
    private readonly Qwen4ExpTensorSet _tensors;
    // Dequantized copies of the small "control" tensors AsFloatSpan serves (norm weights, HC
    // gate/down/up projections, SSM/GDN scalars, conv kernels) -- these are all small per-layer
    // tensors, not the large MoE expert matrices (those go through DType-aware MatVec dispatch
    // elsewhere, not this cache), so caching every one of them as F32 is bounded (a few GB at
    // most across 48 layers) and safe on this machine's RAM even for the full paged 72.5 GB model.
    // Keyed by the tensor's raw data pointer, which is stable for the model's lifetime (backed by
    // GgufModel's mmap).
    private readonly Dictionary<nint, float[]> _dequantCache = new();
    private readonly Dictionary<nint, float[]> _convWeightTransposeCache = new();
    private readonly bool _q4eDebug = Environment.GetEnvironmentVariable("STINGRAY_Q4E_DEBUG") == "1";
    // Diagnostic dump of l_last-N and result_output at one position (see Phase 0.2 of the Qwen plan).
    private readonly string? _dumpDir = Environment.GetEnvironmentVariable("STINGRAY_Q4E_DUMP_DIR");
    private readonly int _dumpPos = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_DUMP_POS"), out int p) ? p : -1;
    private bool _dumpActive;
    // Noise probe (Phase 0.2): relative embedding perturbation, 0 by default.
    private static readonly float PerturbEps = float.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_PERTURB_EPS"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float pe) ? pe : 0f;
    // Phase 0.2 experiment: ssm_out as an f32 dot instead of the quantised MatVec. Off by default.
    private static readonly bool SsmOutF32Experiment = Environment.GetEnvironmentVariable("STINGRAY_Q4E_SSMOUT_F32") == "1";
    // Phase 0.2 experiment: routed experts as dequantised f32 dots. Off by default.
    private static readonly bool ExpertF32Experiment = Environment.GetEnvironmentVariable("STINGRAY_Q4E_EXPERT_F32") == "1";
    private double[]? _layerSumAccum;
    private double[]? _hcCombine0Accum;
    private double[]? _linearAttnOut0Accum;
    private double[]? _alphaAccum;
    private double[]? _betaAccum;
    private double[]? _qAccum;
    private double[]? _kAccum;
    private double[]? _vAccum;
    private double[]? _qkvRawAccum;
    private double[]? _convRawAccum;
    private double[]? _convSiluAccum;
    private double[]? _ffnOut0Accum;
    private double[]? _ffnInject0Accum;
    private readonly int _embedDim;
    private readonly int _hc;
    private readonly int _hcDim;
    private readonly int _hcLowRank;
    private readonly int _numLayers;
    private readonly int _vocabSize;
    private readonly float _eps;

    // Head counts and dims for QSA
    private readonly int _numHeads;
    private readonly int _numHeadsKv;
    private readonly int _headDim;
    private readonly int _indexerHeadCount;
    private readonly int _indexerKeyLength;
    private readonly int _indexerTopK;
    private readonly int _indexerKPool;

    // SSM dims for GDN
    private readonly int _ssmDState;
    private readonly int _ssmDInner;
    private readonly int _ssmDConv;
    private readonly int _ssmDtRank;
    private readonly int _ssmNGroup;
    private readonly int _convDim;

    // RoPE and PLE dims & state
    private readonly int _ropeDim;
    private readonly float _ropeTheta;
    private readonly int _pleHeadDim;
    private readonly int _pleConvKernel;
    private readonly int _pleNgramSize;
    private readonly int _pleHistSlots;
    private readonly Qwen4ExpPleHasher? _pleHasher;
    private readonly long[]? _pleHeadRows;

    // Phase 6.2 instrumentation: logical PLE table reads by the gather (rows and bytes), not OS pages.
    private long _pleGatherRows;
    private long _pleGatherBytes;

    /// <summary>Head rows read from the PLE table by the gather, summed over every token and layer so far.</summary>
    public long PleGatherRows => _pleGatherRows;

    /// <summary>Bytes of the PLE table covered by those gathered rows (rows x bytes per row).</summary>
    public long PleGatherBytes => _pleGatherBytes;

    /// <summary>Size in bytes of the whole PLE table (<c>per_layer_token_embd.weight</c>), or 0 when absent.</summary>
    public long PleTableBytes => _tensors.PerLayerTokEmbd?.Info.ByteSize ?? 0;

    // Recurrent & State buffers
    private readonly float[] _resHc;             // [hc * embedDim]
    private Qwen4ExpSequenceState _seq = null!; // per-sequence state, see Qwen4ExpSequenceState
    private HiddenTapBuffer? _taps;
    private Qwen4ExpSequenceState? _tapSequence;

    // Qwen4's layer output is the complete hyper-connection residual stream.
    public bool SupportsHiddenTaps => true;
    public bool SupportsBatchRollback => true;
    public int HiddenTapDim => _taps?.TapDim ?? 0;

    public void EnableHiddenTaps(ReadOnlySpan<int> layerIds)
    {
        var taps = new HiddenTapBuffer(layerIds, _numLayers, _hcDim, _maxSeqLen);
        _taps?.Dispose();
        _taps = taps;
        _tapSequence = _seq;
    }

    public ReadOnlySpan<float> HiddenTapsAt(int position) => _taps is { } taps ? taps.At(position) : default;

    public void CopyHiddenTapsTo(int startPos, int count, Span<float> destination)
    {
        if (_taps is not { } taps) throw new InvalidOperationException("Hidden taps are not enabled.");
        taps.CopyRangeTo(startPos, count, destination);
    }

    private void CaptureLayerTap(int layer, int position, ReadOnlySpan<float> residual)
    {
        if (_taps is { } taps && ReferenceEquals(_seq, _tapSequence) && taps.SlotOf(layer) is int slot && slot >= 0)
            residual.CopyTo(taps.RowSlot(position, slot));
    }

    // Scratch buffers
    private readonly float[] _mixed;
    private readonly float[] _inject;
    private readonly float[] _blockOut;
    private readonly float[] _logits;
    private readonly float[] _tokEmbdScratch;
    private readonly float[] _pleEmbScratch;
    private readonly float[] _qFullScratch;
    private readonly float[] _qScratch;
    private readonly float[] _qGateScratch;
    private readonly float[] _kScratch;
    private readonly float[] _vScratch;
    private readonly float[] _attnOutScratch;
    private readonly float[] _routerLogitsScratch;
    // Single-token diagnostic hook. Spans are valid only during the callback.
    internal delegate void DecodeRouteObserver(int layer, ReadOnlySpan<float> input, ReadOnlySpan<float> logits, ReadOnlySpan<int> experts);
    internal DecodeRouteObserver? ObserveDecodeRoutes { get; set; }
    // Diagnostic spans are valid only during the callback.
    internal delegate void DecodeStageObserver(int layer, string stage, ReadOnlySpan<float> values);
    internal DecodeStageObserver? ObserveDecodeStages { get; set; }
    private readonly int[] _moeTopIdxScratch;
    private readonly float[] _moeTopWScratch;
    private readonly float[] _moeGateScratch;
    private readonly float[] _moeUpScratch;
    private readonly float[] _moeDownScratch;
    private readonly float[] _shGateUpScratch;
    private readonly float[] _shOutScratch;

    private readonly int _maxSeqLen;
    private readonly int _mtpHistoryMaxTokens;

    /// <param name="maxContextLength">Configured context cap in tokens; 0 = native model context.
    /// Admission (<see cref="MaxSeqLen"/>) is clamped to the smaller of the two, so a caller's
    /// ContextSize actually bounds memory instead of the native 1M advertising itself.</param>
    /// <param name="mtpHistoryMaxTokens">Cap on recorded MTP trunk hiddens; -1 = default budget
    /// (min(MaxSeqLen, 8192), overridable via STINGRAY_Q4E_MTP_HISTORY_MAX_TOKENS), 0 = record none.</param>
    public Qwen4ExpForwardPass(IModelTensorSource model, Qwen4ExpHyperparams hp, Qwen4ExpTensorSet tensors,
        int maxContextLength = 0, int mtpHistoryMaxTokens = -1)
    {
        _model = model;
        _repackedGates = Qwen4RepackedGateCache.FromEnvironment(model);
        _hp = hp;
        _tensors = tensors;
        int native = hp.ContextLength > 0 ? hp.ContextLength : 4096;
        if (maxContextLength < 0) throw new ArgumentOutOfRangeException(nameof(maxContextLength));
        _maxSeqLen = maxContextLength > 0 ? Math.Min(native, maxContextLength) : native;
        if (mtpHistoryMaxTokens < -1) throw new ArgumentOutOfRangeException(nameof(mtpHistoryMaxTokens));
        _mtpHistoryMaxTokens = mtpHistoryMaxTokens >= 0
            ? Math.Min(mtpHistoryMaxTokens, _maxSeqLen)
            : ResolveMtpHistoryCap(_maxSeqLen);

        _embedDim = hp.EmbedDim > 0 ? hp.EmbedDim : 2560;
        _hc = hp.HyperConnectionCount > 0 ? hp.HyperConnectionCount : 4;
        _hcDim = _hc * _embedDim;
        _hcLowRank = hp.HyperConnectionLowRank > 0 ? hp.HyperConnectionLowRank : 320;
        // The trunk excludes in-file MTP (nextn) blocks: llama.cpp's n_layer() = block_count - nextn_predict_layers. The
        // bartowski Qwen4-35B-A3B GGUF stores the nextn block as blk.40 with block_count 41; running it as a 41st trunk
        // layer gave perplexity 13.7 where llama.cpp gives 4.70 (2026-12-11).
        _numLayers = (hp.NumLayer > 0 ? hp.NumLayer : 48) - Math.Max(0, hp.NumLayerNextn);
        _vocabSize = hp.VocabSize > 0 ? hp.VocabSize : 152064;
        _eps = hp.RmsNormEps;

        _numHeads = hp.NumHeads > 0 ? hp.NumHeads : 32;
        _numHeadsKv = hp.NumHeadsKv > 0 ? hp.NumHeadsKv : 8;
        _headDim = hp.HeadDim > 0 ? hp.HeadDim : (_numHeads > 0 ? _embedDim / _numHeads : 128);

        _indexerHeadCount = hp.IndexerHeadCount > 0 ? hp.IndexerHeadCount : 4;
        _indexerKeyLength = hp.IndexerKeyLength > 0 ? hp.IndexerKeyLength : _headDim;
        _indexerTopK = hp.IndexerTopK;
        _indexerKPool = hp.IndexerKPool > 0 ? hp.IndexerKPool : 4;

        _ssmDState = hp.SsmStateSize > 0 ? hp.SsmStateSize : 128;
        _ssmDInner = hp.SsmInnerSize > 0 ? hp.SsmInnerSize : _embedDim;
        _ssmDConv = hp.SsmConvKernel > 0 ? hp.SsmConvKernel : 4;
        _ssmDtRank = hp.SsmDtRank > 0 ? hp.SsmDtRank : 32;
        _ssmNGroup = hp.SsmGroupCount > 0 ? hp.SsmGroupCount : 16;
        int keyDim = _ssmDState * _ssmNGroup;
        int valDim = _ssmDState * _ssmDtRank;
        _convDim = keyDim * 2 + valDim;

        _pleConvKernel = hp.PleConvKernel > 0 ? hp.PleConvKernel : 3;
        _pleNgramSize = hp.PleNgramSize > 0 ? hp.PleNgramSize : 2;
        _pleHistSlots = (_pleConvKernel - 1) * _pleNgramSize + 1;

        _ropeTheta = hp.RopeTheta > 0 ? hp.RopeTheta : 10000000.0f;
        _ropeDim = hp.RopeDim > 0 ? hp.RopeDim : _headDim;

        if (hp.PleLayers != null && hp.PleLayers.Count > 0)
        {
            _pleHasher = new Qwen4ExpPleHasher(hp);
            _pleHeadRows = new long[_pleHasher.NumHeads];
        }

        int numPleHeads = _pleHasher != null ? _pleHasher.NumHeads : 16;
        _pleHeadDim = hp.PleEmbeddingLengthPerLayer > 0
            ? hp.PleEmbeddingLengthPerLayer
            : (numPleHeads > 0 ? _embedDim / numPleHeads : 160);

        _resHc = new float[_hcDim];
        _seq = CreateSequenceState();

        _mixed = new float[_embedDim];
        _inject = new float[_hc];
        _blockOut = new float[_embedDim];
        _logits = new float[_vocabSize];
        _tokEmbdScratch = new float[_embedDim];
        _pleEmbScratch = new float[_embedDim];

        int totalQDim = _numHeads * _headDim * 2;
        int totalKDim = _numHeadsKv * _headDim;
        int totalVDim = _numHeadsKv * _headDim;
        _qFullScratch = new float[totalQDim];
        _qScratch = new float[_numHeads * _headDim];
        _qGateScratch = new float[_numHeads * _headDim];
        _kScratch = new float[totalKDim];
        _vScratch = new float[totalVDim];
        _attnOutScratch = new float[_numHeads * _headDim];

        int numExperts = hp.ExpertCount > 0 ? hp.ExpertCount : 512;
        int topK = Math.Min(hp.ExpertUsedCount > 0 ? hp.ExpertUsedCount : 10, numExperts);
        _routerLogitsScratch = new float[numExperts];
        _moeTopIdxScratch = new int[topK];
        _moeTopWScratch = new float[topK];

        int maxInterDim = Math.Max(2048, _embedDim * 2);
        _moeGateScratch = new float[maxInterDim];
        _moeUpScratch = new float[maxInterDim];
        _moeDownScratch = new float[_embedDim];
        _shGateUpScratch = new float[maxInterDim];
        _shOutScratch = new float[_embedDim];
    }

    public ReadOnlySpan<float> Forward(int token, int position) => ForwardCore(token, position, computeLogits: true);

    public bool SupportsEmbeddingInput => true;

    public ReadOnlySpan<float> ForwardEmbedding(ReadOnlySpan<float> embedding, int position)
    {
        if (embedding.Length != _embedDim)
            throw new ArgumentException($"Expected {_embedDim} embedding values.", nameof(embedding));
        // The PLE projection uses the padding token for precomputed embeddings.
        return ForwardCore(0, position, computeLogits: true, embedding);
    }

    // Audio soft tokens are followed by a closing marker. Their output logits
    // are unused, while the trunk state and MTP history still need to advance.
    internal void AdvanceEmbedding(ReadOnlySpan<float> embedding, int position)
    {
        if (embedding.Length != _embedDim)
            throw new ArgumentException($"Expected {_embedDim} embedding values.", nameof(embedding));
        ForwardCore(0, position, computeLogits: false, embedding);
    }

    /// <summary>
    /// Activation format for Q4_K matvecs (STINGRAY_Q4E_Q4K_Q8K=1): ggml's Q8_K, one scale per 256 values, with
    /// <see cref="Q4KQ8KKernels"/> (llama.cpp's arithmetic). Default: Stingray's Q8_KS, one float scale per 32 values.
    /// An owner decision made into a setting (2026-12-10); the default follows the measured speed and perplexity.
    /// </summary>
    internal static readonly bool Q4KQ8K = Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4K_Q8K") == "1";

    /// <summary>
    /// Layer-major prefill runs a QSA layer's attention for the whole chunk in one parallel pass over (token, head) pairs,
    /// bit-identical to per-token attention. STINGRAY_Q4E_QSA_CHUNK=0 restores the per-token attention.
    /// </summary>
    private static readonly bool QsaChunk = Environment.GetEnvironmentVariable("STINGRAY_Q4E_QSA_CHUNK") != "0";

    // STINGRAY_Q4E_HC_F32=1 keeps the HC mixes on F32 copies of their weights (the path before 2026-12-10), for A/B runs.
    private static readonly bool HcF32 = Environment.GetEnvironmentVariable("STINGRAY_Q4E_HC_F32") == "1";
    // STINGRAY_Q4E_MTP_DRAFT_VOCAB=N: the MTP head drafts over token ids below N only; 0 drafts over the whole vocabulary.
    // Default 65536. Measured 2026-12-19 (greedy MTP, 200 tokens, 2 interleaved rounds, text unchanged): code 12.5/12.2 ->
    // 13.1/12.9 tok/s, JSON 12.8/12.6 -> 13.3/13.3, prose 11.5/11.6 -> 11.9/11.7, Chinese 12.2/12.3 -> 12.1/11.8 (the window
    // below hands Chinese back to the full vocabulary most of the time).
    private const int MtpRecentHighMax = 4;
    private uint _mtpRecentHigh; // one bit for each of the last 32 tokens through the draft head

    private void ObserveDraftToken(int token) =>
        _mtpRecentHigh = (_mtpRecentHigh << 1) | (token >= MtpDraftVocab ? 1u : 0u);
    private static readonly int MtpDraftVocab =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_DRAFT_VOCAB"), out int dv) ? Math.Max(0, dv) : 65536;
    private float[]? _hcXn, _hcLo, _hcGate, _hcRound;

    /// <summary>
    /// One HC mix. Q8_0/BF16 weights run on the stored data with ggml's activation rounding
    /// (<see cref="Qwen4ExpGatedResidual.MixStored"/>); any other type uses the F32 path.
    /// </summary>
    private void HcMix(ReadOnlySpan<float> res, Qwen4ExpTensorRef? norm, Qwen4ExpTensorRef? down, Qwen4ExpTensorRef? up,
        Qwen4ExpTensorRef? inj, Span<float> mixed, Span<float> inject)
    {
        if (!HcF32 && _vulkanHc is { } gpu && down is { } gd && up is { } gu
            && gpu.TryMix(res, AsFloatSpan(norm), gd, gu, inj, mixed, inject, _hc, _embedDim, _hcLowRank, _eps)) return;
        bool stored = !HcF32 && down is { } d && up is { } u
            && Qwen4ExpGatedResidual.IsStoredMixType(d.DType) && Qwen4ExpGatedResidual.IsStoredMixType(u.DType)
            && (inj is not { } i || Qwen4ExpGatedResidual.IsStoredMixType(i.DType));
        if (!stored)
        {
            Qwen4ExpGatedResidual.Mix(res, AsFloatSpan(norm), AsFloatSpan(down), AsFloatSpan(up),
                inj is null ? ReadOnlySpan<float>.Empty : AsFloatSpan(inj), mixed, inject, _hc, _embedDim, _hcLowRank, _eps);
            return;
        }
        _hcXn ??= new float[_hcDim];
        _hcGate ??= new float[_hcDim];
        _hcRound ??= new float[_hcDim];
        _hcLo ??= new float[_hcLowRank + _hc]; // + hc: room for the fused inject rows (MixStored)
        var injRef = inj.GetValueOrDefault();
        Qwen4ExpGatedResidual.MixStored(res, AsFloatSpan(norm),
            down!.Value.DataPtr, down.Value.DType, up!.Value.DataPtr, up.Value.DType,
            inj is null ? null : injRef.DataPtr, inj is null ? DType.Float32 : injRef.DType,
            mixed, inject, _hc, _embedDim, _hcLowRank, _eps, _hcXn, _hcLo, _hcGate, _hcRound);
    }

    /// <summary>Opt-in stage timers (STINGRAY_Q4E_PROFILE=1), printed to stderr at process exit.</summary>
    private static class Prof
    {
        public static readonly bool On = Environment.GetEnvironmentVariable("STINGRAY_Q4E_PROFILE") == "1";
        // Stages from FirstSub on are parts of the stages above them ("of which"), not counted in the total.
        public static readonly string[] Names = ["ple", "hc mix", "gdn mixer", "qsa mixer", "hc combine", "moe routed", "moe shared", "head mix", "logits",
            ". qsa proj", ". qsa attend", ". qsa out", ". moe router", ". moe experts", ". lm mixer proj", ". lm mixer core", ". lm mixer out", ". gdn prep", ". gdn recurrence", ".. ex choose", ".. ex gate/up", ".. ex silu", ".. ex down", ".. ex combine", ". qsa chunk attention"];
        public static readonly long[] Ticks = new long[Names.Length];
        public static long Tokens, LogitTokens;
        public const int Ple = 0, Mix = 1, Gdn = 2, Qsa = 3, Combine = 4, Routed = 5, Shared = 6, Head = 7, Logits = 8;
        public const int FirstSub = 9, QsaProj = 9, QsaAttend = 10, QsaOut = 11, Router = 12, Experts = 13, LmProj = 14, LmCore = 15, LmOut = 16, GdnPrep = 17, GdnRecur = 18, ExChoose = 19, ExGateUp = 20, ExSilu = 21, ExDown = 22, ExCombine = 23, QsaChunkAttn = 24;

        static Prof()
        {
            if (On) AppDomain.CurrentDomain.ProcessExit += (_, _) => Report(Console.Error);
        }

        public static long Now() => On ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        public static void Add(int stage, ref long t0)
        {
            if (!On) return;
            long t = System.Diagnostics.Stopwatch.GetTimestamp();
            Ticks[stage] += t - t0;
            t0 = t;
        }

        private static void Report(TextWriter w)
        {
            if (Tokens == 0) return;
            double total = 0;
            for (int i = 0; i < FirstSub; i++) total += System.Diagnostics.Stopwatch.GetElapsedTime(0, Ticks[i]).TotalMilliseconds;
            w.WriteLine($"[q4e-profile] {Tokens} tokens ({LogitTokens} with logits), {total:F0} ms in timed stages, {total / Tokens:F1} ms/token");
            for (int i = 0; i < Names.Length; i++)
            {
                double ms = System.Diagnostics.Stopwatch.GetElapsedTime(0, Ticks[i]).TotalMilliseconds;
                w.WriteLine($"  {Names[i],-12} {ms,9:F0} ms  {100 * ms / Math.Max(total, 1e-9),5:F1}%  {ms / Tokens,7:F2} ms/token");
            }
            string[] parts = [". mix norm", ". mix down+inject", ". mix up", ". mix collapse"];
            for (int i = 0; i < parts.Length; i++)
            {
                double ms = Stopwatch.GetElapsedTime(0, Qwen4ExpGatedResidual.PartTicks[i]).TotalMilliseconds;
                w.WriteLine($"  {parts[i],-12} {ms,9:F0} ms  {100 * ms / Math.Max(total, 1e-9),5:F1}%  {ms / Tokens,7:F2} ms/token");
            }
        }
    }

    /// <summary>Snapshot of process-wide routed expert stage timers for isolated diagnostics.</summary>
    internal static (bool Enabled, double GateUpMs, double DownMs, double ExpertMs) RoutedProfileSnapshot()
    {
        static double Ms(int stage) => Stopwatch.GetElapsedTime(0, Prof.Ticks[stage]).TotalMilliseconds;
        return (Prof.On, Ms(Prof.ExGateUp), Ms(Prof.ExDown), Ms(Prof.Experts));
    }

    /// <summary>
    /// Advances the sequence by one token without the output projection. Prefill needs logits only for its last token,
    /// and the 248k-row output matvec is a large share of a token's cost.
    /// </summary>
    public void Advance(int token, int position, Qwen4ExpSequenceState sequence)
    {
        sequence.ThrowIfDisposed();
        var previous = _seq;
        _seq = sequence;
        try { ForwardCore(token, position, computeLogits: false); }
        finally { _seq = previous; }
    }

    /// <summary>
    /// Prefills <paramref name="tokens"/> into <paramref name="sequence"/> (layer-major when possible). Returns the last
    /// token's logits when <paramref name="wantLogits"/>, otherwise an empty span.
    /// </summary>
    public ReadOnlySpan<float> PrefillSequence(IReadOnlyList<int> tokens, int startPos, Qwen4ExpSequenceState sequence, bool wantLogits)
    {
        sequence.ThrowIfDisposed();
        if (tokens.Count == 0) return default;
        var previous = _seq;
        _seq = sequence;
        try { return PrefillCore(tokens, startPos, wantLogits); }
        finally { _seq = previous; }
    }

    private ReadOnlySpan<float> ForwardCore(int token, int position, bool computeLogits, ReadOnlySpan<float> embedding = default)
    {
        using var writing = SimdKernels.ForWriting();
        _dumpActive = _dumpDir != null && position == _dumpPos;
        _seq.TokensProcessed++;

        // 1. Embed token
        if (embedding.IsEmpty) EmbedToken(token, _tokEmbdScratch);
        else embedding.CopyTo(_tokEmbdScratch);
        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, "model_input_embed.bin"), _tokEmbdScratch);
        var observeStages = ObserveDecodeStages;
        observeStages?.Invoke(-1, "embedding", _tokEmbdScratch);
        if (PerturbEps != 0f)
        {
            // Noise probe (Phase 0.2): deterministic relative perturbation of the embedding.
            for (int i = 0; i < _tokEmbdScratch.Length; i++)
            {
                double u = Math.Sin(i * 12.9898 + position * 78.233) * 43758.5453;
                u -= Math.Floor(u);
                _tokEmbdScratch[i] *= 1f + PerturbEps * (float)(2 * u - 1);
            }
        }

        // Wide residual starts as hc identical copies of the embedding (qwen4exp.cpp:443-445)
        for (int c = 0; c < _hc; c++)
        {
            _tokEmbdScratch.AsSpan().CopyTo(_resHc.AsSpan(c * _embedDim, _embedDim));
        }

        if (Prof.On) { Prof.Tokens++; if (computeLogits) Prof.LogitTokens++; }
        long pt = Prof.Now();

        // 2. Execute layers
        for (int il = 0; il < _numLayers; il++)
        {
            var layer = _tensors.Layers[il];
            var observe = il is 0 or 10 or 19 or 29 or 39 ? observeStages : null;

            // 2a. PLE if present at this layer
            if (layer.IsPle && layer.PleKey != null && layer.PleValue != null)
            {
                ExecutePle(il, position, layer, _tokEmbdScratch, token);
            }
            Prof.Add(Prof.Ple, ref pt);

            // 2b. HC Mix before Token Mixer
            HcMix(_resHc, layer.HcAttnNorm, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject, _mixed, _inject);
            Prof.Add(Prof.Mix, ref pt);
            observe?.Invoke(il, "attention mix", _mixed);

            if (il == 0 && Environment.GetEnvironmentVariable("STINGRAY_Q4E_DEBUG") == "1")
            {
                double s = 0; foreach (var v in _mixed) s += v;
                Console.Error.WriteLine($"[q4e-dbg] pos={position} hc_mixed(l0,attn) sum={s:F6}");
            }

            // 2c. Token Mixer (GDN or QSA)
            if (layer.IsRecurrent)
            {
                ExecuteGdnMixer(il, layer, _mixed, _blockOut, position);
                Prof.Add(Prof.Gdn, ref pt);
            }
            else
            {
                ExecuteQsaMixer(il, layer, _mixed, position, _blockOut);
                Prof.Add(Prof.Qsa, ref pt);
            }

            observe?.Invoke(il, "token mixer", _blockOut);
            if (_q4eDebug && il == 0 && position <= 4)
            {
                double s = 0; foreach (var v in _blockOut) s += v;
                (_linearAttnOut0Accum ??= new double[1])[0] += s;
                if (position == 4)
                    Console.Error.WriteLine($"[q4e-dbg] linear_attn_out-0 sum={_linearAttnOut0Accum[0]:F6}");
            }

            if (_dumpDir != null && position == _dumpPos)
                DumpFloats(Path.Combine(_dumpDir, $"linear_attn_out_{il}.bin"), _blockOut);

            // 2d. HC Combine after Token Mixer
            pt = Prof.Now();
            CombineHc(_resHc, _blockOut, _inject);
            observe?.Invoke(il, "attention residual", _resHc);
            Prof.Add(Prof.Combine, ref pt);

            if (_dumpDir != null && position == _dumpPos)
                DumpFloats(Path.Combine(_dumpDir, $"hc_combine_{il}.bin"), _resHc);

            if (_q4eDebug && il == 0 && position <= 4)
            {
                double s = 0; foreach (var v in _resHc) s += v;
                (_hcCombine0Accum ??= new double[1])[0] += s;
                if (position == 4)
                    Console.Error.WriteLine($"[q4e-dbg] hc_combine-0 sum={_hcCombine0Accum[0]:F6}");
            }

            // 2e. HC Mix before MoE
            pt = Prof.Now();
            HcMix(_resHc, layer.HcFfnNorm, layer.HcFfnDown, layer.HcFfnUp, layer.HcFfnInject, _mixed, _inject);
            observe?.Invoke(il, "ffn mix", _mixed);
            Prof.Add(Prof.Mix, ref pt);

            if (_q4eDebug && il == 0 && position <= 4)
            {
                double s = 0; foreach (var v in _inject) s += v;
                (_ffnInject0Accum ??= new double[1])[0] += s;
                if (position == 4)
                    Console.Error.WriteLine($"[q4e-dbg] ffn hc_inject-0 sum={_ffnInject0Accum[0]:F6}");
            }

            if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"hc_mixed_occ2_{il}.bin"), _mixed);

            // 2f. MoE (routed + shared expert)
            ExecuteMoe(layer, _mixed, _blockOut);
            observe?.Invoke(il, "moe", _blockOut);

            if (_dumpDir != null && position == _dumpPos)
                DumpFloats(Path.Combine(_dumpDir, $"ffn_out_{il}.bin"), _blockOut);

            if (_q4eDebug && il == 0 && position <= 4)
            {
                double s = 0; foreach (var v in _blockOut) s += v;
                (_ffnOut0Accum ??= new double[1])[0] += s;
                if (position == 4)
                    Console.Error.WriteLine($"[q4e-dbg] ffn_out-0 sum={_ffnOut0Accum[0]:F6}");
            }

            // 2g. HC Combine after MoE
            pt = Prof.Now();
            CombineHc(_resHc, _blockOut, _inject);
            observe?.Invoke(il, "output residual", _resHc);
            CaptureLayerTap(il, _seq.TokensProcessed - 1, _resHc);
            Prof.Add(Prof.Combine, ref pt);

            if (_q4eDebug && position <= 4)
            {
                double s = 0; foreach (var v in _resHc) s += v;
                (_layerSumAccum ??= new double[_numLayers])[il] += s;
                if (il == _numLayers - 1 && position == 4)
                    for (int li = 0; li < _numLayers; li++)
                        Console.Error.WriteLine($"[q4e-dbg] l_last-{li} sum={_layerSumAccum[li]:F6}");
            }

            if (_dumpDir != null && position == _dumpPos)
                DumpFloats(Path.Combine(_dumpDir, $"l_last_{il}.bin"), _resHc);
        }

        // 3. Final head mix (acts as output norm, qwen4exp.cpp:515-517)
        pt = Prof.Now();
        HcMix(_resHc, _tensors.HcHeadNorm, _tensors.HcHeadDown, _tensors.HcHeadUp, null, _mixed, Span<float>.Empty);
        Prof.Add(Prof.Head, ref pt);

        if (_mtpHead != null) RecordMtpHistory(_seq.TokensProcessed - 1);
        if (!computeLogits && !_dumpActive) return default; // a dump position still writes result_output

        // 4. Output projection to logits
        pt = Prof.Now();
        ComputeLogits(_mixed, _logits);
        Prof.Add(Prof.Logits, ref pt);

        if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_DEBUG") == "1")
        {
            double s = 0; foreach (var v in _logits) s += v;
            Console.Error.WriteLine($"[q4e-dbg] pos={position} result_output sum={s:F6}");
        }

        if (_dumpDir != null && position == _dumpPos)
            DumpFloats(Path.Combine(_dumpDir, "result_output.bin"), _logits);

        return _logits;
    }

    private static void DumpFloats(string path, ReadOnlySpan<float> data)
    {
        using var fs = File.Create(path);
        fs.Write(MemoryMarshal.AsBytes(data));
    }

    private static void DumpInts(string path, ReadOnlySpan<int> data)
    {
        using var fs = File.Create(path);
        fs.Write(MemoryMarshal.AsBytes(data));
    }

    private void ExecutePle(int il, int position, Qwen4ExpLayerTensors layer, ReadOnlySpan<float> tokEmb, int token)
    {
        Span<float> pleEmb = _pleEmbScratch;
        GatherPleEmbedding(tokEmb, token, pleEmb);

        // key = ple_key * emb [hcDim]
        Span<float> key = stackalloc float[_hcDim];
        // value = ple_value * emb [embedDim]
        Span<float> val = stackalloc float[_embedDim];
        if (_vulkanPle?.ProjectPair(layer.PleKey!.Value, layer.PleValue!.Value, pleEmb, key, val) != true)
        {
            if (_vulkanPle?.Project(layer.PleKey!.Value, pleEmb, key) != true) MatVec(layer.PleKey!.Value, pleEmb, key);
            if (_vulkanPle?.Project(layer.PleValue!.Value, pleEmb, val) != true) MatVec(layer.PleValue!.Value, pleEmb, val);
        }

        ApplyPle(il, position, layer, pleEmb, key, val);
    }

    /// <summary>
    /// The PLE embedding input: the n-gram table rows for this token (the hasher advances by one token), concatenated per
    /// head; or the token embedding when there is no table.
    /// </summary>
    private void GatherPleEmbedding(ReadOnlySpan<float> tokEmb, int token, Span<float> pleEmb)
    {
        if (!PushPleRows(token, _pleHeadRows))
        {
            tokEmb.CopyTo(pleEmb);
            return;
        }
        AdvisePleRows(_pleHeadRows);
        for (int h = 0; h < _pleHeadRows!.Length; h++) DequantPleRow(_pleHeadRows[h], pleEmb.Slice(h * _pleHeadDim, _pleHeadDim));
    }

    /// <summary>Advances the sequence's hasher by one token and writes its table rows, checked. False without an n-gram table.</summary>
    private bool PushPleRows(int token, Span<long> rows)
    {
        if (_pleHasher == null || _tensors.PerLayerTokEmbd == null || _pleHeadRows == null) return false;
        _seq.PleHasher!.PushToken(token);
        _seq.PleHasher!.ComputeRowIndices(rows);
        var dims = _tensors.PerLayerTokEmbd.Value.Info.Dimensions;
        long totalRows = dims.Length > 1 ? dims[1] : 1;
        for (int h = 0; h < rows.Length; h++)
            if (rows[h] < 0 || rows[h] >= totalRows)
                throw new InvalidOperationException(
                    $"PLE head {h} computed row index {rows[h]} out of bounds [0, {totalRows}) in PerLayerTokEmbd.");
        _pleGatherRows += rows.Length;
        _pleGatherBytes += (long)rows.Length * PleRowBytes;
        return true;
    }

    private int PleRowBytes
    {
        get
        {
            var type = _tensors.PerLayerTokEmbd!.Value.Info.DType;
            return _pleHeadDim / DTypeInfo.BlockSize(type) * DTypeInfo.BytesPerBlock(type);
        }
    }

    /// <summary>
    /// Asks the OS for all these table rows in one request. The table is gigabytes, memory-mapped and read at scattered
    /// rows, so on new text most rows come from disk, and touching them in turn waits for each one. Measured 2026-12-22 on
    /// random rows of a 13 GiB table: 64 rows 1.3 ms against 25.9 ms in turn (8.4 ms from 12 threads); 1,136 rows 13 against 443 ms.
    /// </summary>
    private void AdvisePleRows(ReadOnlySpan<long> rows)
    {
        byte* table = _tensors.PerLayerTokEmbd!.Value.DataPtr;
        int bytes = PleRowBytes;
        var regions = new List<(nint Ptr, long Bytes)>(rows.Length);
        foreach (long row in rows)
            regions.Add(((nint)(_model is IQwen4PleTable segmented ? segmented.GetPleRow(row) : table + row * bytes), bytes));
        MmapPrefault.TryAdvise(regions);
    }

    private void DequantPleRow(long row, Span<float> output)
    {
        var table = _tensors.PerLayerTokEmbd!.Value;
        byte* ptr = _model is IQwen4PleTable segmented ? segmented.GetPleRow(row) : table.DataPtr + row * PleRowBytes;
        fixed (float* p = output) SimdKernels.DequantRow(ptr, p, _pleHeadDim, table.Info.DType);
    }

    /// <summary>The rest of a PLE step for one token, given its key and value projections: gate, conv, residual (_resHc).</summary>
    private void ApplyPle(int il, int position, Qwen4ExpLayerTensors layer, ReadOnlySpan<float> pleEmb, ReadOnlySpan<float> key, ReadOnlySpan<float> val)
    {
        bool dump = _dumpDir != null && position == _dumpPos;
        if (!dump && _vulkanPle is { } gpu && layer.PleConv1d != null && layer.PleNormKey != null
            && layer.PleNormQuery != null && layer.PleNormConv != null
            && gpu.TryStep(key, _resHc, val, AsFloatSpan(layer.PleNormKey), AsFloatSpan(layer.PleNormQuery),
                AsFloatSpan(layer.PleNormConv), _seq.PleConvHistory, GetTransposedPleConv(layer),
                _embedDim, _hc, _pleConvKernel, _pleNgramSize, _pleHistSlots, _eps))
        {
            _seq.PleTokensSeen++;
            return;
        }
        // Grouped RMSNorm on key and hidden (resHc)
        Span<float> normKey = stackalloc float[_hcDim];
        Span<float> normQuery = stackalloc float[_hcDim];

        Qwen4ExpPle.GroupedRmsNorm(key, AsFloatSpan(layer.PleNormKey), normKey, _hc, _embedDim, _eps);
        Qwen4ExpPle.GroupedRmsNorm(_resHc, AsFloatSpan(layer.PleNormQuery), normQuery, _hc, _embedDim, _eps);

        // Signed sqrt dot-product gate per stream
        Span<float> gate = stackalloc float[_hc];
        Qwen4ExpPle.ComputePleGate(normKey, normQuery, gate, _hc, _embedDim);

        // Value broadcast and gated: gated[c, i] = val[i] * gate[c]
        Span<float> gated = stackalloc float[_hcDim];
        for (int c = 0; c < _hc; c++)
        {
            float g = gate[c];
            var dst = gated.Slice(c * _embedDim, _embedDim);
            for (int i = 0; i < _embedDim; i++) dst[i] = val[i] * g;
        }

        if (dump)
        {
            DumpFloats(Path.Combine(_dumpDir!, "ple_embd.bin"), pleEmb);
            DumpFloats(Path.Combine(_dumpDir!, $"ple_gate_{il}.bin"), gate);
            DumpFloats(Path.Combine(_dumpDir!, $"ple_gated_value_{il}.bin"), gated);
        }

        // Grouped RMSNorm on gated
        Span<float> normConvIn = stackalloc float[_hcDim];
        Qwen4ExpPle.GroupedRmsNorm(gated, AsFloatSpan(layer.PleNormConv), normConvIn, _hc, _embedDim, _eps);

        // Update conv history buffer
        // Shift history slots left
        if (_pleHistSlots > 1)
        {
            Array.Copy(_seq.PleConvHistory, _hcDim, _seq.PleConvHistory, 0, (_pleHistSlots - 1) * _hcDim);
        }
        normConvIn.CopyTo(_seq.PleConvHistory.AsSpan((_pleHistSlots - 1) * _hcDim, _hcDim));
        _seq.PleTokensSeen++;

        // Step dilated depthwise causal 1D conv
        Span<float> convOut = stackalloc float[_hcDim];
        if (layer.PleConv1d != null)
        {
            Qwen4ExpPle.StepDilatedConv(
                _seq.PleConvHistory, GetTransposedPleConv(layer), convOut,
                _hcDim, _pleConvKernel, _pleNgramSize, _pleHistSlots);
        }

        if (dump)
        {
            DumpFloats(Path.Combine(_dumpDir!, $"ple_conv_out_{il}.bin"), convOut);
        }

        // Add to residual: res_hc += gated + conv_out (qwen4exp.cpp:1477)
        for (int i = 0; i < _hcDim; i++)
        {
            _resHc[i] += gated[i] + convOut[i];
        }
    }

    private void ExecuteGdnMixer(int layerIdx, Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, Span<float> output, int position)
    {
        // Recurrent GDN mixer
        output.Clear();
        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"hc_mixed_{layerIdx}.bin"), input);
        if (layer.AttnQkv == null) return;

        // QKV projection
        int keyDim = _ssmDState * _ssmNGroup;
        int valDim = _ssmDState * _ssmDtRank;
        int qkvDim = keyDim * 2 + valDim;

        Span<float> qkv = stackalloc float[qkvDim];
        Span<float> z = stackalloc float[valDim];
        bool zDone = false;
        var qkvW = layer.AttnQkv.Value;
        // attn_qkv_gate stores [qkv ; gate] rows: when the gate view directly follows, one matvec over both replaces two
        // (each row's dot is unchanged). Inside a layer-major chunk the rows are precomputed, so Proj is used as before.
        if (_preProj == null && layer.AttnGate is { } gateW && gateW.DType == qkvW.DType
            && gateW.DataPtr == qkvW.DataPtr + (long)qkvDim * (Cols(qkvW) / DTypeInfo.BlockSize(qkvW.DType)) * DTypeInfo.BytesPerBlock(qkvW.DType))
        {
            EnsureLm(ref _gdnQkvz, qkvDim + valDim);
            fixed (float* pOut = _gdnQkvz!, pIn = input)
                MatVecLlamaNumerics(pOut, qkvW.DataPtr, pIn, qkvDim + valDim, Cols(qkvW), qkvW.DType);
            _gdnQkvz!.AsSpan(0, qkvDim).CopyTo(qkv);
            _gdnQkvz.AsSpan(qkvDim, valDim).CopyTo(z);
            zDone = true;
        }
        else
        {
            Proj(qkvW, input, qkv);
        }
        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"linear_attn_qkv_mixed_{layerIdx}.bin"), qkv);

        if (_q4eDebug && layerIdx == 0 && position <= 4)
        {
            double s = 0; foreach (var x in qkv) s += x;
            (_qkvRawAccum ??= new double[1])[0] += s;
            if (position == 4)
                Console.Error.WriteLine($"[q4e-dbg] linear_attn_qkv_mixed-0 sum={_qkvRawAccum[0]:F6}");
        }

        // The Vulkan path keeps convolution, normalization, tiling and recurrence on the device.
        if (_vulkanGdn is { } gpu && layer.SsmConv1d != null && !_dumpActive && !_q4eDebug
            && !SsmOutF32Experiment && layer.SsmOut != null && _ssmDState == 128)
        {
            if (!zDone && layer.AttnGate is { } gate) Proj(gate, input, z);
            Span<float> alphaGpu = stackalloc float[_ssmDtRank];
            Span<float> betaGpu = stackalloc float[_ssmDtRank];
            alphaGpu.Clear(); betaGpu.Clear();
            if (layer.SsmAlpha is { } ag) Proj(ag, input, alphaGpu);
            if (layer.SsmBeta is { } bg) Proj(bg, input, betaGpu);
            Span<float> resultGpu = stackalloc float[valDim];
            if (gpu.TryPrepareScan(qkv, _seq.GdnConvState[layerIdx], GetTransposedConvWeight(layer, qkvDim),
                alphaGpu, betaGpu, AsFloatSpan(layer.SsmA), AsFloatSpan(layer.SsmDt), AsFloatSpan(layer.SsmNorm),
                z, _seq.GdnState[layerIdx], resultGpu, 1, _ssmNGroup, _ssmDtRank, _ssmDState, _ssmDConv, _eps, layerIdx))
            {
                ProjOut(layer.SsmOut.Value, resultGpu, output);
                return;
            }
        }

        // Conv1D over QKV channels
        var convState = _seq.GdnConvState[layerIdx];
        Span<float> qkvPostConv = stackalloc float[qkvDim];

        if (layer.SsmConv1d != null)
        {
            // GGUF stores blk.N.ssm_conv1d.weight as ne=[kernel, channels] (kernel innermost/
            // fastest in memory per ggml's ggml_compute_forward_ssm_conv_f32, c[i0 + i1*nc]) --
            // i.e. on-disk layout is [channel][kernel], the transpose of what Conv1dStep's
            // weight.Slice(k*channels, channels) expects ([kernel][channel]). HybridGdnForwardPass
            // (Qwen 3.5 hybrid, already verified) already transposes this at load time
            // (LoadConv1dTransposed); this port never did, so it silently ran the wrong conv
            // weights on every token. Found 2026-11-07 via real-weight layer-by-layer sum diffing
            // against llama.cpp's eval-callback dump (conv_output_raw was off by ~3.5x; after this
            // fix the raw QKV mixer output -- linear_attn_out-0 -- moved from +30.5 (wrong sign) to
            // -2.76, matching llama.cpp's -2.59 to within quantisation noise).
            var wConvT = GetTransposedConvWeight(layer, qkvDim);
            GdnKernels.CausalDepthwiseConv1dDecode(qkv, convState, wConvT, qkvPostConv, qkvDim, _ssmDConv);
        }
        else
        {
            qkv.CopyTo(qkvPostConv);
        }

        if (_q4eDebug && layerIdx == 0 && position <= 4)
        {
            double s = 0; foreach (var x in qkvPostConv) s += x;
            (_convRawAccum ??= new double[1])[0] += s;
            if (position == 4)
                Console.Error.WriteLine($"[q4e-dbg] conv_output_raw-0 sum={_convRawAccum[0]:F6}");
        }

        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"conv_output_raw_{layerIdx}.bin"), qkvPostConv);

        // SiLU on the conv output, confirmed 2026-11-07 against both llama.cpp (qwen4exp.cpp:1160,
        // "conv_output_silu = ggml_silu(conv_output_proper)") and TensorSharp's own doc comment
        // ("PrepareGdnInputs has already done ... conv1d + SiLU"). This port had NO activation
        // here at all -- found via real-weight layer-by-layer sum diffing against llama.cpp's
        // eval-callback dump: hc_mixed (pre-mixer) matched within 0.4%, but hc_combine (post-GDN-
        // mixer, same layer) was already off by ~90%, isolating the bug to inside this mixer.
        for (int i = 0; i < qkvDim; i++)
        {
            float x = qkvPostConv[i];
            qkvPostConv[i] = x / (1.0f + MathF.Exp(-x));
        }

        if (_q4eDebug && layerIdx == 0 && position <= 4)
        {
            double s = 0; foreach (var x in qkvPostConv) s += x;
            (_convSiluAccum ??= new double[1])[0] += s;
            if (position == 4)
                Console.Error.WriteLine($"[q4e-dbg] conv_output_silu-0 sum={_convSiluAccum[0]:F6}");
        }

        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"conv_output_silu_{layerIdx}.bin"), qkvPostConv);

        // Gate projection z
        if (!zDone && layer.AttnGate != null)
        {
            Proj(layer.AttnGate.Value, input, z);
        }
        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"z_{layerIdx}.bin"), z);

        // Slice Q, K, V
        var q = qkvPostConv.Slice(0, keyDim);
        var k = qkvPostConv.Slice(keyDim, keyDim);
        var v = qkvPostConv.Slice(keyDim * 2, valDim);

        // Per-head L2 norm on Q and K (no learned weight), confirmed 2026-11-07 against
        // llama.cpp's build_gdn_l2_norm (models.h:14-18: rms_norm(x, eps/n) scaled by
        // 1/sqrt(n), which works out to x / sqrt(sum(x^2) + eps) -- plain L2 norm, not
        // RMSNorm-with-gamma). Applied per head, before the K-head tiling below. This port
        // had no normalization here at all -- found the same way as the GDN conv SiLU fix,
        // continuing the layer-by-layer diff after that fix narrowed but did not close the gap.
        for (int h = 0; h < _ssmNGroup; h++)
        {
            var qh = q.Slice(h * _ssmDState, _ssmDState);
            float qSumSq = TensorPrimitives.SumOfSquares(qh);
            TensorPrimitives.Multiply(qh, 1.0f / MathF.Sqrt(qSumSq + _eps), qh);

            var kh = k.Slice(h * _ssmDState, _ssmDState);
            float kSumSq = TensorPrimitives.SumOfSquares(kh);
            TensorPrimitives.Multiply(kh, 1.0f / MathF.Sqrt(kSumSq + _eps), kh);
        }

        // Alpha and Beta projections
        Span<float> alpha = stackalloc float[_ssmDtRank];
        Span<float> beta = stackalloc float[_ssmDtRank];
        if (layer.SsmAlpha != null) Proj(layer.SsmAlpha.Value, input, alpha);
        if (layer.SsmBeta != null) Proj(layer.SsmBeta.Value, input, beta);

        if (_dumpActive)
        {
            DumpFloats(Path.Combine(_dumpDir!, $"alpha_{layerIdx}.bin"), alpha);
            DumpFloats(Path.Combine(_dumpDir!, $"beta_raw_{layerIdx}.bin"), beta);
        }

        // Tile Q and K to numVHeads if needed
        Span<float> qTiled = stackalloc float[valDim];
        Span<float> kTiled = stackalloc float[valDim];
        int repeat = _ssmDtRank / Math.Max(1, _ssmNGroup);
        if (repeat > 1)
        {
            GdnKernels.TileHeads(q, qTiled, _ssmNGroup, repeat, _ssmDState);
            GdnKernels.TileHeads(k, kTiled, _ssmNGroup, repeat, _ssmDState);
        }
        else
        {
            q.CopyTo(qTiled);
            k.CopyTo(kTiled);
        }

        // Autoregressive GDN recurrence step in FP32
        var ssmA = AsFloatSpan(layer.SsmA);
        var ssmDt = AsFloatSpan(layer.SsmDt);
        var normWeight = layer.SsmNorm != null ? AsFloatSpan(layer.SsmNorm) : ReadOnlySpan<float>.Empty;
        var gdnState = _seq.GdnState[layerIdx];

        if (_q4eDebug && layerIdx == 0 && position <= 4)
        {
            double sA = 0; foreach (var x in alpha) sA += x;
            double sB = 0; foreach (var x in beta) sB += x;
            double sQ = 0; foreach (var x in qTiled) sQ += x;
            double sK = 0; foreach (var x in kTiled) sK += x;
            double sV = 0; foreach (var x in v) sV += x;
            (_alphaAccum ??= new double[1])[0] += sA;
            (_betaAccum ??= new double[1])[0] += sB;
            (_qAccum ??= new double[1])[0] += sQ;
            (_kAccum ??= new double[1])[0] += sK;
            (_vAccum ??= new double[1])[0] += sV;
            if (position == 4)
                Console.Error.WriteLine(
                    $"[q4e-dbg] alpha-0(raw) sum={_alphaAccum[0]:F6} beta-0(raw) sum={_betaAccum[0]:F6} " +
                    $"q_tiled-0 sum={_qAccum[0]:F6} k_tiled-0 sum={_kAccum[0]:F6} v-0 sum={_vAccum[0]:F6}");
        }

        Span<float> gdnOut = stackalloc float[valDim];
        // qwen4exp gates the GDN output with sigmoid(z), not SiLU(z) -- confirmed 2026-11-07
        // against TensorSharp's GatedDeltaNetRecurrenceManaged, which documents this exact
        // one-flag difference from the already-verified Qwen 3.5 hybrid model that this shared
        // kernel defaults to.
        if (_vulkanGdn?.TryScan(qTiled, kTiled, v, alpha, beta, ssmA, ssmDt, normWeight, z,
            gdnState, gdnOut, 1, _ssmDtRank, _ssmDState, _eps, layerIdx) != true)
            GdnKernels.GdnRecurrenceDecode(
                qTiled, kTiled, v, alpha, beta, ssmA, ssmDt, normWeight, z,
                gdnState, gdnOut, _ssmDtRank, _ssmDState, _eps, useSigmoidGate: true);

        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"final_output_{layerIdx}.bin"), gdnOut);

        // Output projection
        if (layer.SsmOut != null)
        {
            if (SsmOutF32Experiment)
            {
                // Experiment (Phase 0.2): dot the dequantised f32 weights, no activation rounding.
                var w = AsFloatSpan(layer.SsmOut);
                int inDim = gdnOut.Length;
                for (int r = 0; r < output.Length; r++)
                    output[r] = TensorPrimitives.Dot(w.Slice(r * inDim, inDim), gdnOut);
            }
            else
            {
                ProjOut(layer.SsmOut.Value, gdnOut, output);
            }
        }
    }

    /// <summary>
    /// Image-chunk QSA, phase 1: projects Q (with its gate) and K/V for one token at the M-RoPE position (posT, posY, posX),
    /// and appends K/V and the indexer keys to the sequence caches. Text tokens never call this; see <see cref="ExecuteQsaMixer"/>.
    /// </summary>
    private void QsaAppend(int layerIdx, Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input,
        int posT, int posY, int posX, Span<float> qOut, Span<float> gateOut)
    {
        int totalQDim = _numHeads * _headDim * 2;
        int totalKDim = _numHeadsKv * _headDim;
        int totalVDim = _numHeadsKv * _headDim;

        Span<float> qFull = _qFullScratch.AsSpan(0, totalQDim);
        Proj(layer.AttnQ!.Value, input, qFull);
        Qwen4ExpQsa.SplitAndNormQGated(qFull, AsFloatSpan(layer.AttnQNorm), qOut, gateOut, _numHeads, _headDim, _eps);
        Qwen4ExpRope.ApplyImRope(qOut, posT, posY, posX, _numHeads, _headDim, _hp.RopeDimensionSections, _ropeDim, _ropeTheta);

        Span<float> k = _kScratch.AsSpan(0, totalKDim);
        Proj(layer.AttnK!.Value, input, k);
        var kNorm = AsFloatSpan(layer.AttnKNorm);
        if (!kNorm.IsEmpty)
        {
            for (int h = 0; h < _numHeadsKv; h++)
            {
                var kh = k.Slice(h * _headDim, _headDim);
                float sumSq = TensorPrimitives.SumOfSquares(kh);
                float invRms = 1.0f / MathF.Sqrt(sumSq / _headDim + _eps);
                TensorPrimitives.Multiply(kh, invRms, kh);
                TensorPrimitives.Multiply(kh, kNorm, kh);
            }
        }
        Qwen4ExpRope.ApplyImRope(k, posT, posY, posX, _numHeadsKv, _headDim, _hp.RopeDimensionSections, _ropeDim, _ropeTheta);

        Span<float> v = _vScratch.AsSpan(0, totalVDim);
        Proj(layer.AttnV!.Value, input, v);
        _seq.QsaKeyCache[layerIdx].Add(k.ToArray());
        _seq.QsaValCache[layerIdx].Add(v.ToArray());

        if (layer.IndexKProj != null)
        {
            Span<float> rawIdxK = stackalloc float[_indexerKeyLength];
            Proj(layer.IndexKProj.Value, input, rawIdxK);
            _seq.QsaRawIndexKCache[layerIdx].Add(rawIdxK.ToArray());

            int rawCount = _seq.QsaRawIndexKCache[layerIdx].Count;
            if (rawCount % _indexerKPool == 0)
            {
                int poolIdx = (rawCount / _indexerKPool) - 1;
                Span<float> blockKeys = stackalloc float[_indexerKPool * _indexerKeyLength];
                for (int p = 0; p < _indexerKPool; p++)
                    _seq.QsaRawIndexKCache[layerIdx][poolIdx * _indexerKPool + p].CopyTo(blockKeys.Slice(p * _indexerKeyLength, _indexerKeyLength));
                Span<float> pooledKey = stackalloc float[_indexerKeyLength];
                Qwen4ExpQsa.PoolIndexerKeys(blockKeys, AsFloatSpan(layer.IndexKNorm), pooledKey, _indexerKPool, _indexerKeyLength, _eps);
                int indexerRopeDim = Math.Min(_ropeDim, _indexerKeyLength);
                Qwen4ExpRope.ApplyImRope(pooledKey, poolIdx * _indexerKPool, 1, _indexerKeyLength, _hp.RopeDimensionSections, indexerRopeDim, _ropeTheta);
                _seq.QsaPooledKeys[layerIdx].Add(pooledKey.ToArray());
            }
        }
    }

    /// <summary>
    /// Image-chunk QSA, phase 2: full attention over every cached token (the whole image chunk is already appended, so the
    /// attention inside the image is non-causal, and it stays causal with respect to earlier tokens). Only valid while the
    /// cache fits in the indexer's top-k, where the sparse selection keeps every token.
    /// </summary>
    private void QsaAttendAll(int layerIdx, Qwen4ExpLayerTensors layer, ReadOnlySpan<float> q, ReadOnlySpan<float> gate, Span<float> output)
    {
        int numTokens = _seq.QsaKeyCache[layerIdx].Count;

        float invSqrtD = 1.0f / MathF.Sqrt(_headDim);
        Span<float> attnOut = _attnOutScratch;
        attnOut.Clear();
        float[] scores = new float[numTokens];
        int headsPerKv = _numHeads / _numHeadsKv;

        for (int h = 0; h < _numHeads; h++)
        {
            int kvHead = h / headsPerKv;
            var qh = q.Slice(h * _headDim, _headDim);
            for (int t = 0; t < numTokens; t++)
                scores[t] = TensorPrimitives.Dot(qh, _seq.QsaKeyCache[layerIdx][t].AsSpan(kvHead * _headDim, _headDim)) * invSqrtD;

            RowKernels.SoftmaxInPlace(scores);

            var outHead = attnOut.Slice(h * _headDim, _headDim);
            for (int t = 0; t < numTokens; t++)
            {
                float weight = scores[t];
                if (weight <= 0f || float.IsNaN(weight)) continue;
                var vt = _seq.QsaValCache[layerIdx][t].AsSpan(kvHead * _headDim, _headDim);
                for (int d = 0; d < _headDim; d++)
                    outHead[d] += vt[d] * weight;
            }
        }

        Qwen4ExpQsa.ApplyAttentionGate(attnOut, gate);
        if (layer.AttnOut != null)
            MatVec(layer.AttnOut.Value, attnOut, output);
    }

    /// <summary>
    /// One query head against the first <paramref name="numTokens"/> cached keys: scaled dot scores (unselected tokens get
    /// -inf), softmax, then the weighted sum of values added into <paramref name="outHead"/>. Decode and the layer-major
    /// chunk both call this, so they compute the same thing. The value sum multiplies then adds per element (no FMA), as
    /// the scalar loop it replaced did.
    /// </summary>
    internal static void QsaAttendHead(ReadOnlySpan<float> qh, List<float[]> keys, List<float[]> vals, int kvOffset, int headDim,
        int numTokens, bool[]? selected, float invSqrtD, Span<float> scores, Span<float> outHead, bool? compact = null)
    {
        if ((compact ?? QsaCompact) && selected != null)
        {
            QsaAttendHeadCompact(qh, keys, vals, kvOffset, headDim, numTokens, selected, invSqrtD, scores, outHead);
            return;
        }
        for (int t = 0; t < numTokens; t++)
        {
            if (selected != null && !selected[t]) scores[t] = float.NegativeInfinity;
            else scores[t] = TensorPrimitives.Dot(qh, keys[t].AsSpan(kvOffset, headDim)) * invSqrtD;
        }

        RowKernels.SoftmaxInPlace(scores);

        for (int t = 0; t < numTokens; t++)
        {
            float weight = scores[t];
            if (weight <= 0f || float.IsNaN(weight)) continue;
            AddScaled(outHead, vals[t].AsSpan(kvOffset, headDim), weight);
        }
    }

    /// <summary>
    /// On by default (<c>STINGRAY_Q4E_QSA_COMPACT=0</c> turns it off): the attention over the selected tokens only, in ascending
    /// order, instead of a softmax over every cached token with the unselected ones at minus infinity. Same scores and the same
    /// value order, but the vectorised softmax sums a shorter row, so the last bits can differ from the full row's. At 33k
    /// context it skips about 31k exponentials per head, layer and token. Default since 2026-12-22: perplexity over 32,767
    /// tokens 2.0845 with it and 2.0903 without.
    /// </summary>
    private static readonly bool QsaCompact = Environment.GetEnvironmentVariable("STINGRAY_Q4E_QSA_COMPACT") != "0";

    private static void QsaAttendHeadCompact(ReadOnlySpan<float> qh, List<float[]> keys, List<float[]> vals, int kvOffset, int headDim,
        int numTokens, bool[] selected, float invSqrtD, Span<float> scores, Span<float> outHead)
    {
        int[] idx = System.Buffers.ArrayPool<int>.Shared.Rent(numTokens);
        try
        {
            int m = 0;
            for (int t = 0; t < numTokens; t++)
                if (selected[t]) idx[m++] = t;
            var sc = scores.Slice(0, m);
            for (int i = 0; i < m; i++) sc[i] = TensorPrimitives.Dot(qh, keys[idx[i]].AsSpan(kvOffset, headDim)) * invSqrtD;
            RowKernels.SoftmaxInPlace(sc);
            for (int i = 0; i < m; i++)
            {
                float weight = sc[i];
                if (weight <= 0f || float.IsNaN(weight)) continue;
                AddScaled(outHead, vals[idx[i]].AsSpan(kvOffset, headDim), weight);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(idx);
        }
    }

    /// <summary>out += v * weight per element, multiply then add (no FMA).</summary>
    private static void AddScaled(Span<float> outHead, ReadOnlySpan<float> vt, float weight)
    {
        int headDim = outHead.Length, d = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var w = Vector256.Create(weight);
            ref float o0 = ref MemoryMarshal.GetReference(outHead);
            ref float v0 = ref MemoryMarshal.GetReference(vt);
            for (; d + 8 <= headDim; d += 8)
            {
                var prod = Vector256.LoadUnsafe(ref v0, (nuint)d) * w;
                (Vector256.LoadUnsafe(ref o0, (nuint)d) + prod).StoreUnsafe(ref o0, (nuint)d);
            }
        }
        for (; d < headDim; d++) outHead[d] += vt[d] * weight;
    }

    /// <summary>
    /// <see cref="QsaAttendHead"/> for the query heads that share one KV head (GQA), each key and value read once for all
    /// of them. Every head makes the same Dot calls, softmax and accumulation in the same order as QsaAttendHead, so the
    /// results are identical; only the loops are interchanged. Scores: <paramref name="groupHeads"/> rows of numTokens.
    /// </summary>
    internal static void QsaAttendKvGroup(float[] q, int qOffset, int groupHeads, List<float[]> keys, List<float[]> vals, int kvOffset,
        int headDim, int numTokens, bool[]? selected, float invSqrtD, float[] scores, float[] output, int outOffset, bool? compact = null)
    {
        if ((compact ?? QsaCompact) && selected != null)
        {
            // As QsaAttendHeadCompact for each head, with each selected key and value read once for the whole group.
            int[] idx = System.Buffers.ArrayPool<int>.Shared.Rent(numTokens);
            try
            {
                int m = 0;
                for (int t = 0; t < numTokens; t++)
                    if (selected[t]) idx[m++] = t;
                for (int i = 0; i < m; i++)
                {
                    var kt = keys[idx[i]].AsSpan(kvOffset, headDim);
                    for (int g = 0; g < groupHeads; g++)
                        scores[g * numTokens + i] = TensorPrimitives.Dot(q.AsSpan(qOffset + g * headDim, headDim), kt) * invSqrtD;
                }
                for (int g = 0; g < groupHeads; g++)
                    RowKernels.SoftmaxInPlace(scores.AsSpan(g * numTokens, m));
                for (int i = 0; i < m; i++)
                {
                    var vt = vals[idx[i]].AsSpan(kvOffset, headDim);
                    for (int g = 0; g < groupHeads; g++)
                    {
                        float weight = scores[g * numTokens + i];
                        if (weight <= 0f || float.IsNaN(weight)) continue;
                        AddScaled(output.AsSpan(outOffset + g * headDim, headDim), vt, weight);
                    }
                }
            }
            finally
            {
                System.Buffers.ArrayPool<int>.Shared.Return(idx);
            }
            return;
        }
        for (int t = 0; t < numTokens; t++)
        {
            if (selected != null && !selected[t])
            {
                for (int g = 0; g < groupHeads; g++) scores[g * numTokens + t] = float.NegativeInfinity;
                continue;
            }
            var kt = keys[t].AsSpan(kvOffset, headDim);
            for (int g = 0; g < groupHeads; g++)
                scores[g * numTokens + t] = TensorPrimitives.Dot(q.AsSpan(qOffset + g * headDim, headDim), kt) * invSqrtD;
        }
        for (int g = 0; g < groupHeads; g++)
            RowKernels.SoftmaxInPlace(scores.AsSpan(g * numTokens, numTokens));
        for (int t = 0; t < numTokens; t++)
        {
            var vt = vals[t].AsSpan(kvOffset, headDim);
            for (int g = 0; g < groupHeads; g++)
            {
                float weight = scores[g * numTokens + t];
                if (weight <= 0f || float.IsNaN(weight)) continue;
                AddScaled(output.AsSpan(outOffset + g * headDim, headDim), vt, weight);
            }
        }
    }

    /// <summary>
    /// Per-token query, gate and selection inputs kept by <see cref="ExecuteQsaMixer"/> during a layer-major chunk. A
    /// token with an indexer query (<see cref="IdxQ"/> set) gets its <see cref="Mask"/> in <see cref="QsaAttendChunk"/>.
    /// </summary>
    private sealed class QsaDeferred(int n)
    {
        public readonly float[][] Q = new float[n][], Gate = new float[n][];
        public readonly int[] Count = new int[n];
        public readonly bool[]?[] Mask = new bool[n][];
        public readonly float[]?[] IdxQ = new float[n][];
        public readonly int[] Pools = new int[n];
    }

    /// <summary>
    /// The QSA sparse selection for one query: indexer scores against the first <paramref name="totalPools"/> pooled
    /// keys, the top <paramref name="topKPoolCount"/> pools, and the mask over <paramref name="numTokens"/> cached tokens
    /// (the picked pools' tokens and the incomplete tail), written to <paramref name="mask"/>. The mask is a reused buffer
    /// that may be longer than <paramref name="numTokens"/>; entries past it are stale. Thread-safe: reads the pooled keys,
    /// writes only its own buffers and the mask.
    /// </summary>
    private void BuildQsaSelection(List<float[]> pooledKeys, ReadOnlySpan<float> idxQFull, int totalPools, int topKPoolCount, int numTokens,
        bool[] mask, bool parallelScores = false, ReadOnlySpan<float> suppliedScores = default)
    {
        // Pooled buffers, not stackalloc: they grow with the context (a quarter of a token per entry), about 2 MB at the
        // model's 1M context, past a thread's stack.
        float[] poolScoreArray = System.Buffers.ArrayPool<float>.Shared.Rent(totalPools);
        int[] selectedArray = System.Buffers.ArrayPool<int>.Shared.Rent(totalPools);
        try
        {
            Span<float> poolScores = poolScoreArray.AsSpan(0, totalPools);
            if (suppliedScores.Length >= totalPools)
                suppliedScores[..totalPools].CopyTo(poolScores);
            else if (parallelScores && totalPools >= QsaParallelScorePools)
            {
                // Decode: one query, many pools. Each score is independent, so splitting the range changes nothing.
                float[] q = idxQFull.ToArray();
                int heads = _indexerHeadCount, keyLen = _indexerKeyLength;
                int parts = Math.Min(SimdKernels.CpuThreads, (totalPools + QsaParallelScorePools / 2 - 1) / (QsaParallelScorePools / 2));
                Parallel.For(0, parts, part =>
                {
                    int from = (int)((long)totalPools * part / parts), to = (int)((long)totalPools * (part + 1) / parts);
                    for (int p = from; p < to; p++)
                        poolScoreArray[p] = Qwen4ExpQsa.ComputeBlockScore(q, pooledKeys[p], heads, keyLen);
                });
            }
            else
            {
                for (int p = 0; p < totalPools; p++)
                    poolScores[p] = Qwen4ExpQsa.ComputeBlockScore(idxQFull, pooledKeys[p], _indexerHeadCount, _indexerKeyLength);
            }

            Span<int> selectedPools = selectedArray.AsSpan(0, totalPools);
            int nSelected = Qwen4ExpQsa.SelectTopKPools(poolScores, topKPoolCount, selectedPools);

            mask.AsSpan(0, numTokens).Clear();
            for (int i = 0; i < nSelected; i++)
            {
                int startToken = selectedPools[i] * _indexerKPool;
                for (int t = 0; t < _indexerKPool; t++) mask[startToken + t] = true;
            }
            // Incomplete tail tokens are always retained
            for (int t = totalPools * _indexerKPool; t < numTokens; t++) mask[t] = true;
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(poolScoreArray);
            System.Buffers.ArrayPool<int>.Shared.Return(selectedArray);
        }
    }

    private QsaDeferred? _qsaDefer;
    private bool _qsaCacheOnly;   // ExecuteQsaMixer writes the caches only (MTP head replay and refresh)

    // Pools from which a single query's indexer scores are split across threads (decode at long context; 2,048 pools
    // is about 8k tokens). Below it the work is too small to pay for the hand-off.
    private const int QsaParallelScorePools = 2048;

    /// <summary>
    /// The attention of a layer-major chunk: every (token, head) pair in one parallel pass, each exactly as decode computes
    /// it (<see cref="QsaAttendHead"/> over the keys cached up to that token), then the gate per token. Writes the gated
    /// attention output, [n][heads * headDim], into <paramref name="attnIn"/>.
    /// </summary>
    private void QsaAttendChunk(int layerIdx, QsaDeferred qd, int n, float[] attnIn, int row0 = 0)
    {
        int headDim = _headDim, heads = _numHeads, headsPerKv = _numHeads / _numHeadsKv, qDim = heads * headDim;
        float invSqrtD = 1.0f / MathF.Sqrt(_headDim);
        var keys = _seq.QsaKeyCache[layerIdx];
        var vals = _seq.QsaValCache[layerIdx];
        int maxTokens = 0;
        for (int t = row0; t < row0 + n; t++) maxTokens = Math.Max(maxTokens, qd.Count[t]);

        // Deferred sparse selections, all tokens in parallel (each exactly as ExecuteQsaMixer would have made it).
        var pooled = _seq.QsaPooledKeys[layerIdx];
        int topKPools = Math.Max(1, _indexerTopK / Math.Max(1, _indexerKPool));
        void Select(int t, ReadOnlySpan<float> scores)
        {
            if (qd.IdxQ[t] is not { } idxQ) return;
            bool[] mask = System.Buffers.ArrayPool<bool>.Shared.Rent(qd.Count[t]);
            BuildQsaSelection(pooled, idxQ, qd.Pools[t], topKPools, qd.Count[t], mask, suppliedScores: scores);
            qd.Mask[t] = mask;
        }
        if (_vulkanQsa is { ScoreIndexer: true } indexer)
        {
            for (int tile = row0; tile < row0 + n;)
            {
                if (qd.IdxQ[tile] is null) { int t = tile++; Select(t, default); continue; }
                int first = tile, count = 1;
                while (count < 16 && first + count < row0 + n && qd.IdxQ[first + count] is not null) count++;
                tile += count;
                if (indexer.TryScoreBatch(qd.IdxQ, qd.Pools, first, count, pooled, _indexerHeadCount, _indexerKeyLength,
                    out float[] scores, out int stride))
                    Parallel.For(first, first + count, t => Select(t, scores.AsSpan((t - first) * stride, stride)));
                else Parallel.For(first, first + count, t => Select(t, default));
            }
        }
        else Parallel.For(row0, row0 + n, t => Select(t, default));
        Array.Clear(attnIn, row0 * qDim, n * qDim);
        int kvHeads = _numHeadsKv;
        if (_vulkanQsa != null)
        {
            for (int tile = row0; tile < row0 + n; tile += 16)
            {
                int count = Math.Min(16, row0 + n - tile);
                if (_vulkanQsa.TryAttendBatch(qd.Q, qd.Mask, qd.Count, tile, count, keys, vals, heads, kvHeads, headDim,
                    attnIn.AsSpan(tile * qDim, count * qDim), qd.Gate)) continue;
                for (int t = tile; t < tile + count; t++)
                {
                    if (!_vulkanQsa.TryAttend(qd.Q[t], keys, vals, qd.Mask[t], qd.Count[t], heads, kvHeads, headDim,
                        attnIn.AsSpan(t * qDim, qDim)))
                        for (int kv = 0; kv < kvHeads; kv++)
                            QsaAttendKvGroup(qd.Q[t], kv * headsPerKv * headDim, headsPerKv, keys, vals, kv * headDim,
                                headDim, qd.Count[t], qd.Mask[t], invSqrtD, new float[headsPerKv * maxTokens],
                                attnIn, t * qDim + kv * headsPerKv * headDim);
                    Qwen4ExpQsa.ApplyAttentionGate(attnIn.AsSpan(t * qDim, qDim), qd.Gate[t]);
                }
            }
        }
        else
        {
            Parallel.For(row0 * kvHeads, (row0 + n) * kvHeads, () => new float[headsPerKv * maxTokens], (j, _, scores) =>
            {
                int t = j / kvHeads, kv = j - t * kvHeads;
                QsaAttendKvGroup(qd.Q[t], kv * headsPerKv * headDim, headsPerKv, keys, vals, kv * headDim, headDim, qd.Count[t], qd.Mask[t],
                    invSqrtD, scores, attnIn, t * qDim + kv * headsPerKv * headDim);
                return scores;
            }, _ => { });
            for (int t = row0; t < row0 + n; t++)
                Qwen4ExpQsa.ApplyAttentionGate(attnIn.AsSpan(t * qDim, qDim), qd.Gate[t]);
        }
        for (int t = row0; t < row0 + n; t++)
        {
            // Only the masks rented above (tokens with an indexer query) go back to the pool.
            if (qd.IdxQ[t] is not null && qd.Mask[t] is { } rented)
            {
                qd.Mask[t] = null;
                System.Buffers.ArrayPool<bool>.Shared.Return(rented);
            }
        }
    }

    private void ExecuteQsaMixer(int layerIdx, Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, int position, Span<float> output)
    {
        position += _seq.RopeDelta; // from here on it only sets rotary angles
        output.Clear();
        if (layer.AttnQ == null || layer.AttnK == null || layer.AttnV == null) return;
        long qt = Prof.Now();

        int totalQDim = _numHeads * _headDim * 2;
        int totalKDim = _numHeadsKv * _headDim;
        int totalVDim = _numHeadsKv * _headDim;

        // Q (interleaved Q + gate), K, V. A cache-only step (the MTP head's prompt replay and refresh) needs only the cache
        // writes below, so it skips the query, the indexer query and the attention.
        bool cacheOnly = _qsaCacheOnly;
        Span<float> q = _qScratch;
        Span<float> gate = _qGateScratch;
        if (!cacheOnly)
        {
            Span<float> qFull = _qFullScratch.AsSpan(0, totalQDim);
            Proj(layer.AttnQ.Value, input, qFull);
            var qNorm = AsFloatSpan(layer.AttnQNorm);
            Qwen4ExpQsa.SplitAndNormQGated(qFull, qNorm, q, gate, _numHeads, _headDim, _eps);
        }

        Span<float> k = _kScratch.AsSpan(0, totalKDim);
        Proj(layer.AttnK.Value, input, k);
        var kNorm = AsFloatSpan(layer.AttnKNorm);
        if (!kNorm.IsEmpty)
        {
            for (int h = 0; h < _numHeadsKv; h++)
            {
                var kh = k.Slice(h * _headDim, _headDim);
                float sumSq = TensorPrimitives.SumOfSquares(kh);
                float invRms = 1.0f / MathF.Sqrt(sumSq / _headDim + _eps);
                TensorPrimitives.Multiply(kh, invRms, kh);
                TensorPrimitives.Multiply(kh, kNorm, kh);
            }
        }

        // Apply 4-section IMRoPE to Q and K at current token position
        if (!cacheOnly) Qwen4ExpRope.ApplyImRope(q, position, _numHeads, _headDim, _hp.RopeDimensionSections, _ropeDim, _ropeTheta);
        Qwen4ExpRope.ApplyImRope(k, position, _numHeadsKv, _headDim, _hp.RopeDimensionSections, _ropeDim, _ropeTheta);

        Span<float> v = _vScratch.AsSpan(0, totalVDim);
        Proj(layer.AttnV.Value, input, v);

        // Store K and V in cache
        var kCached = k.ToArray();
        var vCached = v.ToArray();
        _seq.QsaKeyCache[layerIdx].Add(kCached);
        _seq.QsaValCache[layerIdx].Add(vCached);

        // Maintain QSA raw indexer-K cache and form K-pools
        if (layer.IndexKProj != null)
        {
            Span<float> rawIdxK = stackalloc float[_indexerKeyLength];
            Proj(layer.IndexKProj.Value, input, rawIdxK);
            _seq.QsaRawIndexKCache[layerIdx].Add(rawIdxK.ToArray());

            // Check if a full pool of kpool tokens has just been completed
            int rawCount = _seq.QsaRawIndexKCache[layerIdx].Count;
            if (rawCount % _indexerKPool == 0)
            {
                int poolIdx = (rawCount / _indexerKPool) - 1;
                Span<float> blockKeys = stackalloc float[_indexerKPool * _indexerKeyLength];
                for (int p = 0; p < _indexerKPool; p++)
                {
                    int t = poolIdx * _indexerKPool + p;
                    _seq.QsaRawIndexKCache[layerIdx][t].CopyTo(blockKeys.Slice(p * _indexerKeyLength, _indexerKeyLength));
                }
                Span<float> pooledKey = stackalloc float[_indexerKeyLength];
                var indexKNorm = AsFloatSpan(layer.IndexKNorm);
                Qwen4ExpQsa.PoolIndexerKeys(blockKeys, indexKNorm, pooledKey, _indexerKPool, _indexerKeyLength, _eps);

                // Apply IMRoPE to pooled key at first token position of this block
                int blockStartPos = poolIdx * _indexerKPool;
                int indexerRopeDim = Math.Min(_ropeDim, _indexerKeyLength);
                Qwen4ExpRope.ApplyImRope(pooledKey, blockStartPos, 1, _indexerKeyLength, _hp.RopeDimensionSections, indexerRopeDim, _ropeTheta);
                _seq.QsaPooledKeys[layerIdx].Add(pooledKey.ToArray());
            }
        }

        Prof.Add(Prof.QsaProj, ref qt);
        if (cacheOnly) return;
        int numTokens = _seq.QsaKeyCache[layerIdx].Count;
        float invSqrtD = 1.0f / MathF.Sqrt(_headDim);

        Span<float> attnOut = _attnOutScratch;
        attnOut.Clear();

        // Perform sparse block selection if indexer is active and topK is specified
        bool[]? selectedMask = null;
        if (_indexerTopK > 0 && layer.IndexQProj != null && _seq.QsaPooledKeys[layerIdx].Count > 0)
        {
            int totalPools = _seq.QsaPooledKeys[layerIdx].Count;
            int topKPoolCount = Math.Max(1, _indexerTopK / _indexerKPool);

            // Project Indexer Q
            Span<float> idxQFull = stackalloc float[_indexerHeadCount * _indexerKeyLength];
            Proj(layer.IndexQProj.Value, input, idxQFull);

            // Norm and RoPE Indexer Q
            var idxQNorm = AsFloatSpan(layer.IndexQNorm);
            if (!idxQNorm.IsEmpty)
            {
                for (int h = 0; h < _indexerHeadCount; h++)
                {
                    var qh = idxQFull.Slice(h * _indexerKeyLength, _indexerKeyLength);
                    float sumSq = TensorPrimitives.SumOfSquares(qh);
                    float invRms = 1.0f / MathF.Sqrt(sumSq / _indexerKeyLength + _eps);
                    TensorPrimitives.Multiply(qh, invRms, qh);
                    TensorPrimitives.Multiply(qh, idxQNorm, qh);
                }
            }
            int indexerRopeDim = Math.Min(_ropeDim, _indexerKeyLength);
            Qwen4ExpRope.ApplyImRope(idxQFull, position, _indexerHeadCount, _indexerKeyLength, _hp.RopeDimensionSections, indexerRopeDim, _ropeTheta);

            // Layer-major prefill defers the scoring and selection to QsaAttendChunk, which runs them for every token of
            // the chunk in parallel (they read only pools that existed at this token, and pools are never changed later).
            if (_qsaDefer is { } qdSel)
            {
                qdSel.IdxQ[_preT] = idxQFull.ToArray();
                qdSel.Pools[_preT] = totalPools;
            }
            else
            {
                if (_qsaMask is null || _qsaMask.Length < numTokens)
                    _qsaMask = new bool[Math.Max(1024, numTokens + numTokens / 2)];
                selectedMask = _qsaMask;
                if (_vulkanQsa is { ScoreIndexer: true } indexer
                    && indexer.TryScoreBatch([idxQFull.ToArray()], [totalPools], 0, 1, _seq.QsaPooledKeys[layerIdx],
                        _indexerHeadCount, _indexerKeyLength, out float[] scores, out _))
                    BuildQsaSelection(_seq.QsaPooledKeys[layerIdx], idxQFull, totalPools, topKPoolCount, numTokens,
                        selectedMask, suppliedScores: scores);
                else
                    BuildQsaSelection(_seq.QsaPooledKeys[layerIdx], idxQFull, totalPools, topKPoolCount, numTokens, selectedMask,
                        parallelScores: true);
            }
        }

        // Layer-major prefill: keep this token's query, gate and selection; the attention runs for the whole chunk at once
        // (QsaAttendChunk) once every token's key and value is cached.
        if (_qsaDefer is { } qd)
        {
            qd.Q[_preT] = q.ToArray();
            qd.Gate[_preT] = gate.ToArray();
            qd.Count[_preT] = numTokens;
            qd.Mask[_preT] = selectedMask;
            Prof.Add(Prof.QsaAttend, ref qt);
            return;
        }

        // Heads run in parallel, each with its own score row and its own output slice; every head computes exactly what
        // the serial loop did. Score rows live on the heap: a stackalloc of numTokens floats overflows at long context.
        int headsPerKv = _numHeads / _numHeadsKv;
        // Grown with slack: numTokens rises by one per decoded token, and an exact fit would allocate the whole buffer
        // (about 2 MB at 33k tokens) again for each of them.
        if (_qsaScores is null || _qsaScores.Length < _numHeads * numTokens)
            _qsaScores = new float[_numHeads * Math.Max(1024, numTokens + numTokens / 2)];
        var qArr = _qScratch;
        var outArr = _attnOutScratch;
        var keys = _seq.QsaKeyCache[layerIdx];
        var vals = _seq.QsaValCache[layerIdx];
        var selected = selectedMask;
        var scoresAll = _qsaScores!;
        int headDim = _headDim;
        if (_vulkanQsa?.TryAttend(qArr, keys, vals, selected, numTokens, _numHeads, _numHeadsKv, headDim, attnOut) != true)
            SimdKernels.ParallelForCapped(0, _numHeads, h =>
                QsaAttendHead(qArr.AsSpan(h * headDim, headDim), keys, vals, (h / headsPerKv) * headDim, headDim, numTokens, selected,
                    invSqrtD, scoresAll.AsSpan(h * numTokens, numTokens), outArr.AsSpan(h * headDim, headDim)));

        // Apply sigmoid gate to attention output (qwen4exp.cpp:1028)
        Qwen4ExpQsa.ApplyAttentionGate(attnOut, gate);
        Prof.Add(Prof.QsaAttend, ref qt);

        // Output projection
        if (layer.AttnOut != null)
        {
            ProjOut(layer.AttnOut.Value, attnOut, output);
        }
        Prof.Add(Prof.QsaOut, ref qt);
    }

    internal void ExecuteMoe(Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, Span<float> output)
    {
        output.Clear();
        long pt = Prof.Now();

        // 0. Routed experts: softmax router, top-k, renormalised (+ optional scale), SiLU(gate)*up -> down
        //    (llama.cpp qwen4exp.cpp build_moe_ffn call).
        if (_hp.ExpertCount > 0)
        {
            ExecuteRoutedExperts(layer, input, output);
        }
        if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"ffn_moe_out_{layer.LayerIndex}.bin"), output);
        Prof.Add(Prof.Routed, ref pt);

        // 1. Shared expert
        if (layer.FfnGateShexp != null && layer.FfnUpShexp != null && layer.FfnDownShexp != null)
        {
            int shExpDim = (int)layer.FfnDownShexp.Value.Info.Dimensions[0];
            Span<float> shGate = _moeGateScratch.AsSpan(0, shExpDim);
            Span<float> shUp = _moeUpScratch.AsSpan(0, shExpDim);

            Span<float> shOut = _shOutScratch;
            if (_vulkanShared?.TryShared(layer.FfnGateShexp.Value, layer.FfnUpShexp.Value, layer.FfnDownShexp.Value, input, shOut) != true)
            {
                MatVec(layer.FfnGateShexp.Value, input, shGate);
                MatVec(layer.FfnUpShexp.Value, input, shUp);
                // SiLU(gate) * up
                for (int i = 0; i < shExpDim; i++)
                {
                    float g = shGate[i];
                    float sig = 1.0f / (1.0f + MathF.Exp(-g));
                    shGate[i] = (g * sig) * shUp[i];
                }
                MatVec(layer.FfnDownShexp.Value, shGate, shOut);
            }

            // Shared expert scale: sigmoid(ffn_gate_inp_shexp . input)
            if (layer.FfnGateInpShexp != null)
            {
                var wShexp = AsFloatSpan(layer.FfnGateInpShexp);
                float dot = TensorPrimitives.Dot(wShexp, input);
                float scale = 1.0f / (1.0f + MathF.Exp(-dot));
                if (_dumpActive)
                {
                    DumpFloats(Path.Combine(_dumpDir!, $"ffn_shexp_{layer.LayerIndex}.bin"), shOut);
                    DumpFloats(Path.Combine(_dumpDir!, $"shared_expert_gate_sigmoid_{layer.LayerIndex}.bin"), new[] { scale });
                }
                TensorPrimitives.Multiply(shOut, scale, shOut);
            }

            if (_dumpActive) DumpFloats(Path.Combine(_dumpDir!, $"ffn_shexp_gated_{layer.LayerIndex}.bin"), shOut);
            TensorPrimitives.Add(output, shOut, output);
        }
        Prof.Add(Prof.Shared, ref pt);
    }

    private void ExecuteRoutedExperts(Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, Span<float> output)
    {
        if (layer.FfnGateInp is not { } router || layer.FfnDownExps is not { } downExps)
        {
            throw new InvalidOperationException(
                $"qwen4exp layer {layer.LayerIndex}: expert_count={_hp.ExpertCount} but routed expert tensors (ffn_gate_inp / ffn_down_exps) are missing.");
        }

        bool hasSeparate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
        bool hasFused = layer.FfnGateUpExps is not null;

        if (!hasSeparate && !hasFused)
        {
            throw new InvalidOperationException(
                $"qwen4exp layer {layer.LayerIndex}: expert_count={_hp.ExpertCount} but neither separate (ffn_gate_exps, ffn_up_exps) nor fused (ffn_gate_up_exps) tensors were found.");
        }

        int numExperts = _hp.ExpertCount;
        int topK = Math.Min(_hp.ExpertUsedCount, numExperts);
        int interDim = hasSeparate
            ? (int)layer.FfnGateExps!.Value.Info.Dimensions[1]
            : (int)layer.FfnGateUpExps!.Value.Info.Dimensions[1] / 2;

        long rt = Prof.Now();
        Span<float> logits = _routerLogitsScratch.AsSpan(0, numExperts);
        Span<int> topIdx = _moeTopIdxScratch.AsSpan(0, topK);
        Span<float> topW = _moeTopWScratch.AsSpan(0, topK);
        if (_vulkanRouter?.TryRoute(router, input, logits, topIdx, topW, numExperts, topK, _hp.ExpertWeightsScale) != true)
        {
            MatVec(router, input, logits);
            Qwen4ExpMoeRouting.Route(logits, topK, _hp.ExpertWeightsScale, topIdx, topW);
        }
        Prof.Add(Prof.Router, ref rt);
        ObserveDecodeRoutes?.Invoke(layer.LayerIndex, input, logits, topIdx);

        if (_dumpActive)
        {
            int il = layer.LayerIndex;
            DumpFloats(Path.Combine(_dumpDir!, $"ffn_moe_logits_{il}.bin"), logits);
            DumpFloats(Path.Combine(_dumpDir!, $"ffn_moe_weights_norm_{il}.bin"), topW);
            DumpInts(Path.Combine(_dumpDir!, $"ffn_moe_topk_{il}.bin"), topIdx);
        }

        if (_vulkanExperts is { } gpu && !ExpertF32Experiment
            && Qwen4VulkanExperts.Supports(downExps.DType)
            && Qwen4VulkanExperts.Supports((hasSeparate ? layer.FfnGateExps : layer.FfnGateUpExps)!.Value.DType)
            && (!hasSeparate || Qwen4VulkanExperts.Supports(layer.FfnUpExps!.Value.DType)))
        {
            gpu.Run(layer, input, output, topIdx, topW, interDim, hasSeparate,
                _moeGateScratch.AsSpan(0, interDim), _moeUpScratch.AsSpan(0, interDim), _moeDownScratch.AsSpan(0, _embedDim));
            Prof.Add(Prof.Experts, ref rt);
            return;
        }

        if (MoeGrouped && !ExpertF32Experiment && !Q4KQ8K)
        {
            RoutedExpertsGrouped(layer, input, output, topIdx, topW, interDim, hasSeparate, downExps);
            Prof.Add(Prof.Experts, ref rt);
            return;
        }

        Span<float> gate = _moeGateScratch.AsSpan(0, interDim);
        Span<float> up = _moeUpScratch.AsSpan(0, interDim);
        Span<float> down = _moeDownScratch;
        for (int k = 0; k < topK; k++)
        {
            int expert = topIdx[k];
            if (hasSeparate)
            {
                ExpertMatVec(layer.FfnGateExps!.Value, expert, input, gate);
                ExpertMatVec(layer.FfnUpExps!.Value, expert, input, up);
            }
            else
            {
                ExpertMatVec(layer.FfnGateUpExps!.Value, expert, input, gate, rowOffset: 0);
                ExpertMatVec(layer.FfnGateUpExps!.Value, expert, input, up, rowOffset: interDim);
            }

            for (int i = 0; i < interDim; i++)
            {
                float g = gate[i];
                gate[i] = (g / (1.0f + MathF.Exp(-g))) * up[i];
            }
            ExpertMatVec(downExps, expert, gate, down);
            TensorPrimitives.MultiplyAdd(down, topW[k], output, output);
        }
        Prof.Add(Prof.Experts, ref rt);
    }

    // STINGRAY_Q4E_MOE_GROUPED=0 runs a decode token's experts one matvec at a time (A/B runs).
    private static readonly bool MoeGrouped = Environment.GetEnvironmentVariable("STINGRAY_Q4E_MOE_GROUPED") != "0";
    private float[]? _moeGateAll, _moeUpAll, _moeDownAll;

    /// <summary>
    /// A decode token's top-k experts in two or three parallel passes (all gates and ups, then all downs) through
    /// <see cref="MultiTokenMatVec.MatVecMany"/>, instead of three passes per expert. Each matvec uses the same per-row dots
    /// as <see cref="ExpertMatVec"/> and the outputs are added in top-k order, so the result is bit-identical.
    /// </summary>
    private void RoutedExpertsGrouped(Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, Span<float> output,
        ReadOnlySpan<int> topIdx, ReadOnlySpan<float> topW, int interDim, bool hasSeparate, Qwen4ExpTensorRef downExps)
    {
        int topK = topIdx.Length;
        int E = _embedDim;
        EnsureLm(ref _moeGateAll, topK * interDim);
        EnsureLm(ref _moeUpAll, topK * interDim);
        EnsureLm(ref _moeDownAll, topK * E);
        var gateW = hasSeparate ? layer.FfnGateExps!.Value : layer.FfnGateUpExps!.Value;
        var upW = hasSeparate ? layer.FfnUpExps!.Value : layer.FfnGateUpExps!.Value;
        int upOffset = hasSeparate ? 0 : interDim;

        float** outs = stackalloc float*[2 * topK];
        byte** ws = stackalloc byte*[2 * topK];
        float** ins = stackalloc float*[2 * topK];
        fixed (float* pIn = input, pGate = _moeGateAll, pUp = _moeUpAll, pDown = _moeDownAll)
        {
            for (int k = 0; k < topK; k++)
            {
                outs[k] = pGate + (long)k * interDim; ws[k] = ExpertRowPtr(gateW, topIdx[k], 0); ins[k] = pIn;
                outs[topK + k] = pUp + (long)k * interDim; ws[topK + k] = ExpertRowPtr(upW, topIdx[k], upOffset); ins[topK + k] = pIn;
            }
            if (gateW.DType == upW.DType)
                MultiTokenMatVec.MatVecMany(outs, ws, ins, 2 * topK, interDim, E, gateW.DType);
            else
            {
                MultiTokenMatVec.MatVecMany(outs, ws, ins, topK, interDim, E, gateW.DType);
                MultiTokenMatVec.MatVecMany(outs + topK, ws + topK, ins + topK, topK, interDim, E, upW.DType);
            }

            for (int i = 0; i < topK * interDim; i++)
            {
                float g = pGate[i];
                pGate[i] = (g / (1.0f + MathF.Exp(-g))) * pUp[i];
            }

            for (int k = 0; k < topK; k++)
            {
                outs[k] = pDown + (long)k * E; ws[k] = ExpertRowPtr(downExps, topIdx[k], 0); ins[k] = pGate + (long)k * interDim;
            }
            MultiTokenMatVec.MatVecMany(outs, ws, ins, topK, E, interDim, downExps.DType);
        }

        for (int k = 0; k < topK; k++)
            TensorPrimitives.MultiplyAdd(_moeDownAll.AsSpan(k * E, E), topW[k], output, output);
    }

    /// <summary>Pointer to row <paramref name="rowOffset"/> of expert <paramref name="expert"/> in a stacked [in, out, experts] tensor.</summary>
    private static byte* ExpertRowPtr(Qwen4ExpTensorRef tensor, int expert, int rowOffset)
    {
        int inDim = (int)tensor.Info.Dimensions[0];
        int totalRows = (int)tensor.Info.Dimensions[1];
        long bytesPerRow = (long)(inDim / DTypeInfo.BlockSize(tensor.DType)) * DTypeInfo.BytesPerBlock(tensor.DType);
        return tensor.DataPtr + ((long)expert * totalRows + rowOffset) * bytesPerRow;
    }

    /// <summary>Row-sliced matvec into expert <paramref name="expert"/> of a stacked [in, out, experts] tensor.</summary>
    private static void ExpertMatVec(Qwen4ExpTensorRef tensor, int expert, ReadOnlySpan<float> inVec, Span<float> outVec, int rowOffset = 0)
    {
        int inDim = (int)tensor.Info.Dimensions[0];
        int outDim = outVec.Length;
        int totalRows = (int)tensor.Info.Dimensions[1];
        long bytesPerRow = (long)(inDim / DTypeInfo.BlockSize(tensor.DType)) * DTypeInfo.BytesPerBlock(tensor.DType);
        byte* expertPtr = tensor.DataPtr + ((long)expert * totalRows + rowOffset) * bytesPerRow;
        if (ExpertF32Experiment)
        {
            // Experiment (Phase 0.2): dequantised f32 weights, no activation rounding.
            int count = outDim * inDim;
            var wf = new float[count];
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(expertPtr, checked((int)(outDim * bytesPerRow))), wf, tensor.DType, count);
            for (int r = 0; r < outDim; r++)
                outVec[r] = TensorPrimitives.Dot(wf.AsSpan(r * inDim, inDim), inVec);
            return;
        }
        fixed (float* outPtr = outVec, inPtr = inVec)
        {
            if (tensor.DType == DType.Q4_K && Q4KQ8K)
                Q4KQ8KKernels.MatVecQ4K_Q8K(outPtr, expertPtr, inPtr, outDim, inDim);
            else
                SimdKernels.MatVec(outPtr, expertPtr, inPtr, outDim, inDim, tensor.DType);
        }
    }

    private void EmbedToken(int token, Span<float> dest)
    {
        var info = _tensors.TokEmbd.Info;
        int bytesPerRow = (_embedDim / DTypeInfo.BlockSize(info.DType)) * DTypeInfo.BytesPerBlock(info.DType);
        byte* rowPtr = _tensors.TokEmbd.DataPtr + (long)token * bytesPerRow;
        fixed (float* destPtr = dest)
        {
            SimdKernels.DequantRow(rowPtr, destPtr, _embedDim, info.DType);
        }
    }

    private Qwen4VulkanProjection? _vulkanProjection;
    private Qwen4VulkanExperts? _vulkanExperts;
    private Qwen4VulkanRouter? _vulkanRouter;
    internal void AttachVulkanRouter(Qwen4VulkanRouter router) => _vulkanRouter = router;
    private Qwen4VulkanPle? _vulkanPle;
    internal void AttachVulkanPle(Qwen4VulkanPle ple) => _vulkanPle = ple;
    private Qwen4VulkanHc? _vulkanHc;
    internal void AttachVulkanHc(Qwen4VulkanHc hc) => _vulkanHc = hc;
    private Qwen4VulkanQsa? _vulkanQsa;
    internal void AttachVulkanQsa(Qwen4VulkanQsa qsa) => _vulkanQsa = qsa;
    private Qwen4VulkanGdn? _vulkanGdn;
    internal void AttachVulkanGdn(Qwen4VulkanGdn gdn) => _vulkanGdn = gdn;
    private Qwen4VulkanMixers? _vulkanMixers;
    private Qwen4VulkanMixers? _vulkanShared;
    private Qwen4VulkanMixers? _vulkanSharedPrefill;
    private Qwen4VulkanMixers? _vulkanExpertPrefill;
    internal bool VulkanRoutedCpuSingletonsEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_CPU_SINGLE") == "1";
    internal long VulkanRoutedCpuSingletonGroups { get; private set; }
    internal long VulkanRoutedCpuSparseGroups { get; private set; }
    // The singleton experiment remains the default. Larger groups require an explicit opt-in.
    internal int VulkanRoutedCpuMaxRows { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_CPU_MAX_ROWS"), out int maxRows)
            ? Math.Clamp(maxRows, 1, 16) : 1;
    internal void AttachVulkanExperts(Qwen4VulkanExperts experts) => _vulkanExperts = experts;
    internal void AttachVulkanMixers(Qwen4VulkanMixers mixers) => _vulkanMixers = mixers;
    internal void AttachVulkanShared(Qwen4VulkanMixers projections) => _vulkanShared = projections;
    internal void AttachVulkanSharedPrefill(Qwen4VulkanMixers projections) => _vulkanSharedPrefill = projections;
    internal void AttachVulkanExpertPrefill(Qwen4VulkanMixers projections) => _vulkanExpertPrefill = projections;

    internal void AttachVulkanProjection(Qwen4VulkanProjection projection) => _vulkanProjection = projection;

    private void ComputeLogits(ReadOnlySpan<float> input, Span<float> logits)
    {
        if (_vulkanProjection is { } projection) projection.Project(input, logits);
        else MatVec(_tensors.Output, input, logits);
    }

    private static void MatVec(Qwen4ExpTensorRef tensor, ReadOnlySpan<float> inVec, Span<float> outVec)
    {
        int outDim = outVec.Length;
        int inDim = inVec.Length;
        fixed (float* outPtr = outVec, inPtr = inVec)
        {
            MatVecLlamaNumerics(outPtr, tensor.DataPtr, inPtr, outDim, inDim, tensor.DType);
        }
    }

    /// <summary>
    /// Matvec with llama.cpp's activation numerics for the Qwen 3.8 path. llama.cpp's Q5_K matmul quantises the
    /// activation to Q8_K (ggml_vec_dot_q5_K_q8_K). The generic <see cref="SimdKernels.MatVec"/> keeps f32 activations
    /// for Q5_K, which left a 2.2% error at ssm_out (Phase 0.2). Other dtypes already quantise like llama.cpp.
    /// </summary>
    public static void MatVecLlamaNumerics(float* output, byte* weights, float* input, int rows, int cols, DType dtype)
    {
        if (dtype == DType.Q5_K)
            SimdKernels.MatVecQ5K_Q8K(output, weights, input, rows, cols);
        else if (dtype == DType.Q4_K && Q4KQ8K)
            Q4KQ8KKernels.MatVecQ4K_Q8K(output, weights, input, rows, cols);
        else
            SimdKernels.MatVec(output, weights, input, rows, cols, dtype);
    }

    private ReadOnlySpan<float> AsFloatSpan(Qwen4ExpTensorRef? tensorRef)
    {
        if (tensorRef is not { } tensor) return default;
        // Quantized control tensors must be decoded using their actual dtype.
        if (tensor.DType == DType.Float32)
            return new ReadOnlySpan<float>((float*)tensor.DataPtr, checked((int)tensor.Info.ElementCount));
        return GetManagedFloatWeights(tensor);
    }

    // Parallel prefill workers need a managed array. Cache the copy for F32 as well as
    // dequantized tensors so each chunk does not copy the same shared-expert gate.
    internal float[] GetManagedFloatWeights(Qwen4ExpTensorRef tensor)
    {
        nint key = (nint)tensor.DataPtr;
        if (_dequantCache.TryGetValue(key, out var cached)) return cached;
        int count = checked((int)tensor.Info.ElementCount);
        cached = new float[count];
        if (tensor.DType == DType.Float32)
            new ReadOnlySpan<float>((float*)tensor.DataPtr, count).CopyTo(cached);
        else
        {
            long byteSize = DTypeInfo.ByteSize(count, tensor.DType);
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(tensor.DataPtr, checked((int)byteSize)), cached, tensor.DType, count);
        }
        _dequantCache[key] = cached;
        return cached;
    }

    /// <summary>
    /// Dequantized and transposed copy of a layer's <c>ssm_conv1d.weight</c>, from GGUF's
    /// on-disk <c>[channel][kernel]</c> layout into the <c>[kernel][channel]</c> layout
    /// <see cref="GdnKernels.CausalDepthwiseConv1dDecode"/> expects (see the call site's comment
    /// for the source). Cached per tensor pointer, same rationale as <see cref="AsFloatSpan"/>.
    /// </summary>
    private ReadOnlySpan<float> GetTransposedConvWeight(Qwen4ExpLayerTensors layer, int channels)
    {
        var t = layer.SsmConv1d!.Value;
        int count = (int)t.Info.ElementCount;
        nint key = (nint)t.DataPtr;
        if (_convWeightTransposeCache.TryGetValue(key, out var cached)) return cached;

        float[] src;
        if (t.DType == DType.Float32)
        {
            src = new float[count];
            new ReadOnlySpan<float>((float*)t.DataPtr, count).CopyTo(src);
        }
        else
        {
            src = new float[count];
            long byteSize = DTypeInfo.ByteSize(count, t.DType);
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(t.DataPtr, checked((int)byteSize)), src, t.DType, count);
        }

        var dst = new float[count];
        for (int c = 0; c < channels; c++)
            for (int k = 0; k < _ssmDConv; k++)
                dst[k * channels + c] = src[c * _ssmDConv + k];

        _convWeightTransposeCache[key] = dst;
        return dst;
    }

    // GGUF stores blk.N.ple_conv1d.weight as [channel][tap] (tap innermost, bf16). StepDilatedConv reads [tap][channel].
    private ReadOnlySpan<float> GetTransposedPleConv(Qwen4ExpLayerTensors layer)
    {
        var t = layer.PleConv1d!.Value;
        int count = (int)t.Info.ElementCount;
        nint key = (nint)t.DataPtr;
        if (_convWeightTransposeCache.TryGetValue(key, out var cached)) return cached;

        var src = new float[count];
        if (t.DType == DType.Float32)
        {
            new ReadOnlySpan<float>((float*)t.DataPtr, count).CopyTo(src);
        }
        else
        {
            long byteSize = DTypeInfo.ByteSize(count, t.DType);
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(t.DataPtr, checked((int)byteSize)), src, t.DType, count);
        }

        var dst = new float[count];
        Qwen4ExpPle.TransposeConvWeights(src, _hcDim, _pleConvKernel, dst);

        _convWeightTransposeCache[key] = dst;
        return dst;
    }

    /// <summary>
    /// Sum of layer 0's raw GDN-mixer output (post output-projection, pre HC-combine) across
    /// positions 0-4 of a 5-token prefill -- only populated when STINGRAY_Q4E_DEBUG=1. Exposed for
    /// <see cref="OpenTail.Stingray.Tests.Core.Qwen4ExpRealWeightsSmokeTests"/>'s regression test
    /// for the conv1d weight-transpose fix (2026-11-07); not meant for production use.
    /// </summary>
    internal double? DebugLinearAttnOut0Sum => _q4eDebug ? _linearAttnOut0Accum?[0] : null;

    public int VocabSize => _vocabSize;
    public int MaxSeqLen => _maxSeqLen;

    /// <summary>Cap on recorded MTP trunk hiddens (each hcDim floats, ~32 KiB/token on Qwen4).</summary>
    public int MtpHistoryMaxTokens => _mtpHistoryMaxTokens;

    /// <inheritdoc />
    public int MtpHistoryLimit => (int)Math.Min(int.MaxValue, (long)_historyStart + _mtpHistoryMaxTokens);

    /// <summary>MTP trunk hiddens currently recorded.</summary>
    public int MtpHistoryCount => _mtpHistory.Count;

    /// <summary>Bytes held by the recorded MTP trunk hiddens.</summary>
    public long MtpHistoryBytes => (long)_mtpHistory.Count * _hcDim * sizeof(float);

    private static int ResolveMtpHistoryCap(int maxSeqLen)
    {
        // Default budget: 8192 tokens (~256 MiB at 32 KiB/token) — enough for packet/chat
        // contexts, bounded at long context where unconditional recording reached ~1.1 GB
        // at 33k. The engine feeds longer prompts to the head one chunk at a time.
        int cap = Math.Min(maxSeqLen, 8192);
        if (int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_HISTORY_MAX_TOKENS"), out int env) && env >= 0)
            cap = Math.Min(env, maxSeqLen);
        return cap;
    }

    // Optional CPU prefill leaves the host sequence state ready for Vulkan decode.
    // The device caches validate host state on first use and after restores.
    internal bool CpuPrefillWithVulkan { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_CPU_PREFILL") == "1";

    public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0) =>
        PrefillCore(tokens, startPos, wantLogits: true);

    private ReadOnlySpan<float> PrefillCore(IReadOnlyList<int> tokens, int startPos, bool wantLogits)
    {
        if (tokens.Count == 0) return default;
        if (!CpuPrefillWithVulkan) return PrefillCoreImpl(tokens, startPos, wantLogits);

        var saved = (_vulkanProjection, _vulkanExperts, _vulkanRouter, _vulkanPle, _vulkanHc,
            _vulkanQsa, _vulkanGdn, _vulkanMixers, _vulkanShared, _vulkanSharedPrefill, _vulkanExpertPrefill);
        _vulkanProjection = null; _vulkanExperts = null; _vulkanRouter = null; _vulkanPle = null;
        _vulkanHc = null; _vulkanQsa = null; _vulkanGdn = null; _vulkanMixers = null;
        _vulkanShared = null; _vulkanSharedPrefill = null; _vulkanExpertPrefill = null;
        try { return PrefillCoreImpl(tokens, startPos, wantLogits); }
        finally
        {
            (_vulkanProjection, _vulkanExperts, _vulkanRouter, _vulkanPle, _vulkanHc,
                _vulkanQsa, _vulkanGdn, _vulkanMixers, _vulkanShared, _vulkanSharedPrefill, _vulkanExpertPrefill) = saved;
        }
    }

    private ReadOnlySpan<float> PrefillCoreImpl(IReadOnlyList<int> tokens, int startPos, bool wantLogits)
    {
        if (CanPrefillLayerMajor(tokens.Count))
            return PrefillLayerMajor(tokens, startPos, wantLogits);
        for (int i = 0; i < tokens.Count - 1; i++)
            ForwardCore(tokens[i], startPos + i, computeLogits: false);
        var last = ForwardCore(tokens[^1], startPos + tokens.Count - 1, computeLogits: wantLogits);
        return wantLogits ? last.ToArray() : default;
    }

    // ── Layer-major prefill ────────────────────────────────────────────────────────────────────────────────
    // A prompt chunk runs one layer at a time. Matmuls whose inputs do not depend on the per-token recurrence (HC mixes,
    // mixer input projections, mixer output projections, routed and shared experts) run for all tokens of the chunk with
    // MultiTokenMatVec, which uses the same per-row dot kernels as MatVec, so each weight block is read once per chunk.
    // The GDN recurrence, QSA cache appends and attention, and PLE stay per token in token order. Each layer only depends
    // on earlier tokens of the same layer, so the result is bit-identical to Forward token by token.

    // STINGRAY_Q4E_PREFILL_TOKEN=1 keeps prefill token by token (A/B runs).
    private static readonly bool PrefillTokenByToken = Environment.GetEnvironmentVariable("STINGRAY_Q4E_PREFILL_TOKEN") == "1";
    // Larger chunks give each routed expert more tokens per pass. 620-token prompt, bartowski Qwen4, -t 12 (2026-12-11):
    // 128 -> 24.2 / 26.2 tok/s, 512 -> 27.8-28.2, 1024 -> 29.1 / 29.3, text identical. 512 keeps most of the gain at half
    // the buffer memory of 1024.
    /// <summary>Prompt tokens in one layer-major prefill chunk (STINGRAY_Q4E_PREFILL_CHUNK, 512 by default). The memory estimator reads it too.</summary>
    internal static readonly int PrefillChunk =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_PREFILL_CHUNK"), out int pc) && pc > 0 ? pc : 512;

    private Dictionary<nint, float[]>? _preProj;   // precomputed input projections, token-major, keyed by weight pointer
    private Dictionary<nint, float[]>? _deferIn;   // deferred output-projection inputs, token-major
    private bool[]? _deferUsed;                     // which tokens of the chunk deferred an output projection
    private int _preT;                              // token of the chunk the mixer is running

    /// <summary>
    /// Prefill that reports every position's next-token logits (<c>perplexity --batched</c>): the layer-major chunk path,
    /// <paramref name="onLogits"/>(i, logits) after token i of <paramref name="tokens"/>. Falls back to Forward per token
    /// where the chunk path cannot run. With the default settings the logits equal Forward's (the chunk path is
    /// bit-identical), so this scores the prefill-only options (e.g. <c>STINGRAY_Q4E_Q4K_Q8K</c> on the experts).
    /// </summary>
    public void PrefillWithPerPositionLogits(IReadOnlyList<int> tokens, int startPos, Action<int, ReadOnlySpan<float>> onLogits)
    {
        ArgumentNullException.ThrowIfNull(onLogits);
        if (!CpuPrefillWithVulkan)
        {
            PrefillWithPerPositionLogitsCore(tokens, startPos, onLogits);
            return;
        }

        // Per-position scoring must honor the same CPU-prefill handoff as ordinary prefill.
        var saved = (_vulkanProjection, _vulkanExperts, _vulkanRouter, _vulkanPle, _vulkanHc,
            _vulkanQsa, _vulkanGdn, _vulkanMixers, _vulkanShared, _vulkanSharedPrefill, _vulkanExpertPrefill);
        _vulkanProjection = null; _vulkanExperts = null; _vulkanRouter = null; _vulkanPle = null;
        _vulkanHc = null; _vulkanQsa = null; _vulkanGdn = null; _vulkanMixers = null;
        _vulkanShared = null; _vulkanSharedPrefill = null; _vulkanExpertPrefill = null;
        try { PrefillWithPerPositionLogitsCore(tokens, startPos, onLogits); }
        finally
        {
            (_vulkanProjection, _vulkanExperts, _vulkanRouter, _vulkanPle, _vulkanHc,
                _vulkanQsa, _vulkanGdn, _vulkanMixers, _vulkanShared, _vulkanSharedPrefill, _vulkanExpertPrefill) = saved;
        }
    }

    private void PrefillWithPerPositionLogitsCore(IReadOnlyList<int> tokens, int startPos, Action<int, ReadOnlySpan<float>> onLogits)
    {
        if (tokens.Count < 2 || !CanPrefillLayerMajor(tokens.Count))
        {
            for (int i = 0; i < tokens.Count; i++) onLogits(i, Forward(tokens[i], startPos + i));
            return;
        }
        for (int c0 = 0; c0 < tokens.Count; c0 += PrefillChunk)
        {
            int n = Math.Min(PrefillChunk, tokens.Count - c0);
            var logits = new float[n][];
            if (n < 2) logits[0] = Forward(tokens[c0], startPos + c0).ToArray();
            else PrefillChunkLayerMajor(tokens, c0, n, startPos + c0, wantLogits: false, logitsPerToken: logits);
            for (int t = 0; t < n; t++) onLogits(c0 + t, logits[t]);
        }
    }

    internal bool CanPrefillLayerMajor(int count)
    {
        if (PrefillTokenByToken || count < 2 || _dumpDir != null || _q4eDebug || PerturbEps != 0f
            || SsmOutF32Experiment || ExpertF32Experiment)
            return false;
        int pleLayers = 0;
        for (int il = 0; il < _numLayers; il++) if (_tensors.Layers[il].IsPle) pleLayers++;
        return pleLayers <= 1; // PLE pushes one token per call; more than one PLE layer would reorder the pushes
    }

    /// <summary>Input projection of a mixer: a precomputed row inside a layer-major chunk, otherwise a matvec.</summary>
    private void Proj(Qwen4ExpTensorRef w, ReadOnlySpan<float> input, Span<float> output)
    {
        if (_preProj != null && _preProj.TryGetValue((nint)w.DataPtr, out var buf))
        {
            if (Rows(w) != output.Length || buf.Length < _deferUsed!.Length * output.Length)
                throw new InvalidOperationException($"qwen4exp prefill: {w.Name} has {Rows(w)} rows but the mixer reads {output.Length}.");
            buf.AsSpan(_preT * output.Length, output.Length).CopyTo(output);
            return;
        }
        if (_vulkanMixers?.TryProject(w, input, output) != true) MatVec(w, input, output);
    }

    /// <summary>Output projection of a mixer: deferred to one multi-token matvec inside a layer-major chunk.</summary>
    private void ProjOut(Qwen4ExpTensorRef w, ReadOnlySpan<float> input, Span<float> output)
    {
        if (_deferIn != null)
        {
            if (!_deferIn.TryGetValue((nint)w.DataPtr, out var buf))
                _deferIn[(nint)w.DataPtr] = buf = ChunkBuf(SlotDeferOut, _deferUsed!.Length * input.Length);
            input.CopyTo(buf.AsSpan(_preT * input.Length, input.Length));
            _deferUsed![_preT] = true;
            output.Clear();
            return;
        }
        if (_vulkanMixers?.TryProject(w, input, output) != true) MatVec(w, input, output);
    }

    /// <summary>
    /// Multi-token version of <see cref="MatVec(Qwen4ExpTensorRef, ReadOnlySpan{float}, Span{float})"/>, same numerics:
    /// Q5_K keeps MatVecLlamaNumerics per token, every other type goes through MultiTokenMatVec.
    /// </summary>
    /// <param name="inFloat">Leave the inputs in float where that is possible: <see cref="_readsInFloat"/>.</param>
    private static void DenseMulti(byte* w, DType dtype, float[] input, float[] output, int tokens, int rows, int cols, bool inFloat = false)
    {
        fixed (float* pIn = input, pOut = output)
        {
            if (inFloat && PackedSgemmF32.CanGemmQuant(dtype, cols))
                PackedSgemmF32.GemmQuant(pOut, pIn, w, dtype, tokens, rows, cols);
            else if (dtype == DType.Q5_K)
                for (int t = 0; t < tokens; t++) MatVecLlamaNumerics(pOut + (long)t * rows, w, pIn + (long)t * cols, rows, cols, dtype);
            else if (dtype == DType.Q4_K && Q4KQ8K)
                MultiTokenMatVec.MatVecQ4KQ8K(pOut, w, pIn, tokens, rows, cols);
            else
                MultiTokenMatVec.MatVec(pOut, w, pIn, tokens, rows, cols, dtype);
        }
    }

    /// <summary>
    /// <see cref="ExecuteGdnMixer"/> for a layer-major chunk: the per-token conv, SiLU, L2 norms and head tiling run in
    /// token order exactly as there, then the recurrence runs once for the chunk (<see cref="GdnKernels.GdnRecurrenceChunk"/>:
    /// heads in parallel, tokens in order per head) instead of one parallel dispatch per token, and the output projection
    /// is one multi-token matvec. Bit-identical to the per-token mixer.
    /// </summary>
    private void ExecuteGdnMixerChunk(int layerIdx, Qwen4ExpLayerTensors layer, Dictionary<nint, float[]> pre, float[] block, int total,
        ChunkSegment[] segments)
    {
        Array.Clear(block, 0, total * _embedDim);
        if (layer.AttnQkv == null) return;
        var outAll = ChunkBuf(SlotGdnOut, total * _ssmDState * _ssmDtRank);
        foreach (var segment in segments)
        {
            _seq = segment.State;
            GdnMixSegment(layerIdx, layer, pre, outAll, total, segment);
        }
        if (layer.SsmOut is { } ow)
            if (_vulkanMixers?.TryProjectBatch(ow, outAll, block, total, Cols(ow), Rows(ow)) != true)
                DenseMulti(ow.DataPtr, ow.DType, outAll, block, total, Rows(ow), Cols(ow), _readsInFloat);
    }

    /// <summary>The conv, norms and recurrence of one sequence's tokens (rows from <c>segment.Row</c>) of a chunk.</summary>
    private void GdnMixSegment(int layerIdx, Qwen4ExpLayerTensors layer, Dictionary<nint, float[]> pre, float[] outAll, int total,
        ChunkSegment segment)
    {
        int n = segment.Count, row0 = segment.Row;

        int keyDim = _ssmDState * _ssmNGroup;
        int valDim = _ssmDState * _ssmDtRank;
        int qkvDim = keyDim * 2 + valDim;
        int hv = _ssmDtRank;
        float[] qkvAll = pre[(nint)layer.AttnQkv!.Value.DataPtr];
        int qkv0 = row0 * qkvDim;
        float[] zAll = layer.AttnGate is { } g ? pre[(nint)g.DataPtr] : new float[total * valDim];
        float[] alphaAll = layer.SsmAlpha is { } a ? pre[(nint)a.DataPtr] : new float[total * hv];
        float[] betaAll = layer.SsmBeta is { } b ? pre[(nint)b.DataPtr] : new float[total * hv];

        float[] qT = ChunkBuf(SlotGdnQ, n * valDim), kT = ChunkBuf(SlotGdnK, n * valDim), vT = ChunkBuf(SlotGdnV, n * valDim);
        var convState = _seq.GdnConvState[layerIdx];
        bool hasConv = layer.SsmConv1d != null;
        ReadOnlySpan<float> wConvT = hasConv ? GetTransposedConvWeight(layer, qkvDim) : default;
        if (segment.Cap is null && hasConv && _vulkanGdn is { } gpu
            && gpu.TryPrepareScan(qkvAll.AsSpan(qkv0, n * qkvDim), convState, wConvT,
                alphaAll.AsSpan(row0 * hv, n * hv), betaAll.AsSpan(row0 * hv, n * hv),
                AsFloatSpan(layer.SsmA), AsFloatSpan(layer.SsmDt), AsFloatSpan(layer.SsmNorm),
                zAll.AsSpan(row0 * valDim, n * valDim), _seq.GdnState[layerIdx],
                outAll.AsSpan(row0 * valDim, n * valDim), n, _ssmNGroup, hv, _ssmDState, _ssmDConv, _eps, layerIdx))
            return;
        int repeat = _ssmDtRank / Math.Max(1, _ssmNGroup);
        long gt = Prof.Now();

        // Per-token conv, SiLU, L2 norms and head tiling, as ExecuteGdnMixer does them, with the tokens in parallel. The conv
        // reads each token's window of raw inputs (Conv1dStepFromWindow, bit-identical to the decode conv), so tokens do not
        // depend on each other: the first kernel-1 windows start in the conv state, the rest lie inside qkvAll.
        int retained = Math.Max(0, _ssmDConv - 1);
        int headRows = retained + Math.Min(n, retained);
        var head = ChunkBuf(SlotGdnHead, Math.Max(1, headRows * qkvDim));
        if (hasConv && retained > 0)
        {
            convState.AsSpan(0, retained * qkvDim).CopyTo(head);
            qkvAll.AsSpan(qkv0, Math.Min(n, retained) * qkvDim).CopyTo(head.AsSpan(retained * qkvDim));
        }
        var postAll = ChunkBuf(SlotGdnPost, n * qkvDim);
        int nGroup = _ssmNGroup, dState = _ssmDState, kernel = _ssmDConv;
        float eps = _eps;
        fixed (float* pQkv = qkvAll, pHead = head, pPost = postAll, pW = wConvT, pqT = qT, pkT = kT, pvT = vT)
        {
            float* qkvP = pQkv + qkv0, headP = pHead, postP = pPost, wP = pW, qTP = pqT, kTP = pkT, vTP = pvT;
            // A speculative-verify block (a few tokens) runs on this thread, as decode does: a parallel hand-off per layer
            // costs more than the work. The per-token arithmetic is the same either way.
            // Several requests with enough tokens in all do pay for it (three pairs, 2026-12-22: 275 against 359 ms per run).
            if (n < SmallChunkSerialTokens && total < SmallChunkSerialTokens) for (int t = 0; t < n; t++) PrepToken(t);
            else Parallel.For(0, n, PrepToken);

            void PrepToken(int t)
            {
                float* o = postP + (long)t * qkvDim;
                if (hasConv)
                {
                    float* win = t < retained ? headP + (long)t * qkvDim : qkvP + (long)(t - retained) * qkvDim;
                    GdnKernels.Conv1dStepFromWindow(win, wP, o, qkvDim, kernel);
                }
                else new ReadOnlySpan<float>(qkvP + (long)t * qkvDim, qkvDim).CopyTo(new Span<float>(o, qkvDim));
                for (int i = 0; i < qkvDim; i++)
                {
                    float x = o[i];
                    o[i] = x / (1.0f + MathF.Exp(-x));
                }
                var q = new Span<float>(o, keyDim);
                var k = new Span<float>(o + keyDim, keyDim);
                for (int h = 0; h < nGroup; h++)
                {
                    var qh = q.Slice(h * dState, dState);
                    float qSumSq = TensorPrimitives.SumOfSquares(qh);
                    TensorPrimitives.Multiply(qh, 1.0f / MathF.Sqrt(qSumSq + eps), qh);
                    var kh = k.Slice(h * dState, dState);
                    float kSumSq = TensorPrimitives.SumOfSquares(kh);
                    TensorPrimitives.Multiply(kh, 1.0f / MathF.Sqrt(kSumSq + eps), kh);
                }
                var qt = new Span<float>(qTP + (long)t * valDim, valDim);
                var kt = new Span<float>(kTP + (long)t * valDim, valDim);
                if (repeat > 1)
                {
                    GdnKernels.TileHeads(q, qt, nGroup, repeat, dState);
                    GdnKernels.TileHeads(k, kt, nGroup, repeat, dState);
                }
                else
                {
                    q.CopyTo(qt);
                    k.CopyTo(kt);
                }
                new ReadOnlySpan<float>(o + keyDim * 2, valDim).CopyTo(new Span<float>(vTP + (long)t * valDim, valDim));
            }
        }
        // Speculative verify: the conv state after token t (t < n-1) is the kernel-1 raw inputs ending at t, i.e. rows
        // [t+1, t+1+retained) of [old conv state | qkvAll]. Taken before the state is overwritten below.
        if (segment.Cap is { } capC && hasConv && retained > 0)
        {
            for (int t = 0; t < n - 1; t += capC.Stride)
            {
                var dst = capC.ConvBuf(t / capC.Stride, layerIdx, convState.Length);
                convState.AsSpan().CopyTo(dst);
                for (int r = 0; r < retained; r++)
                {
                    int src = t + 1 + r; // row index in [old conv | qkvAll]
                    ReadOnlySpan<float> row = src < retained
                        ? convState.AsSpan(src * qkvDim, qkvDim)
                        : qkvAll.AsSpan(qkv0 + (src - retained) * qkvDim, qkvDim);
                    row.CopyTo(dst.AsSpan(r * qkvDim, qkvDim));
                }
            }
        }
        // The conv state ends as the last kernel-1 raw inputs, as after kernel-1 decode shifts.
        if (hasConv && retained > 0)
        {
            if (n >= retained) qkvAll.AsSpan(qkv0 + (n - retained) * qkvDim, retained * qkvDim).CopyTo(convState);
            else head.AsSpan(n * qkvDim, retained * qkvDim).CopyTo(convState);
        }
        Prof.Add(Prof.GdnPrep, ref gt);
        var ssmA = AsFloatSpan(layer.SsmA);
        var ssmDt = AsFloatSpan(layer.SsmDt);
        var normWeight = layer.SsmNorm != null ? AsFloatSpan(layer.SsmNorm) : ReadOnlySpan<float>.Empty;
        float*[]? statesAfter = null;
        if (segment.Cap is { } capG)
        {
            statesAfter = new float*[n];
            for (int t = 0; t < n - 1; t += capG.Stride)
                statesAfter[t] = VerifyCapture.Ptr(capG.GdnBuf(t / capG.Stride, layerIdx, _seq.GdnState[layerIdx].Length));
        }
        bool ranOnVulkan = segment.Cap is null && _vulkanGdn?.TryScan(qT, kT, vT,
            alphaAll.AsSpan(row0 * hv, n * hv), betaAll.AsSpan(row0 * hv, n * hv), ssmA, ssmDt, normWeight,
            zAll.AsSpan(row0 * valDim, n * valDim), _seq.GdnState[layerIdx],
            outAll.AsSpan(row0 * valDim, n * valDim), n, hv, _ssmDState, _eps, layerIdx) == true;
        if (!ranOnVulkan)
            fixed (float* pq = qT, pk = kT, pv = vT, pa = alphaAll, pb = betaAll, pz = zAll, po = outAll)
                GdnKernels.GdnRecurrenceChunk(n, pq, pk, pv, pa + (long)row0 * hv, pb + (long)row0 * hv, ssmA, ssmDt, normWeight,
                    pz + (long)row0 * valDim, _seq.GdnState[layerIdx], po + (long)row0 * valDim,
                    hv, _ssmDState, _eps, useSigmoidGate: true, statesAfter);
        Prof.Add(Prof.GdnRecur, ref gt);
    }

    private static int Rows(Qwen4ExpTensorRef w) => (int)w.Info.Dimensions[1];
    private static int Cols(Qwen4ExpTensorRef w) => (int)w.Info.Dimensions[0];

    private float[]? _qsaScores, _gdnQkvz;
    private bool[]? _qsaMask;   // decode's sparse selection, rebuilt per layer; its head loop is done before the next one
    private readonly Qwen4MoeRoutingWorkspace _moeRouting = new();
    private float[]? _routerLogits;
    private float[]? _exGate, _exUp, _exDown, _shGate, _shUp, _shOut;
    private float[]? _lmRes, _lmEmb, _lmMixed, _lmInj, _lmBlock, _lmXn, _lmLo, _lmGate, _lmRound;

    private ReadOnlySpan<float> PrefillLayerMajor(IReadOnlyList<int> tokens, int startPos, bool wantLogits)
    {
        ReadOnlySpan<float> last = default;
        for (int c0 = 0; c0 < tokens.Count; c0 += PrefillChunk)
        {
            int n = Math.Min(PrefillChunk, tokens.Count - c0);
            bool isLast = c0 + n == tokens.Count;
            last = PrefillChunkLayerMajor(tokens, c0, n, startPos + c0, wantLogits && isLast);
        }
        return last;
    }

    private ReadOnlySpan<float> PrefillChunkLayerMajor(IReadOnlyList<int> tokens, int offset, int n, int pos0, bool wantLogits,
        float[][]? logitsPerToken = null, (int Index, float Value)[]? winners = null)
    {
        int logicalStart = _seq.TokensProcessed;
        var own = new ChunkSegment { State = _seq, Position = pos0, Count = n, Cap = _verifyCap, Logits = logitsPerToken, Winners = winners };
        RunChunk(tokens, offset, n, [own]);
        if (_mtpHead != null)
            for (int t = 0; t < n; t++)
            {
                _lmRes.AsSpan(t * _hcDim, _hcDim).CopyTo(_resHc);
                RecordMtpHistory(logicalStart + t);
            }
        // The sequence continues from the last token's residual, as after Forward.
        _lmRes.AsSpan((n - 1) * _hcDim, _hcDim).CopyTo(_resHc);
        return wantLogits ? LogitsFromResidual() : default;
    }

    /// <summary>The logits of the residual in <see cref="_resHc"/>, as Forward computes them.</summary>
    private float[] LogitsFromResidual()
    {
        long pt = Prof.Now();
        if (Prof.On) Prof.LogitTokens++;
        HcMix(_resHc, _tensors.HcHeadNorm, _tensors.HcHeadDown, _tensors.HcHeadUp, null, _mixed, Span<float>.Empty);
        Prof.Add(Prof.Head, ref pt);
        ComputeLogits(_mixed, _logits);
        Prof.Add(Prof.Logits, ref pt);
        return _logits.ToArray();
    }

    /// <summary>One sequence's tokens inside a chunk: rows [Row, Row + Count) of every token-major buffer.</summary>
    private sealed class ChunkSegment
    {
        public required Qwen4ExpSequenceState State;
        public int Row, Position, Count;
        public VerifyCapture? Cap;                          // rollback copies (a verify block)
        public float[][]? Logits;                           // logits after every token, or
        public (int Index, float Value)[]? Winners;         // only each row's greedy choice
    }

    /// <summary>A chunk that is one picture: its embeddings and M-RoPE positions, a row per token.</summary>
    private sealed record PictureInput(float[] Embeddings, int[] PosT, int[] PosY, int[] PosX);

    /// <summary>
    /// The trunk over <paramref name="n"/> tokens, one layer at a time, for one or more sequences. Weights are read once for all
    /// tokens; recurrence, attention, PLE and rollback copies belong to a segment's own sequence, so each sequence gets exactly what
    /// a chunk of its own would give it. The residuals after the last layer are left in <see cref="_lmRes"/>. The MTP history is the
    /// caller's job.
    /// </summary>
    private void RunChunk(IReadOnlyList<int> tokens, int offset, int n, ChunkSegment[] segments, PictureInput? picture = null)
    {
        var bound = _seq;
        _readsInFloat = segments.Length == 1 && n >= PackedSgemmF32.MinTokensForReading && SimdKernels.FloatPrefillEnabled;
        try { RunChunkCore(tokens, offset, n, segments, picture); }
        finally { (_seq, _readsInFloat) = (bound, false); }
    }

    /// <summary>
    /// The chunk being read leaves the inputs of its large products in float (<see cref="SimdKernels.FloatPrefillEnabled"/>). Only for one text: where several sessions share a chunk, a
    /// session's result must not depend on how many others there are.
    /// </summary>
    private bool _readsInFloat;

    private void RunChunkCore(IReadOnlyList<int> tokens, int offset, int n, ChunkSegment[] segments, PictureInput? picture)
    {
        int E = _embedDim, H = _hcDim;
        EnsureLm(ref _lmRes, n * H); EnsureLm(ref _lmEmb, n * E); EnsureLm(ref _lmMixed, n * E); EnsureLm(ref _lmInj, n * _hc);
        EnsureLm(ref _lmBlock, n * E); EnsureLm(ref _lmXn, n * H); EnsureLm(ref _lmLo, n * _hcLowRank);
        EnsureLm(ref _lmGate, n * H); EnsureLm(ref _lmRound, n * H);
        float[] res = _lmRes!, emb = _lmEmb!, mixed = _lmMixed!, inj = _lmInj!, block = _lmBlock!;

        if (Prof.On) Prof.Tokens += n;
        long pt = Prof.Now();

        foreach (var segment in segments) segment.State.TokensProcessed += segment.Count;
        for (int t = 0; t < n; t++)
        {
            var e = emb.AsSpan(t * E, E);
            if (picture is null) EmbedToken(tokens[offset + t], e);
            else picture.Embeddings.AsSpan(t * E, E).CopyTo(e);
            for (int c = 0; c < _hc; c++) e.CopyTo(res.AsSpan(t * H + c * E, E));
        }

        for (int il = 0; il < _numLayers; il++)
        {
            var layer = _tensors.Layers[il];

            if (layer.IsPle && layer.PleKey != null && layer.PleValue != null)
            {
                // The n-gram gathers advance the hasher token by token; the key and value projections then run for the
                // whole chunk (MultiTokenMatVec, as MatVec per token), so the 21 MB of PLE weights are read once per
                // chunk instead of once per token. Gate, conv and residual stay per token, in order.
                float[] pleEmbAll = ChunkBuf(SlotPleEmb, n * E), keyAll = ChunkBuf(SlotPleKey, n * H), valAll = ChunkBuf(SlotPleVal, n * E);
                // Every token's rows are found first, so they can be asked for together (AdvisePleRows).
                int pleHeads = _pleHeadRows?.Length ?? 0;
                long[] pleRows = new long[n * pleHeads];
                bool pleTable = false;
                foreach (var segment in segments)
                {
                    _seq = segment.State;
                    for (int i = 0; i < segment.Count; i++)
                    {
                        int t = segment.Row + i;
                        pleTable = PushPleRows(tokens[offset + t], pleRows.AsSpan(t * pleHeads, pleHeads));
                        if (segment.Cap is { } capH && i < segment.Count - 1 && i % capH.Stride == 0)
                            capH.Hasher[i / capH.Stride] = _seq.PleHasher?.Clone();
                    }
                }
                if (pleTable)
                {
                    AdvisePleRows(pleRows);
                    for (int r = 0; r < pleRows.Length; r++)
                        DequantPleRow(pleRows[r], pleEmbAll.AsSpan(r / pleHeads * E + r % pleHeads * _pleHeadDim, _pleHeadDim));
                }
                else emb.AsSpan(0, n * E).CopyTo(pleEmbAll);
                var kw = layer.PleKey.Value; var vw = layer.PleValue.Value;
                if (_vulkanPle?.ProjectPairBatch(kw, vw, pleEmbAll, keyAll, valAll, n, Cols(kw), Rows(kw), Rows(vw)) != true)
                {
                    if (_vulkanPle?.ProjectBatch(kw, pleEmbAll, keyAll, n, Cols(kw), Rows(kw)) != true)
                        DenseMulti(kw.DataPtr, kw.DType, pleEmbAll, keyAll, n, Rows(kw), Cols(kw), _readsInFloat);
                    if (_vulkanPle?.ProjectBatch(vw, pleEmbAll, valAll, n, Cols(vw), Rows(vw)) != true)
                        DenseMulti(vw.DataPtr, vw.DType, pleEmbAll, valAll, n, Rows(vw), Cols(vw), _readsInFloat);
                }
                foreach (var segment in segments)
                {
                    _seq = segment.State;
                    if (_vulkanPle is { } pleGpu && segment.Cap is null && _dumpDir is null
                        && layer.PleConv1d != null && layer.PleNormKey != null && layer.PleNormQuery != null
                        && layer.PleNormConv != null)
                    {
                        int done = 0;
                        while (done < segment.Count)
                        {
                            int t = segment.Row + done, count = Math.Min(16, segment.Count - done);
                            if (!pleGpu.TryBatch(keyAll.AsSpan(t * H, count * H), res.AsSpan(t * H, count * H),
                                valAll.AsSpan(t * E, count * E), AsFloatSpan(layer.PleNormKey),
                                AsFloatSpan(layer.PleNormQuery), AsFloatSpan(layer.PleNormConv), _seq.PleConvHistory,
                                GetTransposedPleConv(layer), E, _hc, _pleConvKernel, _pleNgramSize, _pleHistSlots, _eps, count))
                                break;
                            _seq.PleTokensSeen += count;
                            done += count;
                        }
                        if (done == segment.Count)
                        {
                            res.AsSpan((segment.Row + done - 1) * H, H).CopyTo(_resHc);
                            continue;
                        }
                        // All validated tiles have the same shape, so a rejected first tile uses the scalar path.
                        if (done != 0) throw new InvalidOperationException("PLE batch shape changed within a segment.");
                    }
                    for (int i = 0; i < segment.Count; i++)
                    {
                        int t = segment.Row + i;
                        res.AsSpan(t * H, H).CopyTo(_resHc);
                        ApplyPle(il, segment.Position + i, layer, pleEmbAll.AsSpan(t * E, E), keyAll.AsSpan(t * H, H), valAll.AsSpan(t * E, E));
                        _resHc.AsSpan(0, H).CopyTo(res.AsSpan(t * H, H));
                        if (segment.Cap is { } capP && i < segment.Count - 1 && i % capP.Stride == 0)
                        {
                            capP.PleConv[i / capP.Stride] = (float[])_seq.PleConvHistory.Clone();
                            capP.PleSeen[i / capP.Stride] = _seq.PleTokensSeen;
                        }
                    }
                }
            }
            Prof.Add(Prof.Ple, ref pt);

            HcMixMulti(res, layer.HcAttnNorm, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject, mixed, inj, n);
            Prof.Add(Prof.Mix, ref pt);

            // Mixer: input projections for the whole chunk, the recurrence or attention per token, then the output projection.
            var pre = new Dictionary<nint, float[]>();
            long st = Prof.Now();
            void Pre(Qwen4ExpTensorRef? w)
            {
                if (w is not { } r || pre.ContainsKey((nint)r.DataPtr)) return;
                var buf = ChunkBuf(SlotPre0 + pre.Count, n * Rows(r));
                if (_vulkanMixers?.TryProjectBatch(r, mixed, buf, n, Cols(r), Rows(r)) != true)
                    DenseMulti(r.DataPtr, r.DType, mixed, buf, n, Rows(r), Cols(r), _readsInFloat);
                pre[(nint)r.DataPtr] = buf;
            }
            if (layer.IsRecurrent)
            {
                if (layer.AttnQkv != null) { Pre(layer.AttnQkv); Pre(layer.AttnGate); Pre(layer.SsmAlpha); Pre(layer.SsmBeta); }
            }
            else if (layer.AttnQ != null && layer.AttnK != null && layer.AttnV != null)
            {
                Pre(layer.AttnQ); Pre(layer.AttnK); Pre(layer.AttnV); Pre(layer.IndexKProj);
                if (picture is null) Pre(layer.IndexQProj);
            }

            Prof.Add(Prof.LmProj, ref st);
            if (layer.IsRecurrent)
            {
                ExecuteGdnMixerChunk(il, layer, pre, block, n, segments);
                Prof.Add(Prof.LmCore, ref st);
            }
            else
            {
            _preProj = pre;
            _deferIn = new Dictionary<nint, float[]>();
            _deferUsed = new bool[n];
            var qsaDefer = QsaChunk || picture != null ? new QsaDeferred(n) : null;
            _qsaDefer = qsaDefer;
            try
            {
                foreach (var segment in segments)
                {
                    _seq = segment.State;
                    for (int i = 0; i < segment.Count; i++)
                    {
                        int t = _preT = segment.Row + i;
                        if (picture != null)
                        {
                            qsaDefer!.Q[t] = new float[_numHeads * _headDim];
                            qsaDefer.Gate[t] = new float[_numHeads * _headDim];
                            QsaAppend(il, layer, mixed.AsSpan(t * E, E), picture.PosT[t], picture.PosY[t], picture.PosX[t], qsaDefer.Q[t], qsaDefer.Gate[t]);
                            continue;
                        }
                        ExecuteQsaMixer(il, layer, mixed.AsSpan(t * E, E), segment.Position + i, block.AsSpan(t * E, E));
                    }
                }
            }
            finally
            {
                _preProj = null;
                _qsaDefer = null;
            }
            if (picture != null)
            {
                // Every token of a picture attends to all of it, and to everything before it.
                Array.Fill(qsaDefer!.Count, _seq.QsaKeyCache[il].Count);
            }
            if (qsaDefer != null && layer.AttnOut is { } aOut && qsaDefer.Q[0] != null)
            {
                long at = Prof.Now();
                int qDim = _numHeads * _headDim;
                var attnIn = ChunkBuf(SlotQsaAttn, n * qDim);
                foreach (var segment in segments)
                {
                    _seq = segment.State;
                    QsaAttendChunk(il, qsaDefer, segment.Count, attnIn, segment.Row);
                }
                Prof.Add(Prof.QsaChunkAttn, ref at);
                _deferIn[(nint)aOut.DataPtr] = attnIn;
                Array.Fill(_deferUsed, true);
            }
            Prof.Add(Prof.LmCore, ref st);
            var deferIn = _deferIn; var used = _deferUsed;
            _deferIn = null; _deferUsed = null;
            if (layer.AttnOut is { } ow && deferIn.TryGetValue((nint)ow.DataPtr, out var outIn))
            {
                var outBuf = ChunkBuf(SlotMixerOut, n * E);
                if (_vulkanMixers?.TryProjectBatch(ow, outIn, outBuf, n, Cols(ow), Rows(ow)) != true)
                    DenseMulti(ow.DataPtr, ow.DType, outIn, outBuf, n, Rows(ow), Cols(ow), _readsInFloat);
                for (int t = 0; t < n; t++)
                    if (used[t]) outBuf.AsSpan(t * E, E).CopyTo(block.AsSpan(t * E, E));
            }
            Prof.Add(Prof.LmOut, ref st);
            }
            Prof.Add(layer.IsRecurrent ? Prof.Gdn : Prof.Qsa, ref pt);

            CombineMulti(res, block, inj, n);
            Prof.Add(Prof.Combine, ref pt);

            HcMixMulti(res, layer.HcFfnNorm, layer.HcFfnDown, layer.HcFfnUp, layer.HcFfnInject, mixed, inj, n);
            Prof.Add(Prof.Mix, ref pt);

            ExecuteMoeMulti(layer, mixed, block, n);
            pt = Prof.Now();

            CombineMulti(res, block, inj, n);
            if (_taps is { } taps && taps.SlotOf(il) >= 0)
                foreach (var segment in segments)
                {
                    if (!ReferenceEquals(segment.State, _tapSequence)) continue;
                    _seq = segment.State;
                    int start = segment.State.TokensProcessed - segment.Count;
                    for (int i = 0; i < segment.Count; i++)
                        CaptureLayerTap(il, start + i, res.AsSpan((segment.Row + i) * H, H));
                }
            Prof.Add(Prof.Combine, ref pt);
        }

        foreach (var segment in segments)
            if (segment.Cap is { } capR)
                for (int i = 0; i < segment.Count - 1; i += capR.Stride)
                    capR.Res[i / capR.Stride] = res.AsSpan((segment.Row + i) * H, H).ToArray();

        // Speculative verify: the logits after every token, each as Forward computes them from that token's residual.
        // One head mix per token, then one multi-token pass over the output weights (DenseMulti has ComputeLogits' numerics per
        // token), so the 0.5 GB projection is read once for the block. Tokens whose logits nobody asked for are left out.
        int V = _logits.Length, rows = 0;
        bool full = false;
        foreach (var segment in segments)
            if (segment.Logits != null || segment.Winners != null) { rows += segment.Count; full |= segment.Logits != null; }
        if (rows == 0) return;
        var headIn = new float[rows * E];
        int at0 = 0;
        foreach (var segment in segments)
        {
            if (segment.Logits == null && segment.Winners == null) continue;
            for (int i = 0; i < segment.Count; i++, at0++)
            {
                res.AsSpan((segment.Row + i) * H, H).CopyTo(_resHc);
                HcMix(_resHc, _tensors.HcHeadNorm, _tensors.HcHeadDown, _tensors.HcHeadUp, null, _mixed, Span<float>.Empty);
                _mixed.AsSpan(0, E).CopyTo(headIn.AsSpan(at0 * E, E));
            }
        }
        // A 248k-vocabulary row is almost a megabyte: a verify block reuses one buffer. A long scoring chunk (perplexity) does not
        // keep its hundreds of rows afterwards.
        var outAll = !full || rows <= MaxBatchVerifyTokens ? ChunkBuf(SlotVerify, checked(rows * V)) : new float[(long)rows * V];
        var ow2 = _tensors.Output;
        if (_vulkanProjection?.TryProjectBatch(headIn, outAll, rows) != true)
            DenseMulti(ow2.DataPtr, ow2.DType, headIn, outAll, rows, V, E);
        at0 = 0;
        foreach (var segment in segments)
        {
            if (segment.Logits == null && segment.Winners == null) continue;
            for (int i = 0; i < segment.Count; i++, at0++)
            {
                var row = outAll.AsSpan(at0 * V, V);
                if (segment.Logits is { } logits) logits[i] = row.ToArray();
                else
                {
                    int id = Sampler.Greedy(row);
                    segment.Winners![i] = (id, row[id]);
                }
            }
        }
    }

    private void CombineHc(Span<float> res, ReadOnlySpan<float> block, ReadOnlySpan<float> inj)
    {
        if (_vulkanHc is { } gpu) gpu.Combine(res, block, inj, _hc, _embedDim, 1);
        else Qwen4ExpGatedResidual.Combine(res, block, inj, _hc, _embedDim);
    }

    /// <summary>Combine for every token of a chunk, the tokens in parallel (each token's arithmetic as in Forward).</summary>
    private void CombineMulti(float[] res, float[] block, float[] inj, int n)
    {
        int E = _embedDim, H = _hcDim, hc = _hc;
        if (_vulkanHc is { } gpu) gpu.Combine(res, block, inj, hc, E, n);
        else Parallel.For(0, n, t =>
            Qwen4ExpGatedResidual.Combine(res.AsSpan(t * H, H), block.AsSpan(t * E, E), inj.AsSpan(t * hc, hc), hc, E));
    }

    // Reused per-chunk buffers, one slot per buffer that can be live at the same time. Fresh 5-25 MB arrays per layer
    // cost zeroing and page faults (2026-12-11). Each slot's contents are fully written, or cleared, before they are read,
    // except the deferred output projection's input, whose stale rows (tokens the mixer skipped) are never used.
    private const int SlotPre0 = 0, SlotGdnQ = 8, SlotGdnK = 9, SlotGdnV = 10, SlotGdnOut = 11, SlotGdnPost = 12,
        SlotQsaAttn = 13, SlotMixerOut = 14, SlotDeferOut = 15, SlotPleEmb = 16, SlotPleKey = 17, SlotPleVal = 18, SlotGdnHead = 19,
        SlotVerify = 20, SlotCount = 21;

    // Below this many tokens a chunk's GDN conv/norm stage runs on the calling thread (a speculative-verify block).
    private const int SmallChunkSerialTokens = 4;
    private readonly float[]?[] _chunkBufs = new float[SlotCount][];

    private float[] ChunkBuf(int slot, int size)
    {
        ref float[]? b = ref _chunkBufs[slot];
        if (b == null || b.Length < size) b = new float[size];
        return b;
    }

    private static void EnsureLm(ref float[]? buf, int size)
    {
        if (buf == null || buf.Length < size) buf = new float[size];
    }

    /// <summary>HC mix for every token of a chunk: <see cref="Qwen4ExpGatedResidual.MixStoredMulti"/> where HcMix would use MixStored.</summary>
    private void HcMixMulti(float[] res, Qwen4ExpTensorRef? norm, Qwen4ExpTensorRef? down, Qwen4ExpTensorRef? up,
        Qwen4ExpTensorRef? injW, float[] mixed, float[] inject, int n)
    {
        int E = _embedDim, H = _hcDim;
        if (!HcF32 && _vulkanHc is { } gpu && down is { } gd && up is { } gu
            && gpu.TryMixBatch(res, AsFloatSpan(norm), gd, gu, injW, mixed, inject, n, _hc, E, _hcLowRank, _eps)) return;
        if (_vulkanHc != null)
        {
            for (int t = 0; t < n; t++)
                HcMix(res.AsSpan(t * H, H), norm, down, up, injW, mixed.AsSpan(t * E, E),
                    injW is null ? Span<float>.Empty : inject.AsSpan(t * _hc, _hc));
            return;
        }
        bool stored = !HcF32 && down is { } d && up is { } u
            && Qwen4ExpGatedResidual.IsStoredMixType(d.DType) && Qwen4ExpGatedResidual.IsStoredMixType(u.DType)
            && (injW is not { } i || Qwen4ExpGatedResidual.IsStoredMixType(i.DType));
        if (!stored)
        {
            for (int t = 0; t < n; t++)
                HcMix(res.AsSpan(t * H, H), norm, down, up, injW, mixed.AsSpan(t * E, E),
                    injW is null ? Span<float>.Empty : inject.AsSpan(t * _hc, _hc));
            return;
        }
        var injRef = injW.GetValueOrDefault();
        Qwen4ExpGatedResidual.MixStoredMulti(res, AsFloatSpan(norm),
            down!.Value.DataPtr, down.Value.DType, up!.Value.DataPtr, up.Value.DType,
            injW is null ? null : injRef.DataPtr, injW is null ? DType.Float32 : injRef.DType,
            mixed, injW is null ? null : inject, n, _hc, E, _hcLowRank, _eps, _lmXn!, _lmLo!, _lmGate!, _lmRound!, _readsInFloat);
    }

    /// <summary>
    /// <see cref="ExecuteMoe"/> for every token of a chunk, bit-identical to it per token: routing per token, each used
    /// expert's gate/up/down run once for the tokens routed to it, and each token's expert outputs added in top-k order.
    /// </summary>
    private void ExecuteMoeMulti(Qwen4ExpLayerTensors layer, float[] input, float[] output, int n)
    {
        int E = _embedDim;
        long pt = Prof.Now();
        Array.Clear(output, 0, n * E);

        if (_hp.ExpertCount > 0)
        {
            if (layer.FfnGateInp is not { } router || layer.FfnDownExps is not { } downExps)
                throw new InvalidOperationException($"qwen4exp layer {layer.LayerIndex}: routed expert tensors are missing.");
            bool hasSeparate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
            if (!hasSeparate && layer.FfnGateUpExps is null)
                throw new InvalidOperationException($"qwen4exp layer {layer.LayerIndex}: no gate/up expert tensors.");

            int numExperts = _hp.ExpertCount;
            int topK = Math.Min(_hp.ExpertUsedCount, numExperts);
            int interDim = hasSeparate
                ? (int)layer.FfnGateExps!.Value.Info.Dimensions[1]
                : (int)layer.FfnGateUpExps!.Value.Info.Dimensions[1] / 2;

            _moeRouting.Prepare(n, topK, numExperts);
            var topIdx = _moeRouting.TopIndices;
            var topW = _moeRouting.TopWeights;
            // Tokens route concurrently, each through the same matvec call as decode (its row split, and so its sums, do
            // not depend on the caller), so the routing is unchanged.
            float wScale = _hp.ExpertWeightsScale;
            if (_vulkanRouter?.TryRouteBatch(router, input, topIdx, topW, n, E, numExperts, topK, wScale) == true) { }
            else if (router.DType == DType.Float32)
            {
                // F32 router (bartowski): all tokens in one pass, each logit as the per-token matvec computes it.
                EnsureLm(ref _routerLogits, n * numExperts);
                float[] allLogits = _routerLogits!;
                fixed (float* pl = allLogits, pin = input)
                    SimdKernels.MatVecF32Multi(pl, (float*)router.DataPtr, pin, n, numExperts, E);
                Parallel.For(0, n, t =>
                    Qwen4ExpMoeRouting.Route(allLogits.AsSpan(t * numExperts, numExperts), topK, wScale,
                        topIdx.AsSpan(t * topK, topK), topW.AsSpan(t * topK, topK)));
            }
            else
            Parallel.For(0, n, () => new float[numExperts], (t, _, logits) =>
            {
                MatVec(router, input.AsSpan(t * E, E), logits);
                Qwen4ExpMoeRouting.Route(logits, topK, wScale, topIdx.AsSpan(t * topK, topK), topW.AsSpan(t * topK, topK));
                return logits;
            }, _ => { });
            long rs = pt;
            Prof.Add(Prof.Router, ref rs);

            // Bucket pairs in token order and reuse the routing buffers across layers.
            _moeRouting.Bucketize(topK);
            var count = _moeRouting.Counts;
            var pairOf = _moeRouting.Pairs;
            var usedExperts = _moeRouting.UsedExperts;
            int maxCnt = _moeRouting.MaxCount;
            var gateW = hasSeparate ? layer.FfnGateExps!.Value : layer.FfnGateUpExps!.Value;
            var upW = hasSeparate ? layer.FfnUpExps!.Value : layer.FfnGateUpExps!.Value;
            int upOffset = hasSeparate ? 0 : interDim;
            bool splitSingletons = _vulkanExpertPrefill is not null && VulkanRoutedCpuSingletonsEnabled;
            if (splitSingletons)
                foreach (int x in usedExperts)
                {
                    int rows = count[x + 1] - count[x];
                    if (rows == 1) VulkanRoutedCpuSingletonGroups++;
                    if (rows <= VulkanRoutedCpuMaxRows) VulkanRoutedCpuSparseGroups++;
                }
            bool routedGpu = !splitSingletons && _vulkanExpertPrefill?.TryRoutedBatch(gateW, upW, downExps, upOffset,
                usedExperts, count, pairOf, topW, input, output, n, topK, E, interDim) == true;
            if (!routedGpu)
            {
                EnsureLm(ref _exDown, n * topK * E); var down = _exDown!; // the pairs' outputs, expert by expert
                if (MoeGroupsPrefill && (!Q4KQ8K || MoeQ8KGroupsEnabled) && _vulkanExpertPrefill is null && _repackedGates is null)
                    RoutedExpertsGroups(gateW, upW, upOffset, downExps, usedExperts, count, pairOf, topK, input, down, interDim, n);
                else
                Parallel.For(0, usedExperts.Count,
                    // Sparse Vulkan routing uses this path on every layer. Reuse worker buffers across layers;
                    // only the first cnt rows are read or written, so rented arrays need no clearing.
                    () => splitSingletons
                        ? (gathered: ArrayPool<float>.Shared.Rent(maxCnt * E), gate: ArrayPool<float>.Shared.Rent(maxCnt * interDim),
                           up: ArrayPool<float>.Shared.Rent(maxCnt * interDim), down: ArrayPool<float>.Shared.Rent(maxCnt * E))
                        : (gathered: new float[maxCnt * E], gate: new float[maxCnt * interDim], up: new float[maxCnt * interDim], down: new float[maxCnt * E]),
                    (ui, _, buf) =>
                    {
                        int x = usedExperts[ui];
                        int p0 = count[x], cnt = count[x + 1] - p0;
                        for (int i = 0; i < cnt; i++)
                            input.AsSpan(pairOf[p0 + i] / topK * E, E).CopyTo(buf.gathered.AsSpan(i * E, E));
                        bool gpu = false;
                        if (_vulkanExpertPrefill is { } projections && cnt >= 2
                            && (!splitSingletons || cnt > VulkanRoutedCpuMaxRows))
                        {
                            var g = Qwen4VulkanExperts.Slice(gateW, x, 0, interDim);
                            var u = Qwen4VulkanExperts.Slice(upW, x, upOffset, interDim);
                            var d = Qwen4VulkanExperts.Slice(downExps, x, 0, E);
                            gpu = projections.TrySharedBatch(g, u, d, buf.gathered, buf.down, cnt, E, interDim, E,
                                routedPrefill: splitSingletons);
                        }
                        if (!gpu)
                        {
                            if (_repackedGates?.TryMultiply(gateW, x, 0, interDim, E, buf.gathered, buf.gate, cnt, Q4KQ8K) != true)
                                ExpertMulti(gateW, x, 0, buf.gathered, buf.gate, cnt, interDim, parallel: false);
                            ExpertMulti(upW, x, upOffset, buf.gathered, buf.up, cnt, interDim, parallel: false);
                            for (int i = 0; i < cnt * interDim; i++)
                            {
                                float g = buf.gate[i];
                                buf.gate[i] = (g / (1.0f + MathF.Exp(-g))) * buf.up[i];
                            }
                            ExpertMulti(downExps, x, 0, buf.gate, buf.down, cnt, E, parallel: false);
                        }
                        buf.down.AsSpan(0, cnt * E).CopyTo(down.AsSpan(p0 * E));
                        return buf;
                    },
                    buf =>
                    {
                        if (!splitSingletons) return;
                        ArrayPool<float>.Shared.Return(buf.gathered);
                        ArrayPool<float>.Shared.Return(buf.gate);
                        ArrayPool<float>.Shared.Return(buf.up);
                        ArrayPool<float>.Shared.Return(buf.down);
                    });

                long ct = Prof.Now();
                var placeOf = _moeRouting.Places;
                Parallel.For(0, n, t =>
                {
                    var o = output.AsSpan(t * E, E);
                    for (int k = 0; k < topK; k++)
                        TensorPrimitives.MultiplyAdd(down.AsSpan(placeOf[t * topK + k] * E, E), topW[t * topK + k], o, o);
                });
                Prof.Add(Prof.ExCombine, ref ct);
            }
            Prof.Add(Prof.Experts, ref rs);
        }
        Prof.Add(Prof.Routed, ref pt);

        if (layer.FfnGateShexp != null && layer.FfnUpShexp != null && layer.FfnDownShexp != null)
        {
            var gW = layer.FfnGateShexp.Value; var uW = layer.FfnUpShexp.Value; var dW = layer.FfnDownShexp.Value;
            int shExpDim = (int)dW.Info.Dimensions[0];
            EnsureLm(ref _shGate, n * shExpDim); EnsureLm(ref _shUp, n * shExpDim); EnsureLm(ref _shOut, n * E);
            float[] shGate = _shGate!, shUp = _shUp!, shOut = _shOut!;
            if (_vulkanSharedPrefill?.TrySharedBatch(gW, uW, dW, input, shOut, n, E, shExpDim, E) != true)
            {
                DenseMulti(gW.DataPtr, gW.DType, input, shGate, n, shExpDim, E, _readsInFloat);
                DenseMulti(uW.DataPtr, uW.DType, input, shUp, n, shExpDim, E, _readsInFloat);
                Parallel.For(0, n, t =>
                {
                    for (int i = t * shExpDim, e = i + shExpDim; i < e; i++)
                    {
                        float g = shGate[i];
                        float sig = 1.0f / (1.0f + MathF.Exp(-g));
                        shGate[i] = (g * sig) * shUp[i];
                    }
                });
                DenseMulti(dW.DataPtr, dW.DType, shGate, shOut, n, E, shExpDim, _readsInFloat);
            }
            float[]? wShexp = layer.FfnGateInpShexp is { } gateInp ? GetManagedFloatWeights(gateInp) : null;
            Parallel.For(0, n, t =>
            {
                var so = shOut.AsSpan(t * E, E);
                if (wShexp != null)
                {
                    float dot = TensorPrimitives.Dot(wShexp, input.AsSpan(t * E, E));
                    float scale = 1.0f / (1.0f + MathF.Exp(-dot));
                    TensorPrimitives.Multiply(so, scale, so);
                }
                var o = output.AsSpan(t * E, E);
                TensorPrimitives.Add(o, so, o);
            });
        }
        Prof.Add(Prof.Shared, ref pt);
    }

    /// <summary>
    /// Prefill MoE experts with every expert's row blocks scheduled together: gate and up of all used experts in one pass
    /// (<see cref="MultiTokenMatVec.MatVecPicked"/>, each token's input rounded once for all its experts), then the downs in another
    /// (<see cref="MultiTokenMatVec.MatVecGroups"/>). Bit-identical to one expert per worker with serial kernels: each expert sees the
    /// same tokens, in the same order, through the same row-block code. <paramref name="down"/> holds the outputs expert by expert.
    /// STINGRAY_Q4E_MOE_GROUPS=0 restores one expert per worker.
    /// </summary>
    private void RoutedExpertsGroups(Qwen4ExpTensorRef gateW, Qwen4ExpTensorRef upW, int upOffset, Qwen4ExpTensorRef downW,
        List<int> usedExperts, int[] count, int[] pairOf, int topK, float[] input, float[] down, int interDim, int n)
    {
        int E = _embedDim, pairs = n * topK, u = usedExperts.Count;
        // Busiest experts first, so the parallel loop does not end on one long expert. The order changes no result.
        usedExperts.Sort((a, b) => (count[b + 1] - count[b]).CompareTo(count[a + 1] - count[a]));
        long xt = Prof.Now();
        // Reused across layers and chunks: fresh 10-30 MB arrays per layer cost zeroing and page faults (2026-12-11:
        // in the model the grouped kernels ran 1.25-1.7x slower than the same calls on reused buffers in the bench).
        EnsureLm(ref _exGate, pairs * interDim); EnsureLm(ref _exUp, pairs * interDim);
        float[] gate = _exGate!, up = _exUp!;
        var tokenOf = _moeRouting.Tokens;

        long gateRowBytes = RowBytes(gateW), upRowBytes = RowBytes(upW), downRowBytes = RowBytes(downW);
        int gateRows = (int)gateW.Info.Dimensions[1], upRows = (int)upW.Info.Dimensions[1], downRows = (int)downW.Info.Dimensions[1];
        _moeRouting.PrepareGroups(u);
        var outs = _moeRouting.GroupOutputs; var ws = _moeRouting.GroupWeights;
        var ins = _moeRouting.GroupInputs; var toks = _moeRouting.GroupLengths;
        Prof.Add(Prof.ExChoose, ref xt);
        fixed (int* pTokenOf = tokenOf)
        fixed (float* pInput = input, pGate = gate, pUp = up, pDown = down)
        {
            for (int i = 0; i < u; i++)
            {
                int x = usedExperts[i], p0 = count[x], cnt = count[x + 1] - p0;
                toks[i] = toks[u + i] = cnt;
                ins[i] = ins[u + i] = (nint)(pTokenOf + p0);
                outs[i] = (nint)(pGate + (long)p0 * interDim);
                outs[u + i] = (nint)(pUp + (long)p0 * interDim);
                ws[i] = (nint)(gateW.DataPtr + (long)x * gateRows * gateRowBytes);
                ws[u + i] = (nint)(upW.DataPtr + ((long)x * upRows + upOffset) * upRowBytes);
            }
            fixed (nint* po = outs, pw = ws, pi = ins)
            fixed (int* pt = toks)
            {
                if (gateW.DType == upW.DType)
                    MultiTokenMatVec.MatVecPicked((float**)po, (byte**)pw, pInput, n, (int**)pi, pt, 2 * u, interDim, E, gateW.DType, Q4KQ8K);
                else
                {
                    MultiTokenMatVec.MatVecPicked((float**)po, (byte**)pw, pInput, n, (int**)pi, pt, u, interDim, E, gateW.DType, Q4KQ8K);
                    MultiTokenMatVec.MatVecPicked((float**)po + u, (byte**)pw + u, pInput, n, (int**)pi + u, pt + u, u, interDim, E, upW.DType, Q4KQ8K);
                }
            }
            Prof.Add(Prof.ExGateUp, ref xt);

            int chunkLen = 4096;
            Parallel.For(0, (pairs * interDim + chunkLen - 1) / chunkLen, c =>
            {
                int i0 = c * chunkLen, i1 = Math.Min(pairs * interDim, i0 + chunkLen);
                for (int i = i0; i < i1; i++)
                {
                    float g = gate[i];
                    gate[i] = (g / (1.0f + MathF.Exp(-g))) * up[i];
                }
            });
            Prof.Add(Prof.ExSilu, ref xt);

            for (int i = 0; i < u; i++)
            {
                int x = usedExperts[i], p0 = count[x];
                ins[i] = (nint)(pGate + (long)p0 * interDim);
                outs[i] = (nint)(pDown + (long)p0 * E);
                ws[i] = (nint)(downW.DataPtr + (long)x * downRows * downRowBytes);
            }
            fixed (nint* po = outs, pw = ws, pi = ins)
            fixed (int* pt = toks)
                MultiTokenMatVec.MatVecGroups((float**)po, (byte**)pw, (float**)pi, pt, u, E, interDim, downW.DType, q4kQ8k: Q4KQ8K);
        }
        Prof.Add(Prof.ExDown, ref xt);
    }

    private static long RowBytes(Qwen4ExpTensorRef t)
    {
        int inDim = (int)t.Info.Dimensions[0];
        return (long)(inDim / DTypeInfo.BlockSize(t.DType)) * DTypeInfo.BytesPerBlock(t.DType);
    }

    private static readonly bool MoeGroupsPrefill = Environment.GetEnvironmentVariable("STINGRAY_Q4E_MOE_GROUPS") != "0";
    internal bool MoeQ8KGroupsEnabled { get; set; } = Environment.GetEnvironmentVariable("STINGRAY_Q4E_MOE_Q8K_GROUPS") == "1";

    /// <summary>Multi-token <see cref="ExpertMatVec"/>: rows [rowOffset, rowOffset + outDim) of expert <paramref name="expert"/>.</summary>

    private static void ExpertMulti(Qwen4ExpTensorRef tensor, int expert, int rowOffset, float[] input, float[] output, int tokens, int outDim, bool parallel = true)
    {
        int inDim = (int)tensor.Info.Dimensions[0];
        int totalRows = (int)tensor.Info.Dimensions[1];
        long bytesPerRow = (long)(inDim / DTypeInfo.BlockSize(tensor.DType)) * DTypeInfo.BytesPerBlock(tensor.DType);
        byte* expertPtr = tensor.DataPtr + ((long)expert * totalRows + rowOffset) * bytesPerRow;
        fixed (float* pIn = input, pOut = output)
        {
            if (tensor.DType == DType.Q4_K && Q4KQ8K)
                MultiTokenMatVec.MatVecQ4KQ8K(pOut, expertPtr, pIn, tokens, outDim, inDim, parallel);
            else
                MultiTokenMatVec.MatVec(pOut, expertPtr, pIn, tokens, outDim, inDim, tensor.DType, parallel);
        }
    }

    public void TruncateTo(int length)
    {
        if (length == 0) { ResetCache(); return; }
        if (length == _seq.TokensProcessed) return;
        var held = _snapshot is { } s1 && length == s1.TokensProcessed ? s1
            : _continuationSnapshot is { } s2 && length == s2.TokensProcessed ? s2
            : null;
        if (held is not null)
        {
            // Back to a captured state (chat-turn prefix reuse). The snapshot stays held, so a
            // later turn can return to it again.
            _seq.Restore(held);
            RestoreWindow(ReferenceEquals(held, _snapshot) ? _snapshotWindow : _continuationWindow);
            return;
        }
        // GDN conv/recurrent state and the QSA raw-key/pool caches are destructively updated
        // per token (SupportsPartialRewind defaults to false and is not overridden here), so
        // only a full reset, a no-op at the current length, or a return to the held snapshot is
        // representable -- any other value previously fell through silently instead of rejecting
        // the call, which left whatever state existed unchanged while callers believed the
        // rewind had happened.
        throw new NotSupportedException(
            $"Qwen4ExpForwardPass (alpha): TruncateTo({length}) is not supported -- only " +
            $"full reset (TruncateTo(0)), a no-op (current length {_seq.TokensProcessed}) or the " +
            $"snapshot lengths ({SnapshotLength}, {ContinuationSnapshotLength}) are representable, because GDN/QSA state is " +
            "destructively updated per token.");
    }

    // ── Snapshot (engine prefix reuse across chat turns, issues #21/#102) ──
    // The engine captures one snapshot at the end of the canonical history mid-prefill (or at the
    // end of decode) and, when the next turn's prompt starts with the same tokens, restores it with
    // TruncateTo(SnapshotLength) and prefills only the rest. Without this every agent turn
    // re-prefilled the whole conversation. A snapshot costs a copy of the GDN states and the PLE
    // history; the QSA attention rows are shared, not copied (see Qwen4ExpSequenceState.CopyLists).
    private Qwen4ExpSequenceState? _snapshot;
    private HiddenWindow _snapshotWindow, _continuationWindow;

    // A long prefill advances the head between chunks and drops old hidden rows.
    // Keep the offset with each snapshot. The rows are immutable and shared.
    private readonly record struct HiddenWindow(int Start, float[][] Rows);

    private HiddenWindow SaveWindow() => new(_historyStart, [.. _mtpHistory]);

    private void RestoreWindow(HiddenWindow window)
    {
        _historyStart = window.Start;
        _mtpHistory.Clear();
        _mtpHistory.AddRange(window.Rows);
    }

    /// <inheritdoc />
    public bool SupportsSnapshot => true;

    /// <inheritdoc />
    public int SnapshotLength => _snapshot?.TokensProcessed ?? -1;

    /// <inheritdoc />
    public void CaptureSnapshot()
    {
        _snapshot?.Dispose();
        _snapshot = _seq.Snapshot();
        _snapshotWindow = SaveWindow();
    }

    // The end of the previous reply (see IForwardPass.ContinuationSnapshotLength). Safe to hold
    // beside _snapshot: both share QSA rows, which are only ever appended as fresh arrays.
    private Qwen4ExpSequenceState? _continuationSnapshot;

    /// <inheritdoc />
    public int ContinuationSnapshotLength => _continuationSnapshot?.TokensProcessed ?? -1;

    /// <inheritdoc />
    public void CaptureContinuationSnapshot()
    {
        _continuationSnapshot?.Dispose();
        _continuationSnapshot = _seq.Snapshot();
        _continuationWindow = SaveWindow();
    }

    // ── Saved conversations (ConversationBank) ──

    /// <summary>The trunk and head state at one position, and the trunk hiddens up to it. Attention rows and hiddens are shared by
    /// reference: they are only ever appended as fresh arrays.</summary>
    private sealed class SavedConversation(Qwen4ExpSequenceState state, HiddenWindow history, long bytes, HiddenTapBuffer? tapOwner = null, float[]? tapRows = null) : ISavedConversation
    {
        public Qwen4ExpSequenceState State { get; } = state;
        public HiddenWindow History { get; } = history;
        public HiddenTapBuffer? TapOwner { get; } = tapOwner;
        public float[]? TapRows { get; } = tapRows;
        public int Length => State.TokensProcessed;
        public long Bytes { get; } = bytes;
        public void Dispose() => State.Dispose();
    }

    // Media prefixes are saved during trunk prefill, before draft replay. A
    // snapshot from a plain media request may lack the picture residuals.
    // Replay uses the restored rotary delta, as in a cold media prefill.
    internal bool CanReplayMtpPrefix(ISavedConversation saved) =>
        saved is SavedConversation s && s.History.Start == 0 && s.History.Rows.Length >= s.Length
        && s.State.QsaKeyCache[_numLayers].Count == 0;

    /// <inheritdoc />
    public int MtpCacheLength => _seq.QsaKeyCache[_numLayers].Count;

    /// <inheritdoc />
    public ISavedConversation SaveConversation()
    {
        var state = _seq.Snapshot();
        var history = SaveWindow();
        long bytes = ConversationBytes(state.TokensProcessed, history.Rows.Length, MtpCacheLength);
        return new SavedConversation(state, history, bytes);
    }

    private long ConversationBytes(int tokens, int historyRows, int draftTokens) =>
        FixedStateBytesPerSequence + PerTokenStateBytes * tokens + (long)historyRows * _hcDim * sizeof(float)
        + DraftCacheBytesPerToken * draftTokens;

    internal ISavedConversation? SaveConversationWithinBudget(long budget) =>
        ConversationBytes(_seq.TokensProcessed, _mtpHistory.Count, MtpCacheLength) <= budget ? SaveConversation() : null;

    // A DSpark prefix must restore the target taps as well as the trunk state.
    // Tap arrays are charged to the bank and tied to this exact tap configuration.
    internal bool CanReplayDSparkPrefix(ISavedConversation saved) =>
        _taps is not null && ReferenceEquals(_seq, _tapSequence)
        && saved is SavedConversation s && ReferenceEquals(s.TapOwner, _taps)
        && s.TapRows is not null;

    internal ISavedConversation? SaveConversationWithTaps(long budget)
    {
        if (_taps is not { } taps || !ReferenceEquals(_seq, _tapSequence)) return null;
        int length = _seq.TokensProcessed;
        long count = (long)length * taps.TapDim;
        if (count > Array.MaxLength || length > taps.CapturedPositions) return null;
        long extra = count * sizeof(float);
        // Reject before cloning the trunk state and hidden history when the bank cannot hold it.
        if (extra > budget || ConversationBytes(length, _mtpHistory.Count, MtpCacheLength) > budget - extra) return null;
        var saved = (SavedConversation)SaveConversation();
        var rows = new float[(int)count];
        taps.CopyPrefixTo(rows, saved.Length);
        return new SavedConversation(saved.State, saved.History, saved.Bytes + extra, taps, rows);
    }

    /// <inheritdoc />
    public void RestoreConversation(ISavedConversation saved)
    {
        if (saved is not SavedConversation s) throw new ArgumentException("The state was not saved by a Qwen4Exp forward pass.", nameof(saved));
        _seq.Restore(s.State);
        RestoreWindow(s.History);
        _snapshot?.Dispose();
        _snapshot = null;
        _continuationSnapshot?.Dispose();
        _continuationSnapshot = null;
        _snapshotWindow = _continuationWindow = default;
    }

    internal void RestoreConversationWithTaps(ISavedConversation saved)
    {
        if (!CanReplayDSparkPrefix(saved) || saved is not SavedConversation s || s.TapRows is not { } rows || _taps is not { } taps)
            throw new ArgumentException("The state has no taps for this forward pass.", nameof(saved));
        RestoreConversation(saved);
        taps.RestorePrefix(rows, s.Length);
    }

    /// <summary>The state that <see cref="Forward(int, int)"/> writes to. <c>ResetCache</c> clears it in place, so it stays valid.</summary>
    public Qwen4ExpSequenceState DefaultSequence => _seq;

    public void ResetCache()
    {
        _seq.Reset();
        Array.Clear(_resHc);
        _historyStart = 0;
        _mtpHistory.Clear();
        _snapshot?.Dispose();
        _snapshot = null;
        _continuationSnapshot?.Dispose();
        _continuationSnapshot = null;
        _snapshotWindow = _continuationWindow = default;
    }

    /// <summary>A new, empty sequence state for this model (its own PLE token history and caches).</summary>
    public Qwen4ExpSequenceState CreateSequenceState() => new(
        SeqNumLayers,
        SeqIsRecurrent,
        SeqGdnConvLength,
        SeqGdnStateLength,
        SeqPleHistoryLength,
        _hp.PleLayers != null && _hp.PleLayers.Count > 0 ? new Qwen4ExpPleHasher(_hp) : null);

    /// <summary>Bytes every sequence holds before its first token (see <see cref="Qwen4ExpSequenceState.FixedFloatBytes"/>).</summary>
    public long FixedStateBytesPerSequence => Qwen4ExpSequenceState.FixedFloatBytes(
        SeqNumLayers, SeqIsRecurrent, SeqGdnConvLength, SeqGdnStateLength, SeqPleHistoryLength);

    /// <summary>
    /// Exact growing bytes per token, counted from this model's real layers (attention layers, and which of them have an
    /// indexer), not an assumption. See <see cref="Qwen4ExpSequenceState.PerTokenBytes"/>.
    /// </summary>
    public long PerTokenStateBytes
    {
        get
        {
            int attention = 0, indexers = 0;
            for (int l = 0; l < _numLayers; l++)
            {
                if (_hp.IsRecurrentLayer(l)) continue;
                attention++;
                if (_tensors.Layers[l].IndexKProj != null) indexers++;
            }
            return Qwen4ExpSequenceState.PerTokenBytes(
                attention, indexers, _numHeadsKv, _headDim, _indexerKeyLength, _indexerKPool, _hp.PleLayers is { Count: > 0 });
        }
    }

    internal long DraftCacheBytesPerToken => _mtpHead is null ? 0 :
        Qwen4ExpSequenceState.PerTokenBytes(1, _mtpHead.Layer.IndexKProj is null ? 0 : 1,
            _numHeadsKv, _headDim, _indexerKeyLength, _indexerKPool, false);

    // Sequence-state sizing: one definition, used by both the allocation and the byte count above.
    private int SeqNumLayers => _numLayers + 1; // + the MTP head's block, whose attention cache lives at index _numLayers
    private bool SeqIsRecurrent(int l) => l < _numLayers && _hp.IsRecurrentLayer(l);
    private int SeqGdnConvLength => (_ssmDConv - 1) * _convDim;
    private int SeqGdnStateLength => _ssmDtRank * _ssmDState * _ssmDState;
    private int SeqPleHistoryLength => _pleHistSlots * _hcDim;

    /// <summary>Hyperparameters this pass was built with.</summary>
    public Qwen4ExpHyperparams Hyperparameters => _hp;

    /// <summary>Number of transformer layers.</summary>
    public int NumLayers => _numLayers;

    /// <summary>
    /// HC residual after the last <see cref="Forward(int, int, Qwen4ExpSequenceState)"/> call: the trunk's h_nextn for that
    /// position. Valid until the next forward call.
    /// </summary>
    public ReadOnlySpan<float> LastHcResidual => _resHc;

    private Qwen4ExpMtpHead? _mtpHead;
    private float[]? _mtpEmbed, _mtpEnorm, _mtpHnorm, _mtpRes, _mtpConcat;

    /// <summary>Attaches the qwen4exp MTP draft head (Phase 4). Required before <see cref="ForwardMtp"/>.</summary>
    public void AttachMtpHead(Qwen4ExpMtpHead head)
    {
        _mtpHead = head ?? throw new ArgumentNullException(nameof(head));
        _mtpEmbed ??= new float[_embedDim];
        _mtpEnorm ??= new float[_embedDim];
        _mtpHnorm ??= new float[_hcDim];
        _mtpRes ??= new float[_hcDim];
        _mtpConcat ??= new float[2 * _embedDim];
    }

    /// <summary>
    /// One MTP draft step (reference graph_mtp, qwen4exp.cpp ~529-612). Given the draft token and the trunk's HC residual
    /// <paramref name="hIn"/> at the previous position, returns the draft logits and writes the next residual into
    /// <paramref name="hOut"/>. Uses the head's own attention cache in <paramref name="sequence"/> (index NumLayers).
    /// </summary>
    public ReadOnlySpan<float> ForwardMtp(
        int draftToken, ReadOnlySpan<float> hIn, int position, Qwen4ExpSequenceState sequence, Span<float> hOut)
        => ForwardMtpCore(draftToken, hIn, position, sequence, hOut, cacheOnly: false, draftVocabLimit: false);

    /// <summary>
    /// <see cref="ForwardMtp"/>; with <paramref name="cacheOnly"/> it stops after the attention block, which writes the
    /// head's cache entry at <paramref name="position"/> (the FFN, the output mixer and the full-vocabulary logits do not
    /// feed the cache), and returns no logits. <paramref name="hOut"/> is not written then.
    /// </summary>
    private ReadOnlySpan<float> ForwardMtpCore(
        int draftToken, ReadOnlySpan<float> hIn, int position, Qwen4ExpSequenceState sequence, Span<float> hOut, bool cacheOnly,
        bool draftVocabLimit = false)
    {
        using var writing = SimdKernels.ForWriting();
        var head = _mtpHead ?? throw new InvalidOperationException("No MTP head attached (AttachMtpHead).");
        if (hIn.Length != _hcDim || hOut.Length != _hcDim)
            throw new ArgumentException($"MTP residual must have {_hcDim} values.");
        sequence.ThrowIfDisposed();

        // Text that uses high token ids (Chinese measured: 50% accepted against 89% with the full vocabulary, and the
        // adaptive probe then dropped MTP) drafts over the full vocabulary: more than MtpRecentHighMax of the last
        // 32 tokens through the head at or above the limit turn the reduced draft off. The window counts the
        // prompt replay and the cache refreshes too, so a Chinese prompt starts with the full vocabulary. English code
        // had 4 of 120 generated tokens above 64k.
        if (MtpDraftVocab > 0)
        {
            ObserveDraftToken(draftToken);
        }

        var previous = _seq;
        _seq = sequence;
        try
        {
            int head0 = _numLayers;
            var layer = head.Layer;
            var res = _mtpRes!;

            // 1. token embedding (shared with the trunk), then RMS norm with enorm.
            EmbedToken(draftToken, _mtpEmbed!);
            Qwen4ExpPle.GroupedRmsNorm(_mtpEmbed!, AsFloatSpan(head.EnNorm), _mtpEnorm!, 1, _embedDim, _eps);

            // 2. hidden state: grouped RMS norm per stream with hnorm.
            Qwen4ExpPle.GroupedRmsNorm(hIn, AsFloatSpan(head.HNorm), _mtpHnorm!, _hc, _embedDim, _eps);

            // 3. eh_proj over concat(enorm, hnorm_c) for every stream c.
            var concat = _mtpConcat!;
            for (int c = 0; c < _hc; c++)
            {
                _mtpEnorm!.AsSpan().CopyTo(concat.AsSpan(0, _embedDim));
                _mtpHnorm!.AsSpan(c * _embedDim, _embedDim).CopyTo(concat.AsSpan(_embedDim, _embedDim));
                MatVec(head.EhProj, concat, res.AsSpan(c * _embedDim, _embedDim));
            }

            // 4. attention block with the head's own cache.
            HcMix(res, layer.HcAttnNorm, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject, _mixed, _inject);
            _qsaCacheOnly = cacheOnly;
            try { ExecuteQsaMixer(head0, layer, _mixed, position, _blockOut); }
            finally { _qsaCacheOnly = false; }
            if (cacheOnly) return default;
            Qwen4ExpGatedResidual.Combine(res, _blockOut, _inject, _hc, _embedDim);

            // 5. FFN block (routed MoE + shared expert).
            HcMix(res, layer.HcFfnNorm, layer.HcFfnDown, layer.HcFfnUp, layer.HcFfnInject, _mixed, _inject);
            ExecuteMoe(layer, _mixed, _blockOut);
            Qwen4ExpGatedResidual.Combine(res, _blockOut, _inject, _hc, _embedDim);

            res.AsSpan().CopyTo(hOut);

            // 6. head output mixer (no injection), then the shared output projection.
            HcMix(res, head.HcHeadNorm, head.HcHeadDown, head.HcHeadUp, null, _mixed, Span<float>.Empty);
            // Only the decoder's draft surface (MtpForward) limits the vocabulary; ForwardMtp returns full logits.
            int draftVocab = !draftVocabLimit || System.Numerics.BitOperations.PopCount(_mtpRecentHigh) > MtpRecentHighMax ? 0 : MtpDraftVocab;
            if (draftVocab > 0 && draftVocab < _logits.Length)
            {
                // Draft over the first draftVocab token ids only (BPE ids are roughly in merge order, so the low ids are
                // the common tokens): the head's output projection reads that many rows instead of all 248k. The verify
                // still uses the full vocabulary, so the output is unchanged (greedy) or keeps its distribution (sampled).
                fixed (float* pOut = _logits, pIn = _mixed)
                    MatVecLlamaNumerics(pOut, _tensors.Output.DataPtr, pIn, draftVocab, _embedDim, _tensors.Output.DType);
                _logits.AsSpan(draftVocab).Fill(float.NegativeInfinity);
            }
            else ComputeLogits(_mixed, _logits);
            return _logits;
        }
        finally
        {
            _seq = previous;
        }
    }

    // ── IForwardPass MTP surface (MtpDecoder, sequential path) ─────────────────────────
    // The head's attention cache is the sequence's slot _numLayers. Its replay needs
    // the preceding trunk hidden for each position. Long prefills slide this window.
    private List<float[]> _mtpHistory = new();
    private int _historyStart;

    // In continuous batching, replay the head at each prefill chunk, then discard
    // the chunk's hiddens. Only the last row crosses a scheduler boundary. A shared
    // pass must never look up another request's history at the same position.
    internal T WithDraftWindow<T>(Qwen4ExpSequenceState state, float[]? previousHidden, ref uint recentHigh, Func<T> run, int? position = null)
    {
        var savedSequence = _seq;
        var savedHistory = _mtpHistory;
        uint savedHigh = _mtpRecentHigh;
        _mtpRecentHigh = recentHigh;
        int savedStart = _historyStart;
        _seq = state;
        _mtpHistory = previousHidden is null ? [] : [previousHidden];
        _historyStart = (position ?? state.TokensProcessed) - _mtpHistory.Count;
        try { return run(); }
        finally
        {
            _seq = savedSequence;
            recentHigh = _mtpRecentHigh;
            _mtpRecentHigh = savedHigh;
            _mtpHistory = savedHistory;
            _historyStart = savedStart;
        }
    }
    private float[]? _mtpHidden;

    /// <summary>True once an MTP head is attached.</summary>
    public bool HasMtpHead => _mtpHead != null;

    /// <summary>
    /// SpecType.Auto uses the MTP head (greedy or sampled, reasoning off, no history penalty). Measured 2026-12-19 on bartowski
    /// Qwen4-35B-A3B Q4_K_M, -t 12, 200 tokens, interleaved, 3 rounds: MTP 10.9-11.0 / 11.5-11.9 / 11.2-11.9 tok/s against
    /// plain 9.1-9.5 / 8.7-9.5 / 8.9-9.6 on prose, code and JSON prompts, identical text (levers plan, B4).
    /// STINGRAY_Q4E_MTP_AUTO=0 turns it off.
    /// </summary>
    public bool MtpAutoEligible => HasMtpHead && Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_AUTO") != "0";

    /// <summary>The trunk's HC residual after the last forward: the hidden the head drafts from.</summary>
    public ReadOnlySpan<float> LastHidden => _resHc;

    /// <summary>The head's own hidden output from the last <see cref="MtpForward"/>.</summary>
    public ReadOnlySpan<float> MtpLastHidden => _mtpHidden is null ? default : _mtpHidden;

    /// <summary>One MTP draft step on the default sequence: the token at <paramref name="position"/> with the trunk hidden of
    /// position - 1 predicts the token at position + 1.</summary>
    public ReadOnlySpan<float> MtpForward(int token, int position, ReadOnlySpan<float> prevHidden)
    {
        _mtpHidden ??= new float[_hcDim];
        return ForwardMtpCore(token, prevHidden, position, _seq, _mtpHidden, cacheOnly: false, draftVocabLimit: true);
    }

    /// <summary>The head's cache entry at <paramref name="position"/> only (the <see cref="IForwardPass.MtpAdvanceCache"/>
    /// contract): the attention block of <see cref="MtpForward"/>, without the FFN, the output mixer and the logits.</summary>
    public void MtpAdvanceCache(int token, int position, ReadOnlySpan<float> prevHidden) =>
        AdvanceMtpCache(token, prevHidden, position, _seq);

    /// <summary>The head's cache entry at <paramref name="position"/> in <paramref name="sequence"/>, as
    /// <see cref="ForwardMtp"/> writes it, without the work after the attention block.</summary>
    public void AdvanceMtpCache(int draftToken, ReadOnlySpan<float> hIn, int position, Qwen4ExpSequenceState sequence)
    {
        _mtpHidden ??= new float[_hcDim];
        _ = ForwardMtpCore(draftToken, hIn, position, sequence, _mtpHidden, cacheOnly: true);
    }

    /// <summary>Fills the head's attention cache for prompt tokens from the recorded trunk hiddens (the PrefillMtp contract).</summary>
    public void PrefillMtp(IReadOnlyList<int> tokens, int startPos = 0)
    {
        if (_mtpHead is null) return;
        _mtpHidden ??= new float[_hcDim];
        var zero = new float[_hcDim];
        ReadOnlySpan<float> PrevHidden(int p)
        {
            if (p == 0) return zero;
            var hidden = HiddenAt(p - 1);
            if (!hidden.IsEmpty) return hidden;
            throw new InvalidOperationException(
                $"PrefillMtp at position {p} needs the trunk hidden of position {p - 1}, which was not recorded " +
                $"(MTP history cap {_mtpHistoryMaxTokens} tokens; raise STINGRAY_Q4E_MTP_HISTORY_MAX_TOKENS or shorten the context).");
        }
        if (MtpPrefillChunked && tokens.Count >= 2 && CanPrefillLayerMajor(tokens.Count))
        {
            for (int c0 = 0; c0 < tokens.Count; c0 += PrefillChunk)
            {
                int n = Math.Min(PrefillChunk, tokens.Count - c0);
                if (n < 2)
                {
                    _ = ForwardMtpCore(tokens[c0], PrevHidden(startPos + c0), startPos + c0, _seq, _mtpHidden, cacheOnly: true);
                    continue;
                }
                for (int t = 0; t < n; t++) PrevHidden(startPos + c0 + t);   // the history check, before any cache is written
                PrefillMtpChunk(tokens, c0, n, startPos + c0, PrevHidden);
            }
            return;
        }
        for (int i = 0; i < tokens.Count; i++)
        {
            int p = startPos + i;
            _ = ForwardMtpCore(tokens[i], PrevHidden(p), p, _seq, _mtpHidden, cacheOnly: true);
        }
    }

    internal int DraftPrefillSize => Math.Min(PrefillChunk, _mtpHistoryMaxTokens - 1);

    // A prefix produced without the head may lack the rows needed to catch it up.
    internal bool CanStreamHead(int prefix) =>
        _mtpHistoryMaxTokens > MaxBatchVerifyTokens &&
        (prefix == 0 || (!HiddenAt(prefix - 1).IsEmpty && (_historyStart == 0 || MtpCacheLength > _historyStart)));

    internal float[] PrefillWithHead(IReadOnlyList<int> tokens, int start, bool wantLogits)
    {
        if (tokens.Count == 0 || tokens.Count > DraftPrefillSize)
            throw new ArgumentOutOfRangeException(nameof(tokens));
        if (MtpCacheLength != start || _seq.TokensProcessed != start)
            throw new InvalidOperationException("The draft and trunk caches must both be at the chunk boundary.");
        // Keep just the hidden needed by the next token. The head has already
        // consumed the earlier rows. Each call must fit in the bounded window.
        if (start > 0)
        {
            var previous = _mtpHistory[start - 1 - _historyStart];
            _mtpHistory.Clear();
            _mtpHistory.Add(previous);
            _historyStart = start - 1;
        }
        var logits = PrefillSequence(tokens, start, _seq, wantLogits).ToArray();
        PrefillMtp(tokens, start);
        var last = _mtpHistory[^1];
        _mtpHistory.Clear();
        _mtpHistory.Add(last);
        _historyStart = start + tokens.Count - 1;
        return logits;
    }

    // STINGRAY_Q4E_MTP_PREFILL_CHUNK=0 replays the prompt into the MTP head one token at a time (A/B runs).
    private static readonly bool MtpPrefillChunked = Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_PREFILL_CHUNK") != "0";

    private delegate ReadOnlySpan<float> PrevHiddenAt(int position);

    /// <summary>
    /// The head's cache entries for <paramref name="n"/> prompt tokens at once, equal to n cache-only steps
    /// (<see cref="ForwardMtpCore"/> with cacheOnly): the per-token embedding and norms, then eh_proj for every token and stream
    /// as one multi-token matvec, the HC mix for the chunk, the QSA key, value and indexer-key projections for the chunk, and
    /// the QSA mixer per token in order in cache-only mode (no query, no attention: only its cache writes are wanted). At 6.5k prompt tokens
    /// the per-token replay cost about 3 ms per token, mostly re-reading eh_proj's weights for every token.
    /// </summary>
    private void PrefillMtpChunk(IReadOnlyList<int> tokens, int offset, int n, int pos0, PrevHiddenAt prevHidden)
    {
        var head = _mtpHead!;
        var layer = head.Layer;
        int E = _embedDim, H = _hcDim, head0 = _numLayers;

        // Draft-vocabulary window: every token through the head counts, as in ForwardMtpCore.
        if (MtpDraftVocab > 0)
            for (int t = 0; t < n; t++)
            {
                ObserveDraftToken(tokens[offset + t]);
            }

        // 1-2. eh_proj input rows: for token t and stream c, concat(enorm(embed(token)), hnorm_c(prev hidden)).
        var concat = new float[n * _hc * 2 * E];
        var emb = new float[E];
        var enorm = new float[E];
        var hnorm = new float[H];
        for (int t = 0; t < n; t++)
        {
            EmbedToken(tokens[offset + t], emb);
            Qwen4ExpPle.GroupedRmsNorm(emb, AsFloatSpan(head.EnNorm), enorm, 1, E, _eps);
            Qwen4ExpPle.GroupedRmsNorm(prevHidden(pos0 + t), AsFloatSpan(head.HNorm), hnorm, _hc, E, _eps);
            for (int c = 0; c < _hc; c++)
            {
                int row = (t * _hc + c) * 2 * E;
                enorm.AsSpan().CopyTo(concat.AsSpan(row, E));
                hnorm.AsSpan(c * E, E).CopyTo(concat.AsSpan(row + E, E));
            }
        }
        EnsureLm(ref _lmRes, n * H); EnsureLm(ref _lmMixed, n * E); EnsureLm(ref _lmInj, n * _hc);
        EnsureLm(ref _lmBlock, n * E); EnsureLm(ref _lmXn, n * H); EnsureLm(ref _lmLo, n * _hcLowRank);
        EnsureLm(ref _lmGate, n * H); EnsureLm(ref _lmRound, n * H);
        float[] res = _lmRes!, mixed = _lmMixed!, inj = _lmInj!, block = _lmBlock!;
        // Row (t * hc + c) of the output is stream c of token t, which is where res keeps it ([t][c][E]).
        var ehW = head.EhProj;
        DenseMulti(ehW.DataPtr, ehW.DType, concat, res, n * _hc, Rows(ehW), Cols(ehW));

        // 3. HC mix for the chunk.
        HcMixMulti(res, layer.HcAttnNorm, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject, mixed, inj, n);

        // 4. QSA input projections for the chunk, then the mixer per token (cache writes; attention deferred, not run).
        var pre = new Dictionary<nint, float[]>();
        void Pre(Qwen4ExpTensorRef? w)
        {
            if (w is not { } r || pre.ContainsKey((nint)r.DataPtr)) return;
            var buf = ChunkBuf(SlotPre0 + pre.Count, n * Rows(r));
            DenseMulti(r.DataPtr, r.DType, mixed, buf, n, Rows(r), Cols(r));
            pre[(nint)r.DataPtr] = buf;
        }
        Pre(layer.AttnK); Pre(layer.AttnV); Pre(layer.IndexKProj);   // the queries are not needed for cache writes
        _preProj = pre;
        _deferIn = new Dictionary<nint, float[]>();
        _deferUsed = new bool[n];
        _qsaCacheOnly = true;
        try
        {
            for (int t = 0; t < n; t++)
            {
                _preT = t;
                ExecuteQsaMixer(head0, layer, mixed.AsSpan(t * E, E), pos0 + t, block.AsSpan(t * E, E));
            }
        }
        finally
        {
            _preProj = null;
            _deferIn = null;
            _deferUsed = null;
            _qsaCacheOnly = false;
        }
    }

    /// <summary>Clears the head's attention cache (sequence slot _numLayers). The trunk cache is untouched.</summary>
    public void MtpResetCache()
    {
        _seq.QsaKeyCache[_numLayers].Clear();
        _seq.QsaValCache[_numLayers].Clear();
        _seq.QsaRawIndexKCache[_numLayers].Clear();
        _seq.QsaPooledKeys[_numLayers].Clear();
    }

    /// <summary>
    /// Keeps the MTP head's first <paramref name="length"/> positions. The head holds one K, V and raw indexer-K entry per
    /// position, and one pooled key per complete pool of <c>_indexerKPool</c> positions. Assumes the head was fed from position
    /// 0 (<see cref="PrefillMtp"/> with start 0), so list index equals position.
    /// </summary>
    public void MtpTruncateTo(int length)
    {
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        int head = _numLayers;
        TruncateCache(_seq.QsaKeyCache[head], length);
        TruncateCache(_seq.QsaValCache[head], length);
        TruncateCache(_seq.QsaRawIndexKCache[head], length);
        TruncateCache(_seq.QsaPooledKeys[head], length / _indexerKPool);
    }

    /// <summary>The trunk hidden at an absolute position, from the MTP hidden history. Empty when that position is not recorded.</summary>
    public ReadOnlySpan<float> HiddenAt(int position)
        => (uint)(position - _historyStart) < (uint)_mtpHistory.Count ? _mtpHistory[position - _historyStart] : default;

    private static void TruncateCache(List<float[]> cache, int count)
    {
        if (count < cache.Count) cache.RemoveRange(count, cache.Count - count);
    }

    // Batched verify, replay form: the weights are read once per token, so this is not a speed path yet. It keeps the
    // state before the block, and a rollback restores it and replays the accepted prefix. A multi-row pass is the real gain.
    private Qwen4ExpSequenceState? _batchSnapshot;
    private int _batchStart;
    private int[] _batchTokens = Array.Empty<int>();

    // Keep the normal block near a history boundary. Only longer copies need sparse checkpoints.
    internal const int NormalVerifyTokens = 16;

    /// <summary>Long copies checkpoint the recurrent state sparsely to bound scratch memory.</summary>
    public int MaxBatchVerifyTokens => 3 * NormalVerifyTokens;

    /// <summary>
    /// Opts into the replay form when the chunk path cannot run (it was slower than the sequential MTP path on this CPU:
    /// about 2.0 tok/s against 2.5 plain). The chunk-path verify (<see cref="BatchVerifyChunk"/>) is on by default.
    /// </summary>
    public bool BatchVerifyEnabled { get; set; }

    public bool SupportsBatchVerify => BatchVerifyEnabled || (ChunkVerify && CanPrefillLayerMajor(2));

    public float[][] BatchVerify(int[] tokens, int startPos)
    {
        if (ChunkVerify && CanPrefillLayerMajor(tokens.Length))
            return BatchVerifyChunk(tokens, startPos);
        BeginBatch(tokens, startPos);
        var result = new float[tokens.Length][];
        for (int i = 0; i < tokens.Length; i++)
            result[i] = Forward(tokens[i], startPos + i).ToArray();
        return result;
    }

    public void BatchForward2(int t1, int t2, int startPos, out ReadOnlySpan<float> logits1, out ReadOnlySpan<float> logits2)
    {
        if (ChunkVerify && CanPrefillLayerMajor(2))
        {
            var both = BatchVerifyChunk(new[] { t1, t2 }, startPos);
            logits1 = both[0];
            logits2 = both[1];
            return;
        }
        BeginBatch(new[] { t1, t2 }, startPos);
        logits1 = Forward(t1, startPos).ToArray();
        logits2 = Forward(t2, startPos + 1).ToArray();
    }

    /// <summary>Rolls the state back to <paramref name="lengthAfter"/> (inside the last block) by restoring the snapshot and replaying the accepted prefix.</summary>
    public void RestoreBatchSnapshot(int lengthAfter)
    {
        if (_batchFromChunk)
        {
            RestoreChunkPosition(lengthAfter);
            return;
        }
        if (_batchSnapshot is null)
            throw new InvalidOperationException("No verify block to roll back: call BatchVerify or BatchForward2 first.");
        int keep = lengthAfter - _batchStart;
        if (keep < 0 || keep > _batchTokens.Length)
            throw new ArgumentOutOfRangeException(nameof(lengthAfter), $"lengthAfter must lie inside the last block [{_batchStart}, {_batchStart + _batchTokens.Length}].");
        _seq.Restore(_batchSnapshot);
        TruncateHistory(lengthAfter);
        for (int i = 0; i < keep; i++)
            Forward(_batchTokens[i], _batchStart + i);
    }

    private void BeginBatch(int[] tokens, int startPos)
    {
        if (tokens.Length == 0 || tokens.Length > MaxBatchVerifyTokens)
            throw new ArgumentOutOfRangeException(nameof(tokens), $"a verify block takes 1 to {MaxBatchVerifyTokens} tokens.");
        if (_seq.TokensProcessed != startPos)
            throw new InvalidOperationException($"BatchVerify at {startPos}, but the sequence holds {_seq.TokensProcessed} tokens.");
        _batchSnapshot?.Dispose();
        _batchSnapshot = _seq.Snapshot();
        _batchStart = startPos;
        _batchTokens = (int[])tokens.Clone();
        _batchFromChunk = false;
    }

    // ── Batched verify through the layer-major chunk path ──
    // The verify block runs as one prefill chunk: every weight is read once for the block (the expert union aside), and the
    // chunk path is bit-identical to token-by-token Forward. Rollback starts at the nearest checkpoint.
    // Each checkpoint keeps the GDN states, PLE history and hasher, and residual. QSA rows are append-only.
    // Long blocks may replay one or two tokens after restoring. STINGRAY_Q4E_CHUNK_VERIFY=0 uses full replay.
    private const int MaxWordsOnPool = 4;   // blocks of drafts this short are many short loops, like a single word
    private static readonly bool ChunkVerify = Environment.GetEnvironmentVariable("STINGRAY_Q4E_CHUNK_VERIFY") != "0";
    private VerifyCapture? _verifyCap;      // set only while a verify block runs through the chunk path
    private VerifyCapture? _verifyCapPool;  // the buffers, kept for the next block (grow-only)
    private VerifyCapture? _verifyCapLast;  // the copies of the block that RestoreBatchSnapshot rolls back
    private bool _batchFromChunk;

    public bool SupportsBatchVerifyArgmax => ChunkVerify && CanPrefillLayerMajor(2);

    public (int Index, float Value)[] BatchVerifyArgmax(int[] tokens, int startPos)
    {
        if (tokens.Length == 0 || tokens.Length > MaxBatchVerifyTokens)
            throw new ArgumentOutOfRangeException(nameof(tokens));
        var winners = new (int Index, float Value)[tokens.Length];
        if (ChunkVerify && CanPrefillLayerMajor(tokens.Length))
            BatchVerifyChunk(tokens, startPos, winners);
        else
        {
            var rows = BatchVerify(tokens, startPos);
            for (int t = 0; t < rows.Length; t++)
            {
                int id = Sampler.Greedy(rows[t]);
                winners[t] = (id, rows[t][id]);
            }
        }
        return winners;
    }

    private float[][] BatchVerifyChunk(int[] tokens, int startPos, (int Index, float Value)[]? winners = null)
    {
        int n = tokens.Length;
        using var writing = SimdKernels.ForWriting(n <= MaxWordsOnPool);
        if (n == 0 || n > MaxBatchVerifyTokens)
            throw new ArgumentOutOfRangeException(nameof(tokens), $"a verify block takes 1 to {MaxBatchVerifyTokens} tokens.");
        if (_seq.TokensProcessed != startPos)
            throw new InvalidOperationException($"BatchVerify at {startPos}, but the sequence holds {_seq.TokensProcessed} tokens.");
        _batchSnapshot?.Dispose();
        _batchSnapshot = null;
        _batchStart = startPos;
        _batchTokens = (int[])tokens.Clone();
        _batchFromChunk = true;

        var cap = _verifyCapPool ??= new VerifyCapture(_numLayers);
        cap.Begin(n - 1);
        _verifyCapLast = cap;
        var logits = winners is null ? new float[n][] : null;
        _verifyCap = cap;
        try
        {
            PrefillChunkLayerMajor(tokens, 0, n, startPos, wantLogits: false, logitsPerToken: logits, winners: winners);
        }
        finally
        {
            _verifyCap = null;
        }
        return logits ?? [];
    }

    /// <summary>Back to <paramref name="lengthAfter"/> inside the last chunk-verified block, from the copies it kept.</summary>
    private void RestoreChunkPosition(int lengthAfter)
    {
        int keep = lengthAfter - _batchStart;
        if (keep < 1 || keep > _batchTokens.Length)
            throw new ArgumentOutOfRangeException(nameof(lengthAfter),
                $"lengthAfter must lie inside the last block [{_batchStart + 1}, {_batchStart + _batchTokens.Length}].");
        if (keep == _batchTokens.Length) return; // every token kept: the state already is that
        var cap = _verifyCapLast!;
        int slot = (keep - 1) / cap.Stride;
        int t = slot * cap.Stride;
        int checkpoint = _batchStart + t + 1;
        _seq.RestoreVerifyPosition(checkpoint, _numLayers, cap.Gdn[slot], cap.Conv[slot],
            cap.PleConv[slot] ?? _seq.PleConvHistory, cap.PleConv[slot] != null ? cap.PleSeen[slot] : _seq.PleTokensSeen,
            cap.Hasher[slot], _indexerKPool);
        cap.Res[slot].AsSpan().CopyTo(_resHc);
        TruncateHistory(checkpoint);
        for (int p = checkpoint; p < lengthAfter; p++)
            ForwardCore(_batchTokens[p - _batchStart], p, computeLogits: false);
    }

    /// <summary>Checkpoints taken during verification. Slot i holds the state after token i * Stride.</summary>
    private sealed class VerifyCapture(int layers)
    {
        public float[]?[][] Gdn = [], Conv = [];
        public float[]?[] PleConv = [];
        public int[] PleSeen = [];
        public Qwen4ExpPleHasher?[] Hasher = [];
        public float[][] Res = [];

        // A recurrent snapshot is about 35 MiB. Keep at most 16 and replay at most
        // two tokens on a partial hit. Short blocks still restore every position directly.
        public int Stride { get; private set; }

        public void Begin(int positions)
        {
            Stride = Math.Max(1, (positions + NormalVerifyTokens - 1) / NormalVerifyTokens);
            positions = (positions + Stride - 1) / Stride;
            if (Gdn.Length < positions)
            {
                Array.Resize(ref Gdn, positions); Array.Resize(ref Conv, positions);
                for (int t = 0; t < positions; t++) { Gdn[t] ??= new float[layers][]; Conv[t] ??= new float[layers][]; }
                Array.Resize(ref PleConv, positions); Array.Resize(ref PleSeen, positions);
                Array.Resize(ref Hasher, positions); Array.Resize(ref Res, positions);
            }
            for (int t = 0; t < PleConv.Length; t++) { PleConv[t] = null; Hasher[t] = null; }
        }

        // Pinned, so the GDN kernel can write through a pointer while other threads run.
        public float[] GdnBuf(int t, int layer, int length) =>
            Gdn[t][layer] is { } b && b.Length == length ? b : (Gdn[t][layer] = GC.AllocateUninitializedArray<float>(length, pinned: true));

        public float[] ConvBuf(int t, int layer, int length) =>
            Conv[t][layer] is { } b && b.Length == length ? b : (Conv[t][layer] = new float[length]);

        public static float* Ptr(float[] pinned) => (float*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(pinned));
    }

    /// <summary>Tests only: reads pictures one token at a time, the route the chunk is compared with.</summary>
    internal bool ReadPicturesTokenByToken { get; set; }

    private void TruncateHistory(int position)
    {
        int count = position - _historyStart;
        if ((uint)count < (uint)_mtpHistory.Count) _mtpHistory.RemoveRange(count, _mtpHistory.Count - count);
    }

    private void RecordMtpHistory(int position)
    {
        TruncateHistory(position);
        // Bounded: past the cap nothing is recorded (PrefillMtp then refuses loudly rather
        // than silently drafting from a partial history).
        if (position - _historyStart == _mtpHistory.Count && _mtpHistory.Count < _mtpHistoryMaxTokens) _mtpHistory.Add(_resHc.ToArray());
    }

    /// <summary>
    /// Image chunk (Phase 5.2): forwards the projector embeddings of one image (n tokens, each <c>EmbedDim</c> wide) layer by
    /// layer, so the attention inside the image is non-causal. <paramref name="placeholderTokens"/> are the image placeholder
    /// ids (used by the PLE token path); (<paramref name="posT"/>, <paramref name="posY"/>, <paramref name="posX"/>) are the M-RoPE
    /// positions per token. Afterwards the sequence holds the image and <see cref="Forward(int, int, Qwen4ExpSequenceState)"/>
    /// continues the text. All tokens go through a layer together, as a text chunk's do (<see cref="RunChunk"/>); the
    /// token-by-token route below is for the debug switches, and is what the tests compare with.
    /// </summary>
    public void ForwardImageChunk(
        ReadOnlySpan<float> embeddings, ReadOnlySpan<int> placeholderTokens,
        ReadOnlySpan<int> posT, ReadOnlySpan<int> posY, ReadOnlySpan<int> posX,
        Qwen4ExpSequenceState sequence, bool recordMtp = false)
    {
        if (!CpuPrefillWithVulkan)
        {
            ForwardImageChunkCore(embeddings, placeholderTokens, posT, posY, posX, sequence, recordMtp);
            return;
        }

        // Image and video chunks are also prefill. Leave the device attachments available for subsequent decode.
        var saved = (_vulkanProjection, _vulkanExperts, _vulkanRouter, _vulkanPle, _vulkanHc,
            _vulkanQsa, _vulkanGdn, _vulkanMixers, _vulkanShared, _vulkanSharedPrefill, _vulkanExpertPrefill);
        _vulkanProjection = null; _vulkanExperts = null; _vulkanRouter = null; _vulkanPle = null;
        _vulkanHc = null; _vulkanQsa = null; _vulkanGdn = null; _vulkanMixers = null;
        _vulkanShared = null; _vulkanSharedPrefill = null; _vulkanExpertPrefill = null;
        try { ForwardImageChunkCore(embeddings, placeholderTokens, posT, posY, posX, sequence, recordMtp); }
        finally
        {
            (_vulkanProjection, _vulkanExperts, _vulkanRouter, _vulkanPle, _vulkanHc,
                _vulkanQsa, _vulkanGdn, _vulkanMixers, _vulkanShared, _vulkanSharedPrefill, _vulkanExpertPrefill) = saved;
        }
    }

    private void ForwardImageChunkCore(
        ReadOnlySpan<float> embeddings, ReadOnlySpan<int> placeholderTokens,
        ReadOnlySpan<int> posT, ReadOnlySpan<int> posY, ReadOnlySpan<int> posX,
        Qwen4ExpSequenceState sequence, bool recordMtp)
    {
        sequence.ThrowIfDisposed();
        int n = placeholderTokens.Length;
        if (n == 0) return;
        if (embeddings.Length != n * _embedDim || posT.Length != n || posY.Length != n || posX.Length != n)
            throw new ArgumentException("image chunk: embeddings and positions must have one entry per token.");

        // Checked before anything is read, so that a refused picture leaves the sequence as it was.
        int pleLayers = 0;
        for (int il = 0; il < _numLayers; il++)
        {
            var layer = _tensors.Layers[il];
            if (layer.IsPle) pleLayers++;
            if (!layer.IsRecurrent && layer.IndexQProj != null && layer.IndexKProj != null && _indexerTopK > 0
                && (sequence.QsaRawIndexKCache[il].Count + n) / _indexerKPool > Math.Max(1, _indexerTopK / _indexerKPool))
                throw new NotSupportedException(
                    "qwen4exp image chunk: the cache is longer than the indexer top-k, so the sparse selection is not supported on this path.");
        }
        if (pleLayers > 1)
            throw new NotSupportedException("qwen4exp image chunk: more than one PLE layer needs token-major ordering (not implemented).");

        bool recordPicture = recordMtp && _mtpHead != null && ReferenceEquals(sequence, DefaultSequence);
        int logicalStart = sequence.TokensProcessed;
        var previous = _seq;
        _seq = sequence;
        try
        {
            if (!ReadPicturesTokenByToken && CanPrefillLayerMajor(n))
            {
                RunChunk(placeholderTokens.ToArray(), 0, n, [new ChunkSegment { State = sequence, Position = posT[0], Count = n }],
                    new PictureInput(embeddings.ToArray(), posT.ToArray(), posY.ToArray(), posX.ToArray()));
                if (recordPicture)
                    for (int t = 0; t < n; t++)
                    {
                        _lmRes.AsSpan(t * _hcDim, _hcDim).CopyTo(_resHc);
                        RecordMtpHistory(logicalStart + t);
                    }
                _lmRes.AsSpan((n - 1) * _hcDim, _hcDim).CopyTo(_resHc);
                return;
            }

            int hcDim = _hcDim;
            int embd = _embedDim;
            int qDim = _numHeads * _headDim;
            var res = new float[n * hcDim];
            for (int t = 0; t < n; t++)
                for (int c = 0; c < _hc; c++)
                    embeddings.Slice(t * embd, embd).CopyTo(res.AsSpan(t * hcDim + c * embd, embd));

            var mixed = new float[n * embd];
            var inj = new float[n * _hc];
            var blockOut = new float[n * embd];
            var qBuf = new float[n * qDim];
            var gateBuf = new float[n * qDim];

            for (int il = 0; il < _numLayers; il++)
            {
                var layer = _tensors.Layers[il];
                bool recurrent = layer.IsRecurrent;

                // Phase A: per token, PLE, attention-side HC mix, then the GDN mixer or the QSA append.
                for (int t = 0; t < n; t++)
                {
                    var rt = res.AsSpan(t * hcDim, hcDim);
                    rt.CopyTo(_resHc);
                    if (layer.IsPle && layer.PleKey != null && layer.PleValue != null)
                        ExecutePle(il, posT[t], layer, embeddings.Slice(t * embd, embd), placeholderTokens[t]);

                    HcMix(_resHc, layer.HcAttnNorm, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject, _mixed, _inject);
                    _mixed.AsSpan(0, embd).CopyTo(mixed.AsSpan(t * embd, embd));
                    _inject.AsSpan(0, _hc).CopyTo(inj.AsSpan(t * _hc, _hc));

                    var mt = mixed.AsSpan(t * embd, embd);
                    var bt = blockOut.AsSpan(t * embd, embd);
                    if (recurrent)
                        ExecuteGdnMixer(il, layer, mt, bt, posT[t]);
                    else
                        QsaAppend(il, layer, mt, posT[t], posY[t], posX[t],
                            qBuf.AsSpan(t * qDim, qDim), gateBuf.AsSpan(t * qDim, qDim));

                    _resHc.AsSpan(0, hcDim).CopyTo(rt);
                }

                // Phase B: full attention for the QSA layers, now that every image token is cached.
                if (!recurrent)
                {
                    for (int t = 0; t < n; t++)
                        QsaAttendAll(il, layer, qBuf.AsSpan(t * qDim, qDim), gateBuf.AsSpan(t * qDim, qDim),
                            blockOut.AsSpan(t * embd, embd));
                }

                // Phase C: per token, the attention combine, then the FFN block and its combine.
                for (int t = 0; t < n; t++)
                {
                    var rt = res.AsSpan(t * hcDim, hcDim);
                    rt.CopyTo(_resHc);
                    blockOut.AsSpan(t * embd, embd).CopyTo(_blockOut);
                    inj.AsSpan(t * _hc, _hc).CopyTo(_inject);
                    CombineHc(_resHc, _blockOut, _inject);

                    HcMix(_resHc, layer.HcFfnNorm, layer.HcFfnDown, layer.HcFfnUp, layer.HcFfnInject, _mixed, _inject);
                    ExecuteMoe(layer, _mixed, _blockOut);
                    CombineHc(_resHc, _blockOut, _inject);
                    CaptureLayerTap(il, logicalStart + t, _resHc);

                    _resHc.AsSpan(0, hcDim).CopyTo(rt);
                }
            }

            sequence.TokensProcessed += n;
            if (recordPicture)
                for (int t = 0; t < n; t++)
                {
                    res.AsSpan(t * hcDim, hcDim).CopyTo(_resHc);
                    RecordMtpHistory(logicalStart + t);
                }
            res.AsSpan((n - 1) * hcDim, hcDim).CopyTo(_resHc);
        }
        finally
        {
            _seq = previous;
        }
    }

    /// <summary>Forward pass for one token of a given sequence. Calls on different sequences may be interleaved.</summary>
    public ReadOnlySpan<float> Forward(int token, int position, Qwen4ExpSequenceState sequence)
    {
        sequence.ThrowIfDisposed();
        var previous = _seq;
        _seq = sequence;
        try { return Forward(token, position); }
        finally { _seq = previous; }
    }

    /// <summary>Advance one sequence and copy its final normalized head input for a shared output projection.</summary>
    internal void ForwardHeadInput(int token, int position, Qwen4ExpSequenceState sequence, Span<float> headInput)
    {
        sequence.ThrowIfDisposed();
        if (headInput.Length != _embedDim) throw new ArgumentException("Invalid head input size.", nameof(headInput));
        var previous = _seq;
        _seq = sequence;
        try
        {
            ForwardCore(token, position, computeLogits: false);
            _mixed.AsSpan(0, _embedDim).CopyTo(headInput);
        }
        finally { _seq = previous; }
    }

    internal float[][] ProjectHeadInputs(float[] inputs, int count)
    {
        int vocab = _logits.Length;
        if (count < 1 || inputs.Length != checked(count * _embedDim)) throw new ArgumentException("Invalid head inputs.");
        var all = new float[checked(count * vocab)];
        var output = _tensors.Output;
        if (_vulkanProjection?.TryProjectBatch(inputs, all, count) != true)
            DenseMulti(output.DataPtr, output.DType, inputs, all, count, vocab, _embedDim);
        var result = new float[count][];
        for (int i = 0; i < count; i++) result[i] = all.AsSpan(i * vocab, vocab).ToArray();
        return result;
    }

    internal int HeadInputSize => _embedDim;
    internal bool CanBatchHead => _tensors.Output.DType == DType.Q8_0 && !_dumpActive;

    public void Dispose()
    {
        _taps?.Dispose();
        _taps = null;
        _tapSequence = null;
        _repackedGates?.Dispose();
    }
}
