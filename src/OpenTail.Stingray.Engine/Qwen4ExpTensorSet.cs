using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Engine;

// ============================================================================================
// ALPHA / UNTESTED -- Qwen 3.8 Flash Next ("qwen4exp") GGUF tensor resolution.
//
// Status as of 2026-10-03: maps exact GGUF tensor names from llama.cpp
// src/models/qwen4exp.cpp (lines 171-304) for all 48 layers (36 GDN + 12 QSA), 4-stream
// GatedResidual hyper-connections, PLE dilated conv & embeddings, and 512-expert MoE.
//
// Two GGUF layouts are accepted (2026-12-08, llama.cpp de96f03 qwen4exp.cpp load_arch_tensors):
// - older: attn_qkv + attn_gate, ssm_beta + ssm_alpha, hc_*_down + hc_*_inject, index_{q,k}_{proj,norm}
// - newer: attn_qkv_gate = [qkv ; gate] rows, ssm_beta_alpha = [beta ; alpha] rows,
//          hc_*_down_inject = [down ; inject] rows, indexer.{q,k}_{proj,norm}
// The newer name wins when present. A merged tensor is split into zero-copy row views.
// See docs/done/qwen4exp-layout-diff.md for the name-by-name comparison.
// ============================================================================================

/// <summary>
/// A resolved GGUF tensor reference with shape, data type, and pointer into the mapped file.
/// </summary>
public readonly unsafe struct Qwen4ExpTensorRef
{
    public readonly string Name;
    public readonly GgufTensorInfo Info;
    public readonly DType DType;
    private readonly byte* _dataPtr;
    private readonly DeferredPointer? _deferred;
    public byte* DataPtr => _deferred is null ? _dataPtr : _deferred.Get();

    private sealed class DeferredPointer(IModelTensorSource source, GgufTensorInfo info)
    {
        private nint _pointer;
        private readonly object _gate = new();

        internal byte* Get()
        {
            nint pointer = Volatile.Read(ref _pointer);
            if (pointer != 0) return (byte*)pointer;
            lock (_gate)
            {
                pointer = _pointer;
                if (pointer == 0)
                {
                    pointer = (nint)source.GetTensorDataPtr(info);
                    if (pointer == 0) throw new InvalidOperationException($"No data for tensor {info.Name}.");
                    Volatile.Write(ref _pointer, pointer);
                }
                return (byte*)pointer;
            }
        }
    }

    public Qwen4ExpTensorRef(string name, GgufTensorInfo info, byte* dataPtr)
    {
        Name = name;
        Info = info;
        DType = info.DType;
        _dataPtr = dataPtr;
        _deferred = null;
    }

    internal Qwen4ExpTensorRef(string name, GgufTensorInfo info, IModelTensorSource source)
    {
        Name = name;
        Info = info;
        DType = info.DType;
        _dataPtr = null;
        _deferred = new DeferredPointer(source, info);
    }
}

/// <summary>
/// Holds all resolved tensor references for a single Qwen4Exp layer block.
/// Depending on whether the layer is recurrent (GDN) or full attention (QSA),
/// and whether it hosts the PLE block, appropriate fields are populated.
/// </summary>
public sealed unsafe class Qwen4ExpLayerTensors
{
    internal Qwen4ExpLayerTensors ShallowCopy() => (Qwen4ExpLayerTensors)MemberwiseClone();

    public int LayerIndex { get; init; }
    public bool IsRecurrent { get; init; }
    public bool IsPle { get; init; }

    // Hyper-Connections (present on every layer: mixer and MoE)
    public Qwen4ExpTensorRef? HcAttnNorm;
    public Qwen4ExpTensorRef? HcAttnDown;
    public Qwen4ExpTensorRef? HcAttnUp;
    public Qwen4ExpTensorRef? HcAttnInject;
    public Qwen4ExpTensorRef? HcFfnNorm;
    public Qwen4ExpTensorRef? HcFfnDown;
    public Qwen4ExpTensorRef? HcFfnUp;
    public Qwen4ExpTensorRef? HcFfnInject;

    // QSA (Full Attention) tensors (when !IsRecurrent)
    public Qwen4ExpTensorRef? AttnQ;
    public Qwen4ExpTensorRef? AttnK;
    public Qwen4ExpTensorRef? AttnV;
    public Qwen4ExpTensorRef? AttnOut;
    public Qwen4ExpTensorRef? AttnQNorm;
    public Qwen4ExpTensorRef? AttnKNorm;
    public Qwen4ExpTensorRef? IndexQProj;
    public Qwen4ExpTensorRef? IndexKProj;
    public Qwen4ExpTensorRef? IndexQNorm;
    public Qwen4ExpTensorRef? IndexKNorm;

    // GDN (Linear Attention) tensors (when IsRecurrent)
    public Qwen4ExpTensorRef? AttnQkv;
    public Qwen4ExpTensorRef? AttnGate;
    public Qwen4ExpTensorRef? SsmConv1d;
    public Qwen4ExpTensorRef? SsmDt;
    public Qwen4ExpTensorRef? SsmA;
    public Qwen4ExpTensorRef? SsmBeta;
    public Qwen4ExpTensorRef? SsmAlpha;
    public Qwen4ExpTensorRef? SsmNorm;
    public Qwen4ExpTensorRef? SsmOut;

    // PLE (Per-Layer Embedding) tensors (when IsPle)
    public Qwen4ExpTensorRef? PleKey;
    public Qwen4ExpTensorRef? PleValue;
    public Qwen4ExpTensorRef? PleNormKey;
    public Qwen4ExpTensorRef? PleNormQuery;
    public Qwen4ExpTensorRef? PleNormConv;
    public Qwen4ExpTensorRef? PleConv1d;

    // MoE tensors (present on all layers)
    public Qwen4ExpTensorRef? FfnGateInp;
    public Qwen4ExpTensorRef? FfnDownExps;
    public Qwen4ExpTensorRef? FfnGateExps;
    public Qwen4ExpTensorRef? FfnUpExps;
    public Qwen4ExpTensorRef? FfnGateUpExps;
    public Qwen4ExpTensorRef? FfnGateInpShexp;
    public Qwen4ExpTensorRef? FfnGateShexp;
    public Qwen4ExpTensorRef? FfnUpShexp;
    public Qwen4ExpTensorRef? FfnDownShexp;
}

/// <summary>
/// Resolves and holds the complete set of tensors for a Qwen4Exp model from a <see cref="GgufModel"/>.
/// </summary>
public sealed unsafe class Qwen4ExpTensorSet
{
    private static readonly bool DeferNativeWeights =
        Environment.GetEnvironmentVariable("STINGRAY_Q4E_SAFETENSORS_LAZY_WEIGHTS") == "1";
    public Qwen4ExpTensorRef TokEmbd { get; }
    public Qwen4ExpTensorRef Output { get; }
    public Qwen4ExpTensorRef HcHeadNorm { get; }
    public Qwen4ExpTensorRef HcHeadDown { get; }
    public Qwen4ExpTensorRef HcHeadUp { get; }
    public Qwen4ExpTensorRef? PerLayerTokEmbd { get; }
    public IReadOnlyList<Qwen4ExpLayerTensors> Layers { get; }

    public Qwen4ExpTensorSet(
        Qwen4ExpTensorRef tokEmbd,
        Qwen4ExpTensorRef output,
        Qwen4ExpTensorRef hcHeadNorm,
        Qwen4ExpTensorRef hcHeadDown,
        Qwen4ExpTensorRef hcHeadUp,
        Qwen4ExpTensorRef? perLayerTokEmbd,
        IReadOnlyList<Qwen4ExpLayerTensors> layers)
    {
        TokEmbd = tokEmbd;
        Output = output;
        HcHeadNorm = hcHeadNorm;
        HcHeadDown = hcHeadDown;
        HcHeadUp = hcHeadUp;
        PerLayerTokEmbd = perLayerTokEmbd;
        Layers = layers;
    }

    /// <summary>
    /// Resolves all Qwen4Exp tensors from the given GGUF model according to the hyperparameters.
    /// </summary>
    public static Qwen4ExpTensorSet Load(IModelTensorSource model, Qwen4ExpHyperparams hp, int numLayers)
    {
        var tokEmbd = Require(model, "token_embd.weight");
        var output = Find(model, "output.weight") ?? tokEmbd;
        // Real tensor names (confirmed against a real Qwen3.8-Flash-Next GGUF and against
        // llama-arch.cpp's LLM_TENSOR_HC_HEAD_NORM/_DOWN/_UP -> "output_hc_norm"/"output_hc_down"/
        // "output_hc_up" mapping): this port previously looked for "hc_head_*", which never
        // existed in any real checkpoint and made Load() throw immediately.
        var hcHeadNorm = Require(model, "output_hc_norm.weight");
        var hcHeadDown = Require(model, "output_hc_down.weight");
        var hcHeadUp = Require(model, "output_hc_up.weight");
        var perLayerTokEmbd = Find(model, "per_layer_token_embd.weight");
        // Fail loud on variants this port does not model, instead of silently degrading:
        // upstream multiplies gathered PLE rows by per_layer_token_embd.scale when present.
        if (Find(model, "per_layer_token_embd.scale") is not null)
            throw new InvalidOperationException(
                "GGUF tensor 'per_layer_token_embd.scale' is present but qwen4exp PLE scaling is not implemented; refusing to load rather than silently ignoring it.");
        if (hp.PleLayers is { Count: > 0 } && perLayerTokEmbd is null)
            throw new InvalidOperationException(
                "Required Qwen4Exp tensor 'per_layer_token_embd.weight' not found in GGUF model (PLE layers are declared in metadata).");

        var layers = new List<Qwen4ExpLayerTensors>(numLayers);
        for (int il = 0; il < numLayers; il++)
        {
            bool isRecr = hp.IsRecurrentLayer(il);
            bool isPle = hp.IsPleLayer(il);

            var layer = LoadLayer(model, il, isRecr, isPle, hp);
            ValidateLayer(layer, hp);
            layers.Add(layer);
        }

        return new Qwen4ExpTensorSet(
            tokEmbd, output, hcHeadNorm, hcHeadDown, hcHeadUp, perLayerTokEmbd, layers);
    }

    /// <summary>
    /// Loads the tensors of one transformer block (index <paramref name="il"/>) from <paramref name="model"/>.
    /// <paramref name="hp"/> is needed only for the newer merged layout (row splits); the MTP head passes none.
    /// </summary>
    internal static Qwen4ExpLayerTensors LoadLayer(IModelTensorSource model, int il, bool isRecr, bool isPle, Qwen4ExpHyperparams? hp = null)
    {
        var layer = new Qwen4ExpLayerTensors
        {
            LayerIndex = il,
            IsRecurrent = isRecr,
            IsPle = isPle,

            // Hyper-connections (down and inject are resolved below)
            HcAttnNorm = Find(model, $"blk.{il}.hc_attn_norm.weight"),
            HcAttnUp = Find(model, $"blk.{il}.hc_attn_up.weight"),
            HcFfnNorm = Find(model, $"blk.{il}.hc_ffn_norm.weight"),
            HcFfnUp = Find(model, $"blk.{il}.hc_ffn_up.weight"),

            // MoE
            FfnGateInp = Find(model, $"blk.{il}.ffn_gate_inp.weight"),
            FfnDownExps = Find(model, $"blk.{il}.ffn_down_exps.weight"),
            FfnGateExps = Find(model, $"blk.{il}.ffn_gate_exps.weight"),
            FfnUpExps = Find(model, $"blk.{il}.ffn_up_exps.weight"),
            FfnGateUpExps = Find(model, $"blk.{il}.ffn_gate_up_exps.weight"),
            FfnGateInpShexp = Find(model, $"blk.{il}.ffn_gate_inp_shexp.weight"),
            FfnGateShexp = Find(model, $"blk.{il}.ffn_gate_shexp.weight"),
            FfnUpShexp = Find(model, $"blk.{il}.ffn_up_shexp.weight"),
            FfnDownShexp = Find(model, $"blk.{il}.ffn_down_shexp.weight"),
        };

        // Hyper-connection down and inject: newer layout rows [down ; inject], rows = low_rank and hc count
        var hcAttn = FindPair(model, $"blk.{il}.hc_attn_down_inject.weight", $"blk.{il}.hc_attn_down.weight", $"blk.{il}.hc_attn_inject.weight",
            hp, h => (h.HyperConnectionLowRank, h.HyperConnectionCount));
        layer.HcAttnDown = hcAttn.First;
        layer.HcAttnInject = hcAttn.Second;
        var hcFfn = FindPair(model, $"blk.{il}.hc_ffn_down_inject.weight", $"blk.{il}.hc_ffn_down.weight", $"blk.{il}.hc_ffn_inject.weight",
            hp, h => (h.HyperConnectionLowRank, h.HyperConnectionCount));
        layer.HcFfnDown = hcFfn.First;
        layer.HcFfnInject = hcFfn.Second;

        if (isRecr)
        {
            // GDN (Linear Attention). Newer layout: attn_qkv_gate rows [qkv ; gate] (conv_dim, value_dim) as in qwen4exp.cpp
            // build_qkvz; ssm_beta_alpha rows [beta ; alpha] (dt_rank each) as in build_layer_attn_linear.
            var qkvGate = FindPair(model, $"blk.{il}.attn_qkv_gate.weight", $"blk.{il}.attn_qkv.weight", $"blk.{il}.attn_gate.weight",
                hp, h => (ConvDim(h), ValueDim(h)));
            layer.AttnQkv = qkvGate.First;
            layer.AttnGate = qkvGate.Second;
            layer.SsmConv1d = Find(model, $"blk.{il}.ssm_conv1d.weight");
            layer.SsmDt = Find(model, $"blk.{il}.ssm_dt.bias");
            layer.SsmA = Find(model, $"blk.{il}.ssm_a");
            var betaAlpha = FindPair(model, $"blk.{il}.ssm_beta_alpha.weight", $"blk.{il}.ssm_beta.weight", $"blk.{il}.ssm_alpha.weight",
                hp, h => (h.SsmDtRank, h.SsmDtRank));
            layer.SsmBeta = betaAlpha.First;
            layer.SsmAlpha = betaAlpha.Second;
            layer.SsmNorm = Find(model, $"blk.{il}.ssm_norm.weight");
            layer.SsmOut = Find(model, $"blk.{il}.ssm_out.weight");
        }
        else
        {
            // QSA (Full Attention). Newer layout names the indexer tensors indexer.{q,k}_{proj,norm}.
            layer.AttnQ = Find(model, $"blk.{il}.attn_q.weight");
            layer.AttnK = Find(model, $"blk.{il}.attn_k.weight");
            layer.AttnV = Find(model, $"blk.{il}.attn_v.weight");
            layer.AttnOut = Find(model, $"blk.{il}.attn_output.weight");
            layer.AttnQNorm = Find(model, $"blk.{il}.attn_q_norm.weight");
            layer.AttnKNorm = Find(model, $"blk.{il}.attn_k_norm.weight");
            layer.IndexQProj = FindEither(model, $"blk.{il}.indexer.q_proj.weight", $"blk.{il}.index_q_proj.weight");
            layer.IndexKProj = FindEither(model, $"blk.{il}.indexer.k_proj.weight", $"blk.{il}.index_k_proj.weight");
            layer.IndexQNorm = FindEither(model, $"blk.{il}.indexer.q_norm.weight", $"blk.{il}.index_q_norm.weight");
            layer.IndexKNorm = FindEither(model, $"blk.{il}.indexer.k_norm.weight", $"blk.{il}.index_k_norm.weight");
        }

        if (isPle)
        {
            // PLE
            layer.PleKey = Find(model, $"blk.{il}.ple_key.weight");
            layer.PleValue = Find(model, $"blk.{il}.ple_value.weight");
            layer.PleNormKey = Find(model, $"blk.{il}.ple_norm_key.weight");
            layer.PleNormQuery = Find(model, $"blk.{il}.ple_norm_query.weight");
            layer.PleNormConv = Find(model, $"blk.{il}.ple_norm_conv.weight");
            layer.PleConv1d = Find(model, $"blk.{il}.ple_conv1d.weight");
        }

        return layer;
    }

    /// <summary>
    /// Load-time refusal naming the missing tensor, instead of zero-attention / dense-MoE
    /// silent degradation on variant or malformed GGUFs. Only tensors the forward pass
    /// unconditionally dereferences for that layer kind are required; genuinely optional
    /// pieces (indexer when top-k is 0, shared expert when its width is 0, fused vs split
    /// expert gate/up) stay optional.
    /// </summary>
    private static void ValidateLayer(Qwen4ExpLayerTensors layer, Qwen4ExpHyperparams hp)
    {
        int il = layer.LayerIndex;
        void Req(Qwen4ExpTensorRef? tensor, string name)
        {
            if (tensor is null)
                throw new InvalidOperationException($"Required Qwen4Exp tensor '{name}' not found in GGUF model.");
            if (tensor.Value.Info.Dimensions.Length == 0 || tensor.Value.Info.Dimensions.Any(d => d <= 0))
                throw new InvalidOperationException($"Qwen4Exp tensor '{name}' has invalid shape [{string.Join(",", tensor.Value.Info.Dimensions)}].");
        }

        Req(layer.HcAttnNorm, $"blk.{il}.hc_attn_norm.weight");
        Req(layer.HcAttnDown, $"blk.{il}.hc_attn_down.weight (or hc_attn_down_inject)");
        Req(layer.HcAttnUp, $"blk.{il}.hc_attn_up.weight");
        Req(layer.HcAttnInject, $"blk.{il}.hc_attn_inject.weight (or hc_attn_down_inject)");
        Req(layer.HcFfnNorm, $"blk.{il}.hc_ffn_norm.weight");
        Req(layer.HcFfnDown, $"blk.{il}.hc_ffn_down.weight (or hc_ffn_down_inject)");
        Req(layer.HcFfnUp, $"blk.{il}.hc_ffn_up.weight");
        Req(layer.HcFfnInject, $"blk.{il}.hc_ffn_inject.weight (or hc_ffn_down_inject)");

        if (hp.ExpertCount > 0)
        {
            Req(layer.FfnGateInp, $"blk.{il}.ffn_gate_inp.weight");
            Req(layer.FfnDownExps, $"blk.{il}.ffn_down_exps.weight");
            if (layer.FfnGateUpExps is null)
            {
                Req(layer.FfnGateExps, $"blk.{il}.ffn_gate_exps.weight (or ffn_gate_up_exps)");
                Req(layer.FfnUpExps, $"blk.{il}.ffn_up_exps.weight (or ffn_gate_up_exps)");
            }
        }
        if (hp.ExpertSharedFeedForwardLength > 0)
        {
            Req(layer.FfnGateShexp, $"blk.{il}.ffn_gate_shexp.weight");
            Req(layer.FfnUpShexp, $"blk.{il}.ffn_up_shexp.weight");
            Req(layer.FfnDownShexp, $"blk.{il}.ffn_down_shexp.weight");
        }

        if (layer.IsRecurrent)
        {
            Req(layer.AttnQkv, $"blk.{il}.attn_qkv.weight (or attn_qkv_gate)");
            Req(layer.AttnGate, $"blk.{il}.attn_gate.weight (or attn_qkv_gate)");
            Req(layer.SsmConv1d, $"blk.{il}.ssm_conv1d.weight");
            Req(layer.SsmDt, $"blk.{il}.ssm_dt.bias");
            Req(layer.SsmA, $"blk.{il}.ssm_a");
            Req(layer.SsmBeta, $"blk.{il}.ssm_beta.weight (or ssm_beta_alpha)");
            Req(layer.SsmAlpha, $"blk.{il}.ssm_alpha.weight (or ssm_beta_alpha)");
            Req(layer.SsmNorm, $"blk.{il}.ssm_norm.weight");
            Req(layer.SsmOut, $"blk.{il}.ssm_out.weight");
        }
        else
        {
            Req(layer.AttnQ, $"blk.{il}.attn_q.weight");
            Req(layer.AttnK, $"blk.{il}.attn_k.weight");
            Req(layer.AttnV, $"blk.{il}.attn_v.weight");
            Req(layer.AttnOut, $"blk.{il}.attn_output.weight");
            Req(layer.AttnQNorm, $"blk.{il}.attn_q_norm.weight");
            Req(layer.AttnKNorm, $"blk.{il}.attn_k_norm.weight");
            if (hp.IndexerTopK > 0)
            {
                Req(layer.IndexQProj, $"blk.{il}.indexer.q_proj.weight (or index_q_proj)");
                Req(layer.IndexKProj, $"blk.{il}.indexer.k_proj.weight (or index_k_proj)");
                Req(layer.IndexQNorm, $"blk.{il}.indexer.q_norm.weight (or index_q_norm)");
                Req(layer.IndexKNorm, $"blk.{il}.indexer.k_norm.weight (or index_k_norm)");
            }
        }

        if (layer.IsPle)
        {
            Req(layer.PleKey, $"blk.{il}.ple_key.weight");
            Req(layer.PleValue, $"blk.{il}.ple_value.weight");
            Req(layer.PleNormKey, $"blk.{il}.ple_norm_key.weight");
            Req(layer.PleNormQuery, $"blk.{il}.ple_norm_query.weight");
            Req(layer.PleNormConv, $"blk.{il}.ple_norm_conv.weight");
            Req(layer.PleConv1d, $"blk.{il}.ple_conv1d.weight");
        }
    }

    internal static Qwen4ExpTensorRef Require(IModelTensorSource model, string name)
    {
        var tensor = Find(model, name);
        if (tensor == null)
        {
            throw new InvalidOperationException($"Required Qwen4Exp tensor '{name}' not found in GGUF model.");
        }
        return tensor.Value;
    }

    internal static Qwen4ExpTensorRef? Find(IModelTensorSource model, string name)
    {
        if (name == "per_layer_token_embd.weight" && model is IQwen4PleTable ple)
            return new Qwen4ExpTensorRef(name, ple.PleInfo, (byte*)null);
        var info = model.FindTensor(name);
        if (!info.HasValue) return null;
        if (DeferNativeWeights && model is Qwen4SafeTensorsSource)
            return new Qwen4ExpTensorRef(name, info.Value, model);
        byte* ptr = model.GetTensorDataPtr(info.Value);
        return new Qwen4ExpTensorRef(name, info.Value, ptr);
    }

    private static Qwen4ExpTensorRef? FindEither(IModelTensorSource model, string newerName, string olderName) =>
        Find(model, newerName) ?? Find(model, olderName);

    // GDN widths as in qwen4exp.cpp load_arch_tensors: key_dim = head_k_dim * n_k_heads, value_dim = head_v_dim * n_v_heads.
    private static long ValueDim(Qwen4ExpHyperparams h) => (long)h.SsmStateSize * h.SsmDtRank;
    private static long ConvDim(Qwen4ExpHyperparams h) => 2L * h.SsmStateSize * h.SsmGroupCount + ValueDim(h);

    /// <summary>
    /// Resolves a pair of matrices that share one input. The newer layout stores them as one tensor whose rows are
    /// [first ; second]; the older layout stores two tensors. Newer names win when the merged tensor exists.
    /// </summary>
    private static (Qwen4ExpTensorRef? First, Qwen4ExpTensorRef? Second) FindPair(
        IModelTensorSource model, string mergedName, string firstName, string secondName,
        Qwen4ExpHyperparams? hp, Func<Qwen4ExpHyperparams, (long First, long Second)> rowsOf)
    {
        var merged = model.FindTensor(mergedName);
        if (!merged.HasValue)
            return (Find(model, firstName), Find(model, secondName));

        if (hp is null)
            throw new InvalidOperationException($"Tensor '{mergedName}' uses the newer merged layout and needs the Qwen4Exp hyperparameters to split it.");

        var (firstRows, secondRows) = rowsOf(hp);
        var info = merged.Value;
        if (info.Dimensions.Length < 2 || info.Dimensions[1] != firstRows + secondRows)
        {
            long rows = info.Dimensions.Length > 1 ? info.Dimensions[1] : 0;
            throw new InvalidOperationException(
                $"Tensor '{mergedName}' has {rows} rows, expected {firstRows} + {secondRows} from the Qwen4Exp hyperparameters.");
        }

        return (RowView(model, info, 0, firstRows), RowView(model, info, firstRows, secondRows));
    }

    /// <summary>
    /// A zero-copy view of rows [<paramref name="firstRow"/>, firstRow + rowCount) of a 2-D tensor [cols, rows].
    /// Rows of a GGUF matrix are contiguous, so the view is a byte offset into the merged tensor.
    /// </summary>
    private static Qwen4ExpTensorRef RowView(IModelTensorSource model, GgufTensorInfo tensor, long firstRow, long rowCount)
    {
        long cols = tensor.Dimensions[0];
        long rowBytes = DTypeInfo.ByteSize(cols, tensor.DType);
        byte* ptr = model.GetTensorDataPtr(tensor) + firstRow * rowBytes;
        var view = tensor with
        {
            Name = $"{tensor.Name}[{firstRow}:{firstRow + rowCount}]",
            NDimensions = 2,
            Dimensions = [cols, rowCount],
        };
        return new Qwen4ExpTensorRef(view.Name, view, ptr);
    }
}
