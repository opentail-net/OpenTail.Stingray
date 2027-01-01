
namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>
/// Container for NVIDIA NeMo Parakeet FastConformer CTC ASR GGUF weights (`general.architecture
/// = canary_ctc`). Full architecture spec, tensor naming, and BN-fold formula verified against
/// `examples/crispasr/src/canary_ctc.cpp` and `src/core/fastconformer.h` -- see
/// docs/audio-review-progress.md's Parakeet section for the full derivation. Eagerly dequantizes
/// every tensor to float32 in file storage order (same convention as Chatterbox/Kokoro weights).
/// </summary>
public sealed class ParakeetWeights : IDisposable
{
    /// <summary>The GGUF file the weights are read from. Weights from NVIDIA's own <c>.nemo</c> file have none: that file is not kept open.</summary>
    public GgufModel Model => _model ?? throw new InvalidOperationException("These weights came from a .nemo file, not from a GGUF.");

    private readonly GgufModel? _model;

    /// <summary>The pieces of text by their number, when they came from a <c>.nemo</c> file.</summary>
    internal string[]? Pieces { get; }

    public int NumLayers { get; } = 24;
    public int HiddenDim { get; } = 1024;
    public int NumHeads { get; } = 8;
    public int HeadDim { get; } = 128;
    public int FfDim { get; } = 4096;
    public int ConvKernel { get; } = 9;
    public int VocabSize { get; } = 1024;
    public int BlankTokenId { get; } = 1024;

    /// <summary>
    /// The encoder input is multiplied by sqrt(HiddenDim) before the first layer (NeMo's <c>encoder.xscaling</c>). When a file does
    /// not say, "parakeet" is scaled and "canary_ctc" is not, as in CrispASR: v2 says false, v3 leaves the key out and needs it.
    /// </summary>
    public bool ScaleInput { get; }
    public int SubsampleFactor { get; } = 8;
    public int SubsampleChannels { get; } = 256;
    public int NMels { get; } = 80;
    public int NFft { get; } = 512;
    public int WinLength { get; } = 400;
    public int HopLength { get; } = 160;
    public int SampleRate { get; } = 16000;

    public const float LayerNormEps = 1e-5f;

    // --- Subsampling front-end: dw_striding, 8x; or for the older Conformer "striding", 4x, which has conv.0 and conv.2 only, both over all channels ---
    public float[] PreConv0Weight { get; }  // [3,3,1,256] full conv2d, in=1
    public float[] PreConv0Bias { get; }
    public float[] PreConv2Weight { get; }  // [3,3,1,256] depthwise
    public float[] PreConv2Bias { get; }
    public float[]? PreConv3Weight { get; }  // [1,1,256,256] pointwise
    public float[]? PreConv3Bias { get; }
    public float[]? PreConv5Weight { get; }  // [3,3,1,256] depthwise
    public float[]? PreConv5Bias { get; }
    public float[]? PreConv6Weight { get; }  // [1,1,256,256] pointwise
    public float[]? PreConv6Bias { get; }
    public ParakeetLinear PreOut { get; }

    // --- Mel preprocessing (shipped in checkpoint, don't recompute) ---
    public float[] MelFilterbank { get; }   // [257, 80]
    public float[] MelWindow { get; }       // [400]

    // --- CTC head (null for a TDT-only checkpoint such as parakeet-tdt-0.6b-v2) ---
    public ParakeetLinear? Ctc { get; }
    public bool HasCtc => Ctc is not null;

    /// <summary>The v3 vocabulary of 8,192 pieces covers 25 languages; the English checkpoints have 1,024.</summary>
    public bool Multilingual => VocabSize > 1024;

    // --- TDT transducer head (null for a CTC checkpoint). CrispASR GGUF layout (convert-parakeet-to-gguf.py). ---
    public ParakeetTdtWeights? Tdt { get; }

    public ParakeetConformerLayer[] Layers { get; }

    public ParakeetWeights(string ggufPath)
    {
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"Parakeet GGUF model file not found: {ggufPath}");

        _model = GgufModel.Open(ggufPath);

        // Metadata prefix: "canary_ctc" (CTC checkpoints) or "parakeet" (CrispASR's TDT checkpoints).
        string p = Model.Metadata.ContainsKey("parakeet.d_model") ? "parakeet" : "canary_ctc";
        NumLayers = GetInt($"{p}.n_layers", NumLayers);
        HiddenDim = GetInt($"{p}.d_model", HiddenDim);
        NumHeads = GetInt($"{p}.n_heads", NumHeads);
        HeadDim = GetInt($"{p}.head_dim", HiddenDim / NumHeads);
        FfDim = GetInt($"{p}.ff_dim", FfDim);
        ConvKernel = GetInt($"{p}.conv_kernel", ConvKernel);
        VocabSize = GetInt($"{p}.vocab_size", VocabSize);
        BlankTokenId = GetInt($"{p}.blank_id", BlankTokenId);
        ScaleInput = GetInt($"{p}.xscaling", p == "parakeet" ? 1 : 0) != 0;
        SubsampleFactor = GetInt($"{p}.subsampling_factor", SubsampleFactor);
        SubsampleChannels = GetInt($"{p}.subsampling_channels", SubsampleChannels);
        NMels = GetInt($"{p}.n_mels", NMels);
        NFft = GetInt($"{p}.n_fft", NFft);
        WinLength = GetInt($"{p}.win_length", WinLength);
        HopLength = GetInt($"{p}.hop_length", HopLength);
        SampleRate = GetInt($"{p}.sample_rate", SampleRate);

        (PreConv0Weight, PreConv0Bias, PreConv2Weight, PreConv2Bias, PreOut, MelFilterbank, MelWindow) = FrontEnd();
        PreConv3Weight = GetTensor("encoder.pre.conv.3.weight");
        PreConv3Bias = GetTensor("encoder.pre.conv.3.bias");
        PreConv5Weight = GetTensor("encoder.pre.conv.5.weight");
        PreConv5Bias = GetTensor("encoder.pre.conv.5.bias");
        PreConv6Weight = GetTensor("encoder.pre.conv.6.weight");
        PreConv6Bias = GetTensor("encoder.pre.conv.6.bias");

        Ctc = Model.FindTensor("ctc.weight") is null ? null : Pack("ctc", VocabSize + 1, HiddenDim);
        if (Model.FindTensor("joint.out.weight") is not null)
            Tdt = new ParakeetTdtWeights(this, p);
        if (Ctc is null && Tdt is null)
            throw new InvalidDataException("Parakeet GGUF has neither a CTC head (ctc.weight) nor a TDT head (joint.out.weight).");

        Layers = ReadLayers();
    }

    /// <summary>NVIDIA's own file: a Conformer with a CTC head and four or eight frames of sound to a step, such as <c>stt_en_conformer_ctc_small.nemo</c>.</summary>
    internal ParakeetWeights(NemoCheckpoint file)
    {
        _nemo = file;
        NumLayers = file.Number("encoder", "n_layers");
        HiddenDim = file.Number("encoder", "d_model");
        NumHeads = file.Number("encoder", "n_heads");
        HeadDim = HiddenDim / NumHeads;
        FfDim = HiddenDim * file.Number("encoder", "ff_expansion_factor");
        ConvKernel = file.Number("encoder", "conv_kernel_size");
        ScaleInput = file.Text("encoder", "xscaling") == "true";
        SubsampleFactor = file.Number("encoder", "subsampling_factor");
        SubsampleChannels = file.Number("encoder", "subsampling_conv_channels");
        NMels = file.Number("preprocessor", "features");
        NFft = file.Number("preprocessor", "n_fft");
        SampleRate = file.Number("preprocessor", "sample_rate");
        Pieces = file.Pieces;
        VocabSize = BlankTokenId = Pieces.Length;
        string subsampling = file.Text("encoder", "subsampling");
        if ((subsampling, SubsampleFactor) is not (("striding", 4) or ("dw_striding", 8)))
            throw new NotSupportedException($"{file.Path}: subsampling '{subsampling}' by {SubsampleFactor} is not supported (striding by 4 or dw_striding by 8).");

        (PreConv0Weight, PreConv0Bias, PreConv2Weight, PreConv2Bias, PreOut, MelFilterbank, MelWindow) = FrontEnd();
        if (SubsampleFactor == 8)
        {
            (PreConv3Weight, PreConv3Bias) = (GetTensor("encoder.pre.conv.3.weight"), GetTensor("encoder.pre.conv.3.bias"));
            (PreConv5Weight, PreConv5Bias) = (GetTensor("encoder.pre.conv.5.weight"), GetTensor("encoder.pre.conv.5.bias"));
            (PreConv6Weight, PreConv6Bias) = (GetTensor("encoder.pre.conv.6.weight"), GetTensor("encoder.pre.conv.6.bias"));
        }
        Ctc = Pack("ctc", VocabSize + 1, HiddenDim);
        Layers = ReadLayers();
        _nemo = null;
    }

    private readonly NemoCheckpoint? _nemo; // while the weights are being read

    private (float[] Conv0, float[] Conv0Bias, float[] Conv2, float[] Conv2Bias, ParakeetLinear Out, float[] Filterbank, float[] Window) FrontEnd() =>
        (GetTensor("encoder.pre.conv.0.weight"), GetTensor("encoder.pre.conv.0.bias"), GetTensor("encoder.pre.conv.2.weight"), GetTensor("encoder.pre.conv.2.bias"),
            Pack("encoder.pre.out", HiddenDim, -1), GetTensor("preprocessor.fb"), GetTensor("preprocessor.window"));

    private ParakeetConformerLayer[] ReadLayers() => [.. Enumerable.Range(0, NumLayers).Select(i => new ParakeetConformerLayer(this, $"encoder.layers.{i}", ConvKernel))];

    internal int GetInt(string key, int fallback) =>
        Model.Metadata.TryGetValue(key, out var v) ? Convert.ToInt32(v) : fallback;

    /// <summary>Loads and dequantizes a required tensor by exact GGUF name to a flat float[] in file storage order.</summary>
    /// <summary>
    /// Binds <c>{stem}.weight</c> (and <c>{stem}.bias</c> if present) as a batched linear. Quantized tensors stay in
    /// the memory-mapped GGUF and run through <see cref="SimdKernels.MatMulBatched"/>; F32/F16 tensors are packed for
    /// the F32 SGEMM. Dequantizing everything to packed F32 took 2.85 GB for the 378 MB q4_k TDT file (2026-09-27).
    /// <paramref name="inDim"/> -1 infers it from the tensor shape.
    /// </summary>
    internal ParakeetLinear Pack(string stem, int outDim, int inDim)
    {
        ParakeetLinear linear;
        if (_nemo is not null)
        {
            float[] weight = GetTensor(stem + ".weight");
            linear = new ParakeetLinear(weight, TryGetTensor(stem + ".bias"), outDim, weight.Length / outDim);
        }
        else
        {
            var info = Model.FindTensor(stem + ".weight") ?? throw new InvalidDataException($"Parakeet GGUF missing required tensor '{stem}.weight'.");
            if (inDim < 0) inDim = (int)(info.ElementCount / outDim);
            linear = new ParakeetLinear(this, info, TryGetTensor(stem + ".bias"), outDim, inDim);
        }
        _linears.Add(linear);
        return linear;
    }

    private readonly List<ParakeetLinear> _linears = [];

    public float[] GetTensor(string name)
    {
        return TryGetTensor(name) ?? throw new InvalidDataException($"The Parakeet checkpoint has no tensor '{name}'.");
    }

    public float[]? TryGetTensor(string name)
    {
        if (_nemo is not null) return _nemo.Tensor(NameInNemo(name));
        return Model.FindTensor(name) is { } info ? DequantTensor(Model, info) : null;
    }

    /// <summary>What NVIDIA calls a weight, from the name that the GGUF files give it.</summary>
    internal static string NameInNemo(string name)
    {
        foreach (var (ours, theirs) in new[]
        {
            ("preprocessor.", "preprocessor.featurizer."), ("encoder.pre.", "encoder.pre_encode."), ("ctc.", "decoder.decoder_layers.0."),
            (".norm_ff1.", ".norm_feed_forward1."), (".ff1.", ".feed_forward1."), (".norm_ff2.", ".norm_feed_forward2."), (".ff2.", ".feed_forward2."),
            (".norm_attn.", ".norm_self_att."), (".attn.pos_bias_", ".self_attn.pos_bias_"), (".attn.", ".self_attn.linear_"),
            (".conv.pw1.", ".conv.pointwise_conv1."), (".conv.pw2.", ".conv.pointwise_conv2."), (".conv.dw.", ".conv.depthwise_conv."), (".conv.bn.", ".conv.batch_norm."),
        })
        {
            if (name.Contains(ours, StringComparison.Ordinal)) return name.Replace(ours, theirs, StringComparison.Ordinal);
        }
        return name;
    }

    private static float[] DequantTensor(GgufModel model, GgufTensorInfo info)
    {
        var bytes = model.GetTensorData(info);
        var dst = new float[info.ElementCount];
        Dequantize.ToFloat32(bytes, dst, info.DType, info.ElementCount);
        return dst;
    }

    public void Dispose()
    {
        foreach (var l in _linears) l.Dispose();
        _model?.Dispose();
    }
}

/// <summary>
/// One Conformer block's weights (macaron FFN1 -> rel-pos self-attn -> conv module -> FFN2 ->
/// final LayerNorm), plus the BatchNorm-folded depthwise conv weight/bias. This checkpoint's
/// q/k/v/out/ff linears carry NO bias (canary_ctc arch, confirmed against the converter);
/// `attn.pos` (the relative-position projection) also has no bias.
/// </summary>
public sealed class ParakeetConformerLayer
{
    public float[] NormFf1Weight { get; }
    public float[] NormFf1Bias { get; }
    public ParakeetLinear Ff1Linear1 { get; }
    public ParakeetLinear Ff1Linear2 { get; }

    public float[] NormAttnWeight { get; }
    public float[] NormAttnBias { get; }
    public ParakeetLinear AttnQ { get; }
    public ParakeetLinear AttnK { get; }
    public ParakeetLinear AttnV { get; }
    public ParakeetLinear AttnOut { get; }
    public ParakeetLinear AttnPos { get; }
    public float[] AttnPosBiasU { get; }  // [head_dim, n_heads]
    public float[] AttnPosBiasV { get; }  // [head_dim, n_heads]

    public float[] NormConvWeight { get; }
    public float[] NormConvBias { get; }
    public ParakeetLinear ConvPw1 { get; }
    /// <summary>Depthwise conv weight, BatchNorm-folded at load time (raw checkpoint ships unfused BN tensors -- see docs/audio-review-progress.md).</summary>
    public float[] ConvDwWeight { get; }    // [K, d]
    public float[] ConvDwBias { get; }
    public ParakeetLinear ConvPw2 { get; }

    public float[] NormFf2Weight { get; }
    public float[] NormFf2Bias { get; }
    public ParakeetLinear Ff2Linear1 { get; }
    public ParakeetLinear Ff2Linear2 { get; }

    public float[] NormOutWeight { get; }
    public float[] NormOutBias { get; }

    public ParakeetConformerLayer(ParakeetWeights w, string prefix, int convKernel)
    {
        NormFf1Weight = w.GetTensor($"{prefix}.norm_ff1.weight");
        NormFf1Bias = w.GetTensor($"{prefix}.norm_ff1.bias");
        Ff1Linear1 = w.Pack($"{prefix}.ff1.linear1", w.FfDim, w.HiddenDim);
        Ff1Linear2 = w.Pack($"{prefix}.ff1.linear2", w.HiddenDim, w.FfDim);

        NormAttnWeight = w.GetTensor($"{prefix}.norm_attn.weight");
        NormAttnBias = w.GetTensor($"{prefix}.norm_attn.bias");
        AttnQ = w.Pack($"{prefix}.attn.q", w.HiddenDim, w.HiddenDim);
        AttnK = w.Pack($"{prefix}.attn.k", w.HiddenDim, w.HiddenDim);
        AttnV = w.Pack($"{prefix}.attn.v", w.HiddenDim, w.HiddenDim);
        AttnOut = w.Pack($"{prefix}.attn.out", w.HiddenDim, w.HiddenDim);
        AttnPos = w.Pack($"{prefix}.attn.pos", w.HiddenDim, w.HiddenDim);
        AttnPosBiasU = w.GetTensor($"{prefix}.attn.pos_bias_u");
        AttnPosBiasV = w.GetTensor($"{prefix}.attn.pos_bias_v");

        NormConvWeight = w.GetTensor($"{prefix}.norm_conv.weight");
        NormConvBias = w.GetTensor($"{prefix}.norm_conv.bias");
        ConvPw1 = w.Pack($"{prefix}.conv.pw1", 2 * w.HiddenDim, w.HiddenDim);
        ConvPw2 = w.Pack($"{prefix}.conv.pw2", w.HiddenDim, w.HiddenDim);

        var dwWeightRaw = w.GetTensor($"{prefix}.conv.dw.weight");  // [K, 1, d] storage order
        var dwBiasRaw = w.GetTensor($"{prefix}.conv.dw.bias");
        var bnWeight = w.GetTensor($"{prefix}.conv.bn.weight");
        var bnBias = w.GetTensor($"{prefix}.conv.bn.bias");
        var bnMean = w.GetTensor($"{prefix}.conv.bn.running_mean");
        var bnVar = w.GetTensor($"{prefix}.conv.bn.running_var");
        (ConvDwWeight, ConvDwBias) = ConformerKernels.FoldBatchNorm(dwWeightRaw, dwBiasRaw, bnWeight, bnBias, bnMean, bnVar, eps: 1e-5f);

        NormFf2Weight = w.GetTensor($"{prefix}.norm_ff2.weight");
        NormFf2Bias = w.GetTensor($"{prefix}.norm_ff2.bias");
        Ff2Linear1 = w.Pack($"{prefix}.ff2.linear1", w.FfDim, w.HiddenDim);
        Ff2Linear2 = w.Pack($"{prefix}.ff2.linear2", w.HiddenDim, w.FfDim);

        NormOutWeight = w.GetTensor($"{prefix}.norm_out.weight");
        NormOutBias = w.GetTensor($"{prefix}.norm_out.bias");
    }
}

/// <summary>
/// TDT transducer head: a 2-layer LSTM prediction network over the last emitted token and a joint network
/// <c>out(relu(enc_proj(enc_t) + pred_proj(g)))</c> whose logits are [vocab + blank | durations]
/// (CrispASR src/parakeet.cpp, NeMo RNNTJoint with ReLU). Weights are row-major [out, in].
/// </summary>
public sealed class ParakeetTdtWeights
{
    public int PredHidden { get; }
    public int JointHidden { get; }
    public int PredLayers { get; }
    public int[] Durations { get; }

    public float[] Embed { get; }                 // [vocab + 1, PredHidden]; the blank row is the SOS input
    public float[][] LstmWih { get; }             // per layer [4 * PredHidden, in], gate order i, f, g, o
    public float[][] LstmWhh { get; }             // per layer [4 * PredHidden, PredHidden]
    public float[][] LstmBih { get; }
    public float[][] LstmBhh { get; }
    public float[] JointEncWeight { get; }        // [JointHidden, d_model]
    public float[] JointEncBias { get; }
    public float[] JointPredWeight { get; }       // [JointHidden, PredHidden]
    public float[] JointPredBias { get; }
    public float[] JointOutWeight { get; }        // [vocab + 1 + durations, JointHidden]
    public float[] JointOutBias { get; }
    public int OutputDim => JointOutBias.Length;

    internal ParakeetTdtWeights(ParakeetWeights w, string prefix)
    {
        PredHidden = w.GetInt($"{prefix}.pred_hidden", 640);
        JointHidden = w.GetInt($"{prefix}.joint_hidden", 640);
        PredLayers = w.GetInt($"{prefix}.pred_layers", 2);
        Durations = w.Model.Metadata.TryGetValue($"{prefix}.tdt_durations", out var dv) && dv is System.Collections.IEnumerable e
            ? e.Cast<object>().Select(Convert.ToInt32).ToArray()
            : [0, 1, 2, 3, 4];

        Embed = w.GetTensor("decoder.embed.weight");
        LstmWih = new float[PredLayers][];
        LstmWhh = new float[PredLayers][];
        LstmBih = new float[PredLayers][];
        LstmBhh = new float[PredLayers][];
        for (int l = 0; l < PredLayers; l++)
        {
            LstmWih[l] = w.GetTensor($"decoder.lstm.{l}.w_ih");
            LstmWhh[l] = w.GetTensor($"decoder.lstm.{l}.w_hh");
            LstmBih[l] = w.GetTensor($"decoder.lstm.{l}.b_ih");
            LstmBhh[l] = w.GetTensor($"decoder.lstm.{l}.b_hh");
        }
        JointEncWeight = w.GetTensor("joint.enc.weight");
        JointEncBias = w.GetTensor("joint.enc.bias");
        JointPredWeight = w.GetTensor("joint.pred.weight");
        JointPredBias = w.GetTensor("joint.pred.bias");
        JointOutWeight = w.GetTensor("joint.out.weight");
        JointOutBias = w.GetTensor("joint.out.bias");
    }
}

/// <summary>
/// One encoder linear over a batch of frames: <c>output[m, OutDim] = input[m, InDim] @ W^T (+ bias)</c>. Quantized
/// weights are read in place from the memory-mapped GGUF (the frames of one utterance are quantized together, like
/// an LLM prefill, so <c>allowQ8</c> is sound); F32/F16 weights use the packed F32 SGEMM.
/// </summary>
public sealed unsafe class ParakeetLinear : IDisposable
{
    private readonly byte* _data;
    private readonly DType _dtype;
    // Q4_K weights repacked into 8-row groups for the batched Q4Kx8 kernel (same size as the Q4_K data), built once.
    private byte* _q4kx8;
    private readonly PackedLinearF32? _packed;
    private readonly float[]? _bias;

    public int OutDim { get; }
    public int InDim { get; }

    internal ParakeetLinear(float[] weight, float[]? bias, int outDim, int inDim) => (OutDim, InDim, _packed) = (outDim, inDim, new PackedLinearF32(weight, bias, outDim, inDim));

    internal ParakeetLinear(ParakeetWeights w, GgufTensorInfo info, float[]? bias, int outDim, int inDim)
    {
        (OutDim, InDim, _bias) = (outDim, inDim, bias);
        if (info.DType == DType.Q8_0 && PackedSgemmF32.CanGemmQuant(DType.Q8_0, inDim))
            _packed = PackedLinearF32.InQ8(new ReadOnlySpan<byte>(w.Model.GetTensorDataPtr(info), checked((int)(outDim * DTypeInfo.ByteSize(inDim, DType.Q8_0)))), bias, outDim, inDim);
        else if (info.DType is DType.Float32 or DType.Float16 or DType.BFloat16 or DType.Q8_0)
            _packed = new PackedLinearF32(w.GetTensor(info.Name), bias, outDim, inDim);
        else
        {
            _dtype = info.DType;
            _data = w.Model.GetTensorDataPtr(info);
            if (_dtype == DType.Q4_K && SimdKernels.CanRepackQ4Kx8(outDim, inDim))
            {
                _q4kx8 = (byte*)NativeMemory.Alloc((nuint)SimdKernels.Q4Kx8PackedBytes(outDim, inDim));
                SimdKernels.RepackQ4KMatrix(_data, _q4kx8, outDim, inDim);
            }
        }
    }

    public void Forward(ReadOnlySpan<float> input, Span<float> output, int m)
    {
        if (_packed is not null) { _packed.Forward(input, output, m); return; }
        fixed (float* xp = input, yp = output)
        {
            if (_q4kx8 == null || !SimdKernels.TryMatMulBatchedQ4Kx8(yp, _q4kx8, xp, m, OutDim, InDim))
                SimdKernels.MatMulBatched(yp, _data, xp, m, OutDim, InDim, _dtype, allowQ8: true);
        }
        if (_bias is not null)
            for (int r = 0; r < m; r++)
            {
                var row = output.Slice(r * OutDim, OutDim);
                TensorPrimitives.Add(row, _bias, row);
            }
    }

    public void Dispose()
    {
        _packed?.Dispose();
        if (_q4kx8 != null) { NativeMemory.Free(_q4kx8); _q4kx8 = null; }
    }
}
