using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>A linear layer with or without a bias. The weight keeps the 16 bits that the file has.</summary>
internal sealed class CohereLinear(DenseMatrix weight, float[]? bias)
{
    public int OutDim => weight.OutDim;

    /// <summary>Y = X W^T + b for <paramref name="rows"/> rows.</summary>
    public void Apply(ReadOnlySpan<float> input, float[] output, int rows)
    {
        weight.ApplyRows(input, output, rows);
        CodecTransformerKernels.AddToRows(output, bias, rows);
    }
}

/// <summary>A convolution module: to twice the width, a gated linear unit, one filter per channel (with the batch norm after it folded in), SiLU, and a mix of the channels.</summary>
internal sealed class CohereConvModule
{
    public required CohereLinear PointwiseIn { get; init; }
    public required CohereLinear PointwiseOut { get; init; }
    public required float[] Depthwise { get; init; }
    public required float[] DepthwiseBias { get; init; }
}

/// <summary>A gated feed-forward block: down(silu(gate x) * up x).</summary>
internal sealed class CohereGatedFeedForward(CohereLinear gate, CohereLinear up, CohereLinear down)
{
    /// <param name="gated">Room for the wide rows, as <paramref name="wide"/>.</param>
    public void Apply(float[] x, float[] output, int rows, float[] gated, float[] wide)
    {
        gate.Apply(x, gated, rows);
        up.Apply(x, wide, rows);
        CodecTransformerKernels.SwiGlu(gated, wide, rows, gate.OutDim);
        down.Apply(wide, output, rows);
    }
}

/// <summary>The projections of one attention block, with the per-head norms of queries and keys.</summary>
internal sealed class CohereAttention
{
    public required CohereLinear Q { get; init; }
    public required CohereLinear K { get; init; }
    public required CohereLinear V { get; init; }
    public required CohereLinear O { get; init; }
    public required float[] QNorm { get; init; }
    public required float[] KNorm { get; init; }
}

internal sealed class CohereEncoderLayer
{
    public required float[] Ffn1Norm { get; init; }
    public required CohereGatedFeedForward Ffn1 { get; init; }
    public required float[] AttentionNorm { get; init; }
    public required CohereAttention Attention { get; init; }
    public required float[] ConvNorm { get; init; }
    public required CohereConvModule Conv { get; init; }
    public required float[] Ffn2Norm { get; init; }
    public required CohereGatedFeedForward Ffn2 { get; init; }
}

internal sealed class CohereDecoderLayer
{
    public required float[] SelfNorm { get; init; }
    public required CohereAttention Self { get; init; }
    public required float[] CrossNorm { get; init; }
    public required CohereAttention Cross { get; init; }
    public required float[] FfnNorm { get; init; }
    public required CohereGatedFeedForward Ffn { get; init; }
}

internal sealed class CohereBoundaryBlock
{
    public required float[] NormWeight { get; init; }
    public required float[] NormBias { get; init; }
    /// <summary>Kernel [width, width, 5].</summary>
    public required float[] Conv { get; init; }
    public required float[] ConvBias { get; init; }
    /// <summary>Kernel [width, width, 1].</summary>
    public required float[] Pointwise { get; init; }
    public required float[] PointwiseBias { get; init; }
}

/// <summary>The word-timing head: a CTC projection and a boundary classifier over the encoder states.</summary>
internal sealed class CohereAlignmentWeights
{
    public required CohereLinear Ctc { get; init; }
    public required CohereLinear EncoderProjection { get; init; }
    /// <summary>[8, boundary width]: one learned offset for each eighth of an encoder frame.</summary>
    public required float[] Subframes { get; init; }
    /// <summary>Kernel [width, 128, 5] with its bias.</summary>
    public required float[] MelProjection { get; init; }
    public required float[] MelProjectionBias { get; init; }
    public required IReadOnlyList<CohereBoundaryBlock> Blocks { get; init; }
    /// <summary>Kernel [2, width, 1] with its bias.</summary>
    public required float[] Classifier { get; init; }
    public required float[] ClassifierBias { get; init; }
}

/// <summary>
/// Every tensor of a Cohere Transcribe 2.0 checkpoint, read from the maker's <c>model.safetensors</c> under its own names.
/// Matrices keep their 16-bit form when the file stores them that way; kernels and norms are floats.
/// </summary>
internal sealed class CohereTranscribeWeights
{
    private const string EncoderPrefix = "encoder.";
    private const string DecoderPrefix = "transf_decoder._decoder.";
    private const string BoundaryPrefix = "aux_ctc.boundary_head.";

    public required CohereTranscribeConfig Config { get; init; }
    public required ConformerKernels.SubsamplingWeights Subsampling { get; init; }
    /// <summary>The 256 channels of 16 bands that the subsampling leaves, to the encoder's width.</summary>
    public required CohereLinear Projection { get; init; }
    public required IReadOnlyList<CohereEncoderLayer> EncoderLayers { get; init; }
    public required float[] EncoderNorm { get; init; }
    /// <summary>Encoder width to decoder width, no bias.</summary>
    public required CohereLinear Bridge { get; init; }
    /// <summary>Token embedding [vocab, decoder width], also the output projection.</summary>
    public required DenseMatrix Embedding { get; init; }
    public required IReadOnlyList<CohereDecoderLayer> DecoderLayers { get; init; }
    public required float[] DecoderNorm { get; init; }
    public required CohereAlignmentWeights Alignment { get; init; }

    /// <summary>How the matrices are kept: <c>1</c> for 8 bits, <c>16</c> and <c>0</c> as in <see cref="DenseMatrix.PrecisionFrom"/>; unset, the 16 bits of the file.</summary>
    internal const string PrecisionEnvironmentVariable = "STINGRAY_COHERE_Q8";

    /// <summary>Opens <c>model.safetensors</c> in <paramref name="folder"/>, checks each shape against <c>config.json</c> and copies the tensors in.</summary>
    public static CohereTranscribeWeights Load(string folder)
    {
        var config = CohereTranscribeConfig.Load(folder);
        using var source = SafetensorsLoader.Open(Path.Combine(folder, "model.safetensors"));
        var r = new Reader(source);
        int w = config.EncoderWidth, dw = config.DecoderWidth;

        const int channels = CohereTranscribeConfig.SubsamplingChannels;
        float[] Front(string name, int count) => r.Vec($"{EncoderPrefix}pre_encode.conv.{name}", count);
        var subsampling = new ConformerKernels.SubsamplingWeights(Front("0.weight", channels * 9), Front("0.bias", channels), Front("2.weight", channels * 9), Front("2.bias", channels),
            Front("3.weight", channels * channels), Front("3.bias", channels), Front("5.weight", channels * 9), Front("5.bias", channels), Front("6.weight", channels * channels), Front("6.bias", channels));

        var encoder = new List<CohereEncoderLayer>();
        int encoderDim = w / config.EncoderHeads;
        for (int i = 0; i < config.EncoderLayers; i++)
        {
            string p = $"{EncoderPrefix}layers.{i}.";
            encoder.Add(new CohereEncoderLayer
            {
                Ffn1Norm = r.Vec(p + "norm_feed_forward1.weight", w),
                Ffn1 = r.FeedForward(p + "feed_forward1", w, config.EncoderFfn, bias: true),
                AttentionNorm = r.Vec(p + "norm_self_att.weight", w),
                Attention = r.Attention(p + "self_attn", w, config.EncoderHeads, encoderDim, kvHeads: config.EncoderHeads),
                ConvNorm = r.Vec(p + "norm_conv.weight", w),
                Conv = r.ConvModule(p + "conv", w, config.ConvKernel),
                Ffn2Norm = r.Vec(p + "norm_feed_forward2.weight", w),
                Ffn2 = r.FeedForward(p + "feed_forward2", w, config.EncoderFfn, bias: true),
            });
        }
        var encoderNorm = r.Vec(EncoderPrefix + "final_norm.weight", w);

        var bridge = new CohereLinear(r.Matrix(DecoderPrefix + "encoder_bridge.weight", dw, w), null);
        var embedding = r.Matrix(DecoderPrefix + "embedding.token_embedding.weight", config.VocabSize, dw);
        var decoder = new List<CohereDecoderLayer>();
        for (int i = 0; i < config.DecoderLayers; i++)
        {
            string p = $"{DecoderPrefix}layers.{i}.";
            decoder.Add(new CohereDecoderLayer
            {
                SelfNorm = r.Vec(p + "self_norm.weight", dw),
                Self = r.Attention(p + "self_attention", dw, config.DecoderHeads, config.HeadDim, kvHeads: config.DecoderKvHeads),
                CrossNorm = r.Vec(p + "cross_norm.weight", dw),
                Cross = r.Attention(p + "cross_attention", dw, config.DecoderHeads, config.HeadDim, kvHeads: config.DecoderHeads),
                FfnNorm = r.Vec(p + "ffn_norm.weight", dw),
                Ffn = r.FeedForward(p + "ffn", dw, config.DecoderFfn, bias: false),
            });
        }
        var decoderNorm = r.Vec(DecoderPrefix + "final_norm.weight", dw);

        int bw = config.BoundaryWidth;
        var blocks = new List<CohereBoundaryBlock>();
        for (int i = 0; i < config.BoundaryDilations.Length; i++)
        {
            string b = $"{BoundaryPrefix}blocks.{i}.";
            blocks.Add(new CohereBoundaryBlock
            {
                NormWeight = r.Vec(b + "norm.weight", bw),
                NormBias = r.Vec(b + "norm.bias", bw),
                Conv = r.Vec(b + "conv.weight", bw * bw * config.BoundaryKernel),
                ConvBias = r.Vec(b + "conv.bias", bw),
                Pointwise = r.Vec(b + "pw.weight", bw * bw),
                PointwiseBias = r.Vec(b + "pw.bias", bw),
            });
        }
        var alignment = new CohereAlignmentWeights
        {
            Ctc = r.Linear($"aux_ctc.heads.{config.TimestampLayer}.net.1", config.AlignmentVocab, w, bias: true),
            EncoderProjection = r.Linear(BoundaryPrefix + "enc_proj", bw, w, bias: true),
            Subframes = r.Vec(BoundaryPrefix + "sub", 8 * bw),
            MelProjection = r.Vec(BoundaryPrefix + "mel_proj.weight", bw * CohereTranscribeConfig.MelBins * 5),
            MelProjectionBias = r.Vec(BoundaryPrefix + "mel_proj.bias", bw),
            Blocks = blocks,
            Classifier = r.Vec(BoundaryPrefix + "out.weight", 2 * bw),
            ClassifierBias = r.Vec(BoundaryPrefix + "out.bias", 2),
        };

        return new CohereTranscribeWeights
        {
            Config = config,
            Subsampling = subsampling,
            Projection = r.Linear(EncoderPrefix + "pre_encode.out", w, channels * 16, bias: true),
            EncoderLayers = encoder,
            EncoderNorm = encoderNorm,
            Bridge = bridge,
            Embedding = embedding,
            DecoderLayers = decoder,
            DecoderNorm = decoderNorm,
            Alignment = alignment,
        };
    }

    /// <summary>Reads tensors by name and checks their element counts.</summary>
    private sealed class Reader(SafetensorsLoader source)
    {
        public float[] Vec(string name, int count)
        {
            long have = Elements(name);
            if (have != count) throw new InvalidDataException($"Tensor '{name}' has {have} values instead of {count}.");
            return source.ReadF32(name);
        }

        /// <summary>A matrix of <paramref name="outDim"/> rows; trailing singleton axes (a pointwise kernel) are allowed.</summary>
        public DenseMatrix Matrix(string name, int outDim, int inDim)
        {
            long have = Elements(name);
            if (have != (long)outDim * inDim) throw new InvalidDataException($"Tensor '{name}' has {have} values instead of {outDim} x {inDim}.");
            var precision = DenseMatrix.PrecisionFrom(PrecisionEnvironmentVariable, DensePrecision.NativeBf16);
            if (precision != DensePrecision.NativeBf16) return DenseMatrix.Create(source.ReadF32(name), outDim, inDim, precision);
            return source.GetDtype(name) == "BF16"
                ? DenseMatrix.FromStored(source.ReadRaw(name, out _), DType.BFloat16, outDim, inDim)
                : DenseMatrix.Create(source.ReadF32(name), outDim, inDim, DensePrecision.NativeBf16);
        }

        /// <summary>A linear layer from <c>{prefix}.weight</c>, with <c>{prefix}.bias</c> when asked.</summary>
        public CohereLinear Linear(string prefix, int outDim, int inDim, bool bias)
        {
            var matrix = Matrix(prefix + ".weight", outDim, inDim);
            return new CohereLinear(matrix, bias ? Vec(prefix + ".bias", outDim) : null);
        }

        public CohereGatedFeedForward FeedForward(string prefix, int width, int hidden, bool bias) =>
            new(Linear(prefix + ".gate_proj", hidden, width, bias), Linear(prefix + ".up_proj", hidden, width, bias), Linear(prefix + ".down_proj", width, hidden, bias));

        /// <summary>
        /// Attention under <paramref name="prefix"/>. The encoder names its projections linear_q/k/v/out, the decoder q_proj/k_proj/v_proj/o_proj;
        /// a projection has a bias exactly when the file has one.
        /// </summary>
        public CohereAttention Attention(string prefix, int width, int heads, int headDim, int kvHeads)
        {
            return new CohereAttention
            {
                Q = Projection(prefix, "q", heads * headDim, width),
                K = Projection(prefix, "k", kvHeads * headDim, width),
                V = Projection(prefix, "v", kvHeads * headDim, width),
                O = Projection(prefix, "o", width, heads * headDim),
                QNorm = Vec(prefix + ".q_norm.weight", headDim),
                KNorm = Vec(prefix + ".k_norm.weight", headDim),
            };
        }

        private CohereLinear Projection(string prefix, string letter, int outDim, int inDim)
        {
            string encoderStyle = prefix + (letter == "o" ? ".linear_out" : ".linear_" + letter);
            string decoderStyle = prefix + "." + letter + "_proj";
            string stem = source.Contains(encoderStyle + ".weight") ? encoderStyle : decoderStyle;
            return Linear(stem, outDim, inDim, bias: source.Contains(stem + ".bias"));
        }

        public CohereConvModule ConvModule(string prefix, int width, int kernel)
        {
            string norm = prefix + ".batch_norm.";
            var (depthwise, depthwiseBias) = ConformerKernels.FoldBatchNorm(Vec(prefix + ".depthwise_conv.weight", width * kernel), Vec(prefix + ".depthwise_conv.bias", width),
                Vec(norm + "weight", width), Vec(norm + "bias", width), Vec(norm + "running_mean", width), Vec(norm + "running_var", width), eps: 1e-5f);
            return new CohereConvModule
            {
                PointwiseIn = Linear(prefix + ".pointwise_conv1", 2 * width, width, bias: true),
                PointwiseOut = Linear(prefix + ".pointwise_conv2", width, width, bias: true),
                Depthwise = depthwise,
                DepthwiseBias = depthwiseBias,
            };
        }

        private long Elements(string name)
        {
            if (!source.Contains(name)) throw new InvalidDataException($"The checkpoint has no tensor '{name}'.");
            long count = 1;
            foreach (int d in source.GetShape(name)) count *= d;
            return count;
        }
    }
}
