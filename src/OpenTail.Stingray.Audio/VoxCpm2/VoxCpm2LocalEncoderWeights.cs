namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// One layer of <see cref="VoxCpm2MiniCpmBidirectionalStack"/>. The matrices are packed for the blocked product; the stack multiplies some 20 rows
/// at a time, and streaming the plain matrices took up to twice as long.
/// </summary>
public sealed class VoxCpm2MiniCpmLayerWeights
{
    private const int Hidden = VoxCpm2MiniCpmBidirectionalStack.HiddenDim, Ffn = VoxCpm2MiniCpmBidirectionalStack.FfnDim;

    /// <summary>What each rotation frequency is divided by: one value for each pair of a head's, so this gives the width of a head as well.</summary>
    public float[] RopeFactors { get; }

    public float[] InputNorm { get; }
    public float[] PostNorm { get; }
    public PackedLinearF32 Q { get; }
    public PackedLinearF32 K { get; }
    public PackedLinearF32 V { get; }
    public PackedLinearF32 O { get; }
    public PackedLinearF32 Gate { get; }
    public PackedLinearF32 Up { get; }
    public PackedLinearF32 Down { get; }

    /// <summary>Reads the layer's tensors by their names inside it, such as <c>self_attn.q_proj.weight</c>.</summary>
    /// <param name="get">A tensor of this layer by its own name.</param>
    /// <param name="matrix">The same for a linear layer (name, outputs, inputs), which can then keep its weights as they are stored. Without it they are made from <paramref name="get"/>.</param>
    public VoxCpm2MiniCpmLayerWeights(Func<string, float[]> get, Func<string, int, int, PackedLinearF32>? matrix = null, float[]? ropeFactors = null)
    {
        RopeFactors = ropeFactors ?? VoxCpm2LocalEncoder.RopeShortFactor;
        int headDim = 2 * RopeFactors.Length, query = VoxCpm2MiniCpmBidirectionalStack.NumHeads * headDim, keyValue = VoxCpm2MiniCpmBidirectionalStack.NumKvHeads * headDim;
        PackedLinearF32 Matrix(string name, int outDim, int inDim) => matrix?.Invoke(name, outDim, inDim) ?? new(get(name), null, outDim, inDim);
        InputNorm = get("input_layernorm.weight");
        Q = Matrix("self_attn.q_proj.weight", query, Hidden);
        K = Matrix("self_attn.k_proj.weight", keyValue, Hidden);
        V = Matrix("self_attn.v_proj.weight", keyValue, Hidden);
        O = Matrix("self_attn.o_proj.weight", Hidden, query);
        PostNorm = get("post_attention_layernorm.weight");
        Gate = Matrix("mlp.gate_proj.weight", Ffn, Hidden);
        Up = Matrix("mlp.up_proj.weight", Ffn, Hidden);
        Down = Matrix("mlp.down_proj.weight", Hidden, Ffn);
    }
}

/// <summary>
/// Real weights for VoxCPM2's local encoder -- a small, bidirectional (`is_causal=false`) MiniCPM-
/// architecture transformer (real config `encoder_config`: `hidden_dim=1024`, `ffn_dim=4096`,
/// `num_heads=16`, `num_layers=12`, `kv_channels=128`; `num_key_value_heads=2` inherited from the
/// base `lm_config`, per `minicpm.cpp`'s `local_transformer_config`), ported from
/// `generator.cpp`'s `VoxCPM2LocalEncoderRuntime::Impl::build` and `minicpm_blocks.h`'s
/// `minicpm_layer`/`minicpm_transformer` (not guessed). Real prefix `weights/feat_encoder.*`.
/// </summary>
public sealed class VoxCpm2LocalEncoderWeights
{
    public required float[] InProjWeight { get; init; } // [encoderHiddenDim, featDim]
    public required float[] InProjBias { get; init; }
    public required float[] SpecialToken { get; init; } // [encoderHiddenDim]
    public required VoxCpm2MiniCpmLayerWeights[] Layers { get; init; }
    public required float[] FinalNorm { get; init; }
    public required float[] EncToLmProjWeight { get; init; } // [lmHiddenDim, encoderHiddenDim]
    public required float[] EncToLmProjBias { get; init; }

    public static VoxCpm2LocalEncoderWeights Load(int numLayers, AudioCppPackedTensorSource source, float[]? ropeFactors = null)
    {
        Func<string, float[]> get = source.GetTensor;
        var layers = new VoxCpm2MiniCpmLayerWeights[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            string p = $"weights/feat_encoder.encoder.layers.{i}.";
            // Five rows at a time: in 8 bits they are faster than as floats (9 against 24 ms a patch, 2027-01-01) and take 0.6 GB less.
            layers[i] = new VoxCpm2MiniCpmLayerWeights(name => get(p + name), (name, outDim, inDim) => source.GetMatrix(p + name, outDim, inDim), ropeFactors);
        }

        return new VoxCpm2LocalEncoderWeights
        {
            InProjWeight = get("weights/feat_encoder.in_proj.weight"),
            InProjBias = get("weights/feat_encoder.in_proj.bias"),
            SpecialToken = get("weights/feat_encoder.special_token"),
            Layers = layers,
            FinalNorm = get("weights/feat_encoder.encoder.norm.weight"),
            EncToLmProjWeight = get("weights/enc_to_lm_proj.weight"),
            EncToLmProjBias = get("weights/enc_to_lm_proj.bias"),
        };
    }
}
