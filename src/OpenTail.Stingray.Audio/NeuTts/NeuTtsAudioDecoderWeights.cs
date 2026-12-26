using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.NeuTts;

public sealed class NeuTtsResnetBlockWeights
{
    public required float[] Norm1Weight { get; init; }
    public required float[] Norm1Bias { get; init; }
    public required GroupedConv1d Conv1 { get; init; }
    public required float[] Norm2Weight { get; init; }
    public required float[] Norm2Bias { get; init; }
    public required GroupedConv1d Conv2 { get; init; }
}

public sealed class NeuTtsCodecTransformerLayerWeights
{
    public required float[] AttnNormWeight { get; init; }
    public required PackedLinearF32 Q { get; init; }
    public required PackedLinearF32 K { get; init; }
    public required PackedLinearF32 V { get; init; }
    public required PackedLinearF32 Out { get; init; }
    public required float[] FfnNormWeight { get; init; }
    public required PackedLinearF32 Fc1 { get; init; }
    public required PackedLinearF32 Fc2 { get; init; }
}

/// <summary>
/// Real weights for NeuTTS's FSQ acoustic-decoder codec, ported from the shared
/// `examples/audio.cpp/src/framework/codecs/fsq_audio_codec_runtime.cpp` (not guessed). Real
/// config, confirmed from the checkpoint's own embedded `neucodec_config.json` (the acoustic
/// decoder's own top-level fields, NOT `semantic_model_config` -- that's the encode-only
/// wav2vec2-bert branch, not needed for decode): `hidden_size=1024, intermediate_size=4096,
/// num_hidden_layers=12, num_attention_heads=16, head_dim=64` (plain MHA -- `num_key_value_heads`
/// equals `num_attention_heads` in this checkpoint, no GQA), `quantization_dim=2048,
/// quantization_levels=[4,4,4,4,4,4,4,4]` (8 dims, level 4 each -&gt; codebook_size=4^8=65536,
/// exactly matching NeuTTS's real `&lt;|speech_0|&gt;..&lt;|speech_65535|&gt;` vocab range),
/// `rope_theta=10000, rms_norm_eps=1e-6`. Real, NOT-in-JSON struct defaults kept from the
/// reference's own `FsqAudioCodecConfig`: `hop_length=480` (the reference's own comment: "the
/// decoder is constructed by the reference code with hop_length=480", not read from config),
/// `prior_blocks=2, post_blocks=2`.
/// </summary>
public sealed class NeuTtsAudioDecoderWeights
{
    public const int HiddenSize = 1024;
    public const int IntermediateSize = 4096;
    public const int NumLayers = 12;
    public const int NumHeads = 16;
    public const int HeadDim = 64;
    public const int QuantizationDim = 2048;
    public static readonly int[] QuantizationLevels = [4, 4, 4, 4, 4, 4, 4, 4];
    public const float RopeTheta = 10000f;
    public const float RmsNormEps = 1e-6f;
    public const int HopLength = 480;
    public const int PriorBlocks = 2;
    public const int PostBlocks = 2;
    public const int SampleRate = 24000;
    public const int NFft = HopLength * 4;

    public required PackedLinearF32 QuantizerProjectOut { get; init; }
    public required PackedLinearF32 AcousticFc { get; init; }
    public required GroupedConv1d EmbedConv { get; init; }
    public required NeuTtsResnetBlockWeights[] PriorNet { get; init; }
    public required NeuTtsCodecTransformerLayerWeights[] Layers { get; init; }
    public required NeuTtsResnetBlockWeights[] PostNet { get; init; }
    public required float[] FinalNormWeight { get; init; }
    public required float[] FinalNormBias { get; init; }
    public required PackedLinearF32 IstftHead { get; init; }

    public static NeuTtsAudioDecoderWeights Load(Func<string, float[]> get)
    {
        NeuTtsResnetBlockWeights LoadResnet(string p) => new()
        {
            Norm1Weight = get($"{p}.norm1.weight"),
            Norm1Bias = get($"{p}.norm1.bias"),
            Conv1 = new GroupedConv1d(get($"{p}.conv1.weight"), get($"{p}.conv1.bias"), groups: 1, kernel: 3),
            Norm2Weight = get($"{p}.norm2.weight"),
            Norm2Bias = get($"{p}.norm2.bias"),
            Conv2 = new GroupedConv1d(get($"{p}.conv2.weight"), get($"{p}.conv2.bias"), groups: 1, kernel: 3),
        };

        var priorNet = new NeuTtsResnetBlockWeights[PriorBlocks];
        for (int i = 0; i < PriorBlocks; i++) priorNet[i] = LoadResnet($"codec/acoustic_decoder.prior_net.{i}");

        var postNet = new NeuTtsResnetBlockWeights[PostBlocks];
        for (int i = 0; i < PostBlocks; i++) postNet[i] = LoadResnet($"codec/acoustic_decoder.post_net.{i}");

        var layers = new NeuTtsCodecTransformerLayerWeights[NumLayers];
        for (int i = 0; i < NumLayers; i++)
        {
            string p = $"codec/acoustic_decoder.layers.{i}";
            layers[i] = new NeuTtsCodecTransformerLayerWeights
            {
                AttnNormWeight = get($"{p}.input_layernorm.weight"),
                Q = new PackedLinearF32(get($"{p}.self_attn.q_proj.weight"), null, HiddenSize, HiddenSize),
                K = new PackedLinearF32(get($"{p}.self_attn.k_proj.weight"), null, HiddenSize, HiddenSize),
                V = new PackedLinearF32(get($"{p}.self_attn.v_proj.weight"), null, HiddenSize, HiddenSize),
                Out = new PackedLinearF32(get($"{p}.self_attn.o_proj.weight"), null, HiddenSize, HiddenSize),
                FfnNormWeight = get($"{p}.post_attention_layernorm.weight"),
                Fc1 = new PackedLinearF32(get($"{p}.mlp.fc1.weight"), null, IntermediateSize, HiddenSize),
                Fc2 = new PackedLinearF32(get($"{p}.mlp.fc2.weight"), null, HiddenSize, IntermediateSize),
            };
        }

        return new NeuTtsAudioDecoderWeights
        {
            QuantizerProjectOut = new PackedLinearF32(get("codec/quantizer.project_out.weight"), get("codec/quantizer.project_out.bias"), QuantizationDim, QuantizationLevels.Length),
            AcousticFc = new PackedLinearF32(get("codec/acoustic_decoder.fc.weight"), get("codec/acoustic_decoder.fc.bias"), HiddenSize, QuantizationDim),
            EmbedConv = new GroupedConv1d(get("codec/acoustic_decoder.embed.weight"), get("codec/acoustic_decoder.embed.bias"), groups: 1, kernel: 7),
            PriorNet = priorNet,
            Layers = layers,
            PostNet = postNet,
            FinalNormWeight = get("codec/acoustic_decoder.norm.weight"),
            FinalNormBias = get("codec/acoustic_decoder.norm.bias"),
            IstftHead = new PackedLinearF32(get("codec/acoustic_decoder.head.linear.weight"), get("codec/acoustic_decoder.head.linear.bias"), HopLength * 4 + 2, HiddenSize),
        };
    }
}
