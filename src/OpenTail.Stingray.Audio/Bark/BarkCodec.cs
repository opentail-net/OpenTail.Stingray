using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// Bark's EnCodec codec (stage B5): the 24 kHz decoder that turns 8 codebooks at 75 frames per second into a waveform. The weights
/// are inside <c>pytorch_model.bin</c> under <c>codec_model.*</c>. The decoder is the engine's EnCodec decoder with causal
/// convolutions, reflect padding and 1x1 shortcut convolutions in the residual blocks (<c>use_causal_conv</c>,
/// <c>pad_mode</c> reflect, <c>use_conv_shortcut</c>, all from the Bark codec config).
/// <para>Not verified against reference audio yet; the Whisper round trip needs the generation loop (B7).</para>
/// </summary>
public static class BarkCodec
{
    public const int SampleRate = 24000;
    public const int Codebooks = 8;           // 6 kbps: the first 8 of the 32 quantizer levels
    public const int CodebookSize = 1024;
    public const int LatentDim = 128;
    public const int SamplesPerFrame = 320;   // 8 * 5 * 4 * 2

    private static readonly int[] UpsampleLayers = [3, 6, 9, 12];
    private static readonly int[] BlockLayers = [4, 7, 10, 13];

    /// <summary>Builds the decoder weights from the checkpoint's tensors, with every length checked.</summary>
    public static EncodecDecoderWeights Load(IReadOnlyDictionary<string, TorchTensor> t)
    {
        ArgumentNullException.ThrowIfNull(t);
        const string Dec = "codec_model.decoder.layers.";

        float[] Data(string name, int length)
        {
            if (!t.TryGetValue(name, out TorchTensor? tensor)) throw new InvalidDataException($"Bark checkpoint is missing tensor '{name}'.");
            if (tensor.Data.Length != length) throw new InvalidDataException($"Bark tensor '{name}' has {tensor.Data.Length} values; expected {length}.");
            return tensor.Data;
        }

        // Weight-normalised convolutions: weight = g * v / ||v|| with the norm over every dimension but the first (PyTorch dim 0).
        float[] Folded(string prefix)
        {
            string gName = prefix + ".weight_g", vName = prefix + ".weight_v";
            if (!t.TryGetValue(gName, out TorchTensor? g) || !t.TryGetValue(vName, out TorchTensor? v))
                throw new InvalidDataException($"Bark checkpoint is missing weight-norm tensors under '{prefix}'.");
            int outCh = v.Shape[0];
            int per = v.Data.Length / outCh;
            var folded = new float[v.Data.Length];
            for (int o = 0; o < outCh; o++)
            {
                double sumSq = 0;
                for (int j = 0; j < per; j++) { double x = v.Data[o * per + j]; sumSq += x * x; }
                float norm = (float)Math.Sqrt(sumSq);
                float scale = norm > 1e-12f ? g.Data[o] / norm : 0f;
                for (int j = 0; j < per; j++) folded[o * per + j] = v.Data[o * per + j] * scale;
            }
            return folded;
        }

        var codebooks = new float[Codebooks][];
        for (int q = 0; q < Codebooks; q++)
            codebooks[q] = Data($"codec_model.quantizer.layers.{q}.codebook.embed", CodebookSize * LatentDim);

        string lstm = Dec + "1.lstm.";
        var lstmWeights = new EncodecLstmWeights
        {
            WeightIhL0 = Data(lstm + "weight_ih_l0", 2048 * 512),
            WeightHhL0 = Data(lstm + "weight_hh_l0", 2048 * 512),
            BiasIhL0 = Data(lstm + "bias_ih_l0", 2048),
            BiasHhL0 = Data(lstm + "bias_hh_l0", 2048),
            WeightIhL1 = Data(lstm + "weight_ih_l1", 2048 * 512),
            WeightHhL1 = Data(lstm + "weight_hh_l1", 2048 * 512),
            BiasIhL1 = Data(lstm + "bias_ih_l1", 2048),
            BiasHhL1 = Data(lstm + "bias_hh_l1", 2048),
        };

        int[] channels = EncodecDecoderWeights.DefaultChannelsPerStage(32, 4);   // 512, 256, 128, 64, 32
        var stages = new EncodecUpsampleStageWeights[4];
        for (int i = 0; i < 4; i++)
        {
            string up = Dec + UpsampleLayers[i] + ".conv";
            string blk = Dec + BlockLayers[i];
            int outCh = channels[i + 1];
            int hidden = outCh / 2;   // compress = 2
            stages[i] = new EncodecUpsampleStageWeights
            {
                UpsampleWeight = Folded(up),
                UpsampleBias = Data(up + ".bias", outCh),
                ResBlockConv0Weight = Folded(blk + ".block.1.conv"),
                ResBlockConv0Bias = Data(blk + ".block.1.conv.bias", hidden),
                ResBlockConv1Weight = Folded(blk + ".block.3.conv"),
                ResBlockConv1Bias = Data(blk + ".block.3.conv.bias", outCh),
                ShortcutWeight = Folded(blk + ".shortcut.conv"),
                ShortcutBias = Data(blk + ".shortcut.conv.bias", outCh),
            };
        }

        return new EncodecDecoderWeights
        {
            LatentDim = LatentDim,
            Ratios = [8, 5, 4, 2],
            ChannelsPerStage = channels,
            Codebooks = codebooks,
            InitConvWeight = Folded(Dec + "0.conv"),
            InitConvBias = Data(Dec + "0.conv.bias", channels[0]),
            Lstm = lstmWeights,
            Stages = stages,
            OutConvWeight = Folded(Dec + "15.conv"),
            OutConvBias = Data(Dec + "15.conv.bias", 1),
            Causal = true,
            ReflectPadding = true,
        };
    }

    /// <summary>Decodes codes [codebook][frame] (8 codebooks, values 0..1023) to mono 24 kHz PCM.</summary>
    public static float[] Decode(EncodecDecoderWeights weights, int[][] codes)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length != Codebooks) throw new ArgumentException($"Expected {Codebooks} codebook streams.", nameof(codes));
        int frames = codes[0].Length;
        if (frames == 0) return [];
        for (int q = 0; q < Codebooks; q++)
        {
            if (codes[q].Length != frames) throw new ArgumentException("All codebook streams need the same frame count.", nameof(codes));
            foreach (int c in codes[q])
                if (c < 0 || c >= CodebookSize) throw new ArgumentOutOfRangeException(nameof(codes), c, "Code outside 0..1023.");
        }
        return EncodecDecoderKernels.Decode(weights, codes);
    }
}
