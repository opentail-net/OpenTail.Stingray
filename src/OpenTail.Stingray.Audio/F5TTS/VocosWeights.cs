
namespace OpenTail.Stingray.Audio.F5TTS;

/// <summary>
/// Real Vocos vocoder weights (charactr/vocos-mel-24khz), loaded from `models/
/// vocos-mel-24khz.safetensors` (converted from the repo's `pytorch_model.bin` -- a pickled
/// torch state_dict, not directly loadable by this project's `SafetensorsLoader`; converted
/// via `torch.load` + `safetensors.torch.save_file`, see scratch-llamacpp-ref/
/// vocos_golden_decode.py's header for the exact key names). A `.gguf` copy also exists at
/// `models/vocos-mel-24khz.gguf` (written with the official `gguf` PyPI package) for callers
/// that prefer GGUF; this loader uses the safetensors copy since the project's
/// `SafetensorsLoader` already handles this checkpoint's flat `[out,in,kernel]` torch-native
/// tensor layout directly with no transpose/anonymization quirks.
///
/// Config confirmed via `models/vocos-mel-24khz-config.yaml` + real key/shape inspection:
/// `VocosBackbone(input_channels=100, dim=512, intermediate_dim=1536, num_layers=8)` (no
/// AdaLayerNorm conditioning -- this checkpoint has no `adanorm` embeddings), `ISTFTHead(dim=512,
/// n_fft=1024, hop_length=256, padding="center")`.
///
/// <para><see cref="ForEncodecCodes"/> reads its sister (charactr/vocos-encodec-24khz, MIT): the same network, narrower, for the codes of EnCodec 24 kHz.</para>
/// </summary>
public sealed class VocosWeights : IDisposable
{
    private readonly IDisposable? _file;

    public const int MelDim = 100;
    public const int HiddenDim = 512;
    public const int IntermediateDim = 1536;
    public const int NumLayers = 8;
    public const int NFft = 1024;
    public const int HopLength = 256;
    public const int NumBins = NFft / 2 + 1; // 513

    /// <summary>The sizes of this network; the constants are those of the mel one.</summary>
    public int Inputs { get; } = MelDim;
    public int Hidden { get; } = HiddenDim;
    public int Intermediate { get; } = IntermediateDim;
    public int Fft { get; } = NFft;
    public int Hop { get; } = HopLength;
    /// <summary>Whether a frame is the middle of its samples (torch's "center": one hop less than there are frames), or every frame gives a whole hop ("same").</summary>
    public bool Centered { get; } = true;
    /// <summary>[codebook * 1024 + code][<see cref="Inputs"/>] for a network that reads codes, or empty.</summary>
    public float[] Codebooks { get; } = [];

    public float[] EmbedWeight { get; } // [512,100,7]
    public float[] EmbedBias { get; }
    public float[] NormWeight { get; } // plain LayerNorm (no adanorm)
    public float[] NormBias { get; }
    public VocosConvNeXtBlockWeights[] Blocks { get; } = new VocosConvNeXtBlockWeights[NumLayers];
    public float[] FinalNormWeight { get; }
    public float[] FinalNormBias { get; }
    public float[] HeadOutWeight { get; } // [1026,512]
    public float[] HeadOutBias { get; }

    public VocosWeights(string safetensorsPath)
    {
        if (!File.Exists(safetensorsPath))
            throw new FileNotFoundException($"Vocos safetensors model file not found: {safetensorsPath}");

        var file = SafetensorsLoader.Open(safetensorsPath);
        _file = file;
        (EmbedWeight, EmbedBias, NormWeight, NormBias, FinalNormWeight, FinalNormBias, HeadOutWeight, HeadOutBias) = ReadAll(file.ReadF32, name => (file.ReadF32($"{name}.weight"), file.ReadF32($"{name}.bias")));
    }

    private const int EncodecBitRates = 4; // 1.5, 3, 6 and 12 kbit/s

    private VocosWeights(IReadOnlyDictionary<string, TorchTensor> file, int bitRate)
    {
        (Inputs, Hidden, Intermediate, Fft, Hop, Centered) = (128, 384, 1152, 1280, 320, false);
        float[] Read(string name) => file.TryGetValue(name, out TorchTensor? tensor) ? tensor.Data : throw new InvalidDataException($"The Vocos checkpoint has no '{name}'.");
        // Each bit rate has a scale and a shift of its own for every norm; for one bit rate that is an ordinary norm.
        float[] Row(string name)
        {
            float[] all = Read(name);
            return all.Length == EncodecBitRates * Hidden ? all.AsSpan(bitRate * Hidden, Hidden).ToArray() : throw new InvalidDataException($"The Vocos checkpoint's '{name}' has {all.Length} values, not {EncodecBitRates * Hidden}.");
        }
        (EmbedWeight, EmbedBias, NormWeight, NormBias, FinalNormWeight, FinalNormBias, HeadOutWeight, HeadOutBias) = ReadAll(Read, name => (Row($"{name}.scale.weight"), Row($"{name}.shift.weight")));
        Codebooks = Read("feature_extractor.codebook_weights");
    }

    /// <summary>The network that turns the codes of EnCodec 24 kHz, eight rows (6 kbit/s), into sound: <c>pytorch_model.bin</c> of huggingface.co/charactr/vocos-encodec-24khz.</summary>
    public static VocosWeights ForEncodecCodes(string path) => new(TorchCheckpointReader.Read(path), bitRate: 2);

    private (float[], float[], float[], float[], float[], float[], float[], float[]) ReadAll(Func<string, float[]> read, Func<string, (float[] Weight, float[] Bias)> norm)
    {
        for (int i = 0; i < NumLayers; i++) Blocks[i] = new VocosConvNeXtBlockWeights(read, norm, i);
        var first = norm("backbone.norm");
        return (read("backbone.embed.weight"), read("backbone.embed.bias"), first.Weight, first.Bias, read("backbone.final_layer_norm.weight"), read("backbone.final_layer_norm.bias"),
            read("head.out.weight"), read("head.out.bias"));
    }

    public void Dispose() => _file?.Dispose();
}

/// <summary>One `backbone.convnext.{i}` ConvNeXtBlock (no GRN -- Vocos uses a simpler learned per-channel `gamma` layer-scale instead, unlike F5-TTS's ConvNeXtV2Block/GRN).</summary>
public sealed class VocosConvNeXtBlockWeights
{
    public float[] DwConvWeight { get; } // [512,1,7]
    public float[] DwConvBias { get; }
    public float[] NormWeight { get; }
    public float[] NormBias { get; }
    public float[] PwConv1Weight { get; } // [1536,512]
    public float[] PwConv1Bias { get; }
    public float[] PwConv2Weight { get; } // [512,1536]
    public float[] PwConv2Bias { get; }
    public float[] Gamma { get; } // [512]

    internal VocosConvNeXtBlockWeights(Func<string, float[]> read, Func<string, (float[] Weight, float[] Bias)> norm, int i)
    {
        string p = $"backbone.convnext.{i}";
        DwConvWeight = read($"{p}.dwconv.weight");
        DwConvBias = read($"{p}.dwconv.bias");
        (NormWeight, NormBias) = norm($"{p}.norm");
        PwConv1Weight = read($"{p}.pwconv1.weight");
        PwConv1Bias = read($"{p}.pwconv1.bias");
        PwConv2Weight = read($"{p}.pwconv2.weight");
        PwConv2Bias = read($"{p}.pwconv2.bias");
        Gamma = read($"{p}.gamma");
    }
}
