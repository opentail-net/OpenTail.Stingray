namespace OpenTail.Stingray.Audio.Citrinet;

/// <summary>NVIDIA's Citrinet: a <see cref="JasperNetwork"/> of 23 blocks whose sizes stand in the checkpoint's own config.</summary>
public sealed class CitrinetAsrWeights
{
    public const int SampleRate = 16000;
    public const int NMels = 80;
    public const int NFft = 512;
    public const int WinLength = 400;
    public const int HopLength = 160;

    /// <summary>The spectrum's length is rounded up to a multiple of this.</summary>
    public required int PadTo { get; init; }
    public required int VocabSize { get; init; }
    public required int BlankId { get; init; }
    public required float[] Window { get; init; }
    public required float[] MelFilterbank { get; init; }
    public required JasperNetwork Network { get; init; }

    /// <param name="get">A tensor by its name.</param>
    /// <param name="configJson">The checkpoint's <c>citrinet_256_config.json</c>, read as audio.cpp's <c>parse_jasper_config</c> does.</param>
    public static CitrinetAsrWeights Load(Func<string, float[]> get, string configJson)
    {
        using var document = JsonDocument.Parse(configJson);
        var root = document.RootElement;
        var blocks = new List<JasperBlockSizes>();
        foreach (var block in root.GetProperty("jasper").EnumerateArray())
        {
            bool gated = block.TryGetProperty("se", out var se) && se.GetBoolean();
            blocks.Add(new(Number("filters"), Number("kernel"), Number("repeat"), Number("stride"), Number("dilation"), block.GetProperty("residual").GetBoolean(),
                block.GetProperty("separable").GetBoolean(), !gated ? 0 : block.TryGetProperty("se_reduction_ratio", out var ratio) ? ratio.GetInt32() : 8));
            int Number(string name) => block.GetProperty(name).GetInt32();
        }
        return new CitrinetAsrWeights
        {
            PadTo = root.GetProperty("pad_to").GetInt32(),
            VocabSize = root.GetProperty("vocab_size").GetInt32(),
            BlankId = root.GetProperty("blank_id").GetInt32(),
            Window = get("preprocessor.featurizer.window"),
            MelFilterbank = get("preprocessor.featurizer.fb"),
            Network = JasperNetwork.Load(get, NMels, blocks, "decoder.decoder_layers.0"),
        };
    }
}
