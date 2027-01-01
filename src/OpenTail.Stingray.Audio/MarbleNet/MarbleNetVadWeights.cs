namespace OpenTail.Stingray.Audio.MarbleNet;

/// <summary>NVIDIA's MarbleNet, which hears where somebody speaks: a <see cref="JasperNetwork"/> of six small blocks.</summary>
public sealed class MarbleNetVadWeights
{
    public const int SampleRate = 16000;
    public const int NMels = 80;
    public const int NFft = 512;
    public const int WinLength = 400;
    public const int HopLength = 160;
    public const int PadTo = 2;

    private static readonly JasperBlockSizes[] Blocks =
    [
        new(128, 11, 1, 2, 1, Residual: false, Separable: true),
        new(64, 13, 2, 1, 1, Residual: true, Separable: true),
        new(64, 15, 2, 1, 1, Residual: true, Separable: true),
        new(64, 17, 2, 1, 1, Residual: true, Separable: true),
        new(128, 29, 1, 1, 2, Residual: false, Separable: true),
        new(128, 1, 1, 1, 1, Residual: false, Separable: false),
    ];

    public required float[] Window { get; init; } // [WinLength]
    public required float[] MelFilterbank { get; init; } // [NMels, NFft / 2 + 1]
    public required JasperNetwork Network { get; init; }

    public static MarbleNetVadWeights Load(SafetensorsLoader source) => new()
    {
        Window = source.ReadF32("preprocessor.featurizer.window"),
        MelFilterbank = source.ReadF32("preprocessor.featurizer.fb"),
        Network = JasperNetwork.Load(name => source.ReadF32(name), NMels, Blocks, "decoder.layer0"),
    };
}
