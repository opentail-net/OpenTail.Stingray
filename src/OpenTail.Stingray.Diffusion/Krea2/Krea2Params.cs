using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.Krea2;

/// <summary>
/// Sizes of the Krea-2 transformer. The defaults are the released model's; <see cref="FromWeights"/> reads them from a file, as
/// stable-diffusion.cpp krea2.hpp detect_from_weights does.
/// </summary>
public sealed record Krea2Params
{
    public const int PatchSize = 2;

    public int LatentChannels { get; init; } = 16;
    public int HiddenSize { get; init; } = 6144;
    public int NumHeads { get; init; } = 48;
    public int NumKvHeads { get; init; } = 12;
    public int NumLayers { get; init; } = 28;
    public int MlpHidden { get; init; } = 16384;
    public int TextDim { get; init; } = 2560;

    /// <summary>How many of the text encoder's layers are read for each token.</summary>
    public int TextLayers { get; init; } = 12;

    public int TextHeads { get; init; } = 20;
    public int TextKvHeads { get; init; } = 20;
    public int TextMlpHidden { get; init; } = 6912;
    public int TimeSinusoidDim { get; init; } = 256;
    public float RopeTheta { get; init; } = 1000f;
    public float Eps { get; init; } = 1e-5f;

    public int HeadDim => HiddenSize / NumHeads;
    public int TextHeadDim => TextDim / TextHeads;

    /// <summary>Rotary sizes of the three position axes (first, height, width): 32, 48, 48 for heads of 128.</summary>
    public int[] AxesDim => [HeadDim - 12 * (HeadDim / 16), 6 * (HeadDim / 16), 6 * (HeadDim / 16)];

    public static Krea2Params FromWeights(IWeightLoader w)
    {
        const string fusion = "txtfusion.layerwise_blocks.0.";
        if (!w.Contains("txtfusion.projector.weight") || !w.Contains("blocks.0.mod.lin") || !w.Contains("first.weight"))
            throw new InvalidDataException("Not a Krea-2 transformer: its tensor names (first, blocks.N.mod.lin, txtfusion) are not there.");

        // Vectors give most sizes; a matrix gives its output size, from the file's shape or else from its element count.
        int Length(string name) => w.ReadF32(name).Length;
        int Rows(string name, int columns) =>
            w.TryGetRaw(name, out _, out _, out _, out int rows, out _) ? rows : Length(name) / columns;

        int hidden = Length("first.bias"), headDim = Length("blocks.0.attn.qknorm.qnorm.scale");
        int textDim = Length(fusion + "prenorm.scale"), textHeadDim = Length(fusion + "attn.qknorm.qnorm.scale");
        int layers = 1;
        while (w.Contains($"blocks.{layers}.mod.lin")) layers++;

        var p = new Krea2Params
        {
            LatentChannels = Length("last.linear.bias") / (PatchSize * PatchSize),
            HiddenSize = hidden,
            NumHeads = hidden / headDim,
            NumKvHeads = Rows("blocks.0.attn.wk.weight", hidden) / headDim,
            NumLayers = layers,
            MlpHidden = Rows("blocks.0.mlp.gate.weight", hidden),
            TextDim = textDim,
            TextLayers = Length("txtfusion.projector.weight"),
            TextHeads = textDim / textHeadDim,
            TextKvHeads = Rows(fusion + "attn.wk.weight", textDim) / textHeadDim,
            TextMlpHidden = Rows(fusion + "mlp.gate.weight", textDim),
            TimeSinusoidDim = w.TryGetRaw("tmlp.0.weight", out _, out _, out _, out _, out int columns)
                ? columns : Length("tmlp.0.weight") / hidden,
        };
        p.Validate();
        return p;
    }

    internal void Validate()
    {
        if (HiddenSize % NumHeads != 0 || NumKvHeads <= 0 || NumHeads % NumKvHeads != 0
            || TextDim % TextHeads != 0 || TextKvHeads <= 0 || TextHeads % TextKvHeads != 0)
            throw new ArgumentException($"Krea-2: heads do not fit ({NumHeads}/{NumKvHeads} over {HiddenSize}, {TextHeads}/{TextKvHeads} over {TextDim}).");
        if (AxesDim.Any(a => a <= 0 || a % 2 != 0))
            throw new ArgumentException($"Krea-2: head size {HeadDim} does not split into three even rotary axes.");
    }
}
