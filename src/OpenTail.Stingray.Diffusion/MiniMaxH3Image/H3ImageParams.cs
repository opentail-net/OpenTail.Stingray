using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary>Sizes of the MiniMax-H3-Image transformer, as its file gives them.</summary>
public sealed record H3ImageParams
{
    /// <summary>Latent cells on a side of one token.</summary>
    public const int PatchSize = 2;

    public required int LatentChannels { get; init; }
    public required int HiddenSize { get; init; }
    public required int NumHeads { get; init; }
    public required int HeadDim { get; init; }
    public required int MlpHidden { get; init; }
    public required int NumLayers { get; init; }
    public required int RefinerLayers { get; init; }
    public required int TextDim { get; init; }

    /// <summary>How many last layers the file holds: the first draws, each other one corrects a stretch of the noise levels.</summary>
    public required int StepHeads { get; init; }

    public float Eps { get; init; } = 1e-5f;

    /// <summary>Values in one token of the picture.</summary>
    public int CellSize => LatentChannels * PatchSize * PatchSize;

    public static H3ImageParams FromWeights(IWeightLoader w)
    {
        if (!w.Contains("adaln_t_table") || !w.Contains("token_refiner.final_norm.weight") || !w.Contains("final_layer.video_out.bias"))
            throw new InvalidDataException("Not a MiniMax-H3-Image transformer: its tensor names (adaln_t_table, token_refiner, final_layer.video_out) are not there.");
        if (w.Contains("audio_patch_proj.weight"))
            throw new NotSupportedException("This is MiniMax H3 for video with sound. Only MiniMax-H3-Image is supported.");

        int Length(string name) => w.ReadF32(name).Length;
        int Columns(string name, int rows) => w.TryGetRaw(name, out _, out _, out _, out _, out int columns) ? columns : Length(name) / rows;
        int Rows(string name, int columns) => w.TryGetRaw(name, out _, out _, out _, out int rows, out _) ? rows : Length(name) / columns;
        int Count(string prefix)
        {
            int count = 0;
            while (w.Contains($"{prefix}.{count}.norm1.weight")) count++;
            return count;
        }

        int hidden = Length("video_patch_proj.bias"), headDim = Length("blocks.0.attn.q_norm.weight"), cell = Columns("video_patch_proj.weight", hidden);
        return new H3ImageParams
        {
            LatentChannels = cell / (PatchSize * PatchSize),
            HiddenSize = hidden,
            HeadDim = headDim,
            NumHeads = Rows("blocks.0.attn.qkv_proj.weight", hidden) / (3 * headDim),
            MlpHidden = Columns("blocks.0.mlp.fc2.weight", hidden),
            NumLayers = Count("blocks"),
            RefinerLayers = Count("token_refiner.blocks"),
            TextDim = Columns("condition_proj.weight", hidden),
            StepHeads = Length("final_layer.video_out.bias") / cell,
        };
    }
}
