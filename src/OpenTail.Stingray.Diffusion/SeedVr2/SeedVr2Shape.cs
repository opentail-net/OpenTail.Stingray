using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary>The sizes and tensor names of SeedVR2's blocks.</summary>
/// <param name="SplitBlocks">The first blocks, which have weights of their own for the picture and for the prompt. The others share theirs.</param>
internal sealed record SeedVr2Shape(int Blocks, int SplitBlocks, int Hidden, int MlpHidden)
{
    public const int HeadDim = 128;
    public const float Eps = 1e-5f;

    /// <summary>The rows of a block: the picture's, then the prompt's.</summary>
    public static readonly string[] Kinds = ["vid", "txt"];

    public int Heads => Hidden / HeadDim;

    /// <summary>The name of a layer for one kind of rows.</summary>
    /// <param name="end">What follows the kind, such as <c>.weight</c>.</param>
    public string Name(int block, string layer, int kind, string end = ".weight") => $"blocks.{block}.{layer}.{(block < SplitBlocks ? Kinds[kind] : "all")}{end}";

    /// <summary>How many different sets of weights a block has.</summary>
    public int KindsOf(int block) => block < SplitBlocks ? Kinds.Length : 1;

    public IEnumerable<(string Name, int Rows, int Cols)> Matrices() => Enumerable.Range(0, Blocks).SelectMany(block => Enumerable.Range(0, KindsOf(block)).SelectMany(kind => new[]
    {
        (Name(block, "attn.proj_qkv", kind), 3 * Hidden, Hidden), (Name(block, "attn.proj_out", kind), Hidden, Hidden),
        (Name(block, "mlp", kind, ".proj_in_gate.weight"), MlpHidden, Hidden), (Name(block, "mlp", kind, ".proj_in.weight"), MlpHidden, Hidden),
        (Name(block, "mlp", kind, ".proj_out.weight"), Hidden, MlpHidden),
    }));

    public static SeedVr2Shape Of(IWeightLoader weights)
    {
        if (!weights.Contains("blocks.0.mlp.vid.proj_in_gate.weight") || !weights.Contains("positive_conditioning"))
            throw new InvalidDataException("Not SeedVR2 3B in ComfyUI's layout (seedvr2_3b_*.safetensors).");
        int blocks = 0, split = 0;
        for (; weights.Contains($"blocks.{blocks}.attn.rope.rope.freqs"); blocks++)
            if (weights.Contains($"blocks.{blocks}.attn.proj_qkv.vid.weight")) split++;
        const string gate = "blocks.0.mlp.vid.proj_in_gate.weight";
        int hidden = weights.ReadF32("vid_in.proj.bias").Length;
        return new(blocks, split, hidden, (int)((weights.TryGetHalf(gate, out _, out long count) ? count : weights.ReadF32(gate).Length) / hidden));
    }
}

/// <summary>What the blocks need to know about a picture besides its rows. The first entry of the lists is for even blocks, the second for odd ones.</summary>
/// <param name="Windows">The tokens of each window.</param>
/// <param name="Rope">The rotation of the picture's rows, which goes by their place in their window.</param>
/// <param name="TextRope">The prompt's, the same in every window.</param>
internal sealed record SeedVr2Layout(int[][][] Windows, (float[] Cos, float[] Sin)[] Rope, (float[] Cos, float[] Sin) TextRope);

/// <summary>SeedVR2's blocks on some device.</summary>
internal interface ISeedVr2Blocks : IDisposable
{
    /// <summary>Runs all blocks and leaves the result in <paramref name="picture"/>. The prompt's rows are left as they are.</summary>
    /// <param name="picture">[tokens, hidden].</param>
    /// <param name="modulation">For a block and a kind of rows: shift, scale and weight of the attention, then of the feed-forward layer, [6 * hidden]. Rows are multiplied by one plus the scale.</param>
    void Run(float[] picture, float[] text, SeedVr2Layout layout, Func<int, int, float[]> modulation);
}
