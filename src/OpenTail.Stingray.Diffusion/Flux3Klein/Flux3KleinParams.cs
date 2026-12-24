using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>
/// Sizes of the FLUX.3 Klein transformer. The defaults are the released model's; <see cref="FromWeights"/> reads them from a file.
/// No layer has a bias. The quick model has a flow map (<see cref="FlowMap"/>): it is also told the next noise level.
/// Reference: Black Forest Labs' flux3/dit.py (Apache-2.0).
/// </summary>
public sealed record Flux3KleinParams
{
    /// <summary>Latent channels per token (the FLUX.2 VAE's 32 times 2 by 2 pixels).</summary>
    public int Channels { get; init; } = 128;
    public int HiddenSize { get; init; } = 3072;
    public int NumHeads { get; init; } = 24;
    public int MlpHidden { get; init; } = 9216;

    /// <summary>Blocks that run on each kind of rows on their own, before the joint ones.</summary>
    public int EarlyBlocks { get; init; } = 5;

    /// <summary>Blocks that run on all the rows together.</summary>
    public int SingleBlocks { get; init; } = 28;

    /// <summary>Width of the text the transformer reads: eight layers of the text encoder side by side.</summary>
    public int TextDim { get; init; } = 20480;

    /// <summary>Whether the file has the flow map: <c>ref_time_in</c>, which adds the next noise level to the time.</summary>
    public bool FlowMap { get; init; } = true;

    public float Eps { get; init; } = 1e-6f;
    public float RopeTheta { get; init; } = 10000f;
    public int TimeSinusoidDim { get; init; } = 256;

    public int HeadDim => HiddenSize / NumHeads;

    /// <summary>Rotary sizes of the four position axes (time-like, height, width, index): a quarter of the head each.</summary>
    public int[] AxesDim => [HeadDim / 4, HeadDim / 4, HeadDim / 4, HeadDim / 4];

    /// <summary>Reads the sizes from a transformer's tensors: a matrix gives its size from the file, a vector from its length.</summary>
    public static Flux3KleinParams FromWeights(IWeightLoader w)
    {
        const string first = "single_blocks.0.", embIn = "emb_in.image.weight", textIn = "txt_in.weight";
        if (!w.Contains(first + "q_proj.weight") || !w.Contains(first + "norm.query_norm.scale") || !w.Contains(embIn) || !w.Contains(textIn))
            throw new InvalidDataException("Not a FLUX.3 Klein transformer: its tensor names (single_blocks.N, emb_in.image, txt_in) are not there.");

        // Matrices are sized from the file's shape; a vector is read, as it is small.
        (int Rows, int Cols) Matrix(string name) =>
            w.TryGetRaw(name, out _, out _, out _, out int rows, out int cols)
                ? (rows, cols)
                : throw new InvalidDataException($"FLUX.3 Klein: {name} has no shape that can be read from this file.");
        int Count(string pattern)
        {
            int n = 0;
            while (w.Contains(string.Format(pattern, n))) n++;
            return n;
        }

        int headDim = w.ReadF32(first + "norm.query_norm.scale").Length;
        int hidden = Matrix(first + "q_proj.weight").Rows;
        var p = new Flux3KleinParams
        {
            Channels = Matrix(embIn).Cols,
            HiddenSize = hidden,
            NumHeads = hidden / headDim,
            MlpHidden = Matrix(first + "mlp_in.weight").Rows / 2,
            TextDim = Matrix(textIn).Cols,
            EarlyBlocks = Count("txt_mode_blocks.{0}.q_proj.weight"),
            SingleBlocks = Count("single_blocks.{0}.q_proj.weight"),
            FlowMap = w.Contains("ref_time_in.in_layer.weight"),
        };
        p.Validate();
        return p;
    }

    /// <summary>Refuses sizes the model cannot be run with.</summary>
    internal void Validate()
    {
        if (HiddenSize <= 0 || NumHeads <= 0 || HiddenSize % NumHeads != 0)
            throw new ArgumentException($"FLUX.3 Klein: {HiddenSize} values do not split into {NumHeads} heads.");
        if (HeadDim % 8 != 0)
            throw new ArgumentException($"FLUX.3 Klein: head size {HeadDim} does not split into four rotary axes of an even size.");
        if (Channels <= 0 || MlpHidden <= 0 || TextDim <= 0 || SingleBlocks <= 0 || EarlyBlocks < 0)
            throw new ArgumentException("FLUX.3 Klein: a size is missing or not positive.");
        if (TextDim % 8 != 0)
            throw new ArgumentException($"FLUX.3 Klein: text width {TextDim} is not eight layers of the text encoder.");
    }
}
