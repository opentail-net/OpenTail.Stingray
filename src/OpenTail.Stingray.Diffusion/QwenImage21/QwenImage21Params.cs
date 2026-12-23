namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>Sizes of the Qwen-Image 2.1 transformer. The defaults are the released model's; tests use small ones.</summary>
public sealed record QwenImage21Params
{
    public int LatentChannels { get; init; } = 64;
    public int HiddenSize { get; init; } = 4096;
    public int NumHeads { get; init; } = 32;
    public int NumLayers { get; init; } = 32;
    public int MlpHidden { get; init; } = 12288;
    public int TextDim { get; init; } = 4096;
    public int TimeSinusoidDim { get; init; } = 256;

    /// <summary>Rotary sizes of the three position axes (frame, height, width); they add up to the head size.</summary>
    public int[] AxesDim { get; init; } = [16, 56, 56];

    public float RopeTheta { get; init; } = 10000f;
    public float Eps { get; init; } = 1e-6f;

    public int HeadDim => HiddenSize / NumHeads;

    internal void Validate()
    {
        if (HiddenSize % NumHeads != 0 || AxesDim.Length != 3 || AxesDim.Sum() != HeadDim || AxesDim.Any(a => a % 2 != 0))
            throw new ArgumentException($"Qwen-Image 2.1: rotary axes [{string.Join(", ", AxesDim)}] do not match head size {HeadDim}.");
    }
}
