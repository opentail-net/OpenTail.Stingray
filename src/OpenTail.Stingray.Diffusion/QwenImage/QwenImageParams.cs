namespace OpenTail.Stingray.Diffusion.QwenImage;

/// <summary>What differs between the two networks that are built from Qwen-Image's blocks.</summary>
/// <param name="PatchSize">Latent cells per token, along each side.</param>
/// <param name="Channels">Latent channels.</param>
/// <param name="ContextDim">Width of the prompt reader's states.</param>
/// <param name="Heads">Attention heads, 128 numbers each.</param>
/// <param name="IsMageFlow">Mage-Flow counts its positions and times differently: <see cref="QwenImageRoPE.ComputeMageFlow"/> and <see cref="QwenImageModel.MageFlowTimeWaves"/>.</param>
public sealed record QwenImageParams(int PatchSize, int Channels, int ContextDim, int Heads, bool IsMageFlow)
{
    /// <summary>Qwen-Image, 60 blocks.</summary>
    public static readonly QwenImageParams QwenImage = new(QwenImageModel.PatchSize, QwenImageModel.OutChannels, QwenImageModel.ContextDim, QwenImageModel.NumHeads, false);

    /// <summary>Microsoft's Mage-Flow, 12 blocks.</summary>
    public static readonly QwenImageParams MageFlow = new(1, 128, 2560, QwenImageModel.NumHeads, true);

    /// <summary>Numbers per token.</summary>
    public int InChannels => Channels * PatchSize * PatchSize;

    /// <summary>Width of the blocks.</summary>
    public int HiddenDim => Heads * QwenImageModel.HeadDim;
}
