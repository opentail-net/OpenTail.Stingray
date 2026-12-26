namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Architecture constants for FLUX.1 models (schnell and dev share the same transformer shape).
/// Values are derived from the GGUF metadata where present; hard-coded defaults match FLUX.1.
/// </summary>
public sealed record FluxParams
{
    // Transformer dims
    public int HiddenSize    { get; init; } = 3072;   // image stream dim
    public int NumHeads      { get; init; } = 24;
    public int HeadDim       => HiddenSize / NumHeads; // 128

    // Block counts
    public int DoubleBlocks  { get; init; } = 19;
    public int SingleBlocks  { get; init; } = 38;

    // Patch / latent
    public int InChannels    { get; init; } = 64;     // 2×2 patch × 16 latent channels
    public int OutChannels   { get; init; } = 64;
    public int PatchSize     { get; init; } = 2;
    public int LatentChannels{ get; init; } = 16;

    // Text / conditioning
    public int ContextDim    { get; init; } = 4096;   // T5-XXL output dim
    public int VecDim        { get; init; } = 768;    // CLIP-L pooled dim

    // Timestep MLP hidden
    public int TimeEmbDim    => HiddenSize * 4;       // 12288
    public int VecEmbDim     => HiddenSize * 4;

    // QK-norm eps
    public float QkNormEps   { get; init; } = 1e-6f;

    // Whether the model has guidance conditioning (dev=yes, schnell=no)
    public bool HasGuidanceIn { get; init; } = false;

    /// <summary>
    /// Chroma: every shift, scale and gate comes from one table [<see cref="ModulationRows"/>, <see cref="HiddenSize"/>], made from the noise level alone, instead of a layer in each
    /// block. The table takes the place of the conditioning vector.
    /// </summary>
    public bool HasModulationTable { get; init; }

    /// <summary>Chroma Radiance: patches of pixels go in, and the picture's rows come out as they leave the last block.</summary>
    public bool IsPixelSpace { get; init; }

    /// <summary>The layer that reads the picture's patches.</summary>
    internal string PictureInput => IsPixelSpace ? "img_in_patch" : "img_in";

    // The table's order: 3 rows for each single block, 6 for the picture's side of each double block, 6 for the text's side, 2 for the last layer.
    internal int SingleModulation(int block) => 3 * block;
    internal int PictureModulation(int block) => 3 * SingleBlocks + 6 * block;
    internal int TextModulation(int block) => 3 * SingleBlocks + 6 * (DoubleBlocks + block);
    internal int FinalModulation => 3 * SingleBlocks + 12 * DoubleBlocks;
    public int ModulationRows => FinalModulation + 2;

    // VAE spatial compression factor
    public int VaeScaleFactor { get; init; } = 8;

    /// <summary>Derive params from GGUF metadata keys (falls back to FLUX.1 defaults). <paramref name="hasGuidanceTensors"/>
    /// is true when the file has the guidance_in tensors, which marks a guidance-distilled (dev) checkpoint.</summary>
    public static FluxParams FromMetadata(IReadOnlyDictionary<string, object> meta, bool hasGuidanceTensors = false)
    {
        int Get(string key, int def) =>
            meta.TryGetValue(key, out var v) && v is int i ? i : def;

        // FLUX GGUF stores these under the "flux" architecture prefix
        // city96's dev GGUF has guidance_in tensors but no flux.guidance_embed key, so the key alone marks dev as schnell.
        bool hasGuidance = meta.ContainsKey("flux.guidance_embed") || hasGuidanceTensors;

        return new FluxParams
        {
            HiddenSize    = Get("flux.hidden_size",           3072),
            NumHeads      = Get("flux.num_attention_heads",   24),
            DoubleBlocks  = Get("flux.num_double_layers",     19),
            SingleBlocks  = Get("flux.num_single_layers",     38),
            InChannels    = Get("flux.in_channels",           64),
            ContextDim    = Get("flux.context_in_dim",        4096),
            VecDim        = Get("flux.vec_in_dim",            768),
            HasGuidanceIn = hasGuidance,
        };
    }
}
