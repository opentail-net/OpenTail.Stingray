namespace OpenTail.Stingray.Diffusion.StableAudio;

/// <summary>
/// The autoencoder of Stable Audio 3 Small (music and sound effects): 768 wide, six layers, attention in blocks of 34 steps. See <see cref="SameAutoencoder"/>, and
/// docs/done/057-stable-audio-3-implementation-plan.md for how it was read from the reference.
/// </summary>
public sealed class AcousticVae : SameAutoencoder
{
    private static readonly SameShape s_shape = new(Dim: 768, Depth: 6, Windowed: false, SineLayers: 0, OutputKernel: 3);

    public AcousticVae(string path) : base(SafetensorsLoader.Open(path), ownsFile: true, s_shape) { }

    private AcousticVae(IWeightLoader loader) : base(loader, ownsFile: false, s_shape) { }

    public static AcousticVae FromLoader(IWeightLoader loader) => new(loader);
}
