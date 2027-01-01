namespace OpenTail.Stingray.Diffusion.StableAudio;

/// <summary>
/// The autoencoder of Stable Audio 3 Medium (SAME-L): 1536 wide, twelve layers, each step sees 17 to both sides. See <see cref="SameAutoencoder"/>.
/// <para>Checked in the reference and the file, because each is easy to get wrong (docs/done/057-stable-audio-3-implementation-plan.md): the class is
/// <c>TransformerResamplingBlock</c> and not the similar <c>TAAEBlock</c> in the same file; the decoder's last convolution is one step wide, where the small model's is three;
/// <c>sinusoidal_blocks: 8</c> gives a sine to the last seven layers of the decoder, not eight, because the reference asks for <c>depth - i &lt; 8</c>.</para>
/// </summary>
public sealed class SameLargeVae : SameAutoencoder
{
    private static readonly SameShape s_shape = new(Dim: 1536, Depth: 12, Windowed: true, SineLayers: 8, OutputKernel: 1);

    public SameLargeVae(string path) : base(SafetensorsLoader.Open(path), ownsFile: true, s_shape) { }

    private SameLargeVae(IWeightLoader loader) : base(loader, ownsFile: false, s_shape) { }

    public static SameLargeVae FromLoader(IWeightLoader loader) => new(loader);
}
