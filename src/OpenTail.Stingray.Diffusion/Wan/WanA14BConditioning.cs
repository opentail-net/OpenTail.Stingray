namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>Builds the 20 conditioning channels used by Wan 2.2 A14B I2V from a Wan 2.1 VAE result.</summary>
public static class WanA14BConditioning
{
    private const int LatentChannels = 16;
    private const int MaskChannels = 4;
    /// <summary>
    /// Packs the 4-channel first-frame mask followed by the Wan 2.1 VAE latent as [20, latent frames, latent height, latent width].
    /// The mask marks the first latent frame as conditioned in all four mask planes.
    /// </summary>
    /// <param name="vaeLatent">The Wan 2.1 VAE encoder output [16, latent frames, latent height, latent width].</param>
    /// <param name="outputFrames">Video picture count, in the 4n+1 format required by Wan.</param>
    /// <param name="latentHeight">Spatial latent height.</param>
    /// <param name="latentWidth">Spatial latent width.</param>
    public static float[] Pack(float[] vaeLatent, int outputFrames, int latentHeight, int latentWidth)
    {
        ArgumentNullException.ThrowIfNull(vaeLatent);
        if (outputFrames < 1 || (outputFrames - 1) % WanVaeDecoder3D.TemporalScale != 0)
            throw new ArgumentOutOfRangeException(nameof(outputFrames), outputFrames, "Wan I2V requires a picture count of 4n+1.");
        if (latentHeight < 1) throw new ArgumentOutOfRangeException(nameof(latentHeight));
        if (latentWidth < 1) throw new ArgumentOutOfRangeException(nameof(latentWidth));

        int frames = (outputFrames - 1) / WanVaeDecoder3D.TemporalScale + 1;
        int spatial = checked(latentHeight * latentWidth);
        int latentLength = checked(LatentChannels * frames * spatial);
        if (vaeLatent.Length != latentLength)
            throw new ArgumentException($"Wan 2.1 VAE latent has {vaeLatent.Length} values, expected {latentLength} for {frames} x {latentHeight} x {latentWidth}.", nameof(vaeLatent));

        int planes = checked(frames * spatial);
        var conditioning = new float[checked((MaskChannels + LatentChannels) * planes)];
        for (int channel = 0; channel < MaskChannels; channel++)
            conditioning.AsSpan(channel * planes, spatial).Fill(1f);
        vaeLatent.CopyTo(conditioning, MaskChannels * planes);
        return conditioning;
    }
}
