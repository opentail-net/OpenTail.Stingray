namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanVae3DTests
{
    [Fact]
    public void WanVaeDecoder3D_Constants_MatchWanReference()
    {
        using var decoder = new WanVaeDecoder3D();
        Assert.Equal(16, decoder.LatentChannels);
        Assert.Equal(4, WanVaeDecoder3D.TemporalScale);
        Assert.Equal(8, decoder.SpatialScale);
        Assert.Equal(13, WanVaeDecoder3D.PicturesOf(4));
    }

    [Fact]
    public void Decode_ThrowsOnInvalidLatentSize()
    {
        using var decoder = new WanVaeDecoder3D();
        var badLatent = new float[10];
        Assert.Throws<ArgumentException>(() => decoder.Decode(badLatent, t: 1, latH: 16, latW: 16));
    }
}
