using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class MuseGlimmerQ8KActivationsTests
{
    [Theory]
    [InlineData(DType.Q4_K)]
    [InlineData(DType.Q6_K)]
    public void RoundsEachBlockWithSignedScaleAndNearestEven(DType dtype)
    {
        var input = new float[768];
        input[0] = 127f;
        input[1] = .5f;
        input[2] = 1.5f;
        input[3] = 2.5f;
        input[4] = -1.5f;
        input[256] = -254f;
        input[257] = 3f;
        input[258] = 5f;
        input[259] = -3f;

        float[] rounded = MuseGlimmerQ8KActivations.Round(input, dtype);
        Assert.NotSame(input, rounded);
        Assert.Equal(new float[] { 127f, 0f, 2f, 2f, -2f }, rounded[..5]);
        Assert.Equal(new float[] { -254f, 4f, 4f, -4f }, rounded[256..260]);
        Assert.All(rounded[512..], value => Assert.Equal(0f, value));
        Assert.Equal(.5f, input[1]);
    }

    [Fact]
    public void NonKWeightsAreUnchangedAndIncompleteBlocksAreRejected()
    {
        float[] input = [1f, 2f];
        Assert.Same(input, MuseGlimmerQ8KActivations.Round(input, DType.Q4_1));
        Assert.Throws<ArgumentException>(() => MuseGlimmerQ8KActivations.Round(input, DType.Q4_K));
        Assert.Empty(MuseGlimmerQ8KActivations.Round([], DType.Q6_K));
    }
}
