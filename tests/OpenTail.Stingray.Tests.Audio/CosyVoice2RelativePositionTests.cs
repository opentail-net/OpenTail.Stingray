using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class CosyVoice2RelativePositionTests
{
    [Fact]
    public void EspnetPositionsRunFromPositiveToNegativeAroundZero()
    {
        var positions = S3GenConformerKernels.RelativePositionEncoding(3, 4);

        Assert.Equal(5, positions.Length);
        for (int i = 0; i < positions.Length; i++)
        {
            int offset = 2 - i;
            Assert.Equal(MathF.Sin(offset), positions[i][0], 5);
            Assert.Equal(MathF.Cos(offset), positions[i][1], 5);
            Assert.Equal(MathF.Sin(offset * 0.01f), positions[i][2], 5);
            Assert.Equal(MathF.Cos(offset * 0.01f), positions[i][3], 5);
        }
    }

    [Fact]
    public void SingleFrameHasOnlyTheZeroOffset()
    {
        var positions = S3GenConformerKernels.RelativePositionEncoding(1, 4);
        Assert.Single(positions);
        Assert.Equal(new float[] { 0, 1, 0, 1 }, positions[0]);
    }
}
