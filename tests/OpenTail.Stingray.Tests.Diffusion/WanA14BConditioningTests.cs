using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanA14BConditioningTests
{
    [Fact]
    public void PixelsKeepTheFirstPictureAndUseSignedZeroForUnknownFrames()
    {
        float[] rgb = [0f, 1f, 0.25f, 0.75f, 0.5f, 0.1f];
        var clip = WanA14BConditioning.Pixels(rgb, 5, 1, 2);
        Assert.Equal(30, clip.Length);
        for (int c = 0; c < 3; c++)
        {
            Assert.Equal(rgb[c * 2] * 2f - 1f, clip[c * 10]);
            Assert.Equal(rgb[c * 2 + 1] * 2f - 1f, clip[c * 10 + 1]);
            Assert.All(clip.Skip(c * 10 + 2).Take(8), value => Assert.Equal(0f, value));
        }
        Assert.Throws<ArgumentException>(() => WanA14BConditioning.Pixels(rgb, 2, 1, 2));
        Assert.Throws<ArgumentException>(() => WanA14BConditioning.Pixels([], 1, 1, 2));
    }

    [Fact]
    public void MaskAndImageArePackedPerPatchAfterNoise()
    {
        const int frames = 2, height = 2, width = 4, area = height * width;
        var image = Enumerable.Range(0, 16 * frames * area).Select(i => (float)i).ToArray();
        var noise = Enumerable.Range(0, 16 * frames * area).Select(i => -1f - i).ToArray();
        var packedNoise = WanModel.PackLatents(noise, frames, height, width, 16);
        var condition = WanA14BConditioning.Pack(image, frames, height, width);
        var joined = WanA14BConditioning.Join(packedNoise, condition);
        for (int token = 0; token < 4; token++)
        {
            Assert.Equal(packedNoise.AsSpan(token * 64, 64).ToArray(), joined.AsSpan(token * 144, 64).ToArray());
            int mask = token * 144 + 64;
            for (int c = 0; c < 4; c++)
                for (int p = 0; p < 4; p++) Assert.Equal(token < 2 ? 1f : 0f, joined[mask + c * 4 + p]);
            for (int c = 0; c < 16; c++)
                for (int p = 0; p < 4; p++)
                {
                    int frame = token / 2, x = token % 2 * 2 + p % 2, y = p / 2;
                    Assert.Equal(image[((c * frames + frame) * height + y) * width + x], joined[mask + 16 + c * 4 + p]);
                }
        }
    }

    [Fact]
    public void InvalidShapesAreRejected()
    {
        Assert.Throws<ArgumentException>(() => WanA14BConditioning.Pack([], 1, 2, 2));
        Assert.Throws<ArgumentException>(() => WanA14BConditioning.Pack([], 1, 3, 2));
        Assert.Throws<ArgumentException>(() => WanA14BConditioning.Join(new float[64], new float[79]));
    }
}
