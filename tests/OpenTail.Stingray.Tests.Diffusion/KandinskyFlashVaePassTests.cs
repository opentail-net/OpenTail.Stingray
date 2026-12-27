using OpenTail.Stingray.Diffusion.KandinskyImageSR;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashVaePassTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RunPass_MapsRectangularPlanarCoordinatesAcrossBothAxes(bool encode)
    {
        // 80 x 112 pixels produce four overlapping 48 x 64 tiles. Distinct channel and
        // coordinate values expose a transposed plane or an offset in the wrong units.
        int height = encode ? 80 : 10, width = encode ? 112 : 14;
        int channels = encode ? 3 : 16;
        int outHeight = encode ? 10 : 80, outWidth = encode ? 14 : 112;
        int outChannels = encode ? 16 : 3;
        var input = new float[channels * height * width];
        for (int i = 0; i < input.Length; i++) input[i] = i / (float)input.Length;

        int count = 0;
        float[] Transform(float[] tile, int h, int w)
        {
            count++;
            Assert.Equal(encode ? 48 : 6, h);
            Assert.Equal(encode ? 64 : 8, w);
            Assert.Equal(channels * h * w, tile.Length);
            int th = encode ? 6 : 48, tw = encode ? 8 : 64;
            var result = new float[outChannels * th * tw];
            for (int c = 0; c < outChannels; c++)
            for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++)
            {
                int row = encode ? y * 8 : y / 8;
                int col = encode ? x * 8 : x / 8;
                int sourceChannel = encode ? c % 3 : 15 - c;
                result[(c * th + y) * tw + x] = tile[(sourceChannel * h + row) * w + col];
            }
            return result;
        }

        float[] output = KandinskyFlashVae.RunPass(input, height, width, 64, 0.25, encode, Transform);
        Assert.Equal(4, count);
        Assert.Equal(outChannels * outHeight * outWidth, output.Length);
        for (int c = 0; c < outChannels; c++)
        for (int y = 0; y < outHeight; y++)
        for (int x = 0; x < outWidth; x++)
        {
            int sourcePlane = (encode ? c % 3 : 15 - c) * height * width;
            int pixel = encode ? 8 * (y * width + x) : y / 8 * width + x / 8;
            float expected = input[sourcePlane + pixel];
            Assert.InRange(MathF.Abs(output[(c * outHeight + y) * outWidth + x] - expected), 0f, 1e-6f);
        }
    }

    [Fact]
    public void RunPass_NormalizesUnequalWindowWeightsInOutputSpace()
    {
        // Decoding 16 x 80 pixels with a 64-pixel side gives two tiles of width 48 at 0 and 32.
        // At x=40, both windows are 1/4. At x=36 the left is 1/2 and the right is (2-sqrt(3))/4.
        int calls = 0;
        float[] output = KandinskyFlashVae.RunPass(new float[16 * 2 * 10], 2, 10, 64, 0.25, encode: false,
            (_, _, _) => Enumerable.Repeat((float)calls++, 3 * 16 * 48).ToArray());

        Assert.Equal(2, calls);
        float right = (2f - MathF.Sqrt(3f)) / 4f;
        for (int row = 0; row < 3 * 16; row++)
        {
            int start = row * 80;
            Assert.Equal(0f, output[start]);
            Assert.Equal(right / (0.5f + right), output[start + 36], precision: 5);
            Assert.Equal(0.5f, output[start + 40], precision: 5);
            Assert.Equal(1f, output[start + 79]);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RunPass_OneTilePassesThroughWithoutCopyOrBlend(bool encode)
    {
        var rgb = new float[3 * 32 * 48];
        var latent = new float[16 * 4 * 6];
        float[] input = encode ? rgb : latent;
        float[] expected = encode ? latent : rgb;
        int height = encode ? 32 : 4, width = encode ? 48 : 6;
        int calls = 0;
        float[] output = KandinskyFlashVae.RunPass(input, height, width, 64, 0.25, encode, (tile, h, w) =>
        {
            calls++;
            Assert.Same(input, tile);
            Assert.Equal((height, width), (h, w));
            return expected;
        });

        Assert.Equal(1, calls);
        Assert.Same(expected, output);
    }

    [Fact]
    public void RunPass_RejectsMisalignedInputsAndIncorrectTileShapes()
    {
        static float[] WrongShape(float[] tile, int height, int width) => [];
        var rgb = new float[3 * 32 * 48];
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyFlashVae.RunPass(rgb, 32, 40, 64, 0.25, true, WrongShape));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyFlashVae.RunPass(rgb, 32, 48, 31, 0.25, true, WrongShape));
        Assert.Throws<ArgumentException>(() => KandinskyFlashVae.RunPass(rgb, 32, 48, 64, 0.25, false, WrongShape));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashVae.RunPass(rgb, 32, 48, 64, 0.25, true, WrongShape));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashVae.RunPass(rgb, 32, 48, 32, 0.5, true, WrongShape));
    }
}
