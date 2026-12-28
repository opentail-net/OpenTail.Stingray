using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashImagePreparationTests
{
    [Fact]
    public void Resize_MatchesTorchBicubicWithoutAlignedCorners()
    {
        // torch 2.11 CPU, F.interpolate(scale_factor=2, mode="bicubic",
        // align_corners=False).clamp(0, 1). The three planes also check channel layout.
        float[] input = [0, .25f, .75f, 1, 1, .75f, .25f, 0, .5f, .5f, .5f, .5f];
        float[] expected = [0, 0, .1142578125f, .197265625f,
            .1435546875f, .2265625f, .36328125f, .4462890625f,
            .5537109375f, .63671875f, .7734375f, .8564453125f,
            .802734375f, .8857421875f, 1, 1];
        var (pixels, height, width) = KandinskyFlashImagePreparation.Resize(input, 2, 2, 2);
        Assert.Equal((4, 4), (height, width));
        for (int i = 0; i < 16; i++)
        {
            Assert.InRange(MathF.Abs(pixels[i] - expected[i]), 0, 1e-6f);
            Assert.InRange(MathF.Abs(pixels[16 + i] - expected[15 - i]), 0, 1e-6f);
            Assert.InRange(MathF.Abs(pixels[32 + i] - .5f), 0, 1e-6f);
        }
    }

    [Fact]
    public void Resize_FourfoldMatchesTorchAtBordersAndInterior()
    {
        float[] input = [0, .25f, .75f, 1, 0, .25f, .75f, 1, 0, .25f, .75f, 1];
        var (pixels, height, width) = KandinskyFlashImagePreparation.Resize(input, 2, 2, 4);
        Assert.Equal((8, 8), (height, width));
        // Selected values from the same PyTorch reference at the listed coordinates.
        (int Y, int X, float Value)[] points = [(0, 0, 0), (0, 3, .007690430f),
            (0, 7, .195068359f), (2, 5, .302246094f), (3, 3, .360351562f),
            (4, 4, .639648438f), (6, 1, .785888672f), (7, 7, 1)];
        foreach (var (y, x, value) in points)
            Assert.InRange(MathF.Abs(pixels[y * width + x] - value), 0, 1e-6f);
    }

    [Fact]
    public void Resize_NonSquareMatchesTorch()
    {
        float[] input = [.1f, .8f, .3f, .9f, .2f, .6f, .1f, .8f, .3f, .9f, .2f, .6f,
            .1f, .8f, .3f, .9f, .2f, .6f];
        var (pixels, height, width) = KandinskyFlashImagePreparation.Resize(input, 2, 3, 2);
        Assert.Equal((4, 6), (height, width));
        (int Y, int X, float Value)[] points = [(0, 0, 0), (0, 2, .733979821f),
            (0, 5, .205613703f), (1, 3, .637353539f), (2, 1, .625125170f),
            (3, 0, 1), (3, 5, .683839440f)];
        foreach (var (y, x, value) in points)
            Assert.InRange(MathF.Abs(pixels[y * width + x] - value), 0, 1e-6f);
    }

    [Fact]
    public void Resize_HandlesIdentitySingletonAndInvalidInputs()
    {
        float[] input = [.25f, .5f, .75f];
        Assert.Same(input, KandinskyFlashImagePreparation.Resize(input, 1, 1, 1).Pixels);
        var (pixels, height, width) = KandinskyFlashImagePreparation.Resize(input, 1, 1, 4);
        Assert.Equal((4, 4), (height, width));
        for (int c = 0; c < 3; c++)
        for (int i = 0; i < 16; i++)
            Assert.InRange(MathF.Abs(pixels[c * 16 + i] - input[c]), 0, 1e-6f);
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyFlashImagePreparation.Resize(input, 1, 1, 3));
        Assert.Throws<ArgumentException>(() => KandinskyFlashImagePreparation.Resize([0], 1, 1, 2));
    }

    [Fact]
    public void Pad_ReplicatesRightAndBottomEdgesForEachChannel()
    {
        float[] rgb = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        var (pixels, height, width) = KandinskyFlashImagePreparation.Pad(rgb, 2, 2);
        Assert.Equal((496, 496), (height, width));
        for (int c = 0; c < 3; c++)
        {
            int plane = c * height * width;
            Assert.Equal(rgb[c * 4], pixels[plane]);
            Assert.Equal(rgb[c * 4 + 1], pixels[plane + width - 1]);
            Assert.Equal(rgb[c * 4 + 2], pixels[plane + (height - 1) * width]);
            Assert.Equal(rgb[c * 4 + 3], pixels[plane + height * width - 1]);
        }
    }

    [Fact]
    public void Pad_AlignsLargeImagesAndPassesThroughAlignedInput()
    {
        var rgb = new float[3 * 497 * 513];
        var (_, height, width) = KandinskyFlashImagePreparation.Pad(rgb, 497, 513);
        Assert.Equal((512, 528), (height, width));
        var aligned = new float[3 * 496 * 512];
        Assert.Same(aligned, KandinskyFlashImagePreparation.Pad(aligned, 496, 512).Pixels);
    }

    [Fact]
    public void CropAndCorrect_CropsEachPlaneBeforeApplyingReferenceCorrection()
    {
        float[] decoded = [0.2f, 0.4f, 9, 0.6f, 0.8f, 9, 0.1f, 0.3f, 9, 0.5f, 0.7f, 9, 0, 0.2f, 9, 0.4f, 0.6f, 9];
        float[] reference = [0.2f, 0.4f, 0.6f, 0.8f, 0.1f, 0.3f, 0.5f, 0.7f, 0, 0.2f, 0.4f, 0.6f];
        float[] result = KandinskyFlashImagePreparation.CropAndCorrect(decoded, 2, 3, reference, 2, 2);
        for (int i = 0; i < reference.Length; i++)
            Assert.InRange(MathF.Abs(result[i] - reference[i]), 0f, 1e-6f);
    }

    [Fact]
    public void RejectsInvalidShapes()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyFlashImagePreparation.Pad([], 0, 1));
        Assert.Throws<ArgumentException>(() => KandinskyFlashImagePreparation.Pad([0], 1, 1));
        Assert.Throws<ArgumentException>(() => KandinskyFlashImagePreparation.CropAndCorrect(new float[3], 1, 1, new float[6], 1, 2));
    }
}
