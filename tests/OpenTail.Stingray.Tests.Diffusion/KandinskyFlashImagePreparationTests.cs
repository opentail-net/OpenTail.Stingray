using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashImagePreparationTests
{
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
