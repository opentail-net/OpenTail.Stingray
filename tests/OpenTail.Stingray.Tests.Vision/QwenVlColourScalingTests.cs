using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

/// <summary>
/// <c>stingray run --image</c> scales the pixels for a Qwen eye as its own file says: Qwen2.5-VL with CLIP's numbers, Qwen3-VL and Qwen4 with 0.5. Until 2026-12-24 all got CLIP's;
/// the comparisons with llama.cpp did not show it, as they hand the eye pixels that are already scaled. (Qwen4 in the server has its own <c>QwenImagePreprocessor</c>.)
/// </summary>
public sealed class QwenVlColourScalingTests
{
    [Fact]
    public void Preprocess_UsesTheGivenNumbers_AndClipsWithoutAny()
    {
        byte[] orange = [.. Enumerable.Range(0, 64 * 64).SelectMany(_ => new byte[] { 255, 128, 0 })];

        var half = QwenVlImagePreprocessor.Preprocess(orange, 64, 64, 16, 2, [0.5f, 0.5f, 0.5f], [0.5f, 0.5f, 0.5f]);
        var clip = QwenVlImagePreprocessor.Preprocess(orange, 64, 64, 16, 2);

        const int plane = 64 * 64;
        Assert.Equal([1f, 128 / 255f * 2f - 1f, -1f], new[] { half.Chw[0], half.Chw[plane], half.Chw[2 * plane] }, (a, b) => MathF.Abs(a - b) < 1e-5f);
        Assert.Equal([1.930336f, 0.168897f, -1.480220f], new[] { clip.Chw[0], clip.Chw[plane], clip.Chw[2 * plane] }, (a, b) => MathF.Abs(a - b) < 1e-3f);
    }

    [Theory]
    [InlineData("mmproj-Qwen3VL-8B-Instruct-F16.gguf", 0.5f)]
    [InlineData("mmproj-Qwen4-35B-A3B-f16.gguf", 0.5f)]
    public void TheFilesNumbersAreRead(string file, float mean)
    {
        string? path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(file);
        Assert.SkipUnless(path is not null, $"{file} not found");
        using var model = QwenVlVisionModel.Open(path!);
        Assert.Equal([mean, mean, mean], model.ImageMean);
        Assert.Equal([mean, mean, mean], model.ImageStd);
    }
}
