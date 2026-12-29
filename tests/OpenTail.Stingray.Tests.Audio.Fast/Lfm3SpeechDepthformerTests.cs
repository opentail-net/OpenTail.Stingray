using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3SpeechDepthformerTests
{
    [Fact]
    public void Codes_ValidateMaskAndVocabularyBoundaries()
    {
        int[] codes = Enumerable.Repeat(0, Lfm3SpeechDepthformer.Codebooks).ToArray();
        codes[0] = -1;
        codes[1] = Lfm3SpeechDepthformer.EndCode;
        Lfm3SpeechDepthformer.ValidateCodes(codes, allowMask: true);
        Assert.Throws<ArgumentOutOfRangeException>(() => Lfm3SpeechDepthformer.ValidateCodes(codes, allowMask: false));
        codes[0] = Lfm3SpeechDepthformer.Vocabulary;
        Assert.Throws<ArgumentOutOfRangeException>(() => Lfm3SpeechDepthformer.ValidateCodes(codes, allowMask: true));
        Assert.Throws<ArgumentException>(() => Lfm3SpeechDepthformer.ValidateCodes([0], allowMask: true));
    }

    [Fact]
    public void HeadGate_ScalesEachHeadIndependently()
    {
        float[] attention = [2, 4, 6, 8, 10, 12, 14, 16];
        Lfm3SpeechDepthformer.ApplyHeadGate(attention, [0, 0, 0, 0], 2, 2, 2);
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, attention);
        Assert.Throws<ArgumentException>(() => Lfm3SpeechDepthformer.ApplyHeadGate(attention, [0], 2, 2, 2));
    }

    [Fact]
    public void RealProjector_HasExpectedDepthformerTensors()
    {
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        using var depthformer = Lfm3SpeechDepthformer.Open(path!);
        Assert.Throws<ArgumentException>(() => depthformer.Predict([], new int[Lfm3SpeechDepthformer.Codebooks]));
    }
}
