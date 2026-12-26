using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>A clip becomes one embedding for each 0.13 s begun, and as many places in the prompt.</summary>
public sealed class VibeVoiceTtsVoiceCloningRealWeightsTests : HeavyTestBase
{
    [Theory]
    [InlineData(4 * VibeVoiceTtsWeights.SamplesPerFrame, 4)]
    [InlineData(4 * VibeVoiceTtsWeights.SamplesPerFrame + 1, 5)]
    public void AClip_GivesAnEmbeddingForEveryFrame(int samples, int frames)
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/vibevoice-tts/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf");
        Assert.SkipUnless(path != null, "vibevoice-1.5b-q8_0.gguf not found");
        using var model = GgufModel.Open(path!);
        using var weights = new VibeVoiceTtsWeights(model);
        var rng = new Random(41);
        float[] rows = VibeVoiceGenerator.ReadVoice(weights, [.. Enumerable.Range(0, samples).Select(_ => rng.NextSingle() * 0.2f - 0.1f)], rng);
        Assert.Equal(frames * weights.HiddenSize, rows.Length);
        Assert.All(rows, v => Assert.True(float.IsFinite(v)));
        Assert.Contains(rows, v => v != 0f);
    }
}
