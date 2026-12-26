using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The language model of VibeVoice on the released checkpoint: a voice scores four tokens, which must come out as they do among all 151,936.</summary>
public sealed class VibeVoiceGeneratorRealWeightsTests : HeavyTestBase
{
    [Fact]
    public void ScoringOnlyTheControlTokens_GivesTheirScoresInTheWholeVocabulary()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/vibevoice-tts/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf");
        Assert.SkipUnless(path != null, "vibevoice-1.5b-q8_0.gguf not found");
        using var model = GgufModel.Open(path!);
        using var weights = new VibeVoiceTtsWeights(model);
        using var whole = new VibeVoiceLlmTensorSource(new AudioCppPackedTensorSource(model), 28, 1536, 12, 2, 128, 8960, 151936, 1_000_000f, 1e-6f);
        using var backend = new CpuBackend();
        using var few = new ForwardPass(weights.Language, backend, ArchitectureModelResolver.ResolveHyperparams(weights.Language.Metadata), 256);
        using var all = new ForwardPass(whole, backend, ArchitectureModelResolver.ResolveHyperparams(whole.Metadata), 256);

        int[] tokens = [9707, 1052, 11, 1879, 13, VibeVoiceTtsWeights.SpeechStart];
        var row = new float[weights.HiddenSize];
        for (int i = 0; i < tokens.Length; i++)
        {
            weights.Embed(tokens[i], row);
            float[] four = few.ForwardEmbedding(row, i).ToArray(), every = all.Forward(tokens[i], i).ToArray();
            Assert.Equal(VibeVoiceTtsWeights.ControlTokens.Length, four.Length);
            Assert.Equal(151936, every.Length);
            for (int t = 0; t < four.Length; t++) Assert.Equal(every[VibeVoiceTtsWeights.ControlTokens[t]], four[t], 0.01f);
        }
    }
}
