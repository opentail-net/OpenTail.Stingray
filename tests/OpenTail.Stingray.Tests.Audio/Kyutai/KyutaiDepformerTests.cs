using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// Kyutai TTS stage S4: the depformer's schedule and sampler (checked directly), and the depformer on the real checkpoint
/// (shapes, finiteness, determinism). Skips visibly when the checkpoint is absent.
/// </summary>
public sealed class KyutaiDepformerTests
{
    [Fact]
    public void Schedule_HasOneEntryPerCodebookStep_AndElevenWeightSets()
    {
        int[] s = KyutaiDepformerArchitecture.Schedule;
        Assert.Equal(KyutaiDepformerArchitecture.Steps, s.Length);
        Assert.Equal(0, s.Min());
        Assert.Equal(KyutaiDepformerArchitecture.WeightSets - 1, s.Max());
        // The config's schedule: 0..7, then 8 (x8), 9 (x8), 10 (x8).
        Assert.Equal(new[] { 0, 7, 8, 8, 9, 9, 10, 10 }, new[] { s[0], s[7], s[8], s[15], s[16], s[23], s[24], s[31] });
    }

    [Fact]
    public void Sample_TemperatureZeroIsArgmax()
    {
        var logits = new float[10];
        logits[6] = 3f;
        Assert.Equal(6, KyutaiDepformer.Sample(logits, new Random(1), temperature: 0f, topK: 0));
    }

    [Fact]
    public void Sample_TopKOneIsDeterministicForAnySeed()
    {
        var logits = new float[20];
        logits[4] = 2f;
        logits[9] = 1.9f;
        for (int seed = 0; seed < 10; seed++)
            Assert.Equal(4, KyutaiDepformer.Sample(logits, new Random(seed), temperature: 0.6f, topK: 1));
    }

    private static string? CheckpointPath()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_TEST_KYUTAI_LM")
            ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr\dsm_tts_1e68beda@240.safetensors";
        return File.Exists(path) ? path : null;
    }

    [Fact]
    public void Depformer_RealCheckpoint_SamplesAFrameDeterministically()
    {
        string? path = CheckpointPath();
        Assert.SkipUnless(path is not null, "Kyutai LM checkpoint not found (set STINGRAY_TEST_KYUTAI_LM).");

        using var loader = SafetensorsLoader.Open(path!);
        var dep = KyutaiDepformer.Load(loader.ReadF32, loader.Contains);

        var rng = new Random(2);
        float[] hidden = new float[KyutaiArchitecture.Dim];
        for (int i = 0; i < hidden.Length; i++) hidden[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;

        int[] first = dep.SampleFrame(textToken: 5, hidden, new Random(11));
        Assert.Equal(KyutaiDepformerArchitecture.Steps, first.Length);
        Assert.All(first, id => Assert.InRange(id, 0, KyutaiDepformerArchitecture.Card - 1));

        int[] again = dep.SampleFrame(textToken: 5, hidden, new Random(11));
        Assert.Equal(first, again);

        var state = dep.NewFrame();
        float[] logits = dep.Logits(0, 5, hidden, state);
        Assert.Equal(KyutaiDepformerArchitecture.Card, logits.Length);
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
    }
}
