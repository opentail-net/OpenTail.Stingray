using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// Kyutai TTS stage S3 (docs/3-product-and-runtime/2026-12-18-kyutai-tts-plan.md): the maths helpers, checked by hand, and
/// the main model on the real checkpoint (shapes and finiteness only; no reference values exist on this machine).
/// </summary>
public sealed class KyutaiLmTests
{
    [Fact]
    public void LinearVec_IsRowMajorOutputByInput()
    {
        // W = [[1, 2], [3, 4]] stored row-major; x = [1, 1] -> [3, 7].
        float[] y = KyutaiMath.LinearVec([1f, 1f], [1f, 2f, 3f, 4f], 2, 2);
        Assert.Equal([3f, 7f], y);
    }

    [Fact]
    public void RmsNorm_ScalesByRootMeanSquare()
    {
        // x = [3, 4]: mean(x^2) = 12.5, so y = x / sqrt(12.5 + 1e-8) with alpha 1.
        float[] y = KyutaiMath.RmsNorm([3f, 4f], [1f, 1f]);
        float scale = 1f / MathF.Sqrt(12.5f);
        Assert.InRange(y[0], 3f * scale - 1e-5f, 3f * scale + 1e-5f);
        Assert.InRange(y[1], 4f * scale - 1e-5f, 4f * scale + 1e-5f);
    }

    [Fact]
    public void LayerNorm_CentresAndScales()
    {
        // x = [1, 2, 3, 4]: mean 2.5, variance 1.25; the first output is (1 - 2.5) / sqrt(1.25 + 1e-5).
        float[] y = KyutaiMath.LayerNorm([1f, 2f, 3f, 4f], [1f, 1f, 1f, 1f], [0f, 0f, 0f, 0f]);
        float expected = (1f - 2.5f) / MathF.Sqrt(1.25f + 1e-5f);
        Assert.InRange(y[0], expected - 1e-4f, expected + 1e-4f);
        Assert.InRange(y.Sum(), -1e-4f, 1e-4f);
    }

    [Fact]
    public void RopeInterleaved_AtPositionZeroIsIdentity_AndPreservesPairNorms()
    {
        var rng = new Random(4);
        float[] a = new float[KyutaiArchitecture.Heads * KyutaiArchitecture.HeadDim];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        float[] at0 = (float[])a.Clone();
        KyutaiMath.RopeInterleaved(at0, 0, KyutaiArchitecture.Heads, KyutaiArchitecture.HeadDim, 0);
        Assert.Equal(a, at0);

        float[] at7 = (float[])a.Clone();
        KyutaiMath.RopeInterleaved(at7, 0, KyutaiArchitecture.Heads, KyutaiArchitecture.HeadDim, 7);
        for (int p = 0; p < a.Length; p += 2)
        {
            float before = a[p] * a[p] + a[p + 1] * a[p + 1];
            float after = at7[p] * at7[p] + at7[p + 1] * at7[p + 1];
            Assert.InRange(after, before - 1e-4f, before + 1e-4f);
        }
    }

    [Fact]
    public void SinEmbedding_PositionZeroIsCosOnesThenSinZeros()
    {
        // Moshi's layout is [cos(phase) for i, sin(phase) for i]; at position 0 the phase is 0.
        float[] e = KyutaiMath.SinEmbedding(3, 8);
        Assert.Equal(3 * 8, e.Length);
        for (int i = 0; i < 4; i++) Assert.Equal(1f, e[i], 6);
        for (int i = 4; i < 8; i++) Assert.Equal(0f, e[i], 6);
    }

    private static string? CheckpointPath()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_TEST_KYUTAI_LM")
            ?? @"F:\_models\kyutai-tts-1.6b-en_fr\dsm_tts_1e68beda@240.safetensors";
        return File.Exists(path) ? path : null;
    }

    [Fact]
    public void Model_RealCheckpoint_StepsGiveFiniteHiddenAndTextLogits()
    {
        string? path = CheckpointPath();
        Assert.SkipUnless(path is not null, "Kyutai LM checkpoint not found (set STINGRAY_TEST_KYUTAI_LM).");

        using var loader = SafetensorsLoader.Open(path!);
        var lm = KyutaiLm.Load(loader.ReadF32, loader.Contains);

        int frames = 20;
        var rng = new Random(9);
        float[] speaker = new float[frames * KyutaiArchitecture.SpeakerDim];
        for (int i = 0; i < speaker.Length; i++) speaker[i] = (float)(rng.NextDouble() * 2 - 1);
        var cross = lm.PrepareCrossSource(speaker, frames);
        float[] cond = lm.ConditionSum(cfgIndex: 2);
        var state = lm.NewState(capacity: 8);

        int[] audio = new int[KyutaiArchitecture.AudioCodebooks];
        Array.Fill(audio, KyutaiArchitecture.ZeroToken);
        for (int step = 0; step < 4; step++)
        {
            var (hidden, logits) = lm.Step(textToken: 5 + step, audio, cond, cross, state);
            Assert.Equal(KyutaiArchitecture.Dim, hidden.Length);
            Assert.Equal(KyutaiArchitecture.TextCard, logits.Length);
            Assert.All(hidden, h => Assert.True(float.IsFinite(h)));
            Assert.All(logits, v => Assert.True(float.IsFinite(v)));
            // Feed the argmax back as the next step's audio code 0, to exercise the audio path.
            int best = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
            audio[0] = best % KyutaiArchitecture.AudioCard;
        }
        Assert.Equal(4, state.Position);
    }
}
