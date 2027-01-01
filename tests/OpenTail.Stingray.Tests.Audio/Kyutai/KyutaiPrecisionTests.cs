using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>The stored precisions of the Kyutai LM and depformer weights against float32.</summary>
public sealed class KyutaiPrecisionTests
{
    /// <summary>The largest reference margin (top-1 minus top-2 logit) at which an argmax flip still counts as a near tie.</summary>
    private const float NearTie = 0.05f;

    [Theory]
    [InlineData(1024, 1024)]   // above the parallel threshold
    [InlineData(96, 64)]
    public void DenseMatrix_Float32_IsTheRowDotProduct_AndTheOthersAreClose(int outDim, int inDim)
    {
        var rng = new Random(7);
        float[] w = new float[outDim * inDim], x = new float[inDim];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() - 0.5);
        float[] expected = KyutaiMath.LinearVec(x, w, inDim, outDim);

        Assert.Equal(expected, DenseMatrix.Create(w, outDim, inDim, DensePrecision.Float32).Apply(x));
        var q8 = DenseMatrix.Create(w, outDim, inDim, DensePrecision.Q8);
        Assert.Equal(DensePrecision.Q8, q8.Precision);
        Assert.True(RelativeError(q8.Apply(x), expected) < 0.02);

        // bfloat16 only when nothing is lost: random float32 values stay float32, rounded ones are stored in half the size.
        Assert.Equal(DensePrecision.Float32, DenseMatrix.Create(w, outDim, inDim, DensePrecision.NativeBf16).Precision);
        for (int i = 0; i < w.Length; i++) w[i] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(w[i]) & 0xFFFF0000);
        var native = DenseMatrix.Create(w, outDim, inDim, DensePrecision.NativeBf16);
        Assert.Equal(DensePrecision.NativeBf16, native.Precision);
        Assert.True(RelativeError(native.Apply(x), KyutaiMath.LinearVec(x, w, inDim, outDim)) < 1e-5);
    }

    private static double RelativeError(float[] y, float[] expected)
    {
        double err = 0, power = 0;
        for (int i = 0; i < y.Length; i++) { err += Math.Pow(y[i] - expected[i], 2); power += Math.Pow(expected[i], 2); }
        return Math.Sqrt(err / power);
    }

    /// <summary>
    /// One float32 generation is recorded, then other precisions read the same inputs (teacher forced): the text logits of
    /// every step and the 32 depformer logits of every audio frame. No argmax may flip where float32's margin is
    /// <see cref="NearTie"/> or more, neither with the checkpoint's own bfloat16 nor with the LM in Q8. The depformer in Q8 is measured
    /// and printed on request; it misses that bound, so it is opt-in.
    /// </summary>
    [Fact]
    public void TeacherForced_Bf16AndTheLmInQ8_FlipNoArgmaxOutsideNearTies()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_KYUTAI_E2E") == "1",
            "set STINGRAY_RUN_KYUTAI_E2E=1 to run the Kyutai precision comparison (slow on the CPU).");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_DIR") ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr";
        string voice = Path.Combine(dir, "voices", "ex01-ex02_default_001_channel1_168s.wav.1e68beda@240.safetensors");
        Assert.SkipUnless(File.Exists(voice), "Kyutai voice file not found.");

        var tokenizer = SentencePieceUnigram.Load(File.ReadAllBytes(Path.Combine(dir, "tokenizer_spm_8k_en_fr_audio.model")));
        var entries = KyutaiScript.ToEntries(tokenizer, "Hello there, this is a short test of speech synthesis.");
        float[] speaker = KyutaiTtsPipeline.LoadVoiceFrames(voice, out int frames);
        using var loader = SafetensorsLoader.Open(Path.Combine(dir, "dsm_tts_1e68beda@240.safetensors"));

        var steps = new List<(int[] Inputs, int Text, int[] Audio)>();
        List<float[]> textRef, audioRef;
        {
            var lm = KyutaiLm.Load(loader.ReadF32, loader.Contains, DensePrecision.Float32);
            var dep = KyutaiDepformer.Load(loader.ReadF32, loader.Contains, DensePrecision.Float32);
            var gen = new KyutaiTtsGenerator(lm, dep) { StepObserver = (i, t, a) => steps.Add((i, t, a)) };
            gen.Generate(entries, lm.ConditionSum(2), lm.PrepareCrossSource(speaker, frames), new Random(1));
            (textRef, audioRef) = Replay(lm, dep, steps, speaker, frames);
        }
        GC.Collect();
        Assert.True(audioRef.Count > 1000, "the replay covered too little audio");

        (Result Text, Result Audio) Against(DensePrecision lmPrecision, DensePrecision depformerPrecision)
        {
            var lm = KyutaiLm.Load(loader.ReadF32, loader.Contains, lmPrecision);
            var dep = KyutaiDepformer.Load(loader.ReadF32, loader.Contains, depformerPrecision);
            var (text, audio) = Replay(lm, dep, steps, speaker, frames);
            var result = (Compare(textRef, text), Compare(audioRef, audio));
            Console.WriteLine($"[KYUTAI-PRECISION] lm={lmPrecision} depformer={depformerPrecision} text: {result.Item1}; audio: {result.Item2}");
            return result;
        }

        var native = Against(DensePrecision.NativeBf16, DensePrecision.NativeBf16);
        var mixed = Against(DensePrecision.Q8, DensePrecision.NativeBf16);
        if (Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_MEASURE_Q8") == "1") Against(DensePrecision.NativeBf16, DensePrecision.Q8);
        Assert.True(native.Text.WorstFlipMargin < NearTie && native.Audio.WorstFlipMargin < NearTie, native.ToString());
        Assert.True(mixed.Text.WorstFlipMargin < NearTie && mixed.Audio.WorstFlipMargin < NearTie, mixed.ToString());
    }

    private static (List<float[]> Text, List<float[]> Audio) Replay(KyutaiLm lm, KyutaiDepformer dep,
        List<(int[] Inputs, int Text, int[] Audio)> steps, float[] speaker, int frames)
    {
        var text = new List<float[]>();
        var audio = new List<float[]>();
        var cross = lm.PrepareCrossSource(speaker, frames);
        float[] cond = lm.ConditionSum(2);
        var state = lm.NewState(steps.Count);
        foreach (var (inputs, processed, sampled) in steps)
        {
            var (hidden, logits) = lm.Step(inputs[0], inputs.AsSpan(1), cond, cross, state);
            text.Add(logits);
            if (sampled.Any(a => a < 0)) continue;   // the first steps have no (or only delayed) audio
            var frame = dep.NewFrame();
            for (int cb = 0; cb < sampled.Length; cb++)
                audio.Add(dep.Logits(cb, cb == 0 ? processed : sampled[cb - 1], hidden, frame));
        }
        return (text, audio);
    }

    /// <param name="AnotherChoice">How likely the other network is to draw something else at the same step, at the engine's temperature of 0.6 (total variation, the mean over the rows).</param>
    private sealed record Result(int Rows, int Flips, float WorstFlipMargin, float MaxAbsDiff, double AnotherChoice);

    private static Result Compare(List<float[]> reference, List<float[]> other)
    {
        int flips = 0;
        float worst = 0f, maxDiff = 0f;
        double another = 0;
        for (int r = 0; r < reference.Count; r++)
        {
            float[] a = reference[r], b = other[r];
            int best = 0, bestB = 0;
            for (int i = 1; i < a.Length; i++) { if (a[i] > a[best]) best = i; if (b[i] > b[bestB]) bestB = i; }
            float second = float.NegativeInfinity;
            for (int i = 0; i < a.Length; i++)
            {
                if (i != best) second = Math.Max(second, a[i]);
                maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b[i]));
            }
            double[] p = Chances(a), q = Chances(b);
            for (int i = 0; i < p.Length; i++) another += Math.Abs(p[i] - q[i]) / 2;
            if (best == bestB) continue;
            flips++;
            worst = Math.Max(worst, a[best] - second);
        }
        return new Result(reference.Count, flips, worst, maxDiff, another / reference.Count);
    }

    private static double[] Chances(float[] logits)
    {
        float max = logits.Max();
        double[] e = [.. logits.Select(v => Math.Exp((v - max) / 0.6))];
        double sum = e.Sum();
        return [.. e.Select(v => v / sum)];
    }
}
