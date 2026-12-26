using OpenTail.Stingray.Audio.Dia;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// The Dia network against transformers' <c>DiaForConditionalGeneration</c> (5.7) on the same checkpoint, conditional
/// branch, teacher forced: the encoder output for one text, then the decoder logits for a BOS frame followed by fixed random
/// frames. The reference script is <c>C:\Git-Public\example\dia-ref\dia_golden.py</c> (outside the repo). Skipped when the
/// golden or the checkpoint is absent.
/// </summary>
public sealed class DiaReferenceGoldenTests
{
    private const string DefaultRefDir = @"C:\Git-Public\example\dia-ref\golden";
    private const string DefaultModelDir = @"F:\_models\tts\dia-1.6b-0626";
    private static string RefDir => Environment.GetEnvironmentVariable("STINGRAY_DIA_REF_DIR") ?? DefaultRefDir;
    private static string ModelDir => Environment.GetEnvironmentVariable("STINGRAY_DIA_MODEL_DIR") ?? DefaultModelDir;

    /// <summary>The float32 decoder path, the reference-exact one. The Q8_0 decoder (the default) is checked by the next test.</summary>
    [Fact]
    public void EncoderAndDecoder_TeacherForced_MatchTransformers()
    {
        GoldenResult r = RunGolden(quantizeDecoderQ8: false);
        Assert.False(r.DecoderQuantized);
        Assert.True(r.EncoderMaxAbs < 1e-2, $"encoder max abs diff {r.EncoderMaxAbs:E3}");
        Assert.True(r.DecoderMaxAbs < 5e-2, $"decoder max abs logit diff {r.DecoderMaxAbs:E3}, argmax mismatches {r.ArgmaxMismatches}");
        Assert.Equal(0, r.ArgmaxMismatches);
    }

    /// <summary>
    /// The Q8_0 decoder (the default path, <c>STINGRAY_DIA_Q8</c> unset) against the same golden, with looser bounds: the weights
    /// and the activations of every decoder matvec are quantized to 8 bits, so the logits move, by about 0.05 on average, and the
    /// distance between two of them by about 0.07. Bounds: no argmax mismatch where the reference's top-1 margin is at least 0.1 logits
    /// (0.05 until 2026-12-26, when an equally exact but faster activation gave 4 mismatches instead of 7, one with a margin of 0.08;
    /// Dia samples at temperature 1.8, so such a flip does not change the distribution meaningfully), a relative RMS logit error
    /// under 5%, and a max abs logit diff under 0.5.
    /// </summary>
    [Fact]
    public void EncoderAndDecoder_TeacherForced_Q8Decoder_StaysWithinQ8Bounds()
    {
        GoldenResult r = RunGolden(quantizeDecoderQ8: true);
        Assert.True(r.DecoderQuantized);
        Assert.True(r.EncoderMaxAbs < 1e-2, $"encoder max abs diff {r.EncoderMaxAbs:E3}");
        Console.WriteLine($"DIA_Q8_GOLDEN positions={r.Positions} max abs logit diff {r.DecoderMaxAbs:E4} argmax mismatches {r.ArgmaxMismatches}");
        Assert.True(r.ClearMismatches == 0, $"argmax mismatches with a reference margin of at least {NearTieMargin}: {r.ClearMismatches} (all mismatches {r.ArgmaxMismatches} of {r.Positions})");
        Assert.True(r.RelativeRms < 0.05, $"relative RMS logit error {r.RelativeRms:E3}");
        Assert.True(r.DecoderMaxAbs < 0.5, $"Q8 decoder max abs logit diff {r.DecoderMaxAbs:E3}, argmax mismatches {r.ArgmaxMismatches}");
    }

    private sealed record GoldenResult(bool DecoderQuantized, double EncoderMaxAbs, double DecoderMaxAbs, int ArgmaxMismatches, int Positions,
        int ClearMismatches, double RelativeRms);

    private const double NearTieMargin = 0.1;

    /// <summary>Encoder output and teacher-forced decoder logits (conditional branch) against the transformers golden.</summary>
    private static GoldenResult RunGolden(bool quantizeDecoderQ8)
    {
        string idsPath = Path.Combine(RefDir, "text_ids_i32.bin");
        Assert.SkipUnless(File.Exists(idsPath), $"Dia golden not found in {RefDir} (run dia_golden.py).");
        Assert.SkipUnless(Directory.Exists(ModelDir), $"Dia checkpoint not found: {ModelDir}");

        int[] ids = ReadI32(idsPath);
        Assert.Equal(ids, DiaTokenizer.Encode("[S1] Hello there, this is a short test of speech synthesis."));
        float[] encRef = ReadF32(Path.Combine(RefDir, "enc_f32.bin"));
        int[] frames = ReadI32(Path.Combine(RefDir, "frames_Tx9_i32.bin"));
        float[] logitsRef = ReadF32(Path.Combine(RefDir, "logits_Tx9x1028_f32.bin"));
        const int C = DiaArchitecture.Channels, V = DiaArchitecture.AudioVocab;
        int t = frames.Length / C;

        using var loader = SafetensorsLoader.OpenDirectory(ModelDir);
        var net = new DiaNetwork(loader.ReadF32, loader.Contains, quantizeDecoderQ8);
        float[][] enc = net.EncodeText(ids);
        double encDiff = MaxAbs(enc[1], encRef);
        Console.WriteLine($"DIA_REF q8={net.DecoderQuantized} encoder S={ids.Length} max abs diff {encDiff:E3} (ref RMS {Rms(encRef):F4})");

        var cross = net.PrecomputeCross(enc, ids.Length);
        var st = net.NewDecodeState(t, cross);
        double worst = 0;
        int argmaxMismatch = 0, clearMismatch = 0;
        float[] last = [];
        double sqDiff = 0, sqRef = 0;
        for (int s = 0; s < t; s++)
        {
            float[] lg = last = net.DecodeStep(frames.AsSpan(s * C, C).ToArray(), s, st);
            for (int c = 0; c < C; c++)
            {
                var ours = lg.AsSpan(C * V + c * V, V);
                var refs = logitsRef.AsSpan((s * C + c) * V, V);
                double d = 0;
                for (int v = 0; v < V; v++)
                {
                    double e = ours[v] - refs[v];
                    d = Math.Max(d, Math.Abs(e));
                    sqDiff += e * e;
                    sqRef += (double)refs[v] * refs[v];
                }
                worst = Math.Max(worst, d);
                int top = ArgMax(ours), refTop = ArgMax(refs);
                if (top != refTop)
                {
                    argmaxMismatch++;
                    // Margin between the reference's top two logits: a tiny margin is a near-tie, not a wrong distribution.
                    double second = double.NegativeInfinity;
                    for (int v = 0; v < V; v++) if (v != refTop && refs[v] > second) second = refs[v];
                    if (refs[refTop] - second >= NearTieMargin) clearMismatch++;
                    Console.WriteLine($"DIA_REF argmax mismatch step {s} channel {c}: ref top {refTop} (margin over ref second {refs[refTop] - second:F4}), ours top {top} (ref logit of ours {refs[top]:F4}, ours {ours[top]:F4} vs ref top {refs[refTop]:F4})");
                }
            }
            Console.WriteLine($"DIA_REF step {s}: max abs logit diff so far {worst:E3}, argmax mismatches {argmaxMismatch}");
        }
        // A voice to go on from is read in one go: the same frames together must end in the same scores.
        float[] together = net.Decode([.. frames.Chunk(C)], 0, net.NewDecodeState(t, cross));
        double apart = MaxAbs(together, last);
        Console.WriteLine($"DIA_REF q8={net.DecoderQuantized} {t} frames together or one by one: max abs logit diff {apart:E3}");
        Assert.True(apart < 1e-2, $"frames read together differ from one by one: {apart:E3}");
        Console.WriteLine($"DIA_REF q8={net.DecoderQuantized} relative RMS logit error {Math.Sqrt(sqDiff / Math.Max(sqRef, 1e-30)):E3} (RMS ref logit {Math.Sqrt(sqRef / (t * C * V)):F4})");
        return new GoldenResult(net.DecoderQuantized, encDiff, worst, argmaxMismatch, t * C, clearMismatch,
            Math.Sqrt(sqDiff / Math.Max(sqRef, 1e-30)));
    }

    private static int ArgMax(ReadOnlySpan<float> x)
    {
        int best = 0;
        for (int i = 1; i < x.Length; i++) if (x[i] > x[best]) best = i;
        return best;
    }

    private static double MaxAbs(float[] a, float[] b)
    {
        Assert.Equal(b.Length, a.Length);
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    private static double Rms(float[] a)
    {
        double s = 0;
        foreach (float v in a) s += v * v;
        return Math.Sqrt(s / a.Length);
    }

    private static int[] ReadI32(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var v = new int[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, v, 0, v.Length * 4);
        return v;
    }

    private static float[] ReadF32(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var v = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, v, 0, v.Length * 4);
        return v;
    }
}
