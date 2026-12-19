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
    private const string DefaultModelDir = @"F:\_models\dia-1.6b-0626";
    private static string RefDir => Environment.GetEnvironmentVariable("STINGRAY_DIA_REF_DIR") ?? DefaultRefDir;
    private static string ModelDir => Environment.GetEnvironmentVariable("STINGRAY_DIA_MODEL_DIR") ?? DefaultModelDir;

    [Fact]
    public void EncoderAndDecoder_TeacherForced_MatchTransformers()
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
        var net = new DiaNetwork(loader.ReadF32, loader.Contains);
        float[][] enc = net.EncodeText(ids);
        double encDiff = MaxAbs(enc[1], encRef);
        Console.WriteLine($"DIA_REF encoder S={ids.Length} max abs diff {encDiff:E3} (ref RMS {Rms(encRef):F4})");

        var cross = net.PrecomputeCross(enc, ids.Length);
        var st = net.NewDecodeState(t, cross);
        double worst = 0;
        int argmaxMismatch = 0;
        for (int s = 0; s < t; s++)
        {
            float[] lg = net.DecodeStep(frames.AsSpan(s * C, C).ToArray(), s, st);
            for (int c = 0; c < C; c++)
            {
                var ours = lg.AsSpan(C * V + c * V, V);
                var refs = logitsRef.AsSpan((s * C + c) * V, V);
                double d = 0;
                for (int v = 0; v < V; v++) d = Math.Max(d, Math.Abs(ours[v] - refs[v]));
                worst = Math.Max(worst, d);
                if (ArgMax(ours) != ArgMax(refs)) argmaxMismatch++;
            }
            Console.WriteLine($"DIA_REF step {s}: max abs logit diff so far {worst:E3}, argmax mismatches {argmaxMismatch}");
        }
        Assert.True(encDiff < 1e-2, $"encoder max abs diff {encDiff:E3}");
        Assert.True(worst < 5e-2, $"decoder max abs logit diff {worst:E3}, argmax mismatches {argmaxMismatch}");
        Assert.Equal(0, argmaxMismatch);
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
