namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// <see cref="DacDecoder"/> against an independent reference: transformers' <c>DacModel</c> (transformers 5.7) with the
/// descript 44 kHz codec weights from <c>parler-tts-mini-v1.safetensors</c> (weight norm fused, keys mapped to the
/// transformers layout), decoding 40 frames of fixed random codes. The script is
/// <c>C:\Git-Public\example\dac-ref\dac_golden.py</c> (outside the repo). Parler and Dia both decode through this class,
/// so this check separates a codec bug from a network bug in either. Skipped when the golden or the checkpoint is absent.
/// </summary>
public sealed class DacReferenceGoldenTests
{
    private const string DefaultRefDir = @"C:\Git-Public\example\dac-ref\golden";
    private static string RefDir => Environment.GetEnvironmentVariable("STINGRAY_DAC_REF_DIR") ?? DefaultRefDir;

    [Fact]
    public void Decode_MatchesTransformersDacModel()
    {
        string codesPath = Path.Combine(RefDir, "dac_codes_9xT_i32.bin");
        string audioPath = Path.Combine(RefDir, "dac_audio_f32.bin");
        Assert.SkipUnless(File.Exists(codesPath) && File.Exists(audioPath), $"DAC golden not found in {RefDir} (run dac_golden.py).");
        string? modelPath = AudioTestPaths.FindRepoOrModel("models/parler-tts-mini-v1.safetensors")
            ?? (File.Exists(@"F:\_models\tts\parler-tts-mini-v1.safetensors") ? @"F:\_models\tts\parler-tts-mini-v1.safetensors" : null);
        Assert.SkipUnless(modelPath != null, "parler-tts-mini-v1.safetensors not found");

        int[] flat = ReadI32(codesPath);
        Assert.Equal(0, flat.Length % 9);
        int t = flat.Length / 9;
        var codes = new int[9][];
        for (int c = 0; c < 9; c++) codes[c] = flat.AsSpan(c * t, t).ToArray();
        float[] golden = ReadF32(audioPath);

        using var loader = SafetensorsLoader.Open(modelPath!);
        float[] pcm = DacDecoder.Decode(new DacWeights(loader), codes);

        Assert.Equal(golden.Length, pcm.Length);
        double maxAbs = 0, dot = 0, na = 0, nb = 0;
        for (int i = 0; i < golden.Length; i++)
        {
            maxAbs = Math.Max(maxAbs, Math.Abs(pcm[i] - golden[i]));
            dot += pcm[i] * golden[i]; na += pcm[i] * pcm[i]; nb += golden[i] * golden[i];
        }
        double cosine = dot / Math.Sqrt(na * nb);
        Console.WriteLine($"DAC_REF samples={golden.Length} maxAbs={maxAbs:E3} cosine={cosine:F7}");
        Assert.True(cosine > 0.9999, $"cosine {cosine:F7} against transformers' DacModel (max abs diff {maxAbs:E3})");
        Assert.True(maxAbs < 1e-3, $"max abs diff {maxAbs:E3} against transformers' DacModel");
    }

    private static int[] ReadI32(string path)
    {
        byte[] b = File.ReadAllBytes(path);
        var v = new int[b.Length / 4];
        Buffer.BlockCopy(b, 0, v, 0, v.Length * 4);
        return v;
    }

    private static float[] ReadF32(string path)
    {
        byte[] b = File.ReadAllBytes(path);
        var v = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, v, 0, v.Length * 4);
        return v;
    }
}
