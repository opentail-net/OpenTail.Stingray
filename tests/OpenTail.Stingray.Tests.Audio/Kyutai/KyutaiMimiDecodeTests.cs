using OpenTail.Stingray.Audio.PersonaPlex;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// Kyutai TTS stage S1 (docs/3-product-and-runtime/2026-12-18-kyutai-tts-plan.md): the standalone Mimi checkpoint that
/// Kyutai ships (32 codebooks, no tensor prefix) decodes through the Mimi decoder. Skips visibly unless the file is
/// present (or <c>STINGRAY_TEST_KYUTAI_MIMI</c> points at it).
/// </summary>
public sealed class KyutaiMimiDecodeTests
{
    private const int SamplesPerFrame = 1920; // 24 kHz audio at 12.5 frames per second

    private static string MimiPath()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_TEST_KYUTAI_MIMI")
            ?? @"F:\_models\kyutai-tts-1.6b-en_fr\tokenizer-e351c8d8-checkpoint125.safetensors";
        Assert.SkipUnless(File.Exists(path), "Kyutai Mimi checkpoint not found (set STINGRAY_TEST_KYUTAI_MIMI).");
        return path;
    }

    private static int[][] RandomCodes(int frames, int codebooks, int seed)
    {
        var rng = new Random(seed);
        var codes = new int[frames][];
        for (int t = 0; t < frames; t++)
        {
            codes[t] = new int[codebooks];
            for (int c = 0; c < codebooks; c++)
                codes[t][c] = rng.Next(MimiCodecDecoderWeights.CodebookSize);
        }
        return codes;
    }

    [Fact]
    public void Decode_ThirtyTwoCodebooks_GivesOneFrameOfAudioPerFrame()
    {
        using var loader = SafetensorsLoader.Open(MimiPath());
        var weights = MimiCodecDecoderWeights.Load(loader.ReadF32, prefix: "", activeCodebooks: 32);
        Assert.Equal(31, weights.AcousticCodebooks.Length);

        const int frames = 12;
        float[] wav = MimiCodecDecoder.Decode(weights, RandomCodes(frames, 32, seed: 3));

        Assert.Equal(frames * SamplesPerFrame, wav.Length);
        Assert.All(wav, s => Assert.True(float.IsFinite(s)));
        float rms = MathF.Sqrt(wav.Sum(s => s * s) / wav.Length);
        Assert.True(rms > 1e-4f, $"silent decode (rms {rms})");
    }

    [Fact]
    public void Decode_EightCodebooks_StillWorksOnTheSameFile()
    {
        // The first 8 of the 32 quantizer levels decode through the same path (the PersonaPlex operating point).
        using var loader = SafetensorsLoader.Open(MimiPath());
        var weights = MimiCodecDecoderWeights.Load(loader.ReadF32, prefix: "", activeCodebooks: 8);
        Assert.Equal(7, weights.AcousticCodebooks.Length);

        float[] wav = MimiCodecDecoder.Decode(weights, RandomCodes(6, 8, seed: 5));
        Assert.Equal(6 * SamplesPerFrame, wav.Length);
        Assert.All(wav, s => Assert.True(float.IsFinite(s)));
    }

    /// <summary>
    /// The 32-codebook decode against the reference: transformers 5.7 <c>MimiModel</c> loaded with the same checkpoint, on 24
    /// frames of fixed codes. The golden (raw little-endian float32) is made by <c>mimi_ref.py</c>, kept outside the repo.
    /// </summary>
    [Fact]
    public void Decode_ThirtyTwoCodebooks_MatchesTransformers()
    {
        string golden = Environment.GetEnvironmentVariable("STINGRAY_TEST_KYUTAI_MIMI_GOLDEN")
            ?? @"C:\Git-Public\example\kyutai-ref\mimi_ref_24f.f32";
        Assert.SkipUnless(File.Exists(golden), "Kyutai Mimi golden not found (set STINGRAY_TEST_KYUTAI_MIMI_GOLDEN).");
        byte[] bytes = File.ReadAllBytes(golden);
        var expected = new float[bytes.Length / 4];
        for (int i = 0; i < expected.Length; i++)
            expected[i] = System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * 4));

        using var loader = SafetensorsLoader.Open(MimiPath());
        var weights = MimiCodecDecoderWeights.Load(loader.ReadF32, prefix: "", activeCodebooks: 32);
        var codes = new int[24][];
        for (int t = 0; t < codes.Length; t++)
        {
            codes[t] = new int[32];
            for (int c = 0; c < 32; c++) codes[t][c] = (t * 397 + c * 131 + t * c * 17 + 5) % 2048;
        }
        float[] wav = MimiCodecDecoder.Decode(weights, codes);

        Assert.Equal(expected.Length, wav.Length);
        double err = 0, power = 0;
        for (int i = 0; i < wav.Length; i++)
        {
            err += Math.Pow(wav[i] - expected[i], 2);
            power += Math.Pow(expected[i], 2);
        }
        double relative = Math.Sqrt(err / power);
        TestContext.Current.TestOutputHelper?.WriteLine($"relative RMS error {relative:E3}");
        Assert.True(relative < 1e-3, $"relative RMS error {relative:E3} against transformers");
    }

    /// <summary>
    /// The encoder (8 codebooks, as PersonaPlex uses it) against transformers <c>MimiModel</c> on the same checkpoint and a
    /// fixed synthetic waveform of 24 frames. Goldens are made by <c>mimi_enc_ref.py</c>, kept outside the repo.
    /// </summary>
    [Fact]
    public void Encode_EightCodebooks_MatchesTransformers()
    {
        string stem = Environment.GetEnvironmentVariable("STINGRAY_TEST_KYUTAI_MIMI_ENC_GOLDEN")
            ?? @"C:\Git-Public\example\kyutai-ref\mimi_enc_24f";
        Assert.SkipUnless(File.Exists(stem + ".codes.i32") && File.Exists(stem + ".wav.f32"),
            "Kyutai Mimi encoder golden not found (set STINGRAY_TEST_KYUTAI_MIMI_ENC_GOLDEN).");
        byte[] wavBytes = File.ReadAllBytes(stem + ".wav.f32"), codeBytes = File.ReadAllBytes(stem + ".codes.i32");
        float[] wav = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(wavBytes).ToArray();
        int[] expected = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(codeBytes).ToArray();

        using var loader = SafetensorsLoader.Open(MimiPath());
        static string Bare(string name) => name["mimi/".Length..];   // the encoder loader asks for PersonaPlex's packed names
        var decoder = MimiCodecDecoderWeights.Load(loader.ReadF32, prefix: "", activeCodebooks: 8);
        var encoder = MimiCodecEncoderWeights.Load(n => loader.ReadF32(Bare(n)), n => loader.Contains(Bare(n)), decoder);
        int[][] codes = MimiCodecEncoder.Encode(encoder, wav);

        Assert.Equal(expected.Length / 8, codes.Length);
        int[] same = new int[8];
        for (int t = 0; t < codes.Length; t++)
            for (int c = 0; c < 8; c++)
                if (codes[t][c] == expected[t * 8 + c]) same[c]++;
        string report = $"frames equal per codebook (of {codes.Length}): {string.Join(", ", same)}";
        TestContext.Current.TestOutputHelper?.WriteLine(report);
        Assert.True(same.All(s => s == codes.Length), report);
    }
}
