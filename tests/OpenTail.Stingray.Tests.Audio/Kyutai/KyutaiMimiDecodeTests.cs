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
}
