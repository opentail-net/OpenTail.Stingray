using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark stage B5 (docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md): the codec decoder on the real checkpoint. The output
/// length is exactly 320 samples per frame; the samples are finite and not silent. Skips visibly when the checkpoint is absent.
/// </summary>
public sealed class BarkCodecTests
{
    [Fact]
    public void Decode_RealCodec_GivesOneHopPerFrame()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\tts\bark-small\pytorch_model.bin";
        Assert.SkipUnless(File.Exists(path), "Bark checkpoint not found (set STINGRAY_BARK_BIN).");

        var tensors = TorchCheckpointReader.Read(path);
        var weights = BarkCodec.Load(tensors);

        const int frames = 25;   // one third of a second
        var rng = new Random(6);
        int[][] codes = new int[BarkCodec.Codebooks][];
        for (int q = 0; q < codes.Length; q++)
        {
            codes[q] = new int[frames];
            for (int f = 0; f < frames; f++) codes[q][f] = rng.Next(BarkCodec.CodebookSize);
        }

        float[] pcm = BarkCodec.Decode(weights, codes);
        Assert.Equal(frames * BarkCodec.SamplesPerFrame, pcm.Length);
        Assert.All(pcm, s => Assert.True(float.IsFinite(s)));
        float peak = pcm.Max(s => MathF.Abs(s));
        Assert.True(peak > 1e-4f, $"silent decode (peak {peak})");
    }

    [Fact]
    public void Decode_RejectsWrongCodebookCountAndOutOfRangeCodes()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\tts\bark-small\pytorch_model.bin";
        Assert.SkipUnless(File.Exists(path), "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
        var weights = BarkCodec.Load(TorchCheckpointReader.Read(path));
        Assert.Throws<ArgumentException>(() => BarkCodec.Decode(weights, new int[3][]));
        var bad = new int[BarkCodec.Codebooks][];
        for (int q = 0; q < bad.Length; q++) bad[q] = [1];
        bad[2][0] = 1024;
        Assert.Throws<ArgumentOutOfRangeException>(() => BarkCodec.Decode(weights, bad));
    }
}
