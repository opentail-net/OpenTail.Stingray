using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Audio.F5TTS;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Bark's second decoder, on the released checkpoint: a hop of sound for every frame, louder for speech than for nothing, and the codebooks are EnCodec's own.</summary>
public sealed class VocosCodesTests
{
    [Fact]
    public void EveryFrame_GivesAHopOfSound_AndTheCodebooksAreBarks()
    {
        string folder = Environment.GetEnvironmentVariable("STINGRAY_BARK_DIR") ?? @"F:\_models\tts\bark-small";
        string file = Path.Combine(folder, BarkPipeline.VocosFile);
        Assert.SkipUnless(File.Exists(file) && File.Exists(Path.Combine(folder, "pytorch_model.bin")), "bark-small with vocos-encodec-24khz is not on this PC");
        using var vocos = VocosWeights.ForEncodecCodes(file);
        var bark = BarkCodec.Load(TorchCheckpointReader.Read(Path.Combine(folder, "pytorch_model.bin")));
        for (int c = 0; c < BarkCodec.Codebooks; c++)
            Assert.Equal(bark.Codebooks[c], vocos.Codebooks.AsSpan(c * BarkCodec.CodebookSize * BarkCodec.LatentDim, BarkCodec.CodebookSize * BarkCodec.LatentDim).ToArray());

        var rng = new Random(6);
        int[][] codes = [.. Enumerable.Range(0, BarkCodec.Codebooks).Select(_ => Enumerable.Range(0, 25).Select(_ => rng.Next(BarkCodec.CodebookSize)).ToArray())];
        float[] sound = VocosVocoder.DecodeCodes(vocos, codes);
        Assert.Equal(25 * BarkCodec.SamplesPerFrame, sound.Length);
        Assert.All(sound, x => Assert.True(float.IsFinite(x)));
        Assert.True(sound.Max(MathF.Abs) > 0.01f);
        Assert.Empty(VocosVocoder.DecodeCodes(vocos, [.. codes.Select(_ => Array.Empty<int>())]));
    }
}
