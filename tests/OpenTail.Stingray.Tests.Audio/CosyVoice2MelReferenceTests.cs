using OpenTail.Stingray.Audio.CosyVoice;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class CosyVoice2MelReferenceTests
{
    [Fact]
    public void PromptMelMatchesMatchaFrontendAtEightKilohertz()
    {
        // Reference: librosa Slaney mel basis, reflect pad 720, periodic Hann,
        // n_fft=1920, hop=480, fmax=8000, and sqrt(power + 1e-9).
        var pcm = new float[4800];
        for (int i = 0; i < pcm.Length; i++)
            pcm[i] = (float)(0.25 * Math.Sin(2 * Math.PI * 1000 * i / 24000)
                + 0.15 * Math.Sin(2 * Math.PI * 9000 * i / 24000));
        var mel = CosyVoiceMelExtractor.ForCosyVoice2.ExtractMel(pcm);

        Assert.Equal(10 * 80, mel.Length);
        Assert.Equal(-1.83057f, mel[10], 2);
        Assert.Equal(1.08593f, mel[25], 2);
        Assert.Equal(-1.92099f, mel[34], 2);
        Assert.Equal(-3.66709f, mel[8 * 80 + 10], 2);
        Assert.Equal(0.37503f, mel[8 * 80 + 25], 2);
    }
}
