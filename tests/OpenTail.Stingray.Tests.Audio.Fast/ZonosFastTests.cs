using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Zonos;
using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>ZONOS3's prompt, draw and choice of experts without the checkpoint.</summary>
public sealed class ZonosFastTests
{
    private const int Width = Codebooks + 1;
    private static readonly int[] Silence = [.. Enumerable.Range(100, Codebooks)];

    private static int[] Column(int[] ids, int column) => [.. Enumerable.Range(0, ids.Length / Width).Select(r => ids[r * Width + column])];

    [Fact]
    public void APrompt_IsTheSpeakerTheConditionsTheTextAndThreeStaggeredFramesOfSilence()
    {
        var (ids, voiceRows) = ZonosPrompt.Layout([5, 6], speaker: true, [], Silence);
        Assert.Equal(1, voiceRows);
        Assert.Equal([TextPad, TextPad, TextPad, TextPad, 2, 9, 10, 3, TextPad, TextPad, TextPad], Column(ids, Codebooks));
        Assert.Equal([.. Enumerable.Repeat(AudioPad, 8), 100, 100, 100], Column(ids, 0));
        Assert.Equal([.. Enumerable.Repeat(AudioPad, 8), AudioPad, AudioPad, 102], Column(ids, 2));
        Assert.All(Column(ids, 3), code => Assert.Equal(AudioPad, code));
        Assert.Equal(0, ZonosPrompt.Layout([5, 6], speaker: false, [], Silence).VoiceRows);
    }

    [Fact]
    public void APromptWithAClip_HoldsItsCodesWithEachCodebookARowLater()
    {
        int[] clip = [.. Enumerable.Range(0, 2 * Codebooks)]; // frame 0 holds 0 to 9, frame 1 holds 10 to 19
        var (ids, voiceRows) = ZonosPrompt.Layout([5], speaker: true, clip, Silence);
        Assert.Equal(2 + Codebooks - 1, voiceRows); // instead of the speaker's row
        Assert.Equal([0, 10, AudioPad], Column(ids, 0)[..3]);
        Assert.Equal([AudioPad, AudioPad, AudioPad, 3, 13, AudioPad], Column(ids, 3)[..6]);
        Assert.Equal([9, 19], Column(ids, 9)[9..11]);
    }

    private static float[] Scores(params (int Book, int Code, float Score)[] high)
    {
        float[] scores = new float[Codebooks * AudioVocab];
        foreach (var (book, code, score) in high) scores[book * AudioVocab + code] = score;
        return scores;
    }

    [Fact]
    public void Codebooks_BeginOneByOne_AndOnlyTheFirstMayEndAtOnce()
    {
        var sampler = new ZonosSampler(new Random(1), temperature: 0f);
        float[] scores = Scores([.. Enumerable.Range(0, Codebooks).SelectMany(b => new[] { (b, AudioPad, 9f), (b, EndId, 8f), (b, 40 + b, 7f) })]);
        Assert.Equal([EndId, 41, 42, .. Enumerable.Repeat(AudioPad, Codebooks - 3)], sampler.Next(scores, started: 3));
        Assert.Equal([EndId, EndId, 42, 43], sampler.Next(scores, started: 4)[..4]);
    }

    /// <summary>In the first six codebooks a code of the last 96 frames counts less, however often it was there; after that it is free again.</summary>
    [Fact]
    public void WhatWasSaidLately_LosesGround()
    {
        var sampler = new ZonosSampler(new Random(1), temperature: 0f);
        float[] both = Scores([.. Enumerable.Range(0, Codebooks).SelectMany(b => new[] { (b, 7, 2f), (b, 8, 1f) })]);
        Assert.All(sampler.Next(both, Codebooks), code => Assert.Equal(7, code));
        Assert.Equal([8, 8, 8, 8, 8, 8, 7, 7, 7, 7], sampler.Next(both, Codebooks));
        Assert.All(sampler.Next(both, Codebooks), code => Assert.Equal(7, code)); // both count less now

        float[] other = Scores([.. Enumerable.Range(0, Codebooks).Select(b => (b, 9, 100f))]);
        for (int i = 0; i < 96; i++) sampler.Next(other, Codebooks);
        Assert.All(sampler.Next(both, Codebooks), code => Assert.Equal(7, code));
    }

    /// <summary>Of four codes with chances 0.4, 0.3, 0.2 and 0.1 the first two hold more than 69%, so the others never come.</summary>
    [Fact]
    public void ADraw_KeepsTheLikeliestUntilTheirChanceIsIn()
    {
        const float temperature = 0.75f;
        float[] scores = new float[Codebooks * AudioVocab];
        Array.Fill(scores, -1000f);
        double[] chances = [0.4, 0.3, 0.2, 0.1];
        for (int b = 0; b < Codebooks; b++)
            for (int i = 0; i < chances.Length; i++) scores[b * AudioVocab + 10 + i] = temperature * (float)Math.Log(chances[i]);
        int[] counts = new int[AudioVocab];
        var rng = new Random(1);
        for (int i = 0; i < 400; i++)
            foreach (int code in new ZonosSampler(rng, temperature).Next(scores, Codebooks)) counts[code]++;
        Assert.Equal(4000, counts[10] + counts[11]);
        Assert.InRange(counts[10] / 4000.0, 0.54, 0.60); // 0.4 of 0.7
    }

    /// <summary>The bias decides who works, but not how much each counts.</summary>
    [Fact]
    public void Experts_AreRankedWithTheirBias_AndSharedWithoutIt()
    {
        int[] experts = new int[2];
        float[] shares = new float[2];
        ZonosExperts.Choose([3f, 2f, 1f, 0f], [2.5f, 0f, 0f, -1.5f], experts, shares);
        Assert.Equal([1, 3], experts);
        Assert.Equal(Math.Exp(2) / (Math.Exp(2) + 1), shares[0], 1e-6);
        Assert.Equal(1, shares[0] + shares[1], 1e-6);
    }

    [Fact]
    public void ANumpyFile_MustHoldTheWantedNumbers()
    {
        string path = Path.Combine(Path.GetTempPath(), $"zonos-{Guid.NewGuid():N}.npy");
        try
        {
            byte[] header = [0x93, .. "NUMPY"u8, 1, 0, 59, 0, .. "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 3), }"u8];
            File.WriteAllBytes(path, [.. header[..^1], (byte)'\n', .. new[] { 1.5f, -2f, 3f }.SelectMany(BitConverter.GetBytes)]);
            Assert.Equal([1.5f, -2f, 3f], NumpyFile.ReadFloats(path, 3));
            Assert.Throws<InvalidDataException>(() => NumpyFile.ReadFloats(path, 4));
            File.WriteAllBytes(path, [1, 2, 3]);
            Assert.Throws<InvalidDataException>(() => NumpyFile.ReadFloats(path, 3));
        }
        finally { File.Delete(path); }
    }
}
