using System.Runtime.InteropServices;
using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Kokoro's last stage against an independent port: CrispASR 0.8.29 (75cfae3a) on the same Q8_0 file and voice, "Yes, of course." The fixture holds its
/// tokens, durations, pitch, loudness and sound (2026-12-22). The pitched source carries random noise, so the waveforms cannot be equal.
/// </summary>
public sealed class KokoroCrispAsrParityTests : HeavyTestBase
{
    [Fact]
    public void Decoder_MatchesCrispAsr()
    {
        string? model = AudioTestPaths.FindModelFile("kokoro-82m-q8_0.gguf"), voice = AudioTestPaths.FindModelFile("kokoro-voice-af_heart.gguf");
        string? fixture = AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Audio/Fixtures/kokoro-crispasr-75cfae3a.bin");
        Assert.SkipUnless(model is not null && voice is not null, "Kokoro is not on this machine");
        Assert.NotNull(fixture);

        byte[] file = File.ReadAllBytes(fixture);
        var counts = MemoryMarshal.Cast<byte, int>(file.AsSpan(0, 12));
        int tokens = counts[0] + 2, curve = counts[1], samples = counts[2], at = 12;
        float[] Next(int n)
        {
            float[] values = MemoryMarshal.Cast<byte, float>(file.AsSpan(at, 4 * n)).ToArray();
            at += 4 * n;
            return values;
        }
        int[] ids = [0, .. Next(tokens - 2).Select(x => (int)x), 0];
        int[] durations = [.. Next(tokens).Select(x => (int)x)];
        float[] pitch = Next(curve), loudness = Next(curve);
        var theirs = MemoryMarshal.Cast<byte, short>(file.AsSpan(at, 2 * samples)).ToArray();

        using var w = new KokoroWeights(model, voice);
        int[] frames = KokoroAlignment.BuildFrameToTokenMap(durations);
        float[] text = KokoroAlignment.Expand(KokoroTextEncoder.Forward(w, ids), 512, frames);
        float[] ours = KokoroDecoder.Forward(w.Decoder, w, text, pitch, loudness, w.GetStyleVector(tokens - 2)![..128], frames.Length);

        Assert.Equal(theirs.Length, ours.Length);
        double dot = 0, a = 0, b = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            double y = theirs[i] / 32767.0;
            dot += ours[i] * y;
            a += (double)ours[i] * ours[i];
            b += y * y;
        }
        double cosine = dot / Math.Sqrt(a * b);
        Console.Error.WriteLine($"[Kokoro] cosine {cosine:F4}, loudness ratio {Math.Sqrt(a / b):F4}");
        Assert.True(cosine > 0.97, $"cosine {cosine}");
        Assert.InRange(Math.Sqrt(a / b), 0.97, 1.03);
    }
}

public sealed class HifiGanConvolutionTests
{
    /// <summary>The blocked product gives what the definition gives, at the edges and at every block boundary too.</summary>
    [Theory]
    [InlineData(22, 17, 64, 1, 1)]
    [InlineData(3, 5, 200, 11, 5)]
    [InlineData(16, 48, 1000, 7, 3)]
    [InlineData(40, 33, 97, 3, 1)]
    [InlineData(8, 16, 70, 11, 5)]
    [InlineData(4, 4, 20, 7, 3)]
    public void Conv1d_MatchesItsDefinition(int inCh, int outCh, int t, int kernel, int dilation)
    {
        var rng = new Random(7);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => (float)rng.NextDouble() - 0.5f)];
        float[] x = Values(inCh * t), w = Values(outCh * inCh * kernel), bias = Values(outCh);
        // Same padding, all of it on the left (causal) and none of it: the three ways the engines call the shared kernel.
        int same = (kernel - 1) * dilation / 2;
        foreach (int pad in new[] { same, (kernel - 1) * dilation, 0 })
        foreach (float[]? b in new[] { bias, null })
        {
            float[] got = pad == same
                ? HifiGanKernels.Conv1dDilated(x, inCh, t, w, b, outCh, kernel, dilation)
                : HifiGanKernels.Conv1dPadded(x, inCh, t, w, b, outCh, kernel, dilation, pad);
            for (int oc = 0; oc < outCh; oc++)
                for (int ti = 0; ti < t; ti++)
                {
                    double sum = b?[oc] ?? 0;
                    for (int ic = 0; ic < inCh; ic++)
                        for (int k = 0; k < kernel; k++)
                            if (ti + k * dilation - pad is var at && at >= 0 && at < t) sum += (double)w[(oc * inCh + ic) * kernel + k] * x[ic * t + at];
                    Assert.Equal(sum, got[oc * t + ti], 1e-4);
                }
        }
    }
}
