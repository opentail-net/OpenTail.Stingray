using System.Runtime.InteropServices;
using System.IO.Compression;
using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3WaveformReferenceTests
{
    private readonly ITestOutputHelper _output;

    public Lfm3WaveformReferenceTests(ITestOutputHelper output) => _output = output;

    private static float[] ReadFloats(string path) =>
        MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path)).ToArray();

    private static float[] ReadFixture(string suffix)
    {
        var assembly = typeof(Lfm3WaveformReferenceTests).Assembly;
        string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith(suffix, StringComparison.Ordinal));
        using Stream resource = assembly.GetManifestResourceStream(name)!;
        using var gzip = new GZipStream(resource, CompressionMode.Decompress);
        using var buffer = new MemoryStream();
        gzip.CopyTo(buffer);
        return MemoryMarshal.Cast<byte, float>(buffer.ToArray()).ToArray();
    }

    private static double RelativeRms(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, energy = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]) && float.IsFinite(expected[i]));
            double delta = (double)actual[i] - expected[i];
            error += delta * delta;
            energy += (double)expected[i] * expected[i];
        }
        Assert.True(energy > 0);
        return Math.Sqrt(error / energy);
    }

    private static (float[] Polar, float[] Pcm) Decode(string path, int[] codes, int[] chunks)
    {
        using var decoder = Lfm3WaveformDecoder.Open(path);
        var polar = new List<float>();
        var pcm = new List<float>();
        int offset = 0;
        foreach (int count in chunks)
        {
            pcm.AddRange(decoder.Push(codes.AsSpan(offset, count * 12), p => polar.AddRange(p.ToArray())));
            offset += count * 12;
        }
        Assert.Equal(codes.Length, offset);
        pcm.AddRange(decoder.Finish());
        return (polar.ToArray(), pcm.ToArray());
    }

    [Fact]
    public void FixedCodes_MatchLlamaCppPolarAndPcmAcrossChunkBoundaries()
    {
        string? referenceDir = Environment.GetEnvironmentVariable("STINGRAY_LFM3_WAVEFORM_REFERENCE");
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        int[] codes = Enumerable.Range(0, 6 * 12)
            .Select(i => ((i / 12) * 173 + (i % 12) * 131 + 7) % 2016).ToArray();
        var whole = Decode(path!, codes, [6]);
        var split = Decode(path!, codes, [1, 2, 3]);
        Assert.Equal(36 * 1282, whole.Polar.Length);
        Assert.Equal(36 * 320, whole.Pcm.Length);
        Assert.Equal(whole.Polar, split.Polar);
        Assert.Equal(whole.Pcm, split.Pcm);
        float[] referencePolar = ReadFixture("split.polar.f32.gz");
        float[] referencePcm = ReadFixture("split.pcm.f32.gz");
        double polarError = RelativeRms(split.Polar, referencePolar);
        double pcmError = RelativeRms(split.Pcm, referencePcm);
        Assert.True(polarError <= 0.025 && pcmError <= 0.06,
            $"Relative RMS error: polar {polarError:G6}, PCM {pcmError:G6}");
        double referenceChunkError = referenceDir is null ? 0 : RelativeRms(
            ReadFloats(Path.Combine(referenceDir, "whole.pcm.f32")), referencePcm);
        if (referenceDir is not null)
        {
            Assert.True(RelativeRms(ReadFloats(Path.Combine(referenceDir, "split.polar.f32")), referencePolar) <= 1e-5);
            Assert.True(RelativeRms(ReadFloats(Path.Combine(referenceDir, "split.pcm.f32")), referencePcm) <= 1e-5);
            Assert.True(RelativeRms(ReadFloats(Path.Combine(referenceDir, "whole.polar.f32")), referencePolar) <= 0.01);
        }
        _output.WriteLine($"Relative RMS error: polar {polarError:G8}, PCM {pcmError:G8}, reference chunk {referenceChunkError:G8}");
        Assert.True(referenceChunkError <= 0.05, $"Reference chunk error {referenceChunkError:G6}");
    }
}
