// Copyright (c) 2026, Zhongkai Fu. TensorSharp-derived signal generators and reference data.
// BSD-3-Clause; see third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Security.Cryptography;
using System.Runtime.InteropServices;
using System.Text.Json;
using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3AudioReferenceTests
{
    private static JsonDocument Reference()
    {
        var assembly = typeof(Lfm3AudioReferenceTests).Assembly;
        string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith("llama-reference.json", StringComparison.Ordinal));
        using Stream stream = assembly.GetManifestResourceStream(name)!;
        return JsonDocument.Parse(stream);
    }

    // Adapted from TensorSharp Lfm3AudioSignals.cs, bbf836269d45c4d3c405988fcce8beb1935a4c78.
    private static double Uniform(ref uint state)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state / 2147483648.0 - 1.0;
    }

    private static double Sin(double x)
    {
        if (x > Math.PI) x -= 2 * Math.PI;
        if (x < -Math.PI) x += 2 * Math.PI;
        if (x > Math.PI / 2) x = Math.PI - x;
        else if (x < -Math.PI / 2) x = -Math.PI - x;
        double x2 = x * x, term = x, sum = x;
        for (int k = 1; k <= 11; k++)
        {
            term *= -x2 / ((2 * k) * (2 * k + 1));
            sum += term;
        }
        return sum;
    }

    private static float[] Signal(string name)
    {
        if (name == "noise_odd")
        {
            var noise = new float[12345];
            uint state = 99;
            for (int i = 0; i < noise.Length; i++) noise[i] = (float)(0.1 * Uniform(ref state));
            return noise;
        }
        if (name == "tiny")
        {
            var tone = new float[300];
            double phase = 0;
            for (int i = 0; i < tone.Length; i++)
            {
                tone[i] = (float)(0.5 * Sin(phase));
                phase += 2 * Math.PI * 1000 / 16000;
                if (phase > Math.PI) phase -= 2 * Math.PI;
            }
            return tone;
        }
        if (name == "chirp_1s")
        {
            var chirp = new float[16000];
            uint state = 7;
            double phase = 0;
            for (int i = 0; i < chirp.Length; i++)
            {
                double frequency = 100 + (7000 - 100) * (double)i / chirp.Length;
                chirp[i] = (float)(0.3 * Sin(phase) + 0.01 * Uniform(ref state));
                phase += 2 * Math.PI * frequency / 16000;
                if (phase > Math.PI) phase -= 2 * Math.PI;
            }
            return chirp;
        }
        throw new ArgumentException("Unknown reference signal.", nameof(name));
    }

    [Theory]
    [InlineData("tiny")]
    [InlineData("noise_odd")]
    [InlineData("chirp_1s")]
    public void Signal_MatchesReferenceBytes(string name)
    {
        using JsonDocument reference = Reference();
        JsonElement clip = reference.RootElement.GetProperty("clips").GetProperty(name);
        float[] signal = Signal(name);
        Assert.Equal(clip.GetProperty("samples").GetInt32(), signal.Length);
        string hash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(signal.AsSpan()))).ToLowerInvariant();
        Assert.Equal(clip.GetProperty("sha256").GetString(), hash);
    }

    [Fact]
    public void RealQ8Encoder_MatchesLlamaCppRows()
    {
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        using JsonDocument reference = Reference();
        using var encoder = Lfm3AudioEncoder.Open(path!);
        foreach (string name in new[] { "tiny", "noise_odd", "chirp_1s" })
        {
            JsonElement clip = reference.RootElement.GetProperty("clips").GetProperty(name);
            float[] mel = new Lfm3MelExtractor().Extract(Signal(name), out int frames);
            Assert.Equal(clip.GetProperty("frames").GetInt32(), frames);
            float[] output = encoder.Forward(mel, frames, out int rows);
            Assert.Equal(clip.GetProperty("rows").GetInt32(), rows);
            const int width = 2048;
            Assert.Equal(rows * width, output.Length);
            JsonElement expected = clip.GetProperty("output");
            int[] indices = expected.GetProperty("row_index").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            JsonElement[] heads = expected.GetProperty("row_head").EnumerateArray().ToArray();
            double worstCos = 1;
            for (int i = 0; i < indices.Length; i++)
            {
                float[] head = heads[i].EnumerateArray().Select(e => e.GetSingle()).ToArray();
                double ab = 0, aa = 0, bb = 0;
                for (int j = 0; j < head.Length; j++)
                {
                    double a = output[indices[i] * width + j], b = head[j];
                    ab += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                worstCos = Math.Min(worstCos, ab / Math.Sqrt(aa * bb));
            }
            float[] norms = expected.GetProperty("row_norm").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            double worstNorm = 0;
            for (int row = 0; row < rows; row++)
            {
                double squared = 0;
                for (int j = 0; j < width; j++)
                {
                    double v = output[row * width + j];
                    squared += v * v;
                }
                worstNorm = Math.Max(worstNorm, Math.Abs(Math.Sqrt(squared) - norms[row]) / norms[row]);
            }
            Assert.True(worstCos >= 0.995 && worstNorm <= 0.03,
                $"{name}: minimum cosine {worstCos:G8}, maximum relative norm error {worstNorm:G8}");
        }
    }
}
