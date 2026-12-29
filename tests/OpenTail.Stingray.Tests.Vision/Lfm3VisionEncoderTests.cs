using System.Buffers.Binary;
using System.Text.Json;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class Lfm3VisionEncoderTests
{
    private const string MmprojFileName = "mmproj-LFM3-Omni-2B-Q8_0.gguf";

    [Fact(Timeout = 120_000)]
    public void SmallSyntheticImageMatchesLlamaCppQ8ProjectorReference()
    {
        string? mmprojPath = VisionTestPaths.FindAnywhere(MmprojFileName);
        Assert.SkipWhen(mmprojPath is null, $"{MmprojFileName} not present");

        string fixturePath = Path.Combine(AppContext.BaseDirectory, "TestData", "lfm3-vision-small-q8.json");
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(fixturePath));
        JsonElement root = fixture.RootElement;
        int expectedRows = root.GetProperty("rows").GetInt32();
        int width = root.GetProperty("width").GetInt32();
        int[] sampleRows = root.GetProperty("sample_rows").EnumerateArray().Select(value => value.GetInt32()).ToArray();
        byte[] expectedBytes = Convert.FromBase64String(root.GetProperty("sample_f16").GetString()!);
        Assert.Equal(sampleRows.Length * width * sizeof(ushort), expectedBytes.Length);

        Lfm3RgbImage source = Lfm3ImageProcessorTests.ReferenceSyntheticImage(100, 80, 1);
        float[] chw = Lfm3ImageProcessor.Preprocess(source);
        using Lfm3VisionEncoder encoder = Lfm3VisionEncoder.Open(mmprojPath!);
        float[] actual = encoder.Forward(chw, 288, 256);

        Assert.Equal((long)expectedRows * width, actual.LongLength);
        double minCosine = 1, squaredError = 0, squaredReference = 0;
        var sampleCosines = new double[sampleRows.Length];
        for (int sample = 0; sample < sampleRows.Length; sample++)
        {
            double dot = 0, actualNorm = 0, referenceNorm = 0;
            for (int column = 0; column < width; column++)
            {
                ushort halfBits = BinaryPrimitives.ReadUInt16LittleEndian(expectedBytes.AsSpan((sample * width + column) * 2, 2));
                double reference = (float)BitConverter.UInt16BitsToHalf(halfBits);
                double value = actual[sampleRows[sample] * width + column];
                dot += reference * value;
                actualNorm += value * value;
                referenceNorm += reference * reference;
                squaredError += (value - reference) * (value - reference);
                squaredReference += reference * reference;
            }
            sampleCosines[sample] = dot / Math.Sqrt(actualNorm * referenceNorm);
            minCosine = Math.Min(minCosine, sampleCosines[sample]);
        }

        double mean = 0, sumSquares = 0;
        foreach (float value in actual)
        {
            mean += value;
            sumSquares += (double)value * value;
        }
        mean /= actual.Length;
        double rms = Math.Sqrt(sumSquares / actual.Length);
        double referenceMean = root.GetProperty("mean").GetDouble();
        double referenceRms = root.GetProperty("rms").GetDouble();
        double relativeRmsError = Math.Sqrt(squaredError / squaredReference);
        double meanDiff = Math.Abs(mean - referenceMean) / referenceRms;
        double rmsRatio = rms / referenceRms;
        string metrics = $"sample cosines=[{string.Join(", ", sampleCosines.Select(value => value.ToString("F6")))}], relative RMS={relativeRmsError:P2}, normalized mean diff={meanDiff:P3}, RMS ratio={rmsRatio:F6}";

        Assert.True(minCosine >= 0.998, metrics);
        Assert.True(relativeRmsError <= 0.04, metrics);
        Assert.True(meanDiff <= 0.002, metrics);
        Assert.True(Math.Abs(rmsRatio - 1) <= 0.006, metrics);
    }
}
