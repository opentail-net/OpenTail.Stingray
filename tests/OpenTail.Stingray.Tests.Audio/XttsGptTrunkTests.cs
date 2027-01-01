using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Xtts;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Real numeric golden verification for <see cref="XttsGptTrunk"/> (the bare, standard
/// HF GPT2 trunk in isolation -- no text/audio tokenization or conditioning), against
/// `scratch-llamacpp-ref/xtts_gpt_trunk_golden.py`'s real `model.gpt.gpt(inputs_embeds=...)`
/// output. Isolates the Conv1D-transpose/attention/MLP math from everything else in the port.</summary>
public sealed class XttsGptTrunkTests : HeavyTestBase
{
    private static string? FindRepoFile(string relativePath) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel(relativePath);


    private static float[] ReadCsv(string path) =>
        Array.ConvertAll(File.ReadAllText(path).Trim().Split(','), float.Parse);

    private static double RelativeError(float[] a, float[] golden)
    {
        Assert.Equal(golden.Length, a.Length);
        double difference = 0, size = 0;
        for (int i = 0; i < a.Length; i++) { difference += Math.Pow((double)a[i] - golden[i], 2); size += Math.Pow(golden[i], 2); }
        return Math.Sqrt(difference / size);
    }

    [Theory]
    [InlineData(DensePrecision.Float32, 1e-4)]
    [InlineData(DensePrecision.Bf16, 1e-2)]
    [InlineData(DensePrecision.Q8, 5e-2)]
    public void Forward_RealWeights_MatchesGoldenOracle(DensePrecision precision, double tolerance)
    {
        string? weightsPath = XttsCheckpoint.Folder;
        Assert.SkipUnless(weightsPath != null, XttsCheckpoint.Missing);
        string? inputPath = FindRepoFile("scratch-llamacpp-ref/xtts_gpt_trunk_golden_input.txt");
        string? outputPath = FindRepoFile("scratch-llamacpp-ref/xtts_gpt_trunk_golden_output.txt");
        Assert.SkipUnless(inputPath != null && outputPath != null, "golden GPT trunk files not found (re-run scratch-llamacpp-ref/xtts_gpt_trunk_golden.py)");

        using var loader = XttsCheckpoint.Open();
        var weights = new XttsGptWeights(loader, precision);

        // Both files are PyTorch [1, T, dim], row by row.
        float[] input = ReadCsv(inputPath!), golden = ReadCsv(outputPath!);
        int rows = input.Length / XttsGptWeights.ModelDim;
        float[] output = XttsGptTrunk.Forward(weights, input, rows);
        double error = RelativeError(output, golden);

        // The same rows, the first ones at once and the rest one at a time.
        var cache = weights.Network.NewCache(rows);
        const int Dim = XttsGptWeights.ModelDim;
        int together = rows / 2;
        List<float> stepped = [.. XttsGptTrunk.Prompt(weights, cache, input[..(together * Dim)], together)];
        for (int i = together; i < rows; i++) stepped.AddRange(XttsGptTrunk.Step(weights, cache, input.AsSpan(i * Dim, Dim)));
        double errorOfSteps = RelativeError([.. stepped], golden[((together - 1) * Dim)..]);

        Console.WriteLine($"XTTS_TRUNK {precision}: {rows} rows, relative error {error:E3} at once, {errorOfSteps:E3} in steps");
        Assert.Equal(precision, weights.Precision);
        Assert.True(error < tolerance, $"relative error {error}");
        Assert.True(errorOfSteps < tolerance, $"relative error of the steps {errorOfSteps}");
    }
}
