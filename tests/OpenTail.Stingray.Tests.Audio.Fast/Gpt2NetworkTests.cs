using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>The layers that Bark and XTTS-v2 share, without a checkpoint: each way to run them gives the same rows.</summary>
public sealed class Gpt2NetworkTests
{
    private const int Width = 96, Inner = 4 * Width, Heads = 4, Rows = 40;

    private static (Gpt2Network Network, float[] X) Random(bool biases, bool exactGelu)
    {
        var rng = new Random(4);
        float[] Values(int n, float size) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() - 0.5) * size; return v; }
        float[]? Bias(int n) => biases ? Values(n, 1) : null;
        DenseMatrix Matrix(int outDim, int inDim) => DenseMatrix.Create(Values(outDim * inDim, 0.3f), outDim, inDim, DensePrecision.Float32);
        Gpt2Layer Layer() => new()
        {
            Norm1 = Values(Width, 2), Norm1Bias = Bias(Width), Qkv = Matrix(3 * Width, Width), QkvBias = Bias(3 * Width), Mix = Matrix(Width, Width), MixBias = Bias(Width),
            Norm2 = Values(Width, 2), Norm2Bias = Bias(Width), Up = Matrix(Inner, Width), UpBias = Bias(Inner), Down = Matrix(Width, Inner), DownBias = Bias(Width),
        };
        return (new Gpt2Network([Layer(), Layer(), Layer()], Heads, exactGelu), Values(Rows * Width, 2));
    }

    private static void Same(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], tolerance: 1e-4f);
    }

    /// <summary>Asking for the last rows only leaves work out of the last layer, and must not change them.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Run_FromALaterRow_GivesTheSameRows(bool causal)
    {
        const int From = 29;
        var (network, x) = Random(biases: true, exactGelu: true);

        float[] all = network.Run([.. x], Rows, causal: causal), last = network.Run([.. x], Rows, From, causal: causal);

        Same(all.AsSpan(From * Width), last.AsSpan(0, (Rows - From) * Width));
    }

    /// <summary>A prompt at once and the rest one by one, against all rows at once.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void StepsAfterAPrompt_GiveTheRowsOfAWholeRun(bool biases, bool exactGelu)
    {
        const int Prompt = 25;
        var (network, x) = Random(biases, exactGelu);
        float[] all = network.Run([.. x], Rows);

        var cache = network.NewCache(8); // too small at first, so it has to grow
        float[] prompt = network.Run(x[..(Prompt * Width)], Prompt, Prompt - 1, cache);
        Same(all.AsSpan((Prompt - 1) * Width, Width), prompt.AsSpan(0, Width));
        for (int i = Prompt; i < Rows; i++)
        {
            float[] row = x[(i * Width)..((i + 1) * Width)];
            network.Step(row, cache);
            Same(all.AsSpan(i * Width, Width), row);
        }
    }

    [Fact]
    public void Run_RefusesAMemoryThatItCannotFill()
    {
        var (network, x) = Random(biases: false, exactGelu: true);
        var cache = network.NewCache(Rows);
        Assert.Throws<ArgumentException>(() => network.Run([.. x], Rows, 0, cache, causal: false));
        network.Run([.. x], Rows, 0, cache);
        Assert.Throws<ArgumentException>(() => network.Run([.. x], Rows, 0, cache));
    }
}
