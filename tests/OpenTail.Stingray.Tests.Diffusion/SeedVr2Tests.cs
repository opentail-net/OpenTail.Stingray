using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.SeedVr2;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>SeedVR2 without its files, and the parts it shares with other models: moving rows on the chip, tiles and colours.</summary>
public sealed class SeedVr2Tests
{
    private static VulkanBackend Device()
    {
        try { return new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"no Vulkan device: {ex.Message}"); throw; }
    }

    private static float[] Numbers(int seed, int count, float reach)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * reach)];
    }

    [Theory]
    [InlineData("seedvr2_3b_fp16.safetensors", true)]
    [InlineData("SeedVR2-3B.safetensors", true)]
    [InlineData("seedvr2_ema_vae_fp16.safetensors", false)]
    [InlineData("wan2.2_vae.safetensors", false)]
    public void IsSeedVr2File_GoesByTheName(string name, bool expected) => Assert.Equal(expected, SeedVr2Pipeline.IsSeedVr2File(name));

    [Theory]
    [InlineData(512, 512, 2f, 1024, 1024, true)]
    [InlineData(333, 200, 1.5f, 500, 300, true)]
    [InlineData(1024, 1024, 2f, 2048, 2048, true)]
    [InlineData(1100, 1024, 2f, 2200, 2048, false)]
    [InlineData(512, 512, 0.5f, 0, 0, false)]
    [InlineData(20, 20, 2f, 40, 40, false)]
    public void SizeFor_SaysWhatComesOut(int width, int height, float factor, int newWidth, int newHeight, bool fits)
    {
        var (w, h, error) = SeedVr2Pipeline.SizeFor(width, height, factor);
        Assert.Equal((newWidth, newHeight, fits), (w, h, error is null));
    }

    [Theory]
    [InlineData(512, 512, 2f, 2f)]
    [InlineData(1024, 1024, 4f, 2f)]
    [InlineData(1280, 1280, 2f, 1.6f)]
    [InlineData(1536, 1024, 2f, 1.633f)]
    [InlineData(2048, 2048, 2f, 1f)]
    public void LargestFactorFor_StaysWithinTheLargestPicture(int width, int height, float wanted, float expected)
    {
        float factor = SeedVr2Pipeline.LargestFactorFor(width, height, wanted);
        Assert.Equal(expected, factor, 0.002f);
        Assert.Null(SeedVr2Pipeline.SizeFor(width, height, factor).Error);
    }

    /// <summary>The cuts of the reference's formula: whole windows, and half a window first when shifted, rounded down.</summary>
    [Fact]
    public void Stretches_AreTheReferences()
    {
        Assert.Equal([(0, 20), (20, 40), (40, 60), (60, 64)], SeedVr2Windows.Stretches(64, 20, shifted: false));
        Assert.Equal([(0, 10), (10, 30), (30, 50), (50, 64)], SeedVr2Windows.Stretches(64, 20, shifted: true));
        Assert.Equal([(0, 7), (7, 22), (22, 37), (37, 45)], SeedVr2Windows.Stretches(45, 15, shifted: true));
        Assert.Equal([(0, 16)], SeedVr2Windows.Stretches(16, 20, shifted: true));
    }

    [Theory]
    [InlineData(64, 64, 16, 16)]
    [InlineData(45, 80, 9, 16)]
    [InlineData(16, 16, 1, 1)]
    public void Windows_HoldEveryTokenOnce(int height, int width, int plain, int shifted)
    {
        foreach (var (isShifted, count) in new[] { (false, plain), (true, shifted) })
        {
            var windows = new SeedVr2Windows(height, width, isShifted);
            Assert.Equal(count, windows.Tokens.Length);
            Assert.Equal(Enumerable.Range(0, height * width), windows.Tokens.SelectMany(tokens => tokens).Order());
            foreach (var tokens in windows.Tokens)
                Assert.All(tokens, token => Assert.Equal((token / width - tokens[0] / width, token % width - tokens[0] % width), windows.Places[token]));
        }
    }

    /// <summary>A token holds its four places row by row: noisy planes, given planes, a one.</summary>
    [Fact]
    public void Tokens_GoRowByRow()
    {
        const int height = 2, width = 4, places = height * width;
        float[] noisy = [.. Enumerable.Range(0, 16 * places).Select(i => i / places * 100f + i % places)], given = [.. noisy.Select(v => -v)];
        var tokens = SeedVr2Model.Tokens(noisy, given, height, width);
        float Value(int token, int place, int plane) => tokens[token * 132 + place * 33 + plane];
        Assert.Equal(2 * 132, tokens.Length);
        Assert.Equal([2, 3, 6, 7], Enumerable.Range(0, 4).Select(place => Value(1, place, 0)));
        Assert.Equal((302f, -1503f, 1f), (Value(1, 0, 3), Value(1, 1, 16 + 15), Value(1, 2, 32)));

        // What the transformer gives has the same order without the last two parts.
        float[] made = [.. Enumerable.Range(0, 2 * 4 * 16).Select(i => tokens[i / 64 * 132 + i / 16 % 4 * 33 + i % 16])];
        Assert.Equal(noisy, SeedVr2Model.Planes(made, height, width));
    }

    /// <summary>One block with weights of its own for the prompt, one that shares them, and a last one, over several windows.</summary>
    [Fact]
    public void Blocks_AreTheSameOnTheChip()
    {
        using var device = Device();
        const int hidden = 256, mlp = 192, height = 5, width = 7, words = 3;
        var shape = new SeedVr2Shape(3, 1, hidden, mlp);
        using var weights = new MadeUpWeights([.. shape.Matrices().Select(m => (m.Name, m.Rows * m.Cols, 0.15f)),
            .. Enumerable.Range(0, shape.Blocks).SelectMany(block => Enumerable.Range(0, shape.KindsOf(block)).SelectMany(kind => new[]
            {
                (shape.Name(block, "attn.norm_q", kind), 128, 1.5f), (shape.Name(block, "attn.norm_k", kind), 128, 1.5f), (shape.Name(block, "attn.proj_out", kind, ".bias"), hidden, 0.2f),
            }))]);
        // Two windows for even blocks, one for odd ones.
        int[] all = [.. Enumerable.Range(0, height * width)];
        int[][][] windows = [[[.. all.Where(i => i % width < 4)], [.. all.Where(i => i % width >= 4)]], [all]];
        (float[], float[]) Rope(int rows)
        {
            float[] angles = Numbers(5, rows * 64, 3f);
            return ([.. angles.Select(MathF.Cos)], [.. angles.Select(MathF.Sin)]);
        }
        var layout = new SeedVr2Layout(windows, [Rope(height * width), Rope(height * width)], Rope(words));
        float[] picture = Numbers(1, height * width * hidden, 2f), text = Numbers(2, words * hidden, 2f);

        float[] Run(ISeedVr2Blocks blocks)
        {
            using (blocks)
            {
                var x = (float[])picture.Clone();
                blocks.Run(x, text, layout, (block, kind) => Numbers(10 * block + kind, 6 * hidden, 0.7f));
                return x;
            }
        }
        float[] expected = Run(new SeedVr2BlocksOnProcessor(weights, shape)), onChip = Run(new SeedVr2BlocksOnDevice(device, weights, shape));
        double off = Math.Sqrt(expected.Zip(onChip, (a, b) => (double)(a - b) * (a - b)).Sum() / expected.Sum(v => (double)v * v));
        Assert.True(off < 2e-3, $"relative L2 {off:E2}");
    }

    [Fact]
    public void Rows_MoveOnTheChip()
    {
        using var device = Device();
        const int rows = 11, dim = 130, count = 4;
        float[] values = Numbers(4, rows * dim, 5f), before = Numbers(6, rows * dim, 5f);
        float[] picked = [7, 0, 10, 3];
        using var from = device.Upload(values, TensorShape.D2(rows, dim), exact: true);
        using var numbers = device.Upload(picked, TensorShape.D1(count), exact: true);
        using var gathered = device.Upload(new float[rows * dim], TensorShape.D2(rows, dim), exact: true);
        using var set = device.Upload(before, TensorShape.D2(rows, dim), exact: true);
        using var added = device.Upload(before, TensorShape.D2(rows, dim), exact: true);
        device.GatherRows(gathered, 2, from, numbers, count, dim);
        device.ScatterRows(set, from, 5, numbers, count, dim, 0.5f);
        device.ScatterRows(added, from, 5, numbers, count, dim, 0.5f, add: true);
        device.Synchronize();
        float[] Read(Tensor tensor)
        {
            var read = new float[rows * dim];
            device.Download(tensor, read);
            return read;
        }
        float[] g = Read(gathered), s = Read(set), a = Read(added);
        for (int row = 0; row < rows; row++)
            for (int i = 0; i < dim; i++)
            {
                int at = row * dim + i, into = Array.IndexOf(picked, row);
                Assert.Equal(row is >= 2 and < 2 + count ? values[(int)picked[row - 2] * dim + i] : 0f, g[at], 1e-6f);
                float moved = into < 0 ? 0f : 0.5f * values[(5 + into) * dim + i];
                Assert.Equal(into < 0 ? before[at] : moved, s[at], 1e-5f);
                Assert.Equal(before[at] + moved, a[at], 1e-5f);
            }
    }

    /// <summary>Tiles cut from a picture and put together again are that picture.</summary>
    [Fact]
    public void Tiles_GiveTheWholeAgain()
    {
        const int planes = 2, cell = 3, height = 23, width = 40, rows = 10, columns = 12;
        float[] whole = Numbers(8, planes * height * width * cell * cell, 1f), result = new float[whole.Length];
        foreach (var down in PictureTiles.Along(height, rows))
            foreach (var across in PictureTiles.Along(width, columns))
                PictureTiles.Blend(PictureTiles.Cut(whole, planes, cell, width, down.Start, across.Start, rows, columns), planes, cell, rows, columns, result, width, down, across);
        Assert.Equal(whole, result, (a, b) => MathF.Abs(a - b) < 1e-5f);
    }

    [Fact]
    public void Colours_AreThoseOfCielab()
    {
        // Red, then a middle grey, in 0..1; the values are the usual ones for sRGB under D65.
        float[] rgb = [1f, 0.5f, 0f, 0.5f, 0f, 0.5f], lab = PictureColours.ToLab(rgb, 2);
        float[] expected = [53.24f, 53.39f, 80.09f, 0f, 67.20f, 0f];
        Assert.Equal(expected, lab, (a, b) => MathF.Abs(a - b) < 0.02f);
        Assert.Equal(rgb, PictureColours.FromLab(lab, 2), (a, b) => MathF.Abs(a - b) < 1e-3f);
        Assert.Equal([30f, 10f, 40f, 20f], PictureColours.WithValuesOf([7f, 1f, 9f, 2f], [40f, 30f, 20f, 10f]));
    }

    /// <summary>A picture whose colours are off by the same everywhere gets the original's back; one that is right stays.</summary>
    [Fact]
    public void Match_TakesTheOriginalsColours()
    {
        const int height = 48, width = 64, area = height * width;
        float[] original = [.. Enumerable.Range(0, 3 * area).Select(i => 0.5f + 0.2f * MathF.Sin(i % width * 0.2f + i / area) * MathF.Cos(i % area / width * 0.15f))];
        Assert.Equal(original, PictureColours.Match(original, original, height, width), (a, b) => MathF.Abs(a - b) < 2e-3f);
        float[] tinted = [.. original.Select((v, i) => v + (i < area ? 0.15f : -0.1f))];
        Assert.Equal(original, PictureColours.Match(tinted, original, height, width), (a, b) => MathF.Abs(a - b) < 0.01f);
    }
}
