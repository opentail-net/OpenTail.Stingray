using OpenTail.Stingray.Diffusion.ControlNet;
using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Drawing only a part of a picture anew, and the edge drawing for a Canny ControlNet. No weights.</summary>
public sealed class InpaintMaskTests
{
    /// <summary>A mask of this size whose rectangle is white.</summary>
    private static float[] White(int width, int height, int left, int top, int right, int bottom)
    {
        var rgb = new float[3 * width * height];
        for (int i = 0; i < rgb.Length; i++)
        {
            int at = i % (width * height), x = at % width, y = at / width;
            if (x >= left && x < right && y >= top && y < bottom) rgb[i] = 1f;
        }
        return rgb;
    }

    [Fact]
    public void Cells_HaveEveryCellTheWhitePartTouches()
    {
        var cells = new InpaintMask(White(32, 16, 15, 0, 17, 8), 32, 16).Cells();

        Assert.Equal([false, true, true, false, false, false, false, false], cells);
    }

    [Fact]
    public void BlackMask_AndWrongSize_AreRefused()
    {
        Assert.Contains("no white part", Assert.Throws<ArgumentException>(() => new InpaintMask(new float[3 * 64], 8, 8)).Message, StringComparison.Ordinal);
        Assert.Contains("16x8", Assert.Throws<ArgumentException>(() => new InpaintMask(new float[3 * 64], 16, 8)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Join_KeepsEveryPixelOutsideTheWhitePart_AndGoesOverInside()
    {
        const int W = 64, H = 48;
        var given = Enumerable.Range(0, 3 * W * H).Select(i => i % 7 / 10f).ToArray();
        var before = (float[])given.Clone();
        var drawn = new float[3 * W * H];
        Array.Fill(drawn, 1f);

        var joined = new InpaintMask(White(W, H, 16, 8, 48, 40), W, H).Join(given, drawn);

        Assert.Equal(before, given);
        for (int i = 0; i < joined.Length; i++)
        {
            int at = i % (W * H), x = at % W, y = at / W;
            int inside = Math.Min(Math.Min(x - 15, 48 - x), Math.Min(y - 7, 40 - y)); // 1 at the edge of the white part
            float share = Math.Clamp(inside, 0, 8) / 8f;
            Assert.Equal(given[i] + share * (1f - given[i]), joined[i], 5);
        }
    }

    [Fact]
    public void Join_AtTheEdgeOfThePicture_HasNoSeam()
    {
        var joined = new InpaintMask(White(32, 32, 0, 0, 32, 32), 32, 32).Join(new float[3 * 1024], Enumerable.Repeat(1f, 3 * 1024).ToArray());

        Assert.All(joined, v => Assert.Equal(1f, v));
    }

    [Theory]
    [InlineData(DiffusionSchedulerType.Euler)]
    [InlineData(DiffusionSchedulerType.EulerAncestral)]
    [InlineData(DiffusionSchedulerType.Ddim)]
    [InlineData(DiffusionSchedulerType.DpmPlusPlus2M)]
    [InlineData(DiffusionSchedulerType.DpmPlusPlus2MKarras)]
    [InlineData(DiffusionSchedulerType.Lcm)]
    [InlineData(DiffusionSchedulerType.DpmPlusPlusSde)]
    [InlineData(DiffusionSchedulerType.DpmPlusPlusSdeKarras)]
    public void Hold_LeadsTheKeptPartBackToThePicture_WithEverySampler(DiffusionSchedulerType sampler)
    {
        // Four channels of 2x2 cells, the first of them drawn anew. The model wants 5 everywhere; the picture has 0.3.
        var scheduler = new EulerDiscreteScheduler(6, sampler);
        var clean = Enumerable.Repeat(0.3f, 16).ToArray();
        var start = scheduler.CreateNoisyLatent(clean, scheduler.CreateUnitNoise(1, 4, 2, 2, seed: 7), startStep: 2);
        var hold = new InpaintMask(White(16, 16, 0, 0, 8, 8), 16, 16).Hold(clean);

        var result = scheduler.Denoise(start, (x, timestep) =>
        {
            float sigma = MathF.Sqrt((1f - Alpha(scheduler, timestep)) / Alpha(scheduler, timestep)), scale = MathF.Sqrt(sigma * sigma + 1f);
            return Array.ConvertAll(x, v => (v * scale - 5f) / sigma);
        }, startStep: 2, seed: 7, adjust: hold);

        for (int i = 0; i < result.Length; i++)
            if (i % 4 != 0) Assert.Equal(0.3f, result[i], 3);
            else Assert.InRange(result[i], 4.5f, 5.5f);
    }

    /// <summary>The share of the picture at a timestep between two trained ones, as the scheduler reads its noise level.</summary>
    private static float Alpha(EulerDiscreteScheduler scheduler, float timestep)
    {
        int low = (int)timestep;
        float Sigma(int t) => MathF.Sqrt((1f - scheduler.AlphasCumprod[t]) / scheduler.AlphasCumprod[t]);
        float sigma = Sigma(low) + (timestep - low) * (Sigma(Math.Min(low + 1, 999)) - Sigma(low));
        return 1f / (sigma * sigma + 1f);
    }

    [Fact]
    public void Canny_DrawsTheOutlineOfASquare_OnePixelWide()
    {
        const int W = 40, H = 30;
        var drawing = CannyEdges.Draw(White(W, H, 10, 8, 30, 22), W, H);

        Assert.All(drawing, v => Assert.True(v is 0f or 1f));
        for (int y = 12; y < 18; y++)
            Assert.Equal(2, Enumerable.Range(0, W).Count(x => drawing[y * W + x] == 1f)); // its left and its right side
        for (int x = 14; x < 26; x++)
            Assert.Equal(2, Enumerable.Range(0, H).Count(y => drawing[y * W + x] == 1f));
        Assert.Equal(0f, drawing[15 * W + 20]);
        Assert.Equal(drawing[..(W * H)], drawing[(2 * W * H)..]);
    }

    [Theory]
    [InlineData(20, 0)]    // 4 x 20 = 80: below both thresholds.
    [InlineData(40, 0)]    // 160: only a weak edge, and no strong one for it to go on from.
    [InlineData(60, 30)]   // 240: strong.
    public void Canny_LeavesOutWeakEdges(int step, int edgePixels)
    {
        const int W = 40, H = 30;
        var rgb = Array.ConvertAll(White(W, H, 20, 0, W, H), v => v * step / 255f);

        Assert.Equal(edgePixels, CannyEdges.Draw(rgb, W, H).Take(W * H).Count(v => v == 1f));
    }

    [Fact]
    public void Canny_AWeakEdgeCounts_WhereItGoesOnFromAStrongOne()
    {
        const int W = 40, H = 30;
        var rgb = White(W, H, 20, 0, W, H);
        for (int i = 0; i < rgb.Length; i++) rgb[i] *= (i % (W * H) / W < 15 ? 60 : 40) / 255f; // strong above, weak below

        Assert.True(CannyEdges.Draw(rgb, W, H).Take(W * H).Count(v => v == 1f) >= H);
    }
}
