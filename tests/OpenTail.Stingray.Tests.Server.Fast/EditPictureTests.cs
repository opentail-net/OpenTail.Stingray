using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Pictures of ordinary sizes are fitted to the image model's 64-pixel blocks instead of being refused.</summary>
public sealed class EditPictureTests
{
    [Theory]
    [InlineData(1920, 1080, 1024, 576)]
    [InlineData(1080, 1920, 576, 1024)]
    [InlineData(4000, 3000, 1024, 768)]
    [InlineData(800, 600, 768, 576)]
    [InlineData(500, 500, 512, 512)]
    [InlineData(100, 100, 256, 256)]
    [InlineData(1600, 1600, 1024, 1024)]
    public void OrdinarySizes_AreFitted(int width, int height, int newWidth, int newHeight)
    {
        Assert.True(EditPicture.TryFit(new byte[width * height * 3], width, height, out byte[] rgb, out int w, out int h, out string? error));
        Assert.Null(error);
        Assert.Equal((newWidth, newHeight), (w, h));
        Assert.Equal(w * h * 3, rgb.Length);
    }

    [Theory]
    [InlineData(512, 512)]
    [InlineData(1536, 256)]
    public void AllowedSizes_AreUntouched(int width, int height)
    {
        var rgb = new byte[width * height * 3];
        Assert.True(EditPicture.TryFit(rgb, width, height, out byte[] same, out int w, out int h, out _));
        Assert.Same(rgb, same);
        Assert.Equal((width, height), (w, h));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(63, 500)]
    [InlineData(3000, 200)]
    public void TooSmallOrTooNarrow_IsRefused(int width, int height)
    {
        Assert.False(EditPicture.TryFit(new byte[width * height * 3], width, height, out _, out _, out _, out string? error));
        Assert.Contains($"{width}x{height}", error);
    }

    [Fact]
    public void TheMiddleStaysInTheMiddle_AndNothingIsStretched()
    {
        // A white square of 200 in the centre of a black 1000x700 picture stays centred and square.
        const int W = 1000, H = 700;
        var rgb = new byte[W * H * 3];
        for (int y = 250; y < 450; y++)
            for (int x = 400; x < 600; x++)
                rgb.AsSpan((y * W + x) * 3, 3).Fill(255);

        Assert.True(EditPicture.TryFit(rgb, W, H, out byte[] fitted, out int w, out int h, out _));

        int[] xs = [.. Enumerable.Range(0, w).Where(x => fitted[(h / 2 * w + x) * 3] > 127)];
        int[] ys = [.. Enumerable.Range(0, h).Where(y => fitted[(y * w + w / 2) * 3] > 127)];
        Assert.InRange(xs.Length - ys.Length, -2, 2);
        Assert.InRange(xs[0] + xs[^1] - (w - 1), -2, 2);
        Assert.InRange(ys[0] + ys[^1] - (h - 1), -2, 2);
    }
}
