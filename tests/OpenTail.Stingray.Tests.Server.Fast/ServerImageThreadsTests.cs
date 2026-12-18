namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Plan 7.7: <c>STINGRAY_IMAGE_THREADS</c> sets the cap on the diffusion loops while an image is made; the default is 2.</summary>
public sealed class ServerImageThreadsTests
{
    [Theory]
    [InlineData(null, 2)]
    [InlineData("", 2)]
    [InlineData("0", 2)]
    [InlineData("-2", 2)]
    [InlineData("x", 2)]
    [InlineData("1", 1)]
    [InlineData("3", 3)]
    [InlineData("12", 12)]
    public void ImageThreads_reads_the_environment_value_and_falls_back_to_two(string? value, int expected) =>
        Assert.Equal(expected, ServerImageGenerator.ParseImageThreads(value));
}
