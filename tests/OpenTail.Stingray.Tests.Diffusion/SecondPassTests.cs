namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class SecondPassTests
{
    [Theory]
    [InlineData(512, 512, 2f, 1024, 1024)]
    [InlineData(512, 768, 1.5f, 768, 1152)]
    [InlineData(520, 512, 1.25f, 648, 640)]   // 650, to the nearest multiple of 8
    public void SizeFor_GivesMultiplesOfEight(int width, int height, float factor, int newWidth, int newHeight) =>
        Assert.Equal((newWidth, newHeight), new SecondPass(factor).SizeFor(width, height));

    [Theory]
    [InlineData(2f, 0.25f, true)]
    [InlineData(4f, 1f, true)]
    [InlineData(1f, 0.25f, false)]
    [InlineData(4.5f, 0.25f, false)]
    [InlineData(float.NaN, 0.25f, false)]
    [InlineData(2f, 0f, false)]
    [InlineData(2f, 1.1f, false)]
    public void Problem_NamesValuesThatCannotWork(float factor, float strength, bool fine) =>
        Assert.Equal(fine, new SecondPass(factor, strength).Problem is null);
}
