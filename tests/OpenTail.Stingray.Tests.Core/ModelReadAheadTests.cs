using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Core;

public sealed class ModelReadAheadTests
{
    [Fact]
    public void TheSmallPartsComeFirst_ThenLayersInTheOrderOfTheirNumbers()
    {
        (string Name, nint, long Bytes)[] file = [("blocks.0.w", 0, 100), ("blocks.10.w", 0, 100), ("blocks.11.w", 0, 100), ("blocks.2.w", 0, 100), ("text.blocks.0.w", 0, 5), ("text.blocks.1.w", 0, 5)];
        Assert.Equal(["text.blocks.0.w", "text.blocks.1.w", "blocks.0.w", "blocks.2.w", "blocks.10.w", "blocks.11.w"], ModelReadAhead.InOrderOfUse(file).Select(t => t.Name));
    }

    /// <summary>The file's user reports what is wrong with it; reading ahead must not bring the program down, nor hold a file after Dispose.</summary>
    [Fact]
    public void MissingAndBrokenFiles_AreLeftAlone()
    {
        string broken = Path.Combine(Path.GetTempPath(), $"stingray-readahead-{Guid.NewGuid():N}.gguf");
        File.WriteAllText(broken, "not a model");
        try
        {
            using (ModelReadAhead.Start((broken + ".missing.safetensors", null), (broken, null))) Thread.Sleep(50);
        }
        finally { File.Delete(broken); }
        Assert.False(File.Exists(broken));
    }

    [Fact]
    public void ReadAhead_PassesOverEmptyRegions() => MappedPages.ReadAhead([(0, 100), (0, 0)]);

    [Fact]
    public void FreeMemory_IsPositive() => Assert.True(PhysicalMemory.AvailableBytes() > 0);
}
