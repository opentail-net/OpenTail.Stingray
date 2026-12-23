using OpenTail.Stingray.Diffusion;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class PromptCacheTests
{
    [Fact]
    public void MakesAValueOnce_KeepsTheLastFew_AndReleasesWhatItDrops()
    {
        var released = new List<int>();
        var cache = new PromptCache<int>(released.Add);
        var prompts = Enumerable.Range(0, PromptCache<int>.Capacity + 1).Select(_ => new float[] { 1f }).ToArray(); // equal content, different prompts
        int made = 0;

        foreach (var prompt in prompts[..^1])
            Assert.Equal(cache.GetOrAdd(prompt, () => made++), cache.GetOrAdd(prompt, () => made++));
        Assert.Equal(PromptCache<int>.Capacity, made);
        Assert.Empty(released);

        cache.GetOrAdd(prompts[^1], () => made++);
        Assert.Equal([0], released);
        cache.Clear();
        Assert.Equal(Enumerable.Range(0, made), released.Order());
    }
}
