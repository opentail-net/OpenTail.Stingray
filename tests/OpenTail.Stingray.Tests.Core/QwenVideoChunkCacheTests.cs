using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class QwenVideoChunkCacheTests
{
    [Fact]
    public void ReusesOnlyIdenticalVideoContentAndLayout()
    {
        var cache = new QwenVideoChunkCache();
        var video = new QwenVideoInput([[1, 2], [3, 4]], 1, 4);
        int calls = 0;
        EncodedPicture Encode() => new([++calls], 1, 1);
        cache.Begin(video);
        var first = cache.GetOrEncode(0, Encode);
        cache.GetOrEncode(1, Encode);
        cache.Begin(new QwenVideoInput([[1, 2], [3, 4]], 1, 4));
        Assert.Same(first.Soft, cache.GetOrEncode(0, Encode).Soft);
        cache.GetOrEncode(1, Encode);
        Assert.Equal(2, calls);

        cache.Begin(new QwenVideoInput([[3, 4], [1, 2]], 1, 4));
        cache.GetOrEncode(0, Encode);
        cache.Begin(video with { Fps = 8 });
        cache.GetOrEncode(0, Encode);
        cache.Begin(video with { Side = 2 });
        cache.GetOrEncode(0, Encode);
        video.FramesChw[0][0] = 9;
        cache.Begin(video);
        cache.GetOrEncode(0, Encode);
        Assert.Equal(6, calls);
    }

    [Fact]
    public void RespectsByteBudgetAndDoesNotCacheFailedEncodes()
    {
        var cache = new QwenVideoChunkCache(sizeof(float));
        var video = new QwenVideoInput([[1], [2]], 1, 4);
        cache.Begin(video);
        int calls = 0;
        EncodedPicture Encode() => new([++calls], 1, 1);
        Assert.Throws<InvalidOperationException>(() => cache.GetOrEncode(0, () => throw new InvalidOperationException()));
        cache.GetOrEncode(0, Encode);
        cache.GetOrEncode(1, Encode);
        cache.Begin(video);
        cache.GetOrEncode(0, Encode);
        cache.GetOrEncode(1, Encode);
        // With room for one chunk, each alternating access evicts the other.
        Assert.Equal(4, calls);
    }

    [Fact]
    public void ChunkKeysIncludeVideoContentAndChunkOrdinal()
    {
        var cache = new QwenVideoChunkCache();
        var video = new QwenVideoInput([[1], [2]], 1, 4);
        cache.Begin(video);
        int[] first = cache.ChunkKey(0), second = cache.ChunkKey(1);
        Assert.All(first, id => Assert.True(id < 0));
        Assert.NotEqual(first, second);
        var changed = new QwenVideoInput([[1], [3]], 1, 4);
        cache.Begin(changed);
        Assert.Equal(first, cache.ChunkKey(0));
        Assert.NotEqual(second, cache.ChunkKey(1));
        cache.Begin(new QwenVideoInput([[2], [1]], 1, 4));
        Assert.NotEqual(first, cache.ChunkKey(0));
        var differentFps = changed with { Fps = 8 };
        cache.Begin(differentFps);
        Assert.NotEqual(first, cache.ChunkKey(0));
    }

    [Fact]
    public void RetainsUnchangedProjectionWhenLaterFrameChanges()
    {
        var cache = new QwenVideoChunkCache();
        var original = new QwenVideoInput([[1], [2], [3]], 1, 4);
        var changed = new QwenVideoInput([[1], [2], [4]], 1, 4);
        int calls = 0;
        EncodedPicture Encode() => new([++calls], 1, 1);
        cache.Begin(original);
        var first = cache.GetOrEncode(0, Encode);
        var second = cache.GetOrEncode(1, Encode);
        cache.Begin(changed);
        Assert.Same(first.Soft, cache.GetOrEncode(0, Encode).Soft);
        Assert.NotSame(second.Soft, cache.GetOrEncode(1, Encode).Soft);
        Assert.Equal(3, calls);
    }

    [Fact]
    public void PlannedKeysRemainUsableAfterSelectingAnotherVideo()
    {
        var cache = new QwenVideoChunkCache();
        var first = new QwenVideoInput([[1], [2], [3]], 1, 4);
        var other = new QwenVideoInput([[4], [5], [6]], 1, 4);
        int[][] planned = QwenVideoChunkCache.Describe(first);
        int calls = 0;
        EncodedPicture Encode() => new([++calls], 1, 1);
        var saved = cache.GetOrEncode(planned[0], Encode);
        cache.Begin(other);
        var different = cache.GetOrEncode(0, Encode);
        Assert.Same(saved.Soft, cache.GetOrEncode(planned[0], Encode).Soft);
        Assert.NotSame(different.Soft, saved.Soft);
        Assert.Equal(2, calls);
        cache.Begin(first);
        Assert.Equal(planned[1], cache.ChunkKey(1));
        Assert.Same(saved.Soft, cache.GetOrEncode(0, Encode).Soft);
    }

    [Fact]
    public void ReusesAlternatingVideosAndEvictsLeastRecentlyUsedWithinBudget()
    {
        var cache = new QwenVideoChunkCache(2 * sizeof(float));
        var a = new QwenVideoInput([[1]], 1, 4);
        var b = new QwenVideoInput([[2]], 1, 4);
        var c = new QwenVideoInput([[3]], 1, 4);
        int calls = 0;
        EncodedPicture Encode() => new([++calls], 1, 1);
        EncodedPicture Read(QwenVideoInput video)
        {
            cache.Begin(video);
            return cache.GetOrEncode(0, Encode);
        }
        var firstA = Read(a);
        var firstB = Read(b);
        Assert.Same(firstA.Soft, Read(a).Soft);
        Read(c); // B is the least recently used.
        Assert.Same(firstA.Soft, Read(a).Soft);
        Assert.NotSame(firstB.Soft, Read(b).Soft);
        Assert.Equal(4, calls);
    }
}
