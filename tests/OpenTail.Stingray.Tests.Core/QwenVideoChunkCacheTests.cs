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
        cache.Begin(video, 2);
        var first = cache.GetOrEncode(0, Encode);
        cache.GetOrEncode(1, Encode);
        cache.Begin(new QwenVideoInput([[1, 2], [3, 4]], 1, 4), 2);
        Assert.Same(first.Soft, cache.GetOrEncode(0, Encode).Soft);
        cache.GetOrEncode(1, Encode);
        Assert.Equal(2, calls);

        cache.Begin(new QwenVideoInput([[3, 4], [1, 2]], 1, 4), 2);
        cache.GetOrEncode(0, Encode);
        cache.Begin(video with { Fps = 8 }, 2);
        cache.GetOrEncode(0, Encode);
        cache.Begin(video with { Side = 2 }, 2);
        cache.GetOrEncode(0, Encode);
        video.FramesChw[0][0] = 9;
        cache.Begin(video, 2);
        cache.GetOrEncode(0, Encode);
        Assert.Equal(6, calls);
    }

    [Fact]
    public void RespectsByteBudgetAndDoesNotCacheFailedEncodes()
    {
        var cache = new QwenVideoChunkCache(sizeof(float));
        var video = new QwenVideoInput([[1]], 1, 4);
        cache.Begin(video, 2);
        int calls = 0;
        EncodedPicture Encode() => new([++calls], 1, 1);
        Assert.Throws<InvalidOperationException>(() => cache.GetOrEncode(0, () => throw new InvalidOperationException()));
        cache.GetOrEncode(0, Encode);
        cache.GetOrEncode(1, Encode);
        cache.Begin(video, 2);
        cache.GetOrEncode(0, Encode);
        cache.GetOrEncode(1, Encode);
        Assert.Equal(3, calls);
    }

    [Fact]
    public void ChunkKeysIncludeVideoContentAndChunkOrdinal()
    {
        var cache = new QwenVideoChunkCache();
        cache.Begin(new QwenVideoInput([[1], [2]], 1, 4), 2);
        int[] first = cache.ChunkKey(0), second = cache.ChunkKey(1);
        Assert.All(first, id => Assert.True(id < 0));
        Assert.NotEqual(first, second);
        cache.Begin(new QwenVideoInput([[1], [2]], 1, 4), 2);
        Assert.Equal(first, cache.ChunkKey(0));
        cache.Begin(new QwenVideoInput([[1], [3]], 1, 4), 2);
        Assert.NotEqual(first, cache.ChunkKey(0));
    }
}
