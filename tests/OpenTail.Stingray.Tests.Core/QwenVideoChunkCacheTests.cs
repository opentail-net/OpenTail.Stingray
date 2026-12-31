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
        var video = new QwenVideoInput([[1], [2]], 1, 4);
        cache.Begin(video, 2);
        int[] first = cache.ChunkKey(video, 0, [0]), second = cache.ChunkKey(video, 1, [1]);
        Assert.All(first, id => Assert.True(id < 0));
        Assert.NotEqual(first, second);
        var changed = new QwenVideoInput([[1], [3]], 1, 4);
        cache.Begin(changed, 2);
        Assert.Equal(first, cache.ChunkKey(changed, 0, [0]));
        Assert.NotEqual(second, cache.ChunkKey(changed, 1, [1]));
        Assert.NotEqual(cache.ChunkKey(changed, 0, [0, 1]), cache.ChunkKey(changed, 0, [1, 0]));
        var differentFps = changed with { Fps = 8 };
        Assert.NotEqual(first, cache.ChunkKey(differentFps, 0, [0]));
    }
}
