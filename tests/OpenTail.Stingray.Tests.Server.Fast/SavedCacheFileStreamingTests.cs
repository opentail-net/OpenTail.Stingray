using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Server.SavedCaches;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// The saved-cache file with a streamed state (features plan 2.5): a state is written in pieces and read back in place,
/// and damage or a replaced file is refused rather than loaded.
/// </summary>
public sealed class SavedCacheFileStreamingTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "stingray-cache-file-" + Guid.NewGuid().ToString("N"));

    public SavedCacheFileStreamingTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public async Task StateReadBack_IsTheStateWritten_AndTheTokensToo()
    {
        byte[] state = Pattern(5000);
        string path = Path.Combine(_dir, "a.stgcache");
        await SavedCacheFile.WriteAsync(path, Header("a"), [10, 20, 30], state);

        var contents = await SavedCacheFile.ReadAsync(path, includeState: true);

        Assert.Equal(new[] { 10, 20, 30 }, contents.Tokens);
        Assert.Equal(state.Length, contents.Header.StateLength);
        Assert.NotNull(contents.State);
        Assert.Equal(state.Length, contents.State!.Length);
        using var read = contents.State.OpenRead();
        var copy = new byte[state.Length];
        read.ReadExactly(copy);
        Assert.Equal(state, copy);
        Assert.Equal(0, read.Read(new byte[1])); // the stream ends at the state, not at the end of the file
    }

    [Fact]
    public async Task StreamedWrite_ProducesTheSameFileAsOneBufferedWrite()
    {
        byte[] state = Pattern(70_001);
        string whole = Path.Combine(_dir, "whole.stgcache");
        string pieces = Path.Combine(_dir, "pieces.stgcache");

        await SavedCacheFile.WriteAsync(whole, Header("x"), [1, 2, 3], state);
        await SavedCacheFile.WriteAsync(pieces, Header("x"), [1, 2, 3], new PiecewiseBody(state, piece: 7));

        byte[] wholeBytes = await File.ReadAllBytesAsync(whole);
        byte[] pieceBytes = await File.ReadAllBytesAsync(pieces);
        Assert.Equal(wholeBytes, pieceBytes); // a state written in 7-byte pieces differs from one written at once
    }

    [Fact]
    public async Task ListingWhileSaving_NeverMakesASaveFail()
    {
        var store = new SavedCacheStore(Microsoft.Extensions.Options.Options.Create(new OpenTailStingrayServerOptions { CacheDirectory = _dir }));
        var identity = new SavedCacheIdentity("m.gguf", 1, "a", "b", "c");
        await store.SaveAsync("same", identity, [1, 2], Pattern(500));
        using var stop = new CancellationTokenSource();
        var listing = Enumerable.Range(0, 4).Select(_ => Task.Run(async () =>
        {
            while (!stop.IsCancellationRequested) Assert.Single(await store.ListAsync(identity));
        })).ToArray();

        // On Windows, replacing a file that a listing has open is refused, which made the save throw.
        for (int i = 0; i < 200; i++) await store.SaveAsync("same", identity, [1, 2], Pattern(500));

        stop.Cancel();
        await Task.WhenAll(listing);
    }

    [Fact]
    public async Task SavingOverAFileAnotherProgramHasOpen_WaitsForIt()
    {
        string path = Path.Combine(_dir, "scanned.stgcache");
        await SavedCacheFile.WriteAsync(path, Header("old"), [1], Pattern(100));
        var scanner = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        // A thread of its own: on a busy machine a delay on the pool can come back later than the second that a save waits.
        var closing = new Thread(() => { Thread.Sleep(150); scanner.Dispose(); });
        closing.Start();
        await SavedCacheFile.WriteAsync(path, Header("new"), [1, 2, 3], Pattern(200));
        closing.Join();

        Assert.Equal(3, (await SavedCacheFile.ReadAsync(path, includeState: true)).Header.TokenCount);
        Assert.False(File.Exists(path + ".tmp"));
    }

    [Fact]
    public async Task DamagedState_FailsTheChecksum()
    {
        string path = Path.Combine(_dir, "damaged.stgcache");
        await SavedCacheFile.WriteAsync(path, Header("d"), [1], Pattern(4000));
        FlipLastByte(path);

        var ex = await Assert.ThrowsAsync<SavedCacheException>(() => SavedCacheFile.ReadAsync(path, includeState: true));
        Assert.Contains("checksum", ex.Message);
    }

    [Fact]
    public async Task TruncatedFile_IsRefused()
    {
        string path = Path.Combine(_dir, "cut.stgcache");
        await SavedCacheFile.WriteAsync(path, Header("c"), [1, 2], Pattern(3000));
        using (var fs = new FileStream(path, FileMode.Open, FileAccess.Write))
            fs.SetLength(fs.Length - 10);

        var ex = await Assert.ThrowsAsync<SavedCacheException>(() => SavedCacheFile.ReadAsync(path, includeState: true));
        Assert.Contains("truncated", ex.Message);
    }

    [Fact]
    public async Task FileReplacedAfterItWasChecked_IsNotLoaded()
    {
        string path = Path.Combine(_dir, "swap.stgcache");
        await SavedCacheFile.WriteAsync(path, Header("s"), [1], Pattern(2000));
        var contents = await SavedCacheFile.ReadAsync(path, includeState: true);

        // Another save replaces the file after the check: same name, new write time.
        await SavedCacheFile.WriteAsync(path, Header("s"), [1], Pattern(2000, seed: 9));
        File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(1));

        var ex = Assert.Throws<SavedCacheException>(() => contents.State!.OpenRead());
        Assert.Contains("changed", ex.Message);
    }

    // A fixed creation time: the header is part of the file, so two writes are byte-identical only with the same header.
    private static SavedCacheHeader Header(string name) =>
        new(name, new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc), "model.gguf", 1234, "hdr", "tpl", null, 0, 0, "");

    private static byte[] Pattern(int length, int seed = 3)
    {
        var bytes = new byte[length];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    private static void FlipLastByte(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.ReadWrite);
        fs.Position = fs.Length - 1;
        int b = fs.ReadByte();
        fs.Position = fs.Length - 1;
        fs.WriteByte((byte)(b ^ 0x5A));
    }

    /// <summary>A state that writes its bytes in small pieces, the way a streamed snapshot does.</summary>
    private sealed class PiecewiseBody(byte[] data, int piece) : SavedStateBody
    {
        public override long Length => data.LongLength;

        public override void WriteTo(Stream destination)
        {
            for (int at = 0; at < data.Length; at += piece)
                destination.Write(data, at, Math.Min(piece, data.Length - at));
        }
    }
}
