using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Server.SavedCaches;

/// <summary>
/// The state of a saved cache, read from its file where it lies. The file's checksum was verified when it was read, so
/// this body only reads. Opening it checks that the file still has the length and write time seen then, and refuses
/// otherwise: a file replaced in between is never loaded as a mix of two states. The file stays open for reading while
/// the engine streams it, so a save over the same name fails rather than changing the file under a load.
/// </summary>
internal sealed class FileSavedStateBody(string path, long offset, long length, long fileLength, DateTime lastWriteUtc) : SavedStateBody
{
    /// <summary>The state's exact length in bytes.</summary>
    public override long Length => length;

    /// <summary>Copies the state to <paramref name="destination"/>.</summary>
    public override void WriteTo(Stream destination)
    {
        using Stream source = OpenRead();
        source.CopyTo(destination);
    }

    /// <summary>Opens a stream of exactly <see cref="Length"/> bytes starting at the state. The caller disposes it.</summary>
    public override Stream OpenRead()
    {
        var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan);
        try
        {
            if (fs.Length != fileLength || File.GetLastWriteTimeUtc(path) != lastWriteUtc)
                throw new SavedCacheException("the file changed after it was checked; load it again");
            fs.Seek(offset, SeekOrigin.Begin);
            return new BoundedReadStream(fs, length);
        }
        catch
        {
            fs.Dispose();
            throw;
        }
    }
}

/// <summary>A read-only view of the next <paramref name="length"/> bytes of an inner stream. It owns the inner stream.</summary>
internal sealed class BoundedReadStream(Stream inner, long length) : Stream
{
    private readonly long _length = length;
    private long _left = length;

    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => _length;
    public override long Position { get => _length - _left; set => throw new NotSupportedException(); }

    public override int Read(Span<byte> buffer)
    {
        if (_left == 0) return 0;
        int n = inner.Read(buffer[..(int)Math.Min(buffer.Length, _left)]);
        _left -= n;
        return n;
    }

    public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

    public override void Flush() { }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    protected override void Dispose(bool disposing)
    {
        if (disposing) inner.Dispose();
        base.Dispose(disposing);
    }
}
