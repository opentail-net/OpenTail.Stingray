using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Sessions;

/// <summary>
/// Cuts a state that is written as a stream into fixed-size chunks, so a cold eviction can save a state larger than one array as
/// packs. Each full chunk goes to <c>sink</c> as it fills; <see cref="Finish"/> sends the last, partly filled chunk, if any.
/// </summary>
internal sealed class KvChunkWriter(int chunkBytes, Action<byte[], int> sink) : Stream
{
    private readonly byte[] _buffer = chunkBytes > 0 ? new byte[chunkBytes] : throw new ArgumentOutOfRangeException(nameof(chunkBytes));
    private readonly Action<byte[], int> _sink = sink ?? throw new ArgumentNullException(nameof(sink));
    private int _filled;
    private bool _finished;

    /// <summary>Bytes written so far, including those already sent to the sink.</summary>
    public long BytesWritten { get; private set; }

    public override void Write(ReadOnlySpan<byte> buffer)
    {
        if (_finished) throw new InvalidOperationException("The chunk writer is finished.");
        while (!buffer.IsEmpty)
        {
            int n = Math.Min(buffer.Length, _buffer.Length - _filled);
            buffer[..n].CopyTo(_buffer.AsSpan(_filled));
            _filled += n;
            BytesWritten += n;
            buffer = buffer[n..];
            if (_filled == _buffer.Length)
            {
                _sink(_buffer, _filled);
                _filled = 0;
            }
        }
    }

    public override void Write(byte[] buffer, int offset, int count) => Write(new ReadOnlySpan<byte>(buffer, offset, count));

    /// <summary>Sends the partly filled chunk, if any. Nothing can be written afterwards.</summary>
    public void Finish()
    {
        if (_finished) return;
        if (_filled > 0) _sink(_buffer, _filled);
        _filled = 0;
        _finished = true;
    }

    public override bool CanRead => false;
    public override bool CanSeek => false;
    public override bool CanWrite => true;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override void Flush() { }
    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
}

/// <summary>
/// A saved KV state kept as an ordered chain of packs, the cold lane's KV blocks. Nothing is read when it is made; it is read when
/// it is written, or opened to import, and each pack is checked against its manifest when it is read.
/// </summary>
internal sealed class PackChainStateBody : SavedStateBody
{
    private readonly string _storageDirectory;
    private readonly IReadOnlyList<SegmentBlockRef> _blocks;

    public PackChainStateBody(string storageDirectory, IReadOnlyList<SegmentBlockRef> blocks)
    {
        ArgumentException.ThrowIfNullOrEmpty(storageDirectory);
        ArgumentNullException.ThrowIfNull(blocks);
        _storageDirectory = storageDirectory;
        _blocks = blocks;
        long total = 0;
        foreach (var block in blocks) total += block.UncompressedBytes;
        Length = total;
    }

    public override long Length { get; }

    public override void WriteTo(Stream destination)
    {
        ArgumentNullException.ThrowIfNull(destination);
        foreach (var block in _blocks)
        {
            byte[] chunk = Load(block);
            destination.Write(chunk, 0, chunk.Length);
        }
    }

    public override Stream OpenRead() => new ChainStream(this);

    /// <summary>Reads every pack once, so damage is found at restore rather than on the next turn. Nothing is kept.</summary>
    public void VerifyPacks()
    {
        foreach (var block in _blocks) _ = Load(block);
    }

    private byte[] Load(SegmentBlockRef block)
    {
        byte[] chunk = SegmentPackStore.LoadBlock(SegmentPackStore.GetPackPath(_storageDirectory, block.BlockId));
        if (chunk.LongLength != block.UncompressedBytes)
            throw new SessionJournalFormatException(
                $"KV pack '{block.BlockId}' holds {chunk.LongLength} bytes but its manifest declares {block.UncompressedBytes}.");
        return chunk;
    }

    /// <summary>Reads the packs in order, one at a time, so at most one pack is held.</summary>
    private sealed class ChainStream(PackChainStateBody body) : Stream
    {
        private int _next;
        private byte[] _current = [];
        private int _position;

        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => body.Length;
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

        public override int Read(Span<byte> buffer)
        {
            int total = 0;
            while (!buffer.IsEmpty)
            {
                if (_position == _current.Length)
                {
                    if (_next == body._blocks.Count) break;
                    _current = body.Load(body._blocks[_next++]);
                    _position = 0;
                    continue;
                }
                int n = Math.Min(buffer.Length, _current.Length - _position);
                _current.AsSpan(_position, n).CopyTo(buffer);
                _position += n;
                total += n;
                buffer = buffer[n..];
            }
            return total;
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
