namespace OpenTail.Stingray.Engine;

/// <summary>
/// The bytes of one saved sequence state: a stream of exactly <see cref="Length"/> bytes in the model's own export layout.
/// A body is written (export, possibly on another thread after the batcher has moved on) or opened for reading (import).
/// Large states use a body that streams; a <see cref="byte"/> array converts implicitly to an in-memory body.
/// </summary>
public abstract class SavedStateBody
{
    /// <summary>Exact number of bytes in the state. May exceed <see cref="int.MaxValue"/>.</summary>
    public abstract long Length { get; }

    /// <summary>Writes exactly <see cref="Length"/> bytes to <paramref name="destination"/>.</summary>
    public abstract void WriteTo(Stream destination);

    /// <summary>
    /// Opens a read stream of exactly <see cref="Length"/> bytes; the caller disposes it. The default materialises the
    /// bytes in memory, so it is limited to what one array holds; file-backed bodies override it and have no such limit.
    /// </summary>
    public virtual Stream OpenRead()
    {
        if (Length > Array.MaxLength)
            throw new NotSupportedException($"A {Length >> 20} MiB state cannot be opened in memory; use a streamed body.");
        var buffer = new MemoryStream(checked((int)Length));
        WriteTo(buffer);
        buffer.Position = 0;
        return buffer;
    }

    /// <summary>Wraps an in-memory state.</summary>
    public static implicit operator SavedStateBody(byte[] bytes) => new ByteArraySavedStateBody(bytes);
}

/// <summary>A state held in one byte array (the dense lane, and tests).</summary>
public sealed class ByteArraySavedStateBody(byte[] bytes) : SavedStateBody
{
    private readonly byte[] _bytes = bytes ?? throw new ArgumentNullException(nameof(bytes));

    /// <summary>The bytes this body holds.</summary>
    public ReadOnlySpan<byte> Bytes => _bytes;

    public override long Length => _bytes.LongLength;

    public override void WriteTo(Stream destination) => destination.Write(_bytes, 0, _bytes.Length);

    public override Stream OpenRead() => new MemoryStream(_bytes, writable: false);
}
