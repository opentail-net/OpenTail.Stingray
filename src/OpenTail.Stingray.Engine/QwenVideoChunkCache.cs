using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace OpenTail.Stingray.Engine;

/// <summary>Retains projected chunks for the most recently used video, within a soft-token byte budget.
/// The engine serializes requests while this cache is in use.</summary>
internal sealed class QwenVideoChunkCache(long budgetBytes = 64L * 1024 * 1024)
{
    private byte[]? _key;
    private EncodedPicture?[] _chunks = [];
    private long _bytes;

    public void Begin(QwenVideoInput video, int chunkCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(chunkCount);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> header = stackalloc byte[12];
        BinaryPrimitives.WriteInt32LittleEndian(header, video.Side);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], BitConverter.SingleToInt32Bits(video.Fps));
        BinaryPrimitives.WriteInt32LittleEndian(header[8..], video.FramesChw.Count);
        hash.AppendData(header);
        foreach (float[] frame in video.FramesChw)
            hash.AppendData(MemoryMarshal.AsBytes(frame.AsSpan()));
        byte[] key = hash.GetHashAndReset();
        if (_key is not null && key.AsSpan().SequenceEqual(_key) && _chunks.Length == chunkCount) return;
        _key = key;
        _chunks = new EncodedPicture?[chunkCount];
        _bytes = 0;
    }

    public EncodedPicture GetOrEncode(int index, Func<EncodedPicture> encode)
    {
        if (_chunks[index] is { } cached) return cached;
        EncodedPicture picture = encode();
        long size = (long)picture.Soft.Length * sizeof(float);
        if (size <= Math.Max(0, budgetBytes) - _bytes)
        {
            _chunks[index] = picture;
            _bytes += size;
        }
        return picture;
    }
}
