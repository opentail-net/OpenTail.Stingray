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

    /// <summary>A content key for one chunk, outside the tokenizer's ID range.</summary>
    public int[] ChunkKey(QwenVideoInput video, int index, ReadOnlySpan<int> frames)
    {
        if (_key is null || (uint)index >= (uint)_chunks.Length) throw new ArgumentOutOfRangeException(nameof(index));
        if (frames.Length is < 1 or > 2) throw new ArgumentException("A chunk needs one or two frames.", nameof(frames));
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData("qwen-video-chunk-v2"u8);
        Span<byte> header = stackalloc byte[16];
        BinaryPrimitives.WriteInt32LittleEndian(header, video.Side);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], BitConverter.SingleToInt32Bits(video.Fps));
        BinaryPrimitives.WriteInt32LittleEndian(header[8..], index);
        BinaryPrimitives.WriteInt32LittleEndian(header[12..], frames.Length);
        hash.AppendData(header);
        Span<byte> frameHeader = stackalloc byte[8];
        foreach (int frameIndex in frames)
        {
            float[] frame = video.FramesChw[frameIndex];
            BinaryPrimitives.WriteInt32LittleEndian(frameHeader, frameIndex);
            BinaryPrimitives.WriteInt32LittleEndian(frameHeader[4..], frame.Length);
            hash.AppendData(frameHeader);
            hash.AppendData(MemoryMarshal.AsBytes(frame.AsSpan()));
        }
        int[] key = MemoryMarshal.Cast<byte, int>(hash.GetHashAndReset()).ToArray();
        for (int i = 0; i < key.Length; i++) key[i] |= int.MinValue;
        return key;
    }
}
