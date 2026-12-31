using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

/// <summary>Retains matching projected chunks across consecutive videos, within a soft-token byte budget.
/// The engine serializes requests while this cache is in use.</summary>
internal sealed class QwenVideoChunkCache(long budgetBytes = 64L * 1024 * 1024)
{
    private int[][] _keys = [];
    private EncodedPicture?[] _chunks = [];
    private long _bytes;

    public void Begin(QwenVideoInput video)
    {
        var frames = VideoPromptLayout.Chunks(VideoPromptLayout.Parts(video.FramesChw.Count, video.Fps));
        int[][] keys = frames.Select((indices, index) => CreateChunkKey(video, index, indices)).ToArray();
        var chunks = new EncodedPicture?[keys.Length];
        long bytes = 0;
        for (int i = 0; i < Math.Min(keys.Length, _keys.Length); i++)
        {
            if (!keys[i].AsSpan().SequenceEqual(_keys[i]) || _chunks[i] is not { } picture) continue;
            chunks[i] = picture;
            bytes += (long)picture.Soft.Length * sizeof(float);
        }
        _keys = keys;
        _chunks = chunks;
        _bytes = bytes;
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
    public int[] ChunkKey(int index) => _keys[index];

    private static int[] CreateChunkKey(QwenVideoInput video, int index, ReadOnlySpan<int> frames)
    {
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
