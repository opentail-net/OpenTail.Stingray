using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

/// <summary>Retains recently used projected chunks across videos, within a soft-token byte budget.
/// The engine serializes requests while this cache is in use.</summary>
internal sealed class QwenVideoChunkCache(long budgetBytes = 64L * 1024 * 1024)
{
    private int[][] _keys = [];
    private sealed class ChunkKeyComparer : IEqualityComparer<int[]>
    {
        public bool Equals(int[]? x, int[]? y) =>
            ReferenceEquals(x, y) || (x is not null && y is not null && x.AsSpan().SequenceEqual(y));
        public int GetHashCode(int[] key) => HashCode.Combine(key[0], key[1]);
    }
    private sealed record Entry(int[] Key, EncodedPicture Picture, long Bytes);
    private readonly Dictionary<int[], LinkedListNode<Entry>> _entries = new(new ChunkKeyComparer());
    private readonly LinkedList<Entry> _recent = new();
    private long _bytes;

    public void Begin(QwenVideoInput video) => _keys = Describe(video);

    /// <summary>Computes the content keys once for planning and subsequent projection.</summary>
    public static int[][] Describe(QwenVideoInput video)
    {
        var frames = VideoPromptLayout.Chunks(VideoPromptLayout.Parts(video.FramesChw.Count, video.Fps));
        return frames.Select((indices, index) => CreateChunkKey(video, index, indices)).ToArray();
    }

    public EncodedPicture GetOrEncode(int index, Func<EncodedPicture> encode) => GetOrEncode(_keys[index], encode);

    public EncodedPicture GetOrEncode(int[] key, Func<EncodedPicture> encode)
    {
        if (_entries.TryGetValue(key, out var node))
        {
            _recent.Remove(node);
            _recent.AddFirst(node);
            return node.Value.Picture;
        }
        EncodedPicture picture = encode();
        long size = (long)picture.Soft.Length * sizeof(float);
        long budget = Math.Max(0, budgetBytes);
        if (size > 0 && size <= budget)
        {
            while (size > budget - _bytes && _recent.Last is { } oldest)
            {
                _recent.RemoveLast();
                _entries.Remove(oldest.Value.Key);
                _bytes -= oldest.Value.Bytes;
            }
            var added = _recent.AddFirst(new Entry(key, picture, size));
            _entries.Add(key, added);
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
