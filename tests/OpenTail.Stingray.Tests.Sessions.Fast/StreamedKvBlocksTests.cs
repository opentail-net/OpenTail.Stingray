using OpenTail.Stingray.Sessions;

namespace OpenTail.Stingray.Tests.Sessions.Fast;

/// <summary>
/// The streamed KV path of a cold eviction: a state is cut into packs as it is written, and read back one pack at a time. The
/// cold round trips in <c>ColdSessionPersistenceTests</c> cover the whole path; these cover the cut points and the chain's reads.
/// </summary>
public sealed class StreamedKvBlocksTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"opentail_kvblocks_{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public void Chunk_writer_cuts_full_chunks_across_writes_and_sends_the_remainder_last()
    {
        var sent = new List<byte[]>();
        var writer = new KvChunkWriter(7, (chunk, length) => sent.Add(chunk.AsSpan(0, length).ToArray()));
        byte[] data = Enumerable.Range(0, 20).Select(i => (byte)i).ToArray();

        writer.Write(data.AsSpan(0, 3));
        writer.Write(data.AsSpan(3, 9));      // crosses the first boundary
        writer.Write(data, 12, 8);            // the rest, through the array overload
        writer.Finish();

        Assert.Equal(20, writer.BytesWritten);
        Assert.Equal(new[] { 7, 7, 6 }, sent.Select(c => c.Length).ToArray());
        Assert.Equal(data, sent.SelectMany(c => c).ToArray());
    }

    [Fact]
    public void Chunk_writer_sends_no_empty_remainder_when_the_state_is_a_whole_number_of_chunks()
    {
        int calls = 0;
        var writer = new KvChunkWriter(4, (_, _) => calls++);

        writer.Write(new byte[8]);
        writer.Finish();

        Assert.Equal(2, calls);
    }

    [Fact]
    public void Chunk_writer_refuses_writes_after_it_is_finished()
    {
        var writer = new KvChunkWriter(4, (_, _) => { });
        writer.Finish();

        Assert.Throws<InvalidOperationException>(() => writer.Write(new byte[1]));
    }

    [Fact]
    public void Pack_chain_reads_back_in_order_through_WriteTo_and_through_small_reads_across_pack_boundaries()
    {
        var blocks = new List<SegmentBlockRef>
        {
            SegmentPackStore.SaveBlock(_dir, "kv_a", 0, 0, new byte[] { 1, 2, 3, 4, 5 }),
            SegmentPackStore.SaveBlock(_dir, "kv_b", 0, 0, new byte[] { 6, 7, 8, 9, 10, 11, 12, 13, 14 }),
            SegmentPackStore.SaveBlock(_dir, "kv_c", 0, 0, new byte[] { 15, 16, 17, 18 }),
        };
        byte[] expected = Enumerable.Range(1, 18).Select(i => (byte)i).ToArray();
        var body = new PackChainStateBody(_dir, blocks);

        Assert.Equal(18, body.Length);
        using (var whole = new MemoryStream())
        {
            body.WriteTo(whole);
            Assert.Equal(expected, whole.ToArray());
        }

        using var read = body.OpenRead();
        var got = new List<byte>();
        var small = new byte[4];
        int n;
        while ((n = read.Read(small, 0, small.Length)) > 0)
            got.AddRange(small.AsSpan(0, n).ToArray());
        Assert.Equal(expected, got.ToArray());
    }

    [Fact]
    public void Pack_chain_refuses_a_pack_whose_size_disagrees_with_its_manifest()
    {
        var saved = SegmentPackStore.SaveBlock(_dir, "kv_x", 0, 0, new byte[] { 1, 2, 3, 4 });
        var wrong = saved with { UncompressedBytes = 5 };
        var body = new PackChainStateBody(_dir, [wrong]);

        Assert.Throws<SessionJournalFormatException>(() => body.VerifyPacks());
    }
}
