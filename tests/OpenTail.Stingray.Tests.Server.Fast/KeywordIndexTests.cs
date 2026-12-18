using OpenTail.Stingray.Server.Collections;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>The keyword pool's tokenizer and BM25 ranking (features plan 5.4). The endpoint behaviour is in CollectionEndpointTests.</summary>
public sealed class KeywordIndexTests
{
    private static CollectionChunk Chunk(string document, int index, string text) =>
        new(document, index, text, []);

    [Fact]
    public void An_identifier_is_one_term_and_also_its_parts()
    {
        var terms = KeywordIndex.Tokenize("Set STINGRAY_CPU_THREADS=12.");

        Assert.Contains("stingray_cpu_threads", terms);
        Assert.Contains("stingray", terms);
        Assert.Contains("cpu", terms);
        Assert.Contains("threads", terms);
        Assert.Contains("12", terms);
    }

    [Fact]
    public void Stop_words_are_dropped_and_terms_are_lowercase()
    {
        var terms = KeywordIndex.Tokenize("How many CPU threads does the Qwen4 server example use?");

        Assert.Equal(["cpu", "threads", "qwen4", "server", "example"], terms);
    }

    [Fact]
    public void The_chunk_with_the_rarer_shared_term_ranks_first()
    {
        // "cpu" appears in one chunk; "server" appears in all three. The chunk with "cpu" scores higher than the others.
        var chunks = new List<CollectionChunk>
        {
            Chunk("a.md", 0, "the server starts"),
            Chunk("a.md", 1, "the server reads the cpu count"),
            Chunk("b.md", 0, "the server stops"),
        };

        var top = KeywordIndex.TopChunks(chunks, "server cpu", 3);

        Assert.Equal("a.md", top[0].Document);
        Assert.Equal(1, top[0].ChunkIndex);
        Assert.Equal(3, top.Count);
    }

    [Fact]
    public void A_chunk_sharing_no_term_is_not_returned()
    {
        var chunks = new List<CollectionChunk>
        {
            Chunk("a.md", 0, "nothing relevant here"),
            Chunk("b.md", 0, "the cpu runs the threads"),
        };

        var top = KeywordIndex.TopChunks(chunks, "cpu threads", 5);

        Assert.Equal(["b.md"], top.Select(c => c.Document).ToArray());
    }

    [Fact]
    public void The_count_is_respected_and_zero_or_an_empty_query_gives_nothing()
    {
        var chunks = new List<CollectionChunk> { Chunk("a.md", 0, "cpu"), Chunk("b.md", 0, "cpu threads") };

        Assert.Single(KeywordIndex.TopChunks(chunks, "cpu", 1));
        Assert.Empty(KeywordIndex.TopChunks(chunks, "cpu", 0));
        Assert.Empty(KeywordIndex.TopChunks(chunks, "the and of", 5));
        Assert.Empty(KeywordIndex.TopChunks([], "cpu", 5));
    }
}
