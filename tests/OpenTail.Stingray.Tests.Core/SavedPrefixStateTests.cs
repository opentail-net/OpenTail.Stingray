using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Saved document caches (features plan 2026-12-12, item 2.1): a retained state is exported, loaded into another engine
/// as a pinned entry, and resumed from by any prompt that starts with its tokens. Synthetic: the fake cache records the
/// tokens it has processed, so "resumed from the document" is checked by what the state holds, not by a counter alone.
/// </summary>
public sealed class SavedPrefixStateTests
{
    private const string Document = "DOCUMENT|";
    private static readonly SamplingParams Sp = new() { Temperature = 0f, MaxNewTokens = 4 };

    private static async Task RunAsync(ContinuousBatchingEngine engine, string prompt, string? canonical = null)
    {
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        await foreach (var _ in engine.GenerateChunksAsync(prompt, Sp, cts.Token, canonical)) { }
    }

    private static ContinuousBatchingEngine NewEngine(RecordingForwardPass fwd, long budget = 100_000) =>
        new(fwd, new ByteTokenizer(), "saved-prefix", maxBatchSize: 2, prefixCacheBytes: budget);

    [Fact]
    public async Task Saved_InAnotherEngine_ResumesFromTheDocument()
    {
        SavedPrefixState saved;
        using (var first = NewEngine(new RecordingForwardPass()))
        {
            await RunAsync(first, Document + "Q1", Document);
            saved = await first.ExportPrefixStateAsync(Document)
                ?? throw new InvalidOperationException("The document's boundary was not retained.");
        }
        Assert.Equal(ByteTokenizer.Tokens(Document), saved.Tokens);

        var fwd = new RecordingForwardPass();
        using var second = NewEngine(fwd);
        Assert.True(await second.ImportPrefixStateAsync(saved));
        await RunAsync(second, Document + "Q2");

        Assert.Equal(Document.Length, second.PrefillTokensReused);
        // The request's prefill started after the document, on a state that already held exactly the document.
        Assert.Equal(Document.Length, fwd.FirstPrefillStart);
        Assert.Equal(ByteTokenizer.Tokens(Document), fwd.FirstPrefillPriorTokens);
    }

    [Fact]
    public async Task Export_WithNoEntryForTheText_ReturnsNull()
    {
        using var engine = NewEngine(new RecordingForwardPass());
        await RunAsync(engine, "OTHER|Q1", "OTHER|");
        Assert.Null(await engine.ExportPrefixStateAsync(Document));
    }

    [Fact]
    public async Task Loaded_State_IsNotEvictedByLaterRequests()
    {
        var saved = new SavedPrefixState(ByteTokenizer.Tokens(Document), RecordingForwardPass.Serialize(ByteTokenizer.Tokens(Document)));
        // Room for the pinned document (9 + 100 bytes) and about one more entry.
        using var engine = NewEngine(new RecordingForwardPass(), budget: 260);
        await engine.ImportPrefixStateAsync(saved);
        for (int i = 0; i < 4; i++)
            await RunAsync(engine, $"OTHER{i}|question", $"OTHER{i}|");

        Assert.NotNull(await engine.ExportPrefixStateAsync(Document));
    }

    [Fact]
    public async Task Import_PastTheBudget_FailsWithTheSizes()
    {
        var saved = new SavedPrefixState(ByteTokenizer.Tokens(Document), RecordingForwardPass.Serialize(ByteTokenizer.Tokens(Document)));
        using var engine = NewEngine(new RecordingForwardPass(), budget: 50);
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.ImportPrefixStateAsync(saved));
        Assert.Contains("MB", ex.Message);
        Assert.Equal(0, engine.PrefixCacheEntries);
    }

    [Fact]
    public async Task Import_WhoseStateDisagreesWithItsTokens_IsRefused()
    {
        var saved = new SavedPrefixState(ByteTokenizer.Tokens(Document), RecordingForwardPass.Serialize(ByteTokenizer.Tokens("SHORT")));
        using var engine = NewEngine(new RecordingForwardPass());
        await Assert.ThrowsAsync<InvalidOperationException>(() => engine.ImportPrefixStateAsync(saved));
        Assert.Equal(0, engine.PrefixCacheEntries);
    }

    [Fact]
    public async Task Release_DropsTheEntryAndItsBytes()
    {
        var saved = new SavedPrefixState(ByteTokenizer.Tokens(Document), RecordingForwardPass.Serialize(ByteTokenizer.Tokens(Document)));
        using var engine = NewEngine(new RecordingForwardPass());
        await engine.ImportPrefixStateAsync(saved);
        Assert.True(engine.PrefixCacheUsedBytes > 0);

        Assert.True(await engine.ReleasePrefixStateAsync(saved.Tokens));
        Assert.False(await engine.ReleasePrefixStateAsync(saved.Tokens));
        Assert.Equal(0, engine.PrefixCacheUsedBytes);
        Assert.Null(await engine.ExportPrefixStateAsync(Document));
    }

    [Fact]
    public async Task AfterDispose_CallsFailInsteadOfHanging()
    {
        var engine = NewEngine(new RecordingForwardPass());
        engine.Dispose();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => engine.ExportPrefixStateAsync(Document));
    }

    [Fact]
    public async Task Import_WithoutAnExactStateModel_IsNotSupported()
    {
        var saved = new SavedPrefixState(ByteTokenizer.Tokens(Document), RecordingForwardPass.Serialize(ByteTokenizer.Tokens(Document)));
        using var engine = new ContinuousBatchingEngine(new RecordingForwardPass(), new ByteTokenizer(), "no-cache", maxBatchSize: 2, prefixCacheBytes: 0);
        Assert.False(engine.SupportsSavedPrefixStates);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.ImportPrefixStateAsync(saved));
    }

    private sealed class ByteTokenizer : ITokenizer
    {
        public const int Pad = 0, Eos = 2, ByteBase = 10;
        public int VocabSize => ByteBase + 256;
        public int BosTokenId => 1;
        public int EosTokenId => Eos;
        public int UnknownTokenId => Pad;
        public int PadTokenId => Pad;
        public bool AddBosToken => false;
        public static int[] Tokens(string text) => Encoding.UTF8.GetBytes(text).Select(b => ByteBase + b).ToArray();
        public IReadOnlyList<int> Encode(string text) => Tokens(text);
        public string Decode(IEnumerable<int> tokens) =>
            Encoding.UTF8.GetString(tokens.Where(t => t >= ByteBase).Select(t => (byte)(t - ByteBase)).ToArray());
        public byte[] DecodeBytes(int token) => token >= ByteBase ? [(byte)(token - ByteBase)] : [];
    }

    /// <summary>A cache that holds the tokens processed so far; its exported state is that token list.</summary>
    private sealed class TokenCache : IRewindableSequenceKvCache, IPersistableSequenceKvCache
    {
        public List<int> Held { get; } = [];
        public int LogicalPosition => Held.Count;
        public bool CanRewindTo(int logicalPosition) => logicalPosition == 0;
        public void RewindTo(int logicalPosition) => Held.Clear();
        public byte[] ExportKvState() => RecordingForwardPass.Serialize([.. Held]);
        public void ImportKvState(ReadOnlySpan<byte> kvStateBytes)
        {
            Held.Clear();
            for (int i = 0; i < kvStateBytes.Length; i += sizeof(int))
                Held.Add(BitConverter.ToInt32(kvStateBytes.Slice(i, sizeof(int))));
        }
        public void Dispose() { }
    }

    /// <summary>Exact-state fake: predicts end-of-generation at once and records the first prefill it is given.</summary>
    private sealed class RecordingForwardPass : IBatchedForwardPass, IPrefixCacheableBatchedForwardPass
    {
        public int FirstPrefillStart { get; private set; } = -1;
        public int[] FirstPrefillPriorTokens { get; private set; } = [];

        public static byte[] Serialize(int[] tokens) => tokens.SelectMany(BitConverter.GetBytes).ToArray();

        public bool SnapKvEnabled => false;
        public long KvBytesPerToken => 1;
        public long FixedBytesPerSequence => 100;
        public int MaxSeqLen => 4096;
        public bool PrefillDequantCacheActive => false;
        public int PrefixCacheBlockSize => 1;
        public bool RequiresExactPrefixBoundary => true;

        public ISequenceKvCache CreateCache() => new TokenCache();
        public ISequenceKvCache CapturePrefix(ISequenceKvCache cache, int prefixLength)
        {
            var c = new TokenCache();
            c.Held.AddRange(((TokenCache)cache).Held.Take(prefixLength));
            return c;
        }
        public ISequenceKvCache ForkPrefix(ISequenceKvCache prefix)
        {
            var c = new TokenCache();
            c.Held.AddRange(((TokenCache)prefix).Held);
            return c;
        }

        private static float[] EosRow()
        {
            var row = new float[ByteTokenizer.ByteBase + 256];
            row[ByteTokenizer.Eos] = 1f;
            return row;
        }

        private void Record(int startPos, TokenCache cache)
        {
            if (FirstPrefillStart >= 0) return;
            FirstPrefillStart = startPos;
            FirstPrefillPriorTokens = [.. cache.Held];
        }

        public ReadOnlySpan<float> PrefillWithCache(IReadOnlyList<int> tokens, ISequenceKvCache cache, int startPos = 0)
        {
            var c = (TokenCache)cache;
            Record(startPos, c);
            c.Held.AddRange(tokens);
            return EosRow();
        }

        public float[]?[] PrefillPackedMulti(ReadOnlyMemory<int>[] chunks, int[] startPos, ISequenceKvCache[] caches, bool[] wantLogits)
        {
            var result = new float[]?[chunks.Length];
            for (int i = 0; i < chunks.Length; i++)
            {
                var c = (TokenCache)caches[i];
                Record(startPos[i], c);
                c.Held.AddRange(chunks[i].ToArray());
                result[i] = wantLogits[i] ? EosRow() : null;
            }
            return result;
        }

        public float[][] BatchForwardMulti(int[] tokens, int[] positions, ISequenceKvCache[] caches)
        {
            for (int i = 0; i < tokens.Length; i++) ((TokenCache)caches[i]).Held.Add(tokens[i]);
            return tokens.Select(_ => EosRow()).ToArray();
        }
    }
}
