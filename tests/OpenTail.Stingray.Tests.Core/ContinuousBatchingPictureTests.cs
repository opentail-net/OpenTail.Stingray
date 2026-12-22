using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Pictures in the batching engine, on a stand-in model that records what it is asked to read. No checkpoint.</summary>
public sealed class ContinuousBatchingPictureTests
{
    private const int Pad = 5;
    private static readonly SamplingParams s_sp = new() { Temperature = 0f, MaxNewTokens = 3 };

    private static ContinuousBatchingEngine Engine(RecordingPass pass, int batch = 2)
    {
        var engine = new ContinuousBatchingEngine(pass, new PictureTokenizer(), "pictures", maxBatchSize: batch, prefillChunkTokens: 4);
        // A picture's bytes are its grid: { nx, ny }.
        engine.EnablePictureInput(b => new EncodedPicture(new float[b[0] * b[1]], b[0], b[1]), Pad);
        return engine;
    }

    private static async Task<string> RunAsync(IAsyncEnumerable<GenerateChunk> chunks)
    {
        var text = new StringBuilder();
        await foreach (var c in chunks)
            if (c.Kind == GenerateChunkKind.Text) text.Append(c.Text);
        return text.ToString();
    }

    [Fact]
    public void Expand_PlacesEachPictureAtItsTokenIndex()
    {
        var (tokens, pictures) = QwenPicturePrompt.Expand([10, Pad, 11, Pad, 12], Pad,
            [new(new float[6], 3, 2), new(new float[2], 1, 2)]);

        Assert.Equal([10, 5, 5, 5, 5, 5, 5, 11, 5, 5, 12], tokens);
        Assert.Equal([1, 8], pictures.Select(p => p.Start));
        Assert.Throws<InvalidOperationException>(() => QwenPicturePrompt.Expand([10, Pad, 11], Pad, []));
        Assert.Throws<InvalidOperationException>(() => QwenPicturePrompt.Expand([10, Pad], Pad, [new(new float[1], 1, 1)]));
    }

    [Fact]
    public async Task PicturesAreReadInPlace_AndTextAroundThemByIndex()
    {
        var pass = new RecordingPass();
        using var engine = Engine(pass);
        string text = await RunAsync(engine.GenerateImageChunksAsync("abcdef<|image|>gh<|image|>i", [[3, 2], [2, 2]], s_sp, TestContext.Current.CancellationToken));

        Assert.Equal("zzz", text);
        // Text runs of at most four tokens that stop at a picture; every step starts where the one before it ended.
        Assert.Equal(["T0+4", "T4+2", "P6+6", "T12+2", "P14+4", "T18+1"], pass.Steps.Where(s => s[0] != 'D'));
        Assert.Equal(["D19", "D20"], pass.Steps.Where(s => s[0] == 'D').Take(2));
    }

    [Fact]
    public async Task OnlyTheTextBeforeThePicture_IsReused()
    {
        var pass = new RecordingPass();
        using var engine = Engine(pass);
        var ct = TestContext.Current.CancellationToken;
        await RunAsync(engine.GenerateImageChunksAsync("abcdef<|image|>gh", [[2, 2]], s_sp, ct));
        Assert.Equal(6, Assert.Single(pass.Captured));

        pass.Steps.Clear();
        // The same tokens with another picture: it must be read, not taken from the cache.
        await RunAsync(engine.GenerateImageChunksAsync("abcdef<|image|>gh", [[4, 1]], s_sp, ct));
        Assert.Equal(["P6+4", "T10+2"], pass.Steps.Where(s => s[0] != 'D'));
        Assert.Equal(6, engine.PrefillTokensReused);
    }

    [Fact]
    public async Task TextBesideAPicture_GetsItsOwnAnswer()
    {
        var pass = new RecordingPass();
        using var engine = Engine(pass);
        var ct = TestContext.Current.CancellationToken;
        string[] answers = await Task.WhenAll(
            RunAsync(engine.GenerateImageChunksAsync("ab<|image|>cd", [[3, 3]], s_sp, ct)),
            RunAsync(engine.GenerateChunksAsync("qrstuvwxy", s_sp, ct)));
        Assert.Equal(["zzz", "zzz"], answers);
        Assert.Equal(1, pass.Steps.Count(s => s[0] == 'P'));
    }

    [Fact]
    public async Task WrongPictureCount_AndAFailingPicture_EndOnlyThatRequest()
    {
        var pass = new RecordingPass();
        using var engine = Engine(pass);
        var ct = TestContext.Current.CancellationToken;
        await Assert.ThrowsAsync<InvalidOperationException>(() => RunAsync(engine.GenerateImageChunksAsync("a<|image|>b", [], s_sp, ct)));
        pass.FailPictures = true;
        await Assert.ThrowsAsync<InvalidDataException>(() => RunAsync(engine.GenerateImageChunksAsync("a<|image|>b", [[1, 1]], s_sp, ct)));
        Assert.Equal("zzz", await RunAsync(engine.GenerateChunksAsync("ab", s_sp, ct)));
        Assert.Equal(0, engine.ActiveRequests);
    }

    [Fact]
    public void AStateThatHasReadAPicture_CopiesItsPositionOffset_AndRefusesToBeSaved()
    {
        var state = new Qwen4ExpSequenceState(1, _ => false, 1, 1, 1, null) { TokensProcessed = 9, RopeDelta = -6 };
        Assert.Equal(-6, state.Clone().RopeDelta);
        Assert.Throws<NotSupportedException>(() => state.Export());
        state.Reset();
        Assert.Equal(0, state.RopeDelta);
        state.Export();
    }

    private sealed class Cache : ISequenceKvCache
    {
        public int Length;
        public void Dispose() { }
    }

    /// <summary>Always answers 'z', and checks that every step starts at the end of the one before.</summary>
    private sealed class RecordingPass : IBatchedForwardPass, IPrefixCacheableBatchedForwardPass, IPicturePrefillPass
    {
        public readonly List<string> Steps = [];
        public readonly List<int> Captured = [];
        public bool FailPictures;

        public bool SnapKvEnabled => false;
        public long KvBytesPerToken => 1;
        public int MaxSeqLen => 4096;
        public bool PrefillDequantCacheActive => false;
        public int PrefixCacheBlockSize => 1;
        public bool RequiresExactPrefixBoundary => true;
        public ISequenceKvCache CreateCache() => new Cache();

        public ISequenceKvCache CapturePrefix(ISequenceKvCache cache, int prefixLength)
        {
            Assert.Equal(((Cache)cache).Length, prefixLength);
            Captured.Add(prefixLength);
            return new Cache { Length = prefixLength };
        }

        public ISequenceKvCache ForkPrefix(ISequenceKvCache prefix) => new Cache { Length = ((Cache)prefix).Length };

        private void Read(char kind, ISequenceKvCache cache, int start, int count)
        {
            var c = (Cache)cache;
            if (c.Length != start) throw new InvalidOperationException($"step at {start}, cache at {c.Length}");
            c.Length += count;
            Steps.Add(kind == 'D' ? $"D{start}" : $"{kind}{start}+{count}");
        }

        public void PrefillPicture(ISequenceKvCache cache, int start, EncodedPicture picture, int padId)
        {
            if (FailPictures) throw new InvalidDataException("bad picture");
            Read('P', cache, start, picture.Count);
        }

        private static float[] Z()
        {
            var row = new float[256];
            row['z'] = 1f;
            return row;
        }

        public ReadOnlySpan<float> PrefillWithCache(IReadOnlyList<int> tokens, ISequenceKvCache cache, int startPos = 0)
        {
            Assert.DoesNotContain(Pad, tokens);
            Read('T', cache, startPos, tokens.Count);
            return Z();
        }

        public float[]?[] PrefillPackedMulti(ReadOnlyMemory<int>[] chunks, int[] startPos, ISequenceKvCache[] caches, bool[] wantLogits)
        {
            var result = new float[]?[chunks.Length];
            for (int i = 0; i < chunks.Length; i++)
            {
                PrefillWithCache(chunks[i].ToArray(), caches[i], startPos[i]);
                if (wantLogits[i]) result[i] = Z();
            }
            return result;
        }

        public float[][] BatchForwardMulti(int[] tokens, int[] positions, ISequenceKvCache[] caches)
        {
            for (int i = 0; i < tokens.Length; i++) Read('D', caches[i], positions[i], 1);
            return tokens.Select(_ => Z()).ToArray();
        }
    }

    private sealed class PictureTokenizer : ITokenizer
    {
        public int VocabSize => 256;
        public int BosTokenId => 1;
        public int EosTokenId => 2;
        public int UnknownTokenId => 0;
        public int PadTokenId => 0;
        public bool AddBosToken => false;
        public IReadOnlyList<int> Encode(string text) =>
            text.Replace(QwenPicturePrompt.Markers, "\u0005").Select(c => (int)c).ToArray();
        public string Decode(IEnumerable<int> tokens) => string.Concat(tokens.Select(t => (char)t));
        public byte[] DecodeBytes(int token) => [(byte)token];
    }
}
