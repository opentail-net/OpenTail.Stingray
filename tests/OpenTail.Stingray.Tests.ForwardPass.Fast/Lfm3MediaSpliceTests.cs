using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

public sealed class Lfm3MediaSpliceTests
{
    private const string Png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task MixedMedia_PreservesOrderAndDoesNotBankSoftTokens(bool audioFirst)
    {
        var pass = new RecordingPass();
        using var engine = new InferenceEngine(pass, new Tokenizer(), "test", -1, -1);
        engine.EnableImageInput(new Image(), 4, 5, 6);
        engine.EnableAudioInput(_ => ([10, 11, 12, 13], 2), new NoopOwner(), 1, 2, 3, 2);
        var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 1 };
        string prompt = audioFirst ? "audio-first" : "image-first";
        int usage = 0;
        await foreach (var chunk in engine.GenerateAudioChunksAsync(prompt, [[0.25f]], [Convert.FromBase64String(Png)], sp))
            if (chunk.Kind == GenerateChunkKind.Usage) usage = chunk.PromptTokens;
        Assert.Equal(9, usage);
        (bool Soft, float Value, int Position)[] expected = audioFirst
            ? [(false, 7, 0), (false, 1, 1), (true, 10, 2), (true, 12, 3), (false, 2, 4),
                (false, 4, 5), (true, 20, 6), (false, 5, 7), (false, 8, 8)]
            : [(false, 7, 0), (false, 4, 1), (true, 20, 2), (false, 5, 3), (false, 1, 4),
                (true, 10, 5), (true, 12, 6), (false, 2, 7), (false, 8, 8)];
        Assert.Equal(expected, pass.Events.ToArray());

        // The next text turn shares ordinary tokens with the media prompt. Its KV must start fresh.
        pass.Events.Clear();
        await foreach (var _ in engine.GenerateChunksAsync("text", sp)) { }
        Assert.Equal(new[] { (false, 7f, 0), (false, 8f, 1) }, pass.Events.ToArray());
    }

    [Fact]
    public async Task AudioCountMismatch_IsRejectedBeforeProjection()
    {
        var pass = new RecordingPass();
        using var engine = new InferenceEngine(pass, new Tokenizer(), "test", -1, -1);
        int projections = 0;
        engine.EnableAudioInput(_ => { projections++; return ([10, 11], 1); }, new NoopOwner(), 1, 2, 3, 2);
        await Assert.ThrowsAsync<InvalidOperationException>(async () =>
        {
            await foreach (var _ in engine.GenerateAudioChunksAsync("audio-first", [[1], [2]], [],
                new SamplingParams { Temperature = 0, MaxNewTokens = 1 })) { }
        });
        Assert.Equal(0, projections);
        Assert.Empty(pass.Events);
    }

    private sealed class Tokenizer : ITokenizer
    {
        public int VocabSize => 9;
        public int BosTokenId => -1;
        public int EosTokenId => 0;
        public int UnknownTokenId => -1;
        public int PadTokenId => -1;
        public bool AddBosToken => false;
        public IReadOnlyList<int> Encode(string text) => text switch
        {
            "audio-first" => [7, 1, 3, 2, 6, 8],
            "image-first" => [7, 6, 1, 3, 2, 8],
            _ => [7, 8],
        };
        public string Decode(IEnumerable<int> tokens) => "";
        public byte[] DecodeBytes(int token) => [];
    }

    private sealed class RecordingPass : IForwardPass
    {
        private readonly float[] _logits = [10, -10, -10, -10, -10, -10, -10, -10, -10];
        public List<(bool Soft, float Value, int Position)> Events { get; } = [];
        public int VocabSize => _logits.Length;
        public int MaxSeqLen => 128;
        public bool SupportsEmbeddingInput => true;
        public bool SupportsPartialRewind => true;
        public ReadOnlySpan<float> Forward(int token, int position)
        {
            Events.Add((false, token, position));
            return _logits;
        }
        public ReadOnlySpan<float> ForwardEmbedding(ReadOnlySpan<float> embedding, int position)
        {
            Events.Add((true, embedding[0], position));
            return _logits;
        }
        public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0)
        {
            for (int i = 0; i < tokens.Count; i++) Forward(tokens[i], startPos + i);
            return _logits;
        }
        public void ResetCache() { }
        public void TruncateTo(int length) { }
        public void Dispose() { }
    }

    private sealed class Image : IVisionEmbedder
    {
        public string ProjectorType => "test";
        public int EmbeddingDim => 2;
        public int ImageWidth => 1;
        public int ImageHeight => 1;
        public string ImageOpenMarker => "open";
        public string ImageCloseMarker => "close";
        public string PlaceholderMarker => "image";
        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            tokenCount = 1;
            return [20, 21];
        }
        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            tokenCount = 1;
            return [20, 21];
        }
        public void Dispose() { }
    }

    private sealed class NoopOwner : IDisposable { public void Dispose() { } }
}
