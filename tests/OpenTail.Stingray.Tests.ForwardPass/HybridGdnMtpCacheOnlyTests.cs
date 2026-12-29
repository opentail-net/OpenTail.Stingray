using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using System.Runtime.InteropServices;
using Xunit;

namespace OpenTail.Stingray.Tests.ForwardPass;

public sealed class HybridGdnMtpCacheOnlyTests : HeavyTestBase
{
    [Fact]
    public void GreedyDraftDecodingMatchesFullHeadCacheReplay()
    {
        string? path = ModelLocator.FindDeep("Qwen3.5-4B-MTP-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen3.5 4B MTP checkpoint is absent");
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new CpuBackend();
        using var pass = new HybridGdnForwardPass(model, backend, hp);
        int[] prompt = tokenizer.Encode("Explain briefly why the seasons change, and include a simple example for a young reader.").ToArray();

        (int[] Tokens, long Drafted, long Accepted) Run(bool cacheOnly)
        {
            pass.ResetCache();
            float[] last = pass.Prefill(prompt).ToArray();
            if (cacheOnly) pass.PrefillMtp(prompt, 0);
            else
            {
                var zero = new float[hp.EmbeddingDim];
                for (int i = 0; i < prompt.Length; i++)
                    _ = pass.MtpForward(prompt[i], i, i == 0 ? zero : pass.HiddenAt(i - 1));
            }
            var decoder = new MtpDecoder(cacheOnly ? pass : new FullHeadReplayPass(pass));
            decoder.Initialize(prompt.Length, last);
            var emitted = new List<int>();
            decoder.Decode(32, ReadOnlySpan<int>.Empty, emitted.Add, pMin: 1f, draftN: 3);
            return (emitted.ToArray(), decoder.TotalDraftsEmitted, decoder.TotalDraftsAccepted);
        }

        var expected = Run(false);
        var actual = Run(true);
        Assert.Equal(expected.Tokens, actual.Tokens);
        Assert.Equal(expected.Drafted, actual.Drafted);
        Assert.Equal(expected.Accepted, actual.Accepted);
        Assert.True(actual.Drafted > actual.Accepted, "The fixture must exercise a rejected draft.");
    }

    [Fact]
    public void CacheOnlyReplayAndRollbackMatchFullHead()
    {
        string? path = ModelLocator.FindDeep("Qwen3.5-4B-MTP-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen3.5 4B MTP checkpoint is absent");
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new CpuBackend();
        using var pass = new HybridGdnForwardPass(model, backend, hp);
        Assert.True(pass.HasMtpHead);
        int[] prompt = tokenizer.Encode("The quick brown fox jumps over the lazy dog and returns home.").ToArray();
        pass.Prefill(prompt);
        float[][] hidden = Enumerable.Range(0, prompt.Length).Select(i => pass.HiddenAt(i).ToArray()).ToArray();
        var zero = new float[hp.EmbeddingDim];

        List<float[]> Run(bool cacheOnly, bool suffix, bool rewind)
        {
            pass.MtpResetCache();
            for (int i = 0; i < prompt.Length; i++)
            {
                float[] previous = i == 0 ? zero : hidden[i - 1];
                if (cacheOnly && (!suffix || i >= 3)) pass.MtpAdvanceCache(prompt[i], i, previous);
                else _ = pass.MtpForward(prompt[i], i, previous);
            }
            if (rewind)
            {
                pass.MtpTruncateTo(prompt.Length - 2);
                for (int i = prompt.Length - 2; i < prompt.Length; i++)
                {
                    if (cacheOnly) pass.MtpAdvanceCache(prompt[i], i, hidden[i - 1]);
                    else _ = pass.MtpForward(prompt[i], i, hidden[i - 1]);
                }
            }
            var rows = new List<float[]>();
            for (int i = 0; i < 3; i++)
                rows.Add(pass.MtpForward(prompt[i], prompt.Length + i, hidden[^1]).ToArray());
            return rows;
        }

        foreach (bool suffix in new[] { false, true })
        foreach (bool rewind in new[] { false, true })
        {
            var full = Run(false, suffix, rewind);
            var cached = Run(true, suffix, rewind);
            for (int i = 0; i < full.Count; i++)
                Assert.True(MemoryMarshal.AsBytes(full[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(cached[i].AsSpan())));
        }

        pass.MtpResetCache();
        Assert.Throws<InvalidOperationException>(() => pass.MtpAdvanceCache(prompt[0], 1, zero));
        Assert.Throws<ArgumentException>(() => pass.MtpAdvanceCache(prompt[0], 0, Array.Empty<float>()));

        pass.MtpResetCache();
        _ = pass.MtpForward(prompt[0], 0, zero);
        float[] previousHead = pass.MtpLastHidden.ToArray();
        pass.MtpAdvanceCache(prompt[1], 1, hidden[0]);
        Assert.True(MemoryMarshal.AsBytes(previousHead.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(pass.MtpLastHidden)));

        pass.MtpResetCache();
        for (int i = 0; i < prompt.Length; i++)
            _ = pass.MtpForward(prompt[i], i, i == 0 ? zero : hidden[i - 1]);
        float[] reference = pass.MtpForward(prompt[0], prompt.Length, hidden[^1]).ToArray();
        pass.MtpResetCache();
        pass.PrefillMtp(prompt, 0);
        float[] actual = pass.MtpForward(prompt[0], prompt.Length, hidden[^1]).ToArray();
        Assert.True(MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));

        pass.MtpResetCache();
        for (int i = 0; i < 3; i++) _ = pass.MtpForward(prompt[i], i, i == 0 ? zero : hidden[i - 1]);
        pass.PrefillMtp(prompt.Skip(3).ToArray(), 3);
        actual = pass.MtpForward(prompt[0], prompt.Length, hidden[^1]).ToArray();
        Assert.True(MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
    }

    private sealed class FullHeadReplayPass(HybridGdnForwardPass pass) : IForwardPass
    {
        private IForwardPass Inner => pass;
        public int VocabSize => pass.VocabSize;
        public int MaxSeqLen => pass.MaxSeqLen;
        public bool HasMtpHead => pass.HasMtpHead;
        public bool SupportsBatchVerify => pass.SupportsBatchVerify;
        public int MaxBatchVerifyTokens => pass.MaxBatchVerifyTokens;
        public int MtpHistoryLimit => Inner.MtpHistoryLimit;
        public ReadOnlySpan<float> LastHidden => pass.LastHidden;
        public ReadOnlySpan<float> MtpLastHidden => pass.MtpLastHidden;
        public ReadOnlySpan<float> Forward(int token, int position) => pass.Forward(token, position);
        public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0) => pass.Prefill(tokens, startPos);
        public ReadOnlySpan<float> MtpForward(int token, int position, ReadOnlySpan<float> previous) => pass.MtpForward(token, position, previous);
        public ReadOnlySpan<float> HiddenAt(int position) => pass.HiddenAt(position);
        public float[][] BatchVerify(int[] tokens, int startPos) => pass.BatchVerify(tokens, startPos);
        public void RestoreBatchSnapshot(int length) => pass.RestoreBatchSnapshot(length);
        public void MtpTruncateTo(int length) => pass.MtpTruncateTo(length);
        public void TruncateTo(int length) => pass.TruncateTo(length);
        public void ResetCache() => pass.ResetCache();
        public void Dispose() { }
    }
}
