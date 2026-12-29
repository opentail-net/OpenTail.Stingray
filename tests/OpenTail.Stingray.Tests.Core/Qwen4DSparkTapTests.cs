using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4DSparkTapTests
{
    private sealed class ScriptedDraft(int tapDim, int vocabSize, int start, int[] expected) : IDSparkDraft
    {
        public int BlockSize => 2;
        public int VocabSize => vocabSize;
        public int TapDim => tapDim;
        public int ContextLength { get; private set; }
        public int MaxContext => 4096;
        public void AppendContext(ReadOnlySpan<float> taps, int startPos, int count)
        {
            Assert.Equal(ContextLength, startPos);
            Assert.Equal(count * TapDim, taps.Length);
            ContextLength += count;
        }
        public DSparkProposal ProposeBlock(int anchorToken, int anchorPos)
        {
            Assert.Equal(ContextLength, anchorPos);
            int index = anchorPos - start + 1;
            int first = index < expected.Length ? expected[index] : 0;
            if (anchorPos == start) first = (first + 1) % VocabSize;
            int second = index + 1 < expected.Length ? expected[index + 1] : 0;
            return new DSparkProposal([first, second], [1f, 1f]);
        }
        public void TruncateContext(int length) => ContextLength = length;
        public void ResetContext() => ContextLength = 0;
        public void Dispose() { }
    }

    private static int Greedy(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    private static double Relative(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double error = 0, norm = 0;
        for (int i = 0; i < a.Length; i++) { error += Math.Pow(a[i] - b[i], 2); norm += (double)a[i] * a[i]; }
        return Math.Sqrt(error / norm);
    }

    [Fact]
    public void CheckpointTapsMatchSequentialAndBatchRollback()
    {
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3, 7]);
        Assert.True(pass.HiddenTapDim > 0);
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("A short test of the target residual stream.").ToArray();
        var expected = new float[tokens.Length][];
        for (int i = 0; i < tokens.Length; i++)
        {
            pass.Forward(tokens[i], i);
            expected[i] = pass.HiddenTapsAt(i).ToArray();
            Assert.Equal(pass.HiddenTapDim, expected[i].Length);
        }
        pass.ResetCache();
        pass.BatchVerify(tokens, 0);
        for (int i = 0; i < tokens.Length; i++)
            Assert.True(Relative(expected[i], pass.HiddenTapsAt(i)) < 0.00001, $"position {i} relative {Relative(expected[i], pass.HiddenTapsAt(i)):G6}");
        pass.RestoreBatchSnapshot(2);
        pass.Forward(tokens[2], 2);
        Assert.True(Relative(expected[2], pass.HiddenTapsAt(2)) < 0.00001);
    }

    [Fact]
    public void CheckpointPictureTapsUseLogicalPositions()
    {
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        const int n = 4;
        int width = hp.EmbedDim;
        float[] embeddings = Enumerable.Range(0, n * width).Select(i => MathF.Sin(i * 0.13f) * 0.1f).ToArray();
        int[] ids = [1, 1, 1, 1], t = [5, 5, 6, 6], y = [5, 6, 5, 6], x = [5, 6, 5, 6];
        pass.Forward(2, 0);
        pass.ForwardImageChunk(embeddings, ids, t, y, x, pass.DefaultSequence);
        var expected = Enumerable.Range(1, n).Select(i => pass.HiddenTapsAt(i).ToArray()).ToArray();
        pass.ResetCache();
        pass.ReadPicturesTokenByToken = true;
        pass.Forward(2, 0);
        pass.ForwardImageChunk(embeddings, ids, t, y, x, pass.DefaultSequence);
        for (int i = 0; i < n; i++)
            Assert.True(Relative(expected[i], pass.HiddenTapsAt(i + 1)) < 0.0001, $"position {i + 1} relative {Relative(expected[i], pass.HiddenTapsAt(i + 1)):G6}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CheckpointMediaDraftRejectAndAcceptMatchGreedy(bool audio)
    {
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        const int n = 4, promptLength = n + 2;
        float[] embeddings = Enumerable.Range(0, n * hp.EmbedDim).Select(i => MathF.Sin(i * 0.13f) * 0.1f).ToArray();
        void Prefill()
        {
            pass.ResetCache();
            pass.Forward(2, 0);
            if (audio)
            {
                for (int i = 0; i < n; i++)
                    pass.ForwardEmbedding(embeddings.AsSpan(i * hp.EmbedDim, hp.EmbedDim), i + 1);
            }
            else
            {
                pass.ForwardImageChunk(embeddings, [1, 1, 1, 1], [5, 5, 6, 6], [5, 6, 5, 6], [5, 6, 5, 6], pass.DefaultSequence);
                pass.DefaultSequence.RopeDelta = 3;
            }
        }
        Prefill();
        var logits = pass.Forward(3, promptLength - 1).ToArray();
        int[] expected = new int[4];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = Greedy(logits);
            logits = pass.Forward(expected[i], promptLength + i).ToArray();
        }
        Prefill();
        logits = pass.Forward(3, promptLength - 1).ToArray();
        using var draft = new ScriptedDraft(pass.HiddenTapDim, pass.VocabSize, promptLength, expected);
        var decoder = new DSparkDecoder(pass, draft);
        decoder.Initialize(promptLength, logits);
        List<int> actual = [];
        decoder.Decode(expected.Length, [], actual.Add);
        Assert.Equal(expected, actual.ToArray());
        Assert.True(decoder.TotalDraftsAccepted > 0);
        Assert.True(decoder.TotalDraftsEmitted > decoder.TotalDraftsAccepted);
    }

    [Fact]
    public void CheckpointAudioEmbeddingsMtpReplayMatchesGreedy()
    {
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        float[] soft = Enumerable.Range(0, 2 * hp.EmbedDim).Select(i => MathF.Sin(i * 0.13f) * 0.1f).ToArray();
        void Prefill()
        {
            pass.ResetCache();
            pass.Forward(2, 0);
            pass.ForwardEmbedding(soft.AsSpan(0, hp.EmbedDim), 1);
            pass.ForwardEmbedding(soft.AsSpan(hp.EmbedDim, hp.EmbedDim), 2);
        }
        Prefill();
        var logits = pass.Forward(3, 3).ToArray();
        int[] expected = new int[4];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = Greedy(logits);
            logits = pass.Forward(expected[i], 4 + i).ToArray();
        }
        Prefill();
        logits = pass.Forward(3, 3).ToArray();
        pass.PrefillMtp([2, 0, 0, 3], 0);
        var decoder = new MtpDecoder(pass);
        decoder.Initialize(4, logits);
        List<int> actual = [];
        decoder.Decode(expected.Length, [], actual.Add, pMin: 1f, draftN: 1);
        Assert.Equal(expected, actual.ToArray());
    }
}
