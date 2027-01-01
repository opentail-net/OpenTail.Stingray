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

    private sealed class RecordingDraft(int tapDim, int vocabSize) : IDSparkDraft
    {
        public int BlockSize => 2;
        public int VocabSize => vocabSize;
        public int TapDim => tapDim;
        public int MaxContext => 4096;
        public int ContextLength { get; private set; }
        public int Proposals { get; private set; }
        public int InitialRows { get; private set; }
        public bool CaptureRows { get; set; }
        private readonly List<float> _rows = [];
        public float[]? FirstProposalRows { get; private set; }
        public void AppendContext(ReadOnlySpan<float> taps, int startPos, int count)
        {
            Assert.Equal(ContextLength, startPos);
            Assert.Equal(count * TapDim, taps.Length);
            for (int row = 0; row < count; row++)
            {
                bool nonzero = false;
                foreach (float value in taps.Slice(row * TapDim, TapDim))
                {
                    if (!float.IsFinite(value)) throw new InvalidOperationException("Nonfinite tap.");
                    nonzero |= value != 0;
                }
                Assert.True(nonzero, $"Empty tap row at {startPos + row}.");
            }
            if (CaptureRows) _rows.AddRange(taps.ToArray());
            ContextLength += count;
            InitialRows = Math.Max(InitialRows, ContextLength);
        }
        public DSparkProposal ProposeBlock(int anchorToken, int anchorPos)
        {
            Assert.Equal(ContextLength, anchorPos);
            Proposals++;
            if (CaptureRows && FirstProposalRows is null) FirstProposalRows = _rows.ToArray();
            return new([0, 0], [1, 1]);
        }
        public void TruncateContext(int length) => ContextLength = length;
        public void ResetContext() { ContextLength = 0; InitialRows = 0; _rows.Clear(); FirstProposalRows = null; }
        public void Dispose() { }
    }

    [Fact]
    public void HiddenTapRangeCopyProfile()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_DSPARK_TAP_COPY_PROFILE") == "1",
            "Synthetic tap-copy profiling requires explicit opt-in.");
        const int positions = 128, width = 8192;
        using var taps = new HiddenTapBuffer([0, 2, 4, 6], 7, width, positions);
        for (int pos = 0; pos < positions; pos++)
            for (int slot = 0; slot < taps.TapCount; slot++)
                taps.RowSlot(pos, slot).Fill(pos + slot * 0.25f);
        float[] rowCopy = new float[positions * taps.TapDim], rangeCopy = new float[rowCopy.Length];
        void CopyRows()
        {
            for (int pos = 0; pos < positions; pos++)
                taps.At(pos).CopyTo(rowCopy.AsSpan(pos * taps.TapDim, taps.TapDim));
        }
        void CopyRange() => taps.CopyRangeTo(0, positions, rangeCopy);
        CopyRows();
        CopyRange();
        double Measure(Action copy)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            copy();
            return System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        List<double> rows = [], ranges = [];
        for (int i = 0; i < 4; i++)
        {
            if (i % 2 == 0) { rows.Add(Measure(CopyRows)); ranges.Add(Measure(CopyRange)); }
            else { ranges.Add(Measure(CopyRange)); rows.Add(Measure(CopyRows)); }
        }
        Assert.True(rowCopy.AsSpan().SequenceEqual(rangeCopy));
        Console.WriteLine($"Synthetic {rowCopy.Length * sizeof(float) / 1048576} MiB taps: row copies " +
            $"{rows.Average():F3} ms, contiguous copies {ranges.Average():F3} ms (four alternating passes).");
    }

    [Fact]
    public void HiddenTapPrefixCopyPreservesAllSlotsAcrossGrowth()
    {
        using var taps = new HiddenTapBuffer([0, 2], 3, 4, 1024);
        const int positions = 300;
        for (int pos = 0; pos < positions; pos++)
            for (int slot = 0; slot < taps.TapCount; slot++)
                for (int lane = 0; lane < 4; lane++)
                    taps.RowSlot(pos, slot)[lane] = pos * 100 + slot * 10 + lane;
        float[] saved = new float[positions * taps.TapDim];
        taps.CopyPrefixTo(saved, positions);
        float[] range = new float[7 * taps.TapDim];
        taps.CopyRangeTo(253, 7, range);
        Assert.True(range.AsSpan().SequenceEqual(saved.AsSpan(253 * taps.TapDim, range.Length)));
        Assert.Throws<ArgumentOutOfRangeException>(() => taps.CopyRangeTo(positions - 2, 7, range));
        using var restored = new HiddenTapBuffer([0, 2], 3, 4, 1024);
        restored.RestorePrefix(saved, positions);
        for (int pos = 0; pos < positions; pos++)
            Assert.True(taps.At(pos).SequenceEqual(restored.At(pos)), $"position {pos}");
        Assert.Throws<ArgumentOutOfRangeException>(() => taps.CopyPrefixTo(saved, positions + 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => restored.RestorePrefix(saved, positions - 1));
    }

    [Fact]
    public async Task CheckpointEngineMediaDSparkConsumesLogicalTapsAndMatchesPlain()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_DSPARK_MEDIA_ENGINE") == "1",
            "Opt in to the synthetic DSpark media engine check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_DSPARK_MEDIA"));
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var draft = new RecordingDraft(pass.HiddenTapDim, pass.VocabSize);
        engine.AttachDSparkDraft(draft);
        engine.EnableQwenPictures(bytes => new EncodedPicture(
            Enumerable.Range(0, 4 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray(), 2, 2),
            tok.Encode("<|image_pad|>").Single());
        engine.EnableAudioInput(samples => (
            Enumerable.Range(0, 4 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray(), 4),
            new MemoryStream(), tok.Encode("<|vision_start|>").Single(), tok.Encode("<|vision_end|>").Single(),
            tok.Encode("<|image_pad|>").Single(), hp.EmbedDim);
        engine.ConversationCacheBytes = 4L << 30;
        async Task<(string Text, int Prompt)> Read(bool audio, SpecType spec)
        {
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 4, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = spec };
            string prompt = audio ? "<|vision_start|><|image_pad|><|vision_end|> Describe this."
                : "<|image|> Describe this.";
            var chunks = audio ? engine.GenerateAudioChunksAsync(prompt, [[0]], [], sp)
                : engine.GenerateImageChunksAsync(prompt, [[1]], sp);
            var text = new System.Text.StringBuilder();
            int count = 0;
            await foreach (var chunk in chunks)
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
                else if (chunk.Kind == GenerateChunkKind.Usage) count = chunk.PromptTokens;
            return (text.ToString(), count);
        }
        foreach (bool audio in new[] { false, true })
        {
            var plain = await Read(audio, SpecType.None);
            int before = draft.Proposals;
            var speculative = await Read(audio, SpecType.DSpark);
            Assert.Equal(plain.Text, speculative.Text);
            Assert.Equal(plain.Prompt, speculative.Prompt);
            Assert.True(draft.Proposals > before);
            Assert.InRange(draft.InitialRows, speculative.Prompt, speculative.Prompt + 4);
        }
    }

    [Fact]
    public async Task CheckpointAudioDSparkRestoresPrefixTaps()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_DSPARK_AUDIO_PREFIX") == "1",
            "Opt in to the synthetic DSpark audio prefix check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_DSPARK_MEDIA"));
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var draft = new RecordingDraft(pass.HiddenTapDim, pass.VocabSize) { CaptureRows = true };
        engine.AttachDSparkDraft(draft);
        engine.EnableAudioInput(samples => (
            Enumerable.Range(0, 8 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * (1.3f + samples[0]))).ToArray(), 8),
            new MemoryStream(), tok.Encode("<|vision_start|>").Single(), tok.Encode("<|vision_end|>").Single(),
            tok.Encode("<|image_pad|>").Single(), hp.EmbedDim);
        engine.ConversationCacheBytes = 4L << 30;
        const string marker = "<|vision_start|><|image_pad|><|vision_end|>";
        string system = "<|im_start|>system\n" + string.Concat(Enumerable.Range(1, 14)
            .Select(i => $"Rule {i}: keep answers short and state only what you know. ")) + "<|im_end|>\n";
        async Task<(string Text, long Reused, float[] Taps)> Read(float first, float second, SpecType spec)
        {
            long before = engine.PrefillTokensReused;
            var text = new System.Text.StringBuilder();
            string prompt = system + "<|im_start|>user\n" + marker + marker +
                " Describe the clips.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 2, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = spec };
            await foreach (var chunk in engine.GenerateAudioChunksAsync(prompt, [[first], [second]], [], sp))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (text.ToString(), engine.PrefillTokensReused - before, draft.FirstProposalRows ?? []);
        }
        await Read(0, 0, SpecType.None); // Plain requests now save tap-bearing audio prefixes.
        var initial = await Read(0, 0, SpecType.DSpark);
        Assert.True(initial.Reused > 128);
        var warm = await Read(0, 1, SpecType.DSpark);
        Assert.True(warm.Reused > 128 && warm.Reused < initial.Taps.Length / pass.HiddenTapDim);
        var changed = await Read(2, 1, SpecType.DSpark);
        Assert.Equal(0, changed.Reused);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Read(0, 1, SpecType.DSpark);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, warm.Text);
        Assert.NotEmpty(warm.Taps);
        double rel = Relative(cold.Taps, warm.Taps);
        int width = pass.HiddenTapDim;
        int first = -1;
        for (int i = 0; i < cold.Taps.Length / width; i++)
            if (Relative(cold.Taps.AsSpan(i * width, width), warm.Taps.AsSpan(i * width, width)) >= 0.0001) { first = i; break; }
        Assert.True(rel < 0.0001, $"relative={rel:G6}, first differing row={first}, reused={warm.Reused}");
    }

    [Fact]
    public async Task CheckpointTextBankDSparkRestoresTapsAfterAnotherRequest()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_DSPARK_TEXT_PREFIX") == "1",
            "Opt in to the checkpoint text-bank DSpark check.");
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var draft = new RecordingDraft(pass.HiddenTapDim, pass.VocabSize) { CaptureRows = true };
        engine.AttachDSparkDraft(draft);
        engine.ConversationCacheBytes = 4L << 30;
        const string first = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n";
        const string other = "<|im_start|>user\nWrite a short poem about rain.<|im_end|>\n<|im_start|>assistant\n";
        async Task<(string Text, long Reused, float[] Taps)> Read(string prompt, SpecType spec, int count)
        {
            long before = engine.PrefillTokensReused;
            var text = new System.Text.StringBuilder();
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = count, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = spec };
            await foreach (var chunk in engine.GenerateChunksAsync(prompt, sp))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (text.ToString(), engine.PrefillTokensReused - before, draft.FirstProposalRows ?? []);
        }
        var initial = await Read(first, SpecType.None, 1);
        Assert.True(engine.ConversationCacheEntries > 0, "The first request did not save a conversation.");
        string extended = first + initial.Text + " more";
        int[] firstTokens = tok.Encode(first).ToArray(), extendedTokens = tok.Encode(extended).ToArray();
        Assert.True(extendedTokens.AsSpan(0, firstTokens.Length).SequenceEqual(firstTokens));
        await Read(other, SpecType.None, 1); // Overwrite the live tap rows.
        var warm = await Read(extended, SpecType.DSpark, 2);
        Assert.InRange(warm.Reused, firstTokens.Length - 1, long.MaxValue);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Read(extended, SpecType.DSpark, 2);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, warm.Text);
        Assert.NotEmpty(warm.Taps);
        Assert.True(Relative(cold.Taps, warm.Taps) < 0.0001);
    }

    [Fact]
    public async Task CheckpointPictureDSparkRestoresPrefixTaps()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_DSPARK_PICTURE_PREFIX") == "1",
            "Opt in to the synthetic DSpark picture prefix check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_DSPARK_MEDIA"));
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var draft = new RecordingDraft(pass.HiddenTapDim, pass.VocabSize) { CaptureRows = true };
        engine.AttachDSparkDraft(draft);
        engine.EnableQwenPictures(bytes =>
        {
            int nx = bytes[0] == 1 ? 14 : 2, ny = bytes[0] == 1 ? 10 : 2;
            return new EncodedPicture(Enumerable.Range(0, nx * ny * hp.EmbedDim)
                .Select(i => 0.02f * MathF.Sin(i * (1.3f + bytes[0]))).ToArray(), nx, ny);
        }, tok.Encode("<|image_pad|>").Single());
        engine.ConversationCacheBytes = 4L << 30;
        async Task<(string Text, long Reused, float[] Taps)> Read(byte first, byte second, SpecType spec = SpecType.DSpark)
        {
            long before = engine.PrefillTokensReused;
            var text = new System.Text.StringBuilder();
            const string prompt = "<|im_start|>user\n<|image|>Compare with <|image|>What differs?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 2, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = spec };
            await foreach (var chunk in engine.GenerateImageChunksAsync(prompt, [[first], [second]], sp))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (text.ToString(), engine.PrefillTokensReused - before, draft.FirstProposalRows ?? []);
        }
        var initial = await Read(1, 2, SpecType.None);
        await Read(1, 3, SpecType.None); // Establish a tap-bearing snapshot at the shared first-picture boundary.
        var warm = await Read(1, 4);
        Assert.Equal(0, initial.Reused);
        Assert.InRange(warm.Reused, 140, long.MaxValue);
        var changed = await Read(5, 4);
        Assert.True(changed.Reused < 140);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Read(1, 4);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, warm.Text);
        Assert.NotEmpty(warm.Taps);
        Assert.True(Relative(cold.Taps, warm.Taps) < 0.0001);
    }

    [Fact]
    public async Task CheckpointVideoDSparkRestoresChunkTaps()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_DSPARK_VIDEO_PREFIX") == "1",
            "Opt in to the synthetic DSpark video prefix check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_DSPARK_MEDIA"));
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, Qwen4ExpTensorSet.Load(model, hp, layers));
        pass.EnableHiddenTaps([0, 3]);
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var draft = new RecordingDraft(pass.HiddenTapDim, pass.VocabSize) { CaptureRows = true };
        engine.AttachDSparkDraft(draft);
        engine.EnableQwenPictures(_ => throw new InvalidOperationException(), tok.Encode("<|image_pad|>").Single());
        engine.EnableQwenVideoProjection(1, (video, a, b) => new EncodedPicture(
            Enumerable.Range(0, 144 * hp.EmbedDim)
                .Select(i => 0.02f * MathF.Sin(i * (1.3f + video.FramesChw[a][0] + video.FramesChw[b][0]))).ToArray(), 12, 12));
        engine.ConversationCacheBytes = 4L << 30;
        float[] Frame(float value) => Enumerable.Repeat(value, 3 * 12 * 12).ToArray();
        async Task<(string Text, long Reused, float[] Taps)> Read(float first, float last, SpecType spec = SpecType.DSpark)
        {
            long before = engine.PrefillTokensReused;
            var text = new System.Text.StringBuilder();
            var video = new QwenVideoInput([Frame(first), Frame(first), Frame(last)], 12, 4);
            const string prompt = "<|im_start|>user\n<|video_pad|> Describe the video.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 2, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = spec };
            await foreach (var chunk in engine.GenerateVideoChunksAsync(prompt, [video], sp))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (text.ToString(), engine.PrefillTokensReused - before, draft.FirstProposalRows ?? []);
        }
        var initial = await Read(0, 0, SpecType.None);
        await Read(0, 1, SpecType.None); // Establish a tap-bearing shared temporal chunk boundary.
        var warm = await Read(0, 2);
        Assert.Equal(0, initial.Reused);
        Assert.InRange(warm.Reused, 144, long.MaxValue);
        var changed = await Read(1, 2);
        Assert.True(changed.Reused < 144);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Read(0, 2);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, warm.Text);
        Assert.NotEmpty(warm.Taps);
        Assert.True(Relative(cold.Taps, warm.Taps) < 0.0001);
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
        using (var saved = pass.SaveConversationWithTaps(long.MaxValue))
        {
            Assert.NotNull(saved);
            using var exact = pass.SaveConversationWithTaps(saved!.Bytes);
            Assert.NotNull(exact);
            Assert.Equal(saved.Bytes, exact!.Bytes);
            Assert.Null(pass.SaveConversationWithTaps(saved.Bytes - 1));
        }
        using (var plain = pass.SaveConversation())
        {
            using var exact = pass.SaveConversationWithinBudget(plain.Bytes);
            Assert.NotNull(exact);
            Assert.Equal(plain.Bytes, exact!.Bytes);
            Assert.Null(pass.SaveConversationWithinBudget(plain.Bytes - 1));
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
