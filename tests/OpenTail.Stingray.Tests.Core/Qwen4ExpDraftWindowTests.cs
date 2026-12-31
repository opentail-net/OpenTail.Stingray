using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>35B Q4_K_M, in-file MTP. Skip explicitly when the checkpoint is absent.</summary>
public sealed class Qwen4ExpDraftWindowTests
{
    private const string Text = "The printing press was one of the most important inventions in history.";
    private const string DecodeText = Text + " Johannes Gutenberg developed movable type in Mainz.";

    private static GgufModel OpenModel()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path != null, "Qwen4-35B-A3B Q4_K_M checkpoint required.");
        return GgufModel.Open(path!);
    }

    private static Qwen4ExpForwardPass CreatePass(GgufModel model, int history = 256, int context = 0)
    {
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors, context, history);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        return pass;
    }

    [Fact]
    public void AudioAdvanceWithoutLogits_PreservesTrunkAndDraftHistory()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] audio = Enumerable.Range(0, 2 * hp.EmbedDim)
            .Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        pass.Forward(10, 0);
        pass.ForwardEmbedding(audio.AsSpan(0, hp.EmbedDim), 1);
        pass.ForwardEmbedding(audio.AsSpan(hp.EmbedDim), 2);
        float[] expected = pass.Forward(11, 3).ToArray();
        float[][] history = Enumerable.Range(0, 4).Select(i => pass.HiddenAt(i).ToArray()).ToArray();
        pass.PrefillMtp([10, 0, 0, 11]);
        float[] draft = pass.MtpForward(12, 4, pass.LastHidden).ToArray();

        pass.ResetCache();
        pass.Forward(10, 0);
        pass.AdvanceEmbedding(audio.AsSpan(0, hp.EmbedDim), 1);
        pass.AdvanceEmbedding(audio.AsSpan(hp.EmbedDim), 2);
        Assert.True(pass.Forward(11, 3).SequenceEqual(expected));
        for (int i = 0; i < history.Length; i++) Assert.True(pass.HiddenAt(i).SequenceEqual(history[i]));
        pass.PrefillMtp([10, 0, 0, 11]);
        Assert.True(pass.MtpForward(12, 4, pass.LastHidden).SequenceEqual(draft));
    }

    [Fact]
    public void PictureResiduals_AreRecordedAtLogicalPositionsForMtpReplay()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] picture = new float[2 * hp.EmbedDim];
        foreach (bool tokenMajor in new[] { false, true })
        {
            pass.ResetCache();
            pass.ReadPicturesTokenByToken = tokenMajor;
            pass.Forward(10, 0);
            pass.ForwardImageChunk(picture, [1, 1], [1, 1], [1, 1], [1, 2], pass.DefaultSequence, recordMtp: true);
            pass.Forward(11, 3);
            for (int i = 0; i < 4; i++) Assert.False(pass.HiddenAt(i).IsEmpty);
            pass.PrefillMtp([10, 1, 1, 11]);
            Assert.Equal(4, pass.MtpCacheLength);
            Assert.False(pass.MtpForward(12, 4, pass.LastHidden).IsEmpty);
        }
    }

    [Fact]
    public void PictureDraftReplay_SurvivesConversationRestoreWithRotaryOffset()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] picture = Enumerable.Range(0, 4 * hp.EmbedDim)
            .Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        pass.Forward(10, 0);
        pass.ForwardImageChunk(picture, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2],
            pass.DefaultSequence, recordMtp: true);
        // Four logical picture tokens occupy two rotary positions.
        pass.DefaultSequence.RopeDelta = -2;
        pass.PrefillMtp([10, 1, 1, 1, 1]);
        using var saved = pass.SaveConversation();
        Assert.Equal(5, saved.Length);

        (float[] Main, float[] Draft) Continue()
        {
            float[] main = pass.Forward(11, 5).ToArray();
            pass.PrefillMtp([11], 5);
            float[] draft = pass.MtpForward(12, 6, pass.LastHidden).ToArray();
            return (main, draft);
        }

        var reference = Continue();
        pass.ResetCache();
        pass.RestoreConversation(saved);
        Assert.Equal(-2, pass.DefaultSequence.RopeDelta);
        Assert.Equal(5, pass.MtpCacheLength);
        var restored = Continue();
        Assert.Equal(reference.Main, restored.Main);
        Assert.Equal(reference.Draft, restored.Draft);
    }

    [Fact]
    public void VideoFramePairDraftReplay_RestoresLogicalAndRotaryPositions()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] first = Enumerable.Range(0, 4 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        float[] second = first.Select(v => -v).ToArray();
        int[] replay = [10, 1, 1, 1, 1, 11, 12, 1, 1, 1, 1, 13];

        void ReadVideo()
        {
            int position = 0;
            void Text(int token) => pass.Forward(token, position++);
            void FramePair(float[] soft)
            {
                position = QwenPicturePrompt.Forward(pass, new EncodedPicture(soft, 2, 2),
                    position, 1, pass.DefaultSequence, recordMtp: true);
            }
            Text(10);
            FramePair(first);
            Text(11);
            Text(12);
            FramePair(second);
            Text(13);
            Assert.Equal(replay.Length - 4, position);
            pass.DefaultSequence.RopeDelta = position - replay.Length;
        }

        (float[] Main, float[] Draft) Continue(int token)
        {
            float[] main = pass.Forward(token, replay.Length).ToArray();
            pass.PrefillMtp([.. replay, token]);
            Assert.Equal(replay.Length + 1, pass.MtpCacheLength);
            return (main, pass.MtpForward(15, replay.Length + 1, pass.LastHidden).ToArray());
        }

        ReadVideo();
        using var saved = pass.SaveConversation();
        Assert.True(pass.CanReplayMtpPrefix(saved));
        _ = Continue(14);
        pass.ResetCache();
        pass.RestoreConversation(saved);
        Assert.Equal(-4, pass.DefaultSequence.RopeDelta);
        var restored = Continue(16);
        pass.ResetCache();
        ReadVideo();
        var cold = Continue(16);
        Assert.Equal(cold.Main, restored.Main);
        Assert.Equal(cold.Draft, restored.Draft);
    }

    [Fact]
    public void PicturePrefixSavedBeforeHeadReplay_CanResumeDifferentTextAndRebuildDraftCache()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] picture = Enumerable.Range(0, 4 * hp.EmbedDim)
            .Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();

        void ReadPicture()
        {
            pass.Forward(10, 0);
            pass.ForwardImageChunk(picture, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2],
                pass.DefaultSequence, recordMtp: true);
            pass.DefaultSequence.RopeDelta = -2;
        }

        (float[] Main, float[] Draft) Continue(int token)
        {
            float[] main = pass.Forward(token, 5).ToArray();
            // A shared prefix can be saved during trunk prefill, before the head has read it.
            Assert.Equal(0, pass.MtpCacheLength);
            pass.PrefillMtp([10, 1, 1, 1, 1, token]);
            Assert.Equal(6, pass.MtpCacheLength);
            return (main, pass.MtpForward(12, 6, pass.LastHidden).ToArray());
        }

        ReadPicture();
        using var saved = pass.SaveConversation();
        Assert.Equal(5, saved.Length);
        _ = Continue(11);

        pass.ResetCache();
        pass.RestoreConversation(saved);
        Assert.Equal(-2, pass.DefaultSequence.RopeDelta);
        var restored = Continue(13);

        pass.ResetCache();
        ReadPicture();
        var cold = Continue(13);
        Assert.Equal(cold.Main, restored.Main);
        Assert.Equal(cold.Draft, restored.Draft);
    }

    [Fact]
    public void PicturePrefixReuse_RejectsCappedHistoryAndAlreadyReplayedHead()
    {
        using var model = OpenModel();
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] picture = new float[4 * hp.EmbedDim];

        foreach (int cap in new[] { 4, 8 })
        {
            using var pass = CreatePass(model, history: cap);
            pass.Forward(10, 0);
            pass.ForwardImageChunk(picture, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2],
                pass.DefaultSequence, recordMtp: true);
            using var beforeReplay = pass.SaveConversation();
            Assert.Equal(cap >= 5, pass.CanReplayMtpPrefix(beforeReplay));

            if (cap >= 5)
            {
                pass.DefaultSequence.RopeDelta = -2;
                using var positioned = pass.SaveConversation();
                Assert.True(pass.CanReplayMtpPrefix(positioned));
                pass.DefaultSequence.RopeDelta = 0;
                pass.PrefillMtp([10, 1, 1, 1, 1]);
                using var afterReplay = pass.SaveConversation();
                Assert.False(pass.CanReplayMtpPrefix(afterReplay));
            }
        }
    }

    [Fact]
    public void MediaDraftAcceptance_MatchesPlainGreedy()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MEDIA_MTP_METRICS") == "1",
            "Opt in to the checkpoint media draft acceptance check.");
        using var model = OpenModel();
        using var pass = CreatePass(model);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        float[] soft = Enumerable.Range(0, 4 * hp.EmbedDim)
            .Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        const int count = 16;

        foreach (bool picture in new[] { true, false })
        {
            int[] replay = picture ? [10, 1, 1, 1, 1, 11] : [10, 0, 0, 11];
            float[] Prefill()
            {
                pass.ResetCache();
                pass.Forward(10, 0);
                if (picture)
                {
                    pass.ForwardImageChunk(soft, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2],
                        pass.DefaultSequence, recordMtp: true);
                    pass.DefaultSequence.RopeDelta = -2;
                }
                else
                    for (int i = 0; i < 2; i++) pass.ForwardEmbedding(soft.AsSpan(i * hp.EmbedDim, hp.EmbedDim), i + 1);
                return pass.Forward(11, replay.Length - 1).ToArray();
            }

            float[] logits = Prefill();
            int[] expected = new int[count];
            var timer = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < count; i++)
            {
                expected[i] = Sampler.Greedy(logits);
                if (i + 1 < count) logits = pass.Forward(expected[i], replay.Length + i).ToArray();
            }
            double plainMs = timer.Elapsed.TotalMilliseconds;

            logits = Prefill();
            timer.Restart();
            pass.PrefillMtp(replay);
            double replayMs = timer.Elapsed.TotalMilliseconds;
            var decoder = new MtpDecoder(pass);
            decoder.Initialize(replay.Length, logits);
            List<int> actual = [];
            timer.Restart();
            decoder.Decode(count, [], actual.Add, pMin: 1f, draftN: 1);
            double draftMs = timer.Elapsed.TotalMilliseconds;
            Assert.Equal(expected, actual.ToArray());
            Console.WriteLine($"Media={(picture ? "picture" : "audio")} tokens={count} " +
                $"drafts={decoder.TotalDraftsAccepted}/{decoder.TotalDraftsEmitted} " +
                $"plainMs={plainMs:F1} replayMs={replayMs:F1} draftMs={draftMs:F1}");
        }
    }

    // Use the 35B checkpoint with the in-file head, so this exercises both the
    // recurrent state and hidden history used by production copy verification.
    [Fact]
    public void LongCopy_RollbackBetweenCheckpoints_MatchesFreshPrefix()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        var tok = GgufTokenizer.FromGgufModel(model);
        int[] prompt = tok.Encode(Text).ToArray();
        int[] block = tok.Encode(string.Concat(Enumerable.Repeat(DecodeText, 4))).Take(48).ToArray();
        Assert.Equal(48, block.Length);
        Assert.True(pass.SupportsBatchVerify);
        pass.Prefill(prompt);
        _ = pass.BatchVerifyArgmax(block, prompt.Length); // warm both the checkpoints and the score buffer
        pass.ResetCache();
        pass.Prefill(prompt);
        long start = GC.GetAllocatedBytesForCurrentThread();
        var rows = pass.BatchVerify(block, prompt.Length);
        long fullBytes = GC.GetAllocatedBytesForCurrentThread() - start;
        foreach (int keep in new[] { 2, 24, 46, 47 })
        {
            pass.ResetCache();
            pass.Prefill(prompt);
            start = GC.GetAllocatedBytesForCurrentThread();
            var winners = pass.BatchVerifyArgmax(block, prompt.Length);
            long reducedBytes = GC.GetAllocatedBytesForCurrentThread() - start;
            if (keep == 2) Console.WriteLine($"Verify caller bytes: full={fullBytes}, greedy={reducedBytes}");
            for (int t = 0; t < block.Length; t++)
            {
                int id = Sampler.Greedy(rows[t]);
                Assert.Equal((id, rows[t][id]), winners[t]);
            }
            int end = prompt.Length + keep;
            pass.RestoreBatchSnapshot(end);
            Assert.Equal(end, pass.DefaultSequence.TokensProcessed);
            Assert.Equal(end, pass.MtpHistoryCount);
            float[] hidden = pass.LastHidden.ToArray();
            Assert.True(pass.HiddenAt(end - 1).SequenceEqual(hidden));
            int alternative = block[keep] + 1;
            float[] rolled = pass.Forward(alternative, end).ToArray();
            pass.ResetCache();
            pass.Prefill(prompt);
            var reference = pass.Prefill(block[..keep], prompt.Length);
            Assert.True(reference.SequenceEqual(rows[keep - 1]), $"verified logits at {keep}");
            Assert.True(pass.LastHidden.SequenceEqual(hidden), $"residual at {keep}");
            Assert.True(pass.Forward(alternative, end).SequenceEqual(rolled), $"rollback at {keep}");
        }
    }

    [Fact]
    public void ChunkedReplay_HeadAndTrunkMatchFullHistory_AfterSnapshotAndBankRestore()
    {
        using var model = OpenModel();
        var tok = GgufTokenizer.FromGgufModel(model);
        int[] ids = tok.Encode(string.Concat(Enumerable.Repeat(DecodeText, 6))).Take(90).ToArray();
        Assert.Equal(90, ids.Length);
        using var full = CreatePass(model);
        var logits = full.Prefill(ids).ToArray();
        full.PrefillMtp(ids);
        int next = Sampler.Greedy(logits);
        var draft = full.MtpForward(next, ids.Length, full.LastHidden).ToArray();

        using var pass = CreatePass(model, 64);
        pass.PrefillWithHead(ids[..40], 0, false);
        pass.CaptureSnapshot();
        using var saved = pass.SaveConversation();
        void Continue()
        {
            var actual = pass.PrefillWithHead(ids[40..], 40, true);
            Assert.Equal(1, pass.MtpHistoryCount);
            Assert.True(pass.HiddenAt(40).IsEmpty);
            Assert.True(pass.HiddenAt(89).SequenceEqual(full.HiddenAt(89)));
            Assert.Equal(90, pass.MtpCacheLength);
            Assert.True(actual.AsSpan().SequenceEqual(logits));
            Assert.True(pass.MtpForward(next, ids.Length, pass.LastHidden).SequenceEqual(draft));
        }
        Continue();
        pass.TruncateTo(40);
        Continue();
        pass.ResetCache();
        pass.RestoreConversation(saved);
        Continue();
    }

    [Fact]
    public async Task MixedBatch_WithSmallHistoryAndChunkedPrompts_MatchesPlainAndReusesPrefix()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model, 64);
        var tok = GgufTokenizer.FromGgufModel(model);
        var adapter = new Qwen4ExpBatchedForwardPass(pass, pass.Hyperparameters, pass.NumLayers);
        using var engine = new ContinuousBatchingEngine(adapter, tok, "qwen4exp", maxBatchSize: 2,
            prefillChunkTokens: 31, prefixCacheBytes: 512L << 20);
        string prompt = string.Concat(Enumerable.Repeat(DecodeText, 4)) + " Continue this passage with";
        Assert.True(tok.Encode(prompt).Count > pass.MtpHistoryMaxTokens);
        var greedy = new SamplingParams { Temperature = 0, MaxNewTokens = 12, SpecType = SpecType.Mtp };
        var plain = greedy with { SpecType = SpecType.None };
        async Task<string> Collect(string input, SamplingParams sp)
        {
            var text = new System.Text.StringBuilder();
            await foreach (var chunk in engine.GenerateAsync(input, sp, TestContext.Current.CancellationToken))
                text.Append(chunk);
            return text.ToString();
        }
        var results = await Task.WhenAll(Collect(prompt, greedy), Collect("A prime number is", plain));
        Assert.NotEmpty(results[0]);
        Assert.Equal(results[1], await Collect("A prime number is", plain));
        long reused = engine.PrefillTokensReused;
        Assert.Equal(results[0], await Collect(prompt, greedy));
        Assert.True(engine.PrefillTokensReused > reused);
        using var cold = CreatePass(model, 64);
        using var single = new InferenceEngine(cold, tok, "qwen4exp", -1, -1);
        var expected = new System.Text.StringBuilder();
        await foreach (var chunk in single.GenerateAsync(prompt, plain, TestContext.Current.CancellationToken))
            expected.Append(chunk);
        Assert.Equal(expected.ToString(), results[0]);
        Assert.Equal(0, engine.CommittedKvTokens);
    }

    /// <summary>A reply longer than the context has room for ends at the context limit, with drafts as without them.</summary>
    [Theory]
    [InlineData(0f)]
    [InlineData(0.7f)]
    public async Task LongReply_StopsAtTheContextLimit_WithDrafts(float temperature)
    {
        const int room = 12;
        using var model = OpenModel();
        var tok = GgufTokenizer.FromGgufModel(model);
        int prompt = tok.Encode(DecodeText).Count;
        using var pass = CreatePass(model, context: prompt + room);
        Assert.Equal(prompt + room, pass.MaxSeqLen);
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", -1, -1);

        var plain = await Run(SpecType.None);
        var drafts = await Run(SpecType.Mtp);

        Assert.True(plain.Truncated);
        Assert.True(drafts.Truncated);
        if (temperature == 0f) Assert.Equal(plain.Text, drafts.Text);

        async Task<(string Text, bool Truncated)> Run(SpecType spec)
        {
            var text = new System.Text.StringBuilder();
            bool truncated = false;
            var sp = new SamplingParams { Temperature = temperature, Seed = 3, MaxNewTokens = 60, SpecType = spec };
            await foreach (var chunk in engine.GenerateChunksAsync(DecodeText, sp, TestContext.Current.CancellationToken))
                if (chunk.Kind == GenerateChunkKind.Stop) truncated = chunk.TruncatedByMaxTokens;
                else text.Append(chunk.Text);
            Assert.True(pass.DefaultSequence.TokensProcessed <= pass.MaxSeqLen, $"{spec} read {pass.DefaultSequence.TokensProcessed} tokens");
            return (text.ToString(), truncated);
        }
    }

    /// <summary>
    /// A thinking limit no longer turns drafts off: with it the batcher must close the thinking at the same token as plain
    /// decoding, whatever the limit does to the last block, and answer the same, alone and with a second request beside it.
    /// </summary>
    [Fact]
    public async Task ThinkingLimit_WithDrafts_ClosesWherePlainDecodingDoes()
    {
        using var model = OpenModel();
        using var pass = CreatePass(model);
        var tok = GgufTokenizer.FromGgufModel(model);
        var (think, endThink) = tok.ReasoningTokens;
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var adapter = new Qwen4ExpBatchedForwardPass(pass, Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers), layers);
        using var engine = new ContinuousBatchingEngine(adapter, tok, "qwen4exp", maxBatchSize: 2, thinkTokenId: think,
            endThinkTokenId: endThink);
        const string first = "<|im_start|>user\nWhat is 17 times 23? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n";
        const string second = "<|im_start|>user\nName three prime numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n";

        foreach (int budget in new[] { 1, 2, 9, 10 }) // the close falls after a whole block for some, inside one for others
        {
            var plain = new SamplingParams { Temperature = 0, MaxNewTokens = 26, MaxThinkingTokens = budget, SpecType = SpecType.None };
            var drafts = plain with { SpecType = SpecType.Mtp };
            var expected = await Collect(first, plain);
            var expectedSecond = await Collect(second, plain);
            Assert.NotEmpty(expected.Text);
            Assert.True(tok.Encode(expected.Thinking).Count <= budget, $"thinking ran past the limit of {budget}");

            long blocks = adapter.DraftBlocks;
            Assert.Equal(expected, await Collect(first, drafts));
            Assert.True(adapter.DraftBlocks > blocks, "the request with a thinking limit ran without drafts");
            var together = await Task.WhenAll(Collect(first, drafts), Collect(second, drafts));
            Assert.Equal(expected, together[0]);
            Assert.Equal(expectedSecond, together[1]);
        }

        // Sampled drafts differ from plain draws, but the limit still holds.
        var sampled = await Collect(first, new SamplingParams
            { Temperature = 0.7f, Seed = 5, MaxNewTokens = 26, MaxThinkingTokens = 9, SpecType = SpecType.Mtp });
        Assert.NotEmpty(sampled.Text);
        Assert.True(tok.Encode(sampled.Thinking).Count <= 9);

        async Task<(string Thinking, string Text)> Collect(string input, SamplingParams sp)
        {
            var thinking = new System.Text.StringBuilder();
            var text = new System.Text.StringBuilder();
            await foreach (var chunk in engine.GenerateChunksAsync(input, sp, TestContext.Current.CancellationToken))
                if (chunk.Kind == GenerateChunkKind.Thinking) thinking.Append(chunk.Text);
                else if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (thinking.ToString(), text.ToString());
        }
    }
}
