using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Several conversations in the single-request engine (qwen4exp): turns of two conversations that alternate resume where each
/// left off, a third starts after the system prompt they share, and every reply equals a cold run's. Greedy, with the MTP
/// decoder. Real trunk and shared MTP head; skipped when absent.
/// </summary>
public sealed class Qwen4ExpConversationBankTests
{
    private static string System() => "<|im_start|>system\nYou are a careful assistant. " + string.Concat(Enumerable.Range(1, 14)
        .Select(i => $"Rule {i}: keep answers short and state only what you know. ")) + "<|im_end|>\n";

    private static string User(string text) => $"<|im_start|>user\n{text}<|im_end|>\n";
    private const string Open = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    [Fact]
    public async Task AlternatingConversations_ResumeWhereTheyLeftOff_AndMatchColdRuns()
    {
        string? trunkPath = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(trunkPath is not null, Qwen4ExpTestSupport.RequiredMessage);

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(trunk, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(trunk);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);

        string system = System();
        int systemTokens = tok.Encode(system).Count;
        string a1 = system + User("Name the capital of France."), b1 = system + User("What is 12 times 12?");

        // With the bank: A, B, A again, then a new conversation C.
        engine.ConversationCacheBytes = 4L << 30;
        var replyA1 = await Run(engine, a1);
        var replyB1 = await Run(engine, b1);
        string a2 = a1 + Open + replyA1.Text + "<|im_end|>\n" + User("And of Spain?");
        var replyA2 = await Run(engine, a2);
        string b2 = b1 + Open + replyB1.Text + "<|im_end|>\n" + User("And 13 times 13?");
        var replyB2 = await Run(engine, b2);
        Console.WriteLine($"[BANK] system={systemTokens} reused: A1={replyA1.Reused} B1={replyB1.Reused} A2={replyA2.Reused} B2={replyB2.Reused} entries={engine.ConversationCacheEntries}");

        Assert.Equal(0, replyA1.Reused);
        Assert.Equal(systemTokens, replyB1.Reused);   // a first turn starts after the shared system prompt
        Assert.True(replyA2.Reused > tok.Encode(a1).Count, $"A's second turn reused {replyA2.Reused} tokens");
        Assert.True(replyB2.Reused > tok.Encode(b1).Count, $"B's second turn reused {replyB2.Reused} tokens");

        // Without it and from an empty state, every reply is the same.
        engine.ConversationCacheBytes = 0;
        foreach (var (prompt, warm) in new[] { (a1, replyA1), (b1, replyB1), (a2, replyA2), (b2, replyB2) })
        {
            engine.Reset();
            var cold = await Run(engine, prompt);
            Assert.Equal(0, cold.Reused);
            Assert.Equal(cold.Text, warm.Text);
        }
    }

    [Fact]
    public async Task AnotherQuestionAboutAPicture_DoesNotReadItAgain_AndMatchesAColdRun()
    {
        string? trunkPath = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(trunkPath is not null, Qwen4ExpTestSupport.RequiredMessage);

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tok = GgufTokenizer.FromGgufModel(trunk);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(new Qwen4ExpForwardPass(trunk, hp, Qwen4ExpTensorSet.Load(trunk, hp, totalLayers)), tok, "qwen4exp", thinkId, endThinkId);
        // Stands in for the projector: a 14 x 10 picture whose tokens depend on its bytes.
        engine.EnableQwenPictures(bytes =>
        {
            var soft = new float[14 * 10 * hp.EmbedDim];
            for (int i = 0; i < soft.Length; i++) soft[i] = 0.02f * MathF.Sin(i * (1.3f + bytes[0]));
            return new EncodedPicture(soft, 14, 10);
        }, tok.Encode("<|image_pad|>").Single());

        string Ask(string text) => User("<|image|>" + text);
        string first = Ask("What is this?"), other = Ask("Name its main colour."), before = "<|im_start|>user\n<|vision_start|>";
        int throughPicture = tok.Encode(before).Count + 140;

        engine.ConversationCacheBytes = 4L << 30;
        var a = await Look(engine, first, 1);
        var b = await Look(engine, other, 1);
        string turn2 = first + Open + a.Text + "<|im_end|>\n" + User("Are you sure?");
        var a2 = await Look(engine, turn2, 1);
        var c = await Look(engine, first, 2);
        Console.WriteLine($"[PICTURE BANK] through picture={throughPicture} reused: A={a.Reused} B={b.Reused} A2={a2.Reused} C={c.Reused}");
        Assert.Equal(0, a.Reused);
        Assert.Equal(throughPicture, b.Reused);
        Assert.True(a2.Reused > a.Prompt, $"the second turn reused {a2.Reused} of the {a.Prompt} tokens before it");
        Assert.Equal(0, c.Reused); // as many tokens, but another picture
        Assert.True(a.Prompt > 140); // the picture's tokens are counted

        engine.ConversationCacheBytes = 0;
        foreach (var (prompt, picture, warm) in new[] { (first, 1, a), (other, 1, b), (turn2, 1, a2), (first, 2, c) })
        {
            engine.Reset();
            var cold = await Look(engine, prompt, (byte)picture);
            Assert.Equal(0, cold.Reused);
            Assert.Equal(cold.Text, warm.Text);
        }
    }

    [Fact]
    public async Task MediaMtp_ReusesOnlyPrefixesWithCompleteDraftHistory()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MEDIA_MTP_PREFIX") == "1",
            "Opt in to the checkpoint media MTP prefix check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_MEDIA"));
        string? path = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        engine.EnableQwenPictures(bytes => new EncodedPicture(
            Enumerable.Range(0, 140 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * (1.3f + bytes[0]))).ToArray(), 14, 10),
            tok.Encode("<|image_pad|>").Single());
        engine.ConversationCacheBytes = 4L << 30;
        string first = User("<|image|>What is this?"), second = User("<|image|>Name its main colour.");
        int throughPicture = tok.Encode("<|im_start|>user\n<|vision_start|>").Count + 140;

        // A plain request did not record picture hiddens for the draft head.
        await Look(engine, first, 1, SpecType.None, 4);
        var missingHistory = await Look(engine, second, 1, SpecType.Mtp, 4);
        Assert.Equal(0, missingHistory.Reused);

        engine.Reset();
        await Look(engine, first, 1, SpecType.Mtp, 4);
        var warm = await Look(engine, second, 1, SpecType.Mtp, 4);
        Assert.Equal(throughPicture, warm.Reused);
        var different = await Look(engine, second, 2, SpecType.Mtp, 4);
        Assert.Equal(0, different.Reused);

        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Look(engine, second, 1, SpecType.Mtp, 4);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, warm.Text);
    }

    [Fact]
    public async Task MediaMtp_TwoPictures_OnlyReusesTheUnchangedFirstPicture()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MEDIA_MTP_PREFIX") == "1",
            "Opt in to the checkpoint media MTP prefix check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_MEDIA"));
        string? path = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        engine.EnableQwenPictures(bytes =>
        {
            int nx = bytes[0] == 1 ? 14 : 2, ny = bytes[0] == 1 ? 10 : 2;
            float[] soft = Enumerable.Range(0, nx * ny * hp.EmbedDim)
                .Select(i => 0.02f * MathF.Sin(i * (1.3f + bytes[0]))).ToArray();
            return new EncodedPicture(soft, nx, ny);
        }, tok.Encode("<|image_pad|>").Single());
        engine.ConversationCacheBytes = 4L << 30;
        string prompt = User("<|image|>Compare with <|image|>What differs?");
        var first = await LookPictures(engine, prompt, [[1], [2]], SpecType.Mtp, 4);
        var second = await LookPictures(engine, prompt, [[1], [3]], SpecType.Mtp, 4);
        var third = await LookPictures(engine, prompt, [[1], [4]], SpecType.Mtp, 4);
        Assert.Equal(0, first.Reused);
        Assert.True(second.Reused < 140);
        Assert.InRange(third.Reused, 140, third.Prompt - 1);

        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await LookPictures(engine, prompt, [[1], [4]], SpecType.Mtp, 4);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, third.Text);
    }

    [Fact]
    public async Task AudioMtp_ReusesCompleteClipAndRejectsChangedClip()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_AUDIO_PREFIX") == "1",
            "Opt in to the synthetic audio prefix checkpoint check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_MEDIA"));
        string? path = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        engine.EnableAudioInput(samples => (
            Enumerable.Range(0, 8 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * (1.3f + samples[0]))).ToArray(), 8),
            new MemoryStream(), tok.Encode("<|vision_start|>").Single(), tok.Encode("<|vision_end|>").Single(),
            tok.Encode("<|image_pad|>").Single(), hp.EmbedDim);
        engine.ConversationCacheBytes = 4L << 30;
        async Task<(string Text, long Reused)> Read(string question, float sample)
        {
            long before = engine.PrefillTokensReused;
            var text = new StringBuilder();
            string prompt = System() + User("<|vision_start|><|image_pad|><|vision_end|>" + question) + Open;
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 2, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = SpecType.Mtp };
            await foreach (var chunk in engine.GenerateAudioChunksAsync(prompt, [[sample]], [], sp))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (text.ToString(), engine.PrefillTokensReused - before);
        }
        var first = await Read("Describe the clip.", 0);
        var warm = await Read("What do you hear?", 0);
        var changed = await Read("What do you hear?", 1);
        Assert.Equal(0, first.Reused);
        Assert.True(warm.Reused > 128);
        Assert.True(changed.Reused < warm.Reused);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var coldWarm = await Read("What do you hear?", 0);
        var coldChanged = await Read("What do you hear?", 1);
        Assert.Equal(coldWarm.Text, warm.Text);
        Assert.Equal(coldChanged.Text, changed.Text);
    }

    [Fact]
    public async Task AudioMtp_ChangedSecondClipReusesOnlyFirstClip()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_AUDIO_PREFIX") == "1",
            "Opt in to the synthetic audio prefix checkpoint check.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_MEDIA"));
        string? path = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        engine.EnableAudioInput(samples => (
            Enumerable.Range(0, 8 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * (1.3f + samples[0]))).ToArray(), 8),
            new MemoryStream(), tok.Encode("<|vision_start|>").Single(), tok.Encode("<|vision_end|>").Single(),
            tok.Encode("<|image_pad|>").Single(), hp.EmbedDim);
        engine.ConversationCacheBytes = 4L << 30;
        string prompt = System() + User("<|vision_start|><|image_pad|><|vision_end|> Compare with " +
            "<|vision_start|><|image_pad|><|vision_end|> the second clip.") + Open;
        async Task<(string Text, long Reused, int Prompt)> Read(float first, float second)
        {
            long before = engine.PrefillTokensReused;
            var text = new StringBuilder();
            int count = 0;
            var sp = new SamplingParams { Temperature = 0, MaxNewTokens = 2, RepetitionPenalty = 1,
                ThinkingDisabled = true, SpecType = SpecType.Mtp };
            await foreach (var chunk in engine.GenerateAudioChunksAsync(prompt, [[first], [second]], [], sp))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
                else if (chunk.Kind == GenerateChunkKind.Usage) count = chunk.PromptTokens;
            return (text.ToString(), engine.PrefillTokensReused - before, count);
        }
        var initial = await Read(0, 1);
        var changedSecond = await Read(0, 2);
        var changedFirst = await Read(3, 2);
        Assert.Equal(0, initial.Reused);
        Assert.True(changedSecond.Reused > 128 && changedSecond.Reused < changedSecond.Prompt);
        Assert.Equal(0, changedFirst.Reused);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Read(0, 2);
        Assert.Equal(cold.Text, changedSecond.Text);
    }

    [Fact]
    public Task VideoMtp_ReusesIdenticalVideoAndMatchesColdOutput() => CheckVideoPrefix(SpecType.Mtp);

    [Fact]
    public Task VideoPlain_ReusesIdenticalVideoAndMatchesColdOutput() => CheckVideoPrefix(SpecType.None);

    [Fact]
    public Task VideoMtp_ChangedLaterFrameReusesEarlierChunk() => CheckVideoPrefix(SpecType.Mtp, changeTail: true);

    private static async Task CheckVideoPrefix(SpecType spec, bool changeTail = false)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MEDIA_MTP_PREFIX") == "1",
            "Opt in to the checkpoint media MTP prefix check.");
        if (spec == SpecType.Mtp) Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_MEDIA"));
        string? path = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(model);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        engine.EnableQwenPictures(_ => throw new InvalidOperationException(), tok.Encode("<|image_pad|>").Single());
        int projections = 0;
        engine.EnableQwenVideoProjection(1, (video, a, b) =>
        {
            projections++;
            return new EncodedPicture(Enumerable.Range(0, 144 * hp.EmbedDim)
                .Select(i => 0.02f * MathF.Sin(i * (1.3f + video.FramesChw[a][0] + video.FramesChw[b][0]))).ToArray(), 12, 12);
        });
        engine.ConversationCacheBytes = 4L << 30;
        float[] Frame(float value) => Enumerable.Repeat(value, 3 * 12 * 12).ToArray();
        var video = new QwenVideoInput(changeTail ? [Frame(0), Frame(0), Frame(0)] : [Frame(0)], 12, 4);
        var changed = new QwenVideoInput([Enumerable.Repeat(1f, 3 * 12 * 12).ToArray()], 12, 4);
        async Task<(string Text, long Reused)> Read(string question, QwenVideoInput input)
        {
            long before = engine.PrefillTokensReused;
            var text = new StringBuilder();
            await foreach (var chunk in engine.GenerateVideoChunksAsync(User("<|video_pad|>" + question) + Open, [input],
                new SamplingParams { Temperature = 0, MaxNewTokens = 2, RepetitionPenalty = 1, ThinkingDisabled = true, SpecType = spec }))
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            return (text.ToString(), engine.PrefillTokensReused - before);
        }
        if (changeTail)
        {
            var second = new QwenVideoInput([Frame(0), Frame(0), Frame(1)], 12, 4);
            var third = new QwenVideoInput([Frame(0), Frame(0), Frame(2)], 12, 4);
            await Read("Describe the video.", video);
            await Read("Name the main colour.", second); // establish the shared boundary
            int before = projections;
            var reused = await Read("Name the main colour.", third);
            Assert.InRange(reused.Reused, 144, long.MaxValue);
            Assert.Equal(before + 1, projections);
            engine.ConversationCacheBytes = 0;
            engine.Reset();
            var coldResult = await Read("Name the main colour.", third);
            Assert.Equal(0, coldResult.Reused);
            Assert.Equal(coldResult.Text, reused.Text);
            return;
        }
        var first = await Read("Describe the video.", video);
        var warm = await Read("Name the main colour.", video);
        Assert.Equal(1, projections);
        var different = await Read("Name the main colour.", changed);
        Assert.Equal(2, projections);
        // The projection cache now holds the changed video. The trunk snapshot can still
        // restore the original video without invoking the projector again.
        var restored = await Read("Name the main colour.", video);
        Assert.InRange(restored.Reused, 144, long.MaxValue);
        Assert.Equal(2, projections);
        Assert.Equal(warm.Text, restored.Text);
        Assert.Equal(0, first.Reused);
        Assert.InRange(warm.Reused, 144, long.MaxValue);
        Assert.True(different.Reused < 144);
        engine.ConversationCacheBytes = 0;
        engine.Reset();
        var cold = await Read("Name the main colour.", video);
        Assert.Equal(0, cold.Reused);
        Assert.Equal(cold.Text, warm.Text);
    }

    private static async Task<(string Text, long Reused, int Prompt)> Look(InferenceEngine engine, string history, byte picture,
        SpecType spec = SpecType.None, int maxTokens = 12) =>
        await LookPictures(engine, history, [[picture]], spec, maxTokens);

    private static async Task<(string Text, long Reused, int Prompt)> LookPictures(InferenceEngine engine, string history,
        byte[][] pictures, SpecType spec, int maxTokens)
    {
        long before = engine.PrefillTokensReused;
        var text = new StringBuilder();
        int prompt = 0;
        var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = maxTokens, RepetitionPenalty = 1f, ThinkingDisabled = true, SpecType = spec };
        await foreach (var chunk in engine.GenerateImageChunksAsync(history + Open, pictures, sp))
            if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            else if (chunk.Kind == GenerateChunkKind.Usage) prompt = chunk.PromptTokens;
        return (text.ToString(), engine.PrefillTokensReused - before, prompt);
    }

    private static async Task<(string Text, long Reused)> Run(InferenceEngine engine, string history)
    {
        long before = engine.PrefillTokensReused;
        var text = new StringBuilder();
        var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = 24, SpecType = SpecType.Mtp, RepetitionPenalty = 1f, ThinkingDisabled = true };
        await foreach (var chunk in engine.GenerateChunksAsync(history + Open, sp, canonicalHistoryPrefix: history))
            if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
        return (text.ToString(), engine.PrefillTokensReused - before);
    }
}
