
namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Scripted-pass coverage for the folded k-token MTP batched verify loop
/// (<see cref="MtpDecoder"/>, issues #30 / #207 goal 4). A deterministic fake
/// <see cref="IForwardPass"/> scripts the trunk's greedy chain and the MTP head's
/// drafts (with injectable disagreement positions), and asserts the decoder's
/// cache-length contracts on every call — so accept/reject bookkeeping bugs fail
/// loudly here without any model file.
///
/// Invariant under pMin = 1 (argmax-match accept): the emitted sequence equals
/// the trunk's greedy chain REGARDLESS of what the MTP head drafts — rejections
/// only cost speed. Every test asserts that first.
/// </summary>
public sealed class MtpDecoderBatchVerifyTests
{
    private const int Vocab = 16;
    private const int EmbDim = 4;

    /// <summary>Deterministic trunk chain: next token after t is (t + 1) % Vocab.</summary>
    private static int NextTarget(int t) => (t + 1) % Vocab;

    private static float[] Logits(int next, float value = 1f)
    {
        var l = new float[Vocab];
        l[next] = value;
        return l;
    }

    /// <summary>
    /// Scripted MTP-capable pass. Trunk chain is <see cref="NextTarget"/>; the MTP
    /// head drafts the same chain except at positions listed in
    /// <see cref="RejectAtPositions"/> (where it proposes t+2, which the verify
    /// rejects). Asserts the MtpDecoder's length contracts on every call.
    /// </summary>
    private sealed class ScriptedMtpPass : IForwardPass
    {
        public bool BatchVerifySupported = true;
        public int MaxBatch = 8;
        public HashSet<int> RejectAtPositions = new();
        public float MtpLogitScale = 1f;   // the head's logit on its draft; above 1 makes the head's distribution sharper

        public int MainLen;            // trunk cache length
        public int MtpLen;             // MTP KV cache length
        public int HistLen;            // hidden-history length

        public int ForwardCalls;
        public int BatchVerifyCalls;
        public readonly List<int> BatchVerifyKs = new();
        public readonly List<int> RestoreCalls = new();
        // (position, prevHiddenMarker) for every MtpForward — markers: trunk hidden
        // at pos p encodes p; MTP self-hidden at draft pos p encodes -(p + 1000).
        public readonly List<(int Pos, float PrevMarker)> MtpCalls = new();

        private readonly float[] _lastHidden = new float[EmbDim];
        private readonly float[] _mtpSelfHidden = new float[EmbDim];
        private readonly Dictionary<int, float[]> _hist = new();

        public ScriptedMtpPass(int prefillLen)
        {
            MainLen = prefillLen;
            MtpLen = prefillLen;
            HistLen = prefillLen;
            _lastHidden[0] = prefillLen - 1;   // trunk hidden marker for h@prefillLen-1
        }

        public int VocabSize => Vocab;
        public int MaxSeqLen => 4096;
        public bool HasMtpHead => true;
        public bool SupportsBatchVerify => BatchVerifySupported;
        public int MaxBatchVerifyTokens => MaxBatch;
        public int HistoryLimit = int.MaxValue;
        public int MtpHistoryLimit => HistoryLimit;
        public ReadOnlySpan<float> LastHidden => _lastHidden;
        public ReadOnlySpan<float> MtpLastHidden => _mtpSelfHidden;

        public ReadOnlySpan<float> HiddenAt(int position)
        {
            if (position < 0 || position >= HistLen || position >= HistoryLimit) return default;
            return _hist.TryGetValue(position, out var h) ? h : default;
        }

        private void WriteHist(int position)
        {
            var h = new float[EmbDim];
            h[0] = position;
            _hist[position] = h;
            if (HistLen < position + 1) HistLen = position + 1;
        }

        public ReadOnlySpan<float> Forward(int token, int position)
        {
            Assert.Equal(MainLen, position);
            ForwardCalls++;
            MainLen++;
            WriteHist(position);
            _lastHidden[0] = position;
            return Logits(NextTarget(token));
        }

        public float[][] BatchVerify(int[] tokens, int startPos)
        {
            Assert.True(BatchVerifySupported, "BatchVerify called while unsupported");
            Assert.True(tokens.Length <= MaxBatch,
                $"BatchVerify k={tokens.Length} exceeds MaxBatchVerifyTokens={MaxBatch}");
            Assert.Equal(MainLen, startPos);
            BatchVerifyCalls++;
            BatchVerifyKs.Add(tokens.Length);
            var result = new float[tokens.Length][];
            for (int i = 0; i < tokens.Length; i++)
            {
                result[i] = Logits(NextTarget(tokens[i]));
                WriteHist(startPos + i);
            }
            MainLen += tokens.Length;
            _lastHidden[0] = startPos + tokens.Length - 1;
            return result;
        }

        public void RestoreBatchSnapshot(int lengthAfter)
        {
            RestoreCalls.Add(lengthAfter);
            Assert.True(lengthAfter < MainLen,
                "RestoreBatchSnapshot must rewind, not extend, the trunk cache.");
            MainLen = lengthAfter;
            if (MtpLen > lengthAfter) MtpLen = lengthAfter;
            if (HistLen > lengthAfter) HistLen = lengthAfter;
        }

        public ReadOnlySpan<float> MtpForward(int token, int position, ReadOnlySpan<float> prevHidden)
        {
            Assert.Equal(MtpLen, position);
            MtpCalls.Add((position, prevHidden[0]));
            MtpLen++;
            _mtpSelfHidden[0] = -(position + 1000);
            int draft = RejectAtPositions.Contains(position + 1)
                ? (token + 2) % Vocab
                : NextTarget(token);
            return Logits(draft, MtpLogitScale);
        }

        public void MtpTruncateTo(int length)
        {
            if (MtpLen > length) MtpLen = length;
        }

        public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0) => new float[Vocab];
        public void TruncateTo(int length) { }
        public void ResetCache() { }
        public void Dispose() { }
    }

    private static List<int> Decode(ScriptedMtpPass pass, int prefillLen, int firstToken,
                                    int maxTokens, int draftN, int[]? stops = null)
    {
        var dec = new MtpDecoder(pass);
        dec.Initialize(prefillLen, Logits(firstToken));
        var emitted = new List<int>();
        dec.Decode(maxTokens, stops ?? [], emitted.Add, pMin: 1f, draftN: draftN);
        return emitted;
    }

    private static List<int> TargetChain(int firstToken, int count)
    {
        var chain = new List<int>(count) { firstToken };
        while (chain.Count < count) chain.Add(NextTarget(chain[^1]));
        return chain;
    }

    [Fact]
    public void AllAccept_EmitsTargetChain_OneBatchPerStep_NoForward()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 12, draftN: 3);

        Assert.Equal(TargetChain(3, 12), emitted);
        // 12 tokens at 4 tokens/step (all drafts accepted) = 3 batched passes.
        Assert.Equal(3, pass.BatchVerifyCalls);
        Assert.All(pass.BatchVerifyKs, k => Assert.Equal(4, k));
        Assert.Empty(pass.RestoreCalls);
        Assert.Equal(0, pass.ForwardCalls);   // the fold: zero per-token trunk forwards
    }

    [Fact]
    public void RejectEveryDraft_StillEmitsTargetChain_WithoutCorrectionForwards()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        // Reject the FIRST draft of every step: drafts predict positions 11, 12, ...
        for (int p = 0; p < 64; p++) pass.RejectAtPositions.Add(p);

        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 8, draftN: 3);

        // pMin=1 invariant: corrections ride into the next batch, output unchanged.
        Assert.Equal(TargetChain(3, 8), emitted);
        // Every step emits only t1 → one batch per emitted token, EXCEPT the final
        // token: with 1 budget left the step degrades to the sequential tail, which
        // emits the pending argmax without any trunk pass. Every batched step rolls
        // back to P+1 (zero accepted drafts); the target never runs Forward.
        Assert.Equal(7, pass.BatchVerifyCalls);
        Assert.Equal(7, pass.RestoreCalls.Count);
        Assert.Equal(0, pass.ForwardCalls);
    }

    [Fact]
    public void MidChainReject_RollsBackToAcceptedBoundary()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        // Step 1 verifies positions [10, 14); drafts predict 11, 12, 13.
        // Reject the draft predicting 13 → 2 drafts accepted, rollback to 13.
        pass.RejectAtPositions.Add(13);

        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 6, draftN: 3);

        Assert.Equal(TargetChain(3, 6), emitted);
        Assert.Equal(13, Assert.Single(pass.RestoreCalls));
    }

    [Fact]
    public void StopToken_NotEmitted_DecodeEnds_StateConsistent()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        // Chain from 3: 3, 4, 5, 6, ... — stop at 6. Step 1 verifies [10, 14):
        // t1=3@10, drafts 4@11, 5@12, 6@13; the accepted stop (6) clamps
        // acceptance at a=2 → rollback to 13, emit 4 and 5, end decode.
        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 12, draftN: 3, stops: [6]);
        Assert.Equal(new List<int> { 3, 4, 5 }, emitted);

        // The accepted-stop boundary must leave EVERY cache exactly at the last
        // emitted position + 1 (13) — the stop is neither emitted nor committed.
        // Pre-#208-review the trunk/MTP caches were stranded at P+1+a past
        // _nextPos, poisoning the GDN recurrence for any follow-up use.
        Assert.Equal(13, Assert.Single(pass.RestoreCalls));
        Assert.Equal(13, pass.MainLen);
        Assert.True(pass.MtpLen <= 13,
            $"MTP KV must not hold positions past the stop boundary (len={pass.MtpLen}).");
        Assert.Equal(13, pass.HistLen);
    }

    [Fact]
    public void CapabilityOff_FallsBackToSequential()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10) { BatchVerifySupported = false };
        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 6, draftN: 3);

        Assert.Equal(TargetChain(3, 6), emitted);
        Assert.Equal(0, pass.BatchVerifyCalls);
        Assert.True(pass.ForwardCalls > 0, "sequential fallback must drive Forward");
    }

    [Fact]
    public void MaxBatchVerifyTokens_ClampsTheChain()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10) { MaxBatch = 2 };
        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 8, draftN: 5);

        Assert.Equal(TargetChain(3, 8), emitted);
        // Every batch clamped to the ring capacity (the fake also hard-asserts ≤ MaxBatch).
        Assert.All(pass.BatchVerifyKs, k => Assert.Equal(2, k));
    }

    [Fact]
    public void DraftN1_MatchesLegacyTwoTokenShape()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 8, draftN: 1);

        Assert.Equal(TargetChain(3, 8), emitted);
        Assert.All(pass.BatchVerifyKs, k => Assert.Equal(2, k));
    }

    [Fact]
    public void DraftChain_SelfChains_AndRefreshUsesTrunkHiddens()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        _ = Decode(pass, 10, firstToken: 3, maxTokens: 4, draftN: 3);

        // One step: chain at positions 10, 11, 12 then (all-accept) refresh at 11, 12, 13.
        Assert.Equal(6, pass.MtpCalls.Count);

        // Chain call 1 (pos 10): prevHidden = trunk h@9 (marker 9).
        Assert.Equal((10, 9f), pass.MtpCalls[0]);
        // Chain calls 2-3 self-chain on the MTP block hidden (marker -(pos-1 + 1000)).
        Assert.Equal((11, -1010f), pass.MtpCalls[1]);
        Assert.Equal((12, -1011f), pass.MtpCalls[2]);
        // Refresh rewrites accepted positions with TRUNK hiddens h@10..h@12.
        Assert.Equal((11, 10f), pass.MtpCalls[3]);
        Assert.Equal((12, 11f), pass.MtpCalls[4]);
        Assert.Equal((13, 12f), pass.MtpCalls[5]);
    }

    [Fact]
    public void RemainingBudget_ShrinksTheLastBatch()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        // maxTokens=6 with k=4 steps: step 1 emits 4, step 2 may batch at most 2.
        var emitted = Decode(pass, 10, firstToken: 3, maxTokens: 6, draftN: 3);

        Assert.Equal(TargetChain(3, 6), emitted);
        Assert.Equal(new List<int> { 4, 2 }, pass.BatchVerifyKs);
    }

    /// <summary>
    /// Sampled mode (temperature 1) is distribution-exact speculative sampling: the emitted tokens follow plain sampling
    /// from the trunk's logits whatever the head drafts. With these one-hot logits (1 at the next token, 0 elsewhere) the
    /// next token is the scripted successor with probability e / (e + 15) and each other token with 1 / (e + 15). Half of
    /// the draft positions propose a wrong successor, so the accept test and the residual draw are both exercised.
    /// </summary>
    [Fact]
    public void SampledMode_EmitsThePlainSamplingDistribution()
    {
        var sp = new SamplingParams { Temperature = 1f, TopK = 0, TopP = 1f, MinP = 0f };
        double pNext = Math.E / (Math.E + 15), pOther = 1 / (Math.E + 15);
        var counts = new long[Vocab];
        long transitions = 0, batches = 0, accepted = 0, drafted = 0;
        for (int trial = 0; trial < 2000; trial++)
        {
            var pass = new ScriptedMtpPass(prefillLen: 10);
            for (int q = 0; q < 64; q += 2) pass.RejectAtPositions.Add(q);
            var dec = new MtpDecoder(pass, new SpeculationSettings(MtpMinAccept: 0f));
            dec.Initialize(10, Logits(5));
            var emitted = new List<int>();
            dec.Decode(6, [], emitted.Add, pMin: 1f, draftN: 2, sampling: sp, rng: new Random(trial));
            Assert.Equal(6, emitted.Count);
            int prev = 4;   // Logits(5) is the trunk's prediction after token 4
            foreach (int t in emitted)
            {
                counts[((t - prev) % Vocab + Vocab) % Vocab]++;
                transitions++;
                prev = t;
            }
            batches += pass.BatchVerifyCalls;
            accepted += dec.TotalDraftsAccepted;
            drafted += dec.TotalDraftsEmitted;
        }
        double tv = 0;
        for (int o = 0; o < Vocab; o++)
            tv += Math.Abs(counts[o] / (double)transitions - (o == 1 ? pNext : pOther));
        tv /= 2;
        double freqNext = counts[1] / (double)transitions;
        Assert.True(batches > 0 && accepted > 0 && accepted < drafted, $"accept test not exercised: {accepted}/{drafted}");
        Assert.InRange(freqNext, pNext - 0.016, pNext + 0.016);
        Assert.True(tv < 0.03, $"total variation {tv:F4} from plain sampling (successor frequency {freqNext:F4}, expected {pNext:F4})");
    }

    /// <summary>A greedy decode is unchanged by the sampled-mode plumbing: temperature 0 passed as sampling keeps the chain.</summary>
    [Fact]
    public void SampledMode_TemperatureZero_StaysGreedy()
    {
        var pass = new ScriptedMtpPass(prefillLen: 10);
        for (int q = 0; q < 64; q += 3) pass.RejectAtPositions.Add(q);
        var dec = new MtpDecoder(pass);
        dec.Initialize(10, Logits(3));
        var emitted = new List<int>();
        dec.Decode(10, [], emitted.Add, pMin: 1f, draftN: 2, sampling: new SamplingParams { Temperature = 0f }, rng: new Random(1));
        Assert.Equal(TargetChain(3, 10), emitted);
    }

    // ── Sampled blocks (the continuous-batching path, one block per scheduler step) ──

    /// <summary>
    /// A head whose draft logit is 4 (against the trunk's 1), so its proposals are far from the target and the accept test
    /// rejects most of them; rejects also land at every <paramref name="rejectEvery"/>th draft position, where the head proposes a wrong token.
    /// </summary>
    private static ScriptedMtpPass SharpHeadPass(int rejectEvery)
    {
        var pass = new ScriptedMtpPass(prefillLen: 10) { MtpLogitScale = 4f };
        for (int q = 1; q < 64; q += rejectEvery) pass.RejectAtPositions.Add(q);
        return pass;
    }

    /// <summary>
    /// Drives <see cref="MtpDecoder.DecodeSampledBlock"/> the way the scheduler does: the caller draws the first token, then
    /// every block is handed the token the previous block returned, and the emitted tokens are the blocks' tokens.
    /// </summary>
    private static (List<int> Emitted, MtpDecoder Decoder) SampledBlocks(ScriptedMtpPass pass, int total, SamplingParams sp, int seed)
    {
        var rng = new Random(seed);
        var dec = new MtpDecoder(pass, new SpeculationSettings(MtpMinAccept: 0f));
        dec.Initialize(10, Logits(5));
        int current = Sampler.Sample(Logits(5), sp, rng);
        var emitted = new List<int>();
        var accepted = new List<int>();
        while (emitted.Count < total)
        {
            int limit = total - emitted.Count;
            if (limit < 2) { emitted.Add(current); break; }
            int next = dec.DecodeSampledBlock(current, limit, [], accepted, sp, rng);
            emitted.Add(current);
            emitted.AddRange(accepted);
            current = next;
        }
        return (emitted, dec);
    }

    private static (List<int> Emitted, MtpDecoder Decoder) SampledDecode(ScriptedMtpPass pass, int total, SamplingParams sp, int seed)
    {
        var dec = new MtpDecoder(pass, new SpeculationSettings(MtpMinAccept: 0f));
        dec.Initialize(10, Logits(5));
        var emitted = new List<int>();
        dec.Decode(total, [], emitted.Add, pMin: 1f, draftN: 1, sampling: sp, rng: new Random(seed));
        return (emitted, dec);
    }

    /// <summary>
    /// Block-by-block sampled decoding emits the plain sampling distribution, as <see cref="SampledMode_EmitsThePlainSamplingDistribution"/>
    /// checks for the whole-budget path. The sharp head is rejected often, so the residual corrections (returned as the next token)
    /// carry much of the distribution. Mutating the block to return a fresh draw from the verified logits instead of the residual
    /// must make this fail.
    /// </summary>
    [Fact]
    public void SampledBlocks_EmitThePlainSamplingDistribution()
    {
        var sp = new SamplingParams { Temperature = 1f, TopK = 0, TopP = 1f, MinP = 0f };
        double pNext = Math.E / (Math.E + 15), pOther = 1 / (Math.E + 15);
        var counts = new long[Vocab];
        long transitions = 0, accepted = 0, drafted = 0;
        for (int trial = 0; trial < 2000; trial++)
        {
            var (emitted, dec) = SampledBlocks(SharpHeadPass(rejectEvery: 2), 6, sp, trial);
            Assert.Equal(6, emitted.Count);
            int prev = 4;   // Logits(5) is the trunk's prediction after token 4
            foreach (int t in emitted)
            {
                counts[((t - prev) % Vocab + Vocab) % Vocab]++;
                transitions++;
                prev = t;
            }
            accepted += dec.TotalDraftsAccepted;
            drafted += dec.TotalDraftsEmitted;
        }
        double tv = 0;
        for (int o = 0; o < Vocab; o++)
            tv += Math.Abs(counts[o] / (double)transitions - (o == 1 ? pNext : pOther));
        tv /= 2;
        double freqNext = counts[1] / (double)transitions;
        Assert.True(accepted > 0 && accepted < drafted, $"accept test not exercised: {accepted}/{drafted}");
        Assert.InRange(freqNext, pNext - 0.016, pNext + 0.016);
        Assert.True(tv < 0.02, $"total variation {tv:F4} from plain sampling (successor frequency {freqNext:F4}, expected {pNext:F4})");
    }

    /// <summary>
    /// With one seed, block-by-block sampling draws the same tokens as <see cref="MtpDecoder.Decode"/> (draft length 1 in both): the
    /// two make the same draws in the same order (first token, then per step the draft, the accept test, and the residual or next draw).
    /// </summary>
    [Fact]
    public void SampledBlocks_OnOneSeed_MatchDecodeTokenForToken()
    {
        var sp = new SamplingParams { Temperature = 1f, TopK = 0, TopP = 1f, MinP = 0f };
        for (int seed = 0; seed < 40; seed++)
        {
            var (blocks, _) = SampledBlocks(SharpHeadPass(rejectEvery: 3), 24, sp, seed);
            var (decoded, _) = SampledDecode(SharpHeadPass(rejectEvery: 3), 24, sp, seed);
            Assert.Equal(decoded, blocks);
        }
    }

    /// <summary>A stop draft that is accepted ends the block: the stop is returned, not accepted, and nothing past it is committed.</summary>
    [Fact]
    public void SampledBlock_AStopDraft_IsReturnedAndNotAccepted()
    {
        // Temperature 0.01 makes every distribution here exactly one-hot, so the chain and the stop are certain.
        var sp = new SamplingParams { Temperature = 0.01f };
        var pass = new ScriptedMtpPass(prefillLen: 10);
        var dec = new MtpDecoder(pass, new SpeculationSettings(MtpMinAccept: 0f));
        dec.Initialize(10, Logits(3));
        var rng = new Random(1);
        var accepted = new List<int>();

        int next = dec.DecodeSampledBlock(3, 12, [6], accepted, sp, rng);
        Assert.Equal([4], accepted);
        Assert.Equal(5, next);

        next = dec.DecodeSampledBlock(next, 11, [6], accepted, sp, rng);
        Assert.Empty(accepted);
        Assert.Equal(6, next);
        Assert.Equal(6, dec.StopToken);
        Assert.Equal(13, pass.MainLen);
        Assert.Equal(13, dec.NextPosition);
    }

    /// <summary>A rejected draft: the block returns the residual correction (not a draw from the verified logits), and the next block feeds it once.</summary>
    [Fact]
    public void SampledBlock_ARejectedDraft_ReturnsTheResidualCorrection()
    {
        // The head drafts 2 for position 11; the trunk wants 1. p(2) is about 0 and q(2) is 1, so the draft is rejected and the
        // residual max(0, p - q) is all on 1.
        var sp = new SamplingParams { Temperature = 0.01f };
        var pass = new ScriptedMtpPass(prefillLen: 10) { RejectAtPositions = [11] };
        var dec = new MtpDecoder(pass, new SpeculationSettings(MtpMinAccept: 0f));
        dec.Initialize(10, Logits(0));
        var accepted = new List<int>();

        int next = dec.DecodeSampledBlock(0, 3, [], accepted, sp, new Random(7));
        Assert.Empty(accepted);
        Assert.Equal(1, next);
        Assert.Equal(11, pass.MainLen);
        Assert.Equal(11, dec.NextPosition);

        // The correction is fed at its own position: the trunk verifies it, accepts the draft 2, and returns 3.
        next = dec.DecodeSampledBlock(next, 2, [], accepted, sp, new Random(7));
        Assert.Equal([2], accepted);
        Assert.Equal(3, next);
        Assert.Equal(13, pass.MainLen);
        Assert.Equal(13, dec.NextPosition);
    }

    // ── Copy drafting ──

    private static (List<int> Emitted, MtpDecoder Decoder) DecodeWithCopies(ScriptedMtpPass pass, int[] context, int firstToken, int maxTokens,
        int[]? stops = null)
    {
        var dec = new MtpDecoder(pass);
        dec.Initialize(10, Logits(firstToken));
        dec.EnableCopyDrafts(context);
        var emitted = new List<int>();
        dec.Decode(maxTokens, stops ?? [], emitted.Add, pMin: 1f, draftN: 1);
        Assert.Equal(dec.NextPosition, pass.MainLen);
        return (emitted, dec);
    }

    /// <summary>The context already holds the text being written: blocks grow to the pass's limit and fewer passes are needed.</summary>
    [Fact]
    public void CopyDrafts_RepeatedText_VerifiesLongBlocks_AndEmitsTheSameTokens()
    {
        var plain = new ScriptedMtpPass(10);
        Assert.Equal(TargetChain(0, 40), Decode(plain, 10, 0, 40, draftN: 1));

        var pass = new ScriptedMtpPass(10);
        var (emitted, dec) = DecodeWithCopies(pass, [.. TargetChain(0, 32)], 0, 40);
        Assert.Equal(TargetChain(0, 40), emitted);
        Assert.Equal(8, pass.BatchVerifyKs.Max());
        Assert.True(pass.BatchVerifyCalls * 2 < plain.BatchVerifyCalls, $"{pass.BatchVerifyCalls} passes against {plain.BatchVerifyCalls}");
        Assert.Equal(dec.CopyDrafted, dec.CopyAccepted);
        Assert.Equal(0, pass.ForwardCalls);
    }

    /// <summary>The copied text agrees with the head's draft and then goes wrong: the verifier cuts it off, output is unchanged.</summary>
    [Fact]
    public void CopyDrafts_WrongAfterTheFirstToken_AreRejected_AndOutputIsUnchanged()
    {
        int[] context = [12, 13, 14, 15, 0, 1, 9, 9, 9, 9, 9, 9, 12, 13, 14, 15];
        var pass = new ScriptedMtpPass(10);
        var (emitted, dec) = DecodeWithCopies(pass, context, 0, 12);
        Assert.Equal(TargetChain(0, 12), emitted);
        Assert.True(dec.CopyDrafted > 0);
        Assert.Equal(0, dec.CopyAccepted);
        Assert.NotEmpty(pass.RestoreCalls);
    }

    /// <summary>A copied continuation that contradicts the head's own draft is not used.</summary>
    [Fact]
    public void CopyDrafts_ThatDisagreeWithTheHead_AreNotUsed()
    {
        int[] context = [12, 13, 14, 15, 0, 9, 9, 9, 9, 12, 13, 14, 15];
        var pass = new ScriptedMtpPass(10);
        var (emitted, dec) = DecodeWithCopies(pass, context, 0, 8);
        Assert.Equal(TargetChain(0, 8), emitted);
        Assert.Equal(0, dec.CopyDrafted);
    }

    /// <summary>Once the probe has switched a useless head off, copied text alone still drafts, and the head is not called again.</summary>
    [Fact]
    public void CopyDrafts_StillWork_AfterTheHeadIsSwitchedOff()
    {
        var pass = new ScriptedMtpPass(10);
        for (int q = 0; q < 200; q++) pass.RejectAtPositions.Add(q);
        var (emitted, dec) = DecodeWithCopies(pass, [.. TargetChain(0, 32)], 0, 60);
        Assert.Equal(TargetChain(0, 60), emitted);
        Assert.Equal(8, pass.MtpCalls.Count);   // the probe's steps only
        Assert.True(dec.CopyAccepted > 20, $"copied {dec.CopyAccepted}/{dec.CopyDrafted}");
    }

    [Fact]
    public void CopyDrafts_AStopInsideTheCopiedText_EndsTheDecode_WithoutEmittingIt()
    {
        var pass = new ScriptedMtpPass(10);
        var (emitted, dec) = DecodeWithCopies(pass, [.. TargetChain(0, 32)], 0, 40, stops: [5]);
        Assert.Equal(TargetChain(0, 5), emitted);
        Assert.Equal(5, dec.StopToken);
    }

    /// <summary>Sampled mode with copied drafts keeps the plain sampling distribution (copied tokens have a point-mass proposal).</summary>
    [Fact]
    public void CopyDrafts_SampledMode_KeepThePlainSamplingDistribution()
    {
        var sp = new SamplingParams { Temperature = 1f, TopK = 0, TopP = 1f, MinP = 0f };
        double pNext = Math.E / (Math.E + 15), pOther = 1 / (Math.E + 15);
        // Every token is followed by its successor 3 times and the runs are long, so short sampled runs find matches often.
        int[] context = [.. TargetChain(0, 64)];
        var counts = new long[Vocab];
        long transitions = 0, copied = 0, accepted = 0;
        for (int trial = 0; trial < 6000; trial++)
        {
            var pass = new ScriptedMtpPass(prefillLen: 10);
            var dec = new MtpDecoder(pass, new SpeculationSettings(MtpMinAccept: 0f));
            dec.Initialize(10, Logits(0));
            dec.EnableCopyDrafts(context);
            var emitted = new List<int>();
            dec.Decode(6, [], emitted.Add, pMin: 1f, draftN: 1, sampling: sp, rng: new Random(trial));
            Assert.Equal(6, emitted.Count);
            int prev = 15;
            foreach (int t in emitted)
            {
                counts[((t - prev) % Vocab + Vocab) % Vocab]++;
                transitions++;
                prev = t;
            }
            copied += dec.CopyDrafted;
            accepted += dec.CopyAccepted;
        }
        double tv = 0;
        for (int o = 0; o < Vocab; o++) tv += Math.Abs(counts[o] / (double)transitions - (o == 1 ? pNext : pOther));
        tv /= 2;
        Assert.True(copied > 300 && accepted > 0 && accepted < copied, $"copied drafts not exercised: {accepted}/{copied}");
        Assert.InRange(counts[1] / (double)transitions, pNext - 0.010, pNext + 0.010);
        Assert.True(tv < 0.02, $"total variation {tv:F4} from plain sampling");
    }

    /// <summary>With a 16-token limit, the longest blocks come only after three full acceptances in a row at the usual length.</summary>
    [Fact]
    public void CopyDrafts_LongestBlocks_OnlyAfterARunOfFullAcceptances()
    {
        var pass = new ScriptedMtpPass(10) { MaxBatch = 16 };
        var (emitted, _) = DecodeWithCopies(pass, [.. TargetChain(0, 48)], 0, 80);
        Assert.Equal(TargetChain(0, 80), emitted);
        // Head draft and 3 copied tokens, then 6 copied (three times), then 14.
        Assert.Equal([5, 8, 8, 8, 16], pass.BatchVerifyKs.Where(k => k > 2).Take(5));
    }

    [Fact]
    public void ColdReplay_UsesTheUncachedSuffixAndHonoursExplicitMtp()
    {
        var sp = new SamplingParams { MaxNewTokens = 64 };
        Assert.False(MtpDecoder.CanAmortizeReplay(sp, 8355));
        Assert.True(MtpDecoder.CanAmortizeReplay(sp, 355));
        Assert.True(MtpDecoder.CanAmortizeReplay(sp with { SpecType = SpecType.Mtp }, 8355));
        Assert.True(MtpDecoder.CanAmortizeReplay(sp with { MaxNewTokens = 300 }, 8355));
    }

    [Fact]
    public void ScheduledBlock_LeavesOnePendingToken_AndRollsBackAtStop()
    {
        var pass = new ScriptedMtpPass(10) { MaxBatch = 48 };
        var dec = new MtpDecoder(pass);
        dec.Initialize(10, Logits(0));
        dec.EnableCopyDrafts([.. TargetChain(0, 32)]);
        var accepted = new List<int>();
        int next = dec.DecodeGreedyBlock(0, 12, [7], accepted);
        Assert.Equal([1, 2, 3, 4], accepted);
        Assert.Equal(5, next);
        Assert.Equal(15, pass.MainLen);
        next = dec.DecodeGreedyBlock(next, 7, [7], accepted);
        Assert.Equal([6], accepted);
        Assert.Equal(7, next);
        Assert.Equal(7, dec.StopToken);
        Assert.Equal(17, pass.MainLen);
        Assert.Equal(pass.MainLen, pass.MtpLen);
        Assert.Equal(pass.MainLen, dec.NextPosition);
    }

    [Fact]
    public void ScheduledBlocks_RejectAndCorrect_ThenReachLimit()
    {
        var pass = new ScriptedMtpPass(10) { RejectAtPositions = [11] };
        var dec = new MtpDecoder(pass);
        dec.Initialize(10, Logits(0));
        var accepted = new List<int>();
        int next = dec.DecodeGreedyBlock(0, 3, [], accepted);
        Assert.Empty(accepted);
        Assert.Equal(1, next);
        Assert.Equal(11, pass.MainLen);
        next = dec.DecodeGreedyBlock(next, 2, [], accepted);
        Assert.Equal([2], accepted);
        Assert.Equal(3, next);
        Assert.Equal(13, pass.MainLen);
        Assert.Equal(13, pass.MtpLen);
        Assert.Equal(13, dec.NextPosition);
    }

    // ── A bounded hidden history ──

    /// <summary>Decoding runs past the positions whose hiddens the pass records: the head stops there, the text does not change.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HiddenHistoryLimit_ReachedWhileDecoding_GoesOnWithoutTheHead(bool copies)
    {
        var pass = new ScriptedMtpPass(10) { HistoryLimit = 40 };
        var dec = new MtpDecoder(pass);
        dec.Initialize(10, Logits(0));
        if (copies) dec.EnableCopyDrafts([.. TargetChain(0, 32)]);
        var emitted = new List<int>();
        dec.Decode(80, [], emitted.Add, pMin: 1f, draftN: 1);
        Assert.Equal(TargetChain(0, 80), emitted);
        Assert.All(pass.MtpCalls, c => Assert.True(c.Pos < 40, $"the head was called at {c.Pos}"));
        Assert.Equal(copies, dec.CopyAccepted > 40);
    }

    /// <summary>A prompt past the limit: the head is never called, copied text still drafts.</summary>
    [Fact]
    public void DecodeWithoutHead_StillDraftsByCopying()
    {
        var pass = new ScriptedMtpPass(100) { HistoryLimit = 40 };
        var dec = new MtpDecoder(pass);
        dec.Initialize(100, Logits(0));
        dec.EnableCopyDrafts([.. TargetChain(0, 32)]);
        dec.DecodeWithoutHead();
        var emitted = new List<int>();
        dec.Decode(50, [], emitted.Add, pMin: 1f, draftN: 1);
        Assert.Equal(TargetChain(0, 50), emitted);
        Assert.Empty(pass.MtpCalls);
        Assert.True(dec.CopyAccepted > 30, $"copied {dec.CopyAccepted}/{dec.CopyDrafted}");
    }
}
