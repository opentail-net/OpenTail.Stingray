
namespace OpenTail.Stingray.Engine;

/// <summary>
/// Multi-Token Prediction (MTP / NEXTN) self-speculative decoder for hybrid
/// GDN models that ship an MTP head (e.g. Qwen3.6-27B-MTP). The draft model
/// is the MTP head of the same network — not a separate weights file — so
/// the vocab, tokenizer, and trunk state are all shared.
///
/// <para><b>Primary algorithm — folded k-token batched verify (issues #30/#207).</b>
/// Per step, the certain next token (argmax of the saved main logits) plus a
/// chain of <c>draftN</c> MTP proposals run through ONE
/// <see cref="IForwardPass.BatchVerify"/> pass, which amortizes the trunk's
/// weight reads k× on memory-bound decode. Leading drafts that match the
/// verifier's argmax are emitted; on a rejection the trunk rolls back via the
/// per-token GDN snapshot ring (<see cref="IForwardPass.RestoreBatchSnapshot"/>)
/// and the correction token rides into the NEXT step's batch — the target never
/// runs a separate correction forward. See <see cref="DecodeBatched"/>.</para>
///
/// <para><b>Fallback algorithm — sequential N=1</b> (<see cref="DecodeSequential"/>),
/// used when the pass doesn't support batched verify (e.g. SnapKV-compacted
/// cache, issue #130) or under <c>STINGRAY_DISABLE_BATCH_VERIFY=1</c>. Per iter:</para>
///
/// <list type="number">
///   <item><c>t1 = argmax(saved_main_logits)</c> — already correct by greedy
///         construction (= argmax of the previous step's main logits).
///         <c>t1</c> is emitted as the first token of the iter.</item>
///   <item>MTP draft: <c>mtp_logits = mtp.Forward(t1, P, h_prev)</c>; advances
///         the MTP KV cache by one position. <c>t2_draft = argmax(mtp_logits)</c>.</item>
///   <item>Main verify: <c>l_main = main.Forward(t1, P)</c>; advances the
///         main caches (KV + GDN) by one position. <c>t2_target = argmax(l_main)</c>.</item>
///   <item>Accept iff <c>t2_target == t2_draft</c>; emit
///         (<c>t2_draft</c> on accept, else <c>t2_target</c>) as the second token.</item>
///   <item>Commit: <c>main.Forward(t2_emitted, P+1)</c> + <c>mtp.Forward(t2_emitted, P+1, h)</c>.
///         These also produce <c>saved_main_logits</c> and the new <c>h_prev</c>
///         for the next iter.</item>
/// </list>
///
/// <para>The sequential form emits 2 tokens per 2 main forwards — near-baseline
/// throughput (the pre-#30 state). The batched form is what realizes the issue
/// #25 ≥1.3× criterion.</para>
///
/// <para><b>State invariants this class relies on.</b></para>
/// <list type="bullet">
///   <item>The main pass exposes <see cref="IForwardPass.LastHidden"/> — the
///         post-trunk pre-final-norm hidden of the most recent <see cref="IForwardPass.Forward"/>
///         call. Refreshed in lockstep with the cache.</item>
///   <item>The MTP head shares the main pass's lm_head (output projection)
///         and embedding table; only the per-block weights differ.</item>
///   <item>This decoder does NOT take ownership of <paramref name="fwd"/>.</item>
/// </list>
/// </summary>
public sealed class MtpDecoder
{
    private readonly IForwardPass _fwd;

    private int _nextPos;
    private readonly float[] _savedMainLogits;
    private float[] _savedHidden;
    // On the greedy verify fast path (pMin=1.0 + BatchVerifyArgmax) we carry only the saved
    // next-token's argmax index, not its full logits. _hasSavedArgmax says which is current; every
    // full-logits write to _savedMainLogits clears it, every argmax-path save sets it.
    private int _savedMainArgmax;
    private bool _hasSavedArgmax;

    // Sampled mode (temperature > 0): the next certain token when it was already drawn (a correction from the residual
    // distribution after a rejected draft), or -1 when it is still to be drawn from _savedMainLogits.
    private int _pendingToken = -1;

    // Sampled-mode scratch, kept across block calls so a block does not allocate vocab-sized arrays every step.
    private float[]? _pDist;                       // the verifier's filtered distribution at the position being tested
    private float[]? _pointMass;                   // one-hot proposal for a copied token; all zero between uses
    private readonly List<float[]> _qScratch = []; // the head's proposal distribution per chain position

    // Acceptance statistics (per Decode call cumulative)
    private long _totalDraftsEmitted;
    private long _totalDraftsAccepted;

    // Adaptive MTP (decode perf): self-spec only pays above a break-even acceptance — the
    // k-token verify re-runs the trunk + CPU-MoE, so below ~0.55 accept it's slower than plain
    // per-token decode (measured Carnice 26.6 t/s @43% vs 31.9 plain). Probe with MTP for the
    // first _mtpProbeSteps steps; if the measured acceptance is below _mtpMinAccept, COMMIT to
    // plain per-token decode for the rest of the call (no re-probe: the MTP KV would be stale
    // across a plain-decode gap, and content type is stable within a response). Greedy MTP is
    // byte-identical to plain greedy, so the switch never changes output. STINGRAY_MTP_MIN_ACCEPT=0
    // disables adaptivity (always MTP); STINGRAY_MTP_PROBE_STEPS tunes the probe length.
    private readonly float _mtpMinAccept;
    private static readonly int _mtpProbeSteps =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_MTP_PROBE_STEPS"), out var ps) && ps >= 1 ? ps : 8;
    private bool _specCommitted;   // probe finished, decision made for the rest of this Decode call
    private bool _specOn = true;   // current decision (true = run the MTP step)
    private int _probeStepsDone;
    private long _probeAccepted, _probeDrafted;

    // Phase timing (issue #207 bench reporting, mirrors SpeculativeDecoder):
    // cumulative wall time in the MTP draft chain + KV refresh forwards, the
    // batched main verify, and rollback/state sync. Uniform slowdown across all
    // three phases under VRAM pressure indicates WDDM paging, not slow kernels.
    private readonly System.Diagnostics.Stopwatch _phaseSw = new();

    /// <summary>Cumulative ms in MTP head forwards (draft chain + KV refresh).</summary>
    public double DraftMs { get; private set; }

    /// <summary>Cumulative ms in the batched main verify passes.</summary>
    public double VerifyMs { get; private set; }

    /// <summary>Cumulative ms in snapshot rollback + saved-state sync.</summary>
    public double CommitMs { get; private set; }

    private readonly bool _batchVerifyAllowed;

    // Copy drafting: when the last tokens also occur earlier in the context, the text that followed them there extends the
    // head's draft, so a step can verify up to MaxBatchVerifyTokens tokens. Only used when the copied text starts with the
    // head's own draft (or, once the probe has switched the head off, on the match alone).
    private PromptLookupDraft? _copy;
    private DocumentLookupDraft? _documentCopy;
    private int _copyLength = CopyLengthStart;   // copied tokens tried per step: grows when all are accepted, shrinks when few are
    private int _copyRuns;                       // steps in a row whose copied tokens were all accepted at CopyLengthUsual
    private const int CopyLengthStart = 3, CopyLengthMin = 2, CopyLengthUsual = 6, CopyNgramMin = 4, CopyNgramMax = 8;

    /// <summary>Tokens drafted by copying from the context, and how many of them were accepted.</summary>
    public long CopyDrafted { get; private set; }

    /// <inheritdoc cref="CopyDrafted"/>
    public long CopyAccepted { get; private set; }

    /// <summary>
    /// Turns on copy drafting. <paramref name="context"/> is every token before the first one to emit (the prompt). The decoder
    /// adds the tokens it emits; a token fed by the caller between two <see cref="Decode"/> calls needs <see cref="NoteToken"/>.
    /// Output is unchanged: the verifier still decides every token.
    /// </summary>
    public void EnableCopyDrafts(IReadOnlyList<int> context, IEnumerable<IReadOnlyList<int>>? documents = null)
    {
        _copy = new PromptLookupDraft(CopyNgramMax, CopyNgramMin);
        _copy.Reset(context);
        _documentCopy = documents is null ? null : new DocumentLookupDraft(documents, CopyNgramMin, CopyNgramMax);
        _copyLength = CopyLengthStart;
        _copyRuns = 0;
    }

    private int[] ProposeCopy(int limit)
    {
        if (_copy is null) return [];
        int[] local = _copy.Propose(limit);
        int[] document = _documentCopy?.Propose(_copy.History, limit) ?? [];
        return document.Length > local.Length ? document : local;
    }

    /// <summary>Whether copy drafting is on for this pass: qwen4exp, unless <c>STINGRAY_Q4E_MTP_COPY=0</c>.</summary>
    public static bool CopyDraftsByDefault(IForwardPass fwd) =>
        fwd is Qwen4ExpForwardPass && Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_COPY") != "0";

    // Qwen4 on the 5700G: replaying 6,551 prompt tokens broke even around 200
    // generated tokens. A requested ceiling below that cannot amortise a cold
    // replay. Explicit MTP remains available and a cached head needs no replay.
    internal static bool CanAmortizeReplay(SamplingParams sp, int uncached) =>
        sp.SpecType == SpecType.Mtp || (long)sp.MaxNewTokens * 32 >= uncached;

    /// <summary>
    /// Whether the head can still draft at <paramref name="position"/>: a normal verify block from there must lie inside the pass's
    /// hidden history (<see cref="IForwardPass.MtpHistoryLimit"/>). Always true for a pass without a limit.
    /// </summary>
    public static bool HeadCanFollow(IForwardPass fwd, int position) =>
        fwd.MtpHistoryLimit == int.MaxValue ||
        (long)position + (fwd is Qwen4ExpForwardPass
            ? Qwen4ExpForwardPass.NormalVerifyTokens : fwd.MaxBatchVerifyTokens) <= fwd.MtpHistoryLimit;

    /// <summary>
    /// Starts with the head off, for a prompt it could not follow (longer than <see cref="IForwardPass.MtpHistoryLimit"/>, so it was
    /// not replayed): plain steps, with copy drafting if that is on. Call after <see cref="Initialize"/>.
    /// </summary>
    public void DecodeWithoutHead()
    {
        _specCommitted = true;
        _specOn = false;
    }

    /// <summary>Adds a token the caller fed itself to the context copy drafting matches against.</summary>
    public void NoteToken(int token) => _copy?.Append(token);

    public MtpDecoder(IForwardPass fwd, SpeculationSettings? spec = null)
    {
        spec ??= EngineEnvironment.ReadTuning().Speculation;
        _batchVerifyAllowed = spec.BatchVerify;
        _mtpMinAccept = spec.MtpMinAccept;
        ArgumentNullException.ThrowIfNull(fwd);
        if (!fwd.HasMtpHead)
            throw new ArgumentException(
                $"MtpDecoder requires the forward pass to ship an MTP head; " +
                $"{fwd.GetType().Name} reports HasMtpHead == false.", nameof(fwd));

        _fwd = fwd;
        _savedMainLogits = new float[fwd.VocabSize];
        // _savedHidden is lazily sized in Initialize so this constructor doesn't
        // depend on prior LastHidden state. EmbeddingDim isn't exposed on the
        // interface.
        _savedHidden = [];
    }

    /// <summary>The stop token that ended the last <see cref="Decode"/> call (not emitted), or -1 when it ended for another reason
    /// (the token budget). The caches then sit at <see cref="NextPosition"/>, where that stop token would go.</summary>
    public int StopToken { get; private set; } = -1;

    /// <summary>Position of the next token: every emitted token is in the caches below it.</summary>
    public int NextPosition => _nextPos;

    /// <summary>Number of MTP drafts emitted as accepted tokens.</summary>
    public long TotalDraftsAccepted => _totalDraftsAccepted;

    /// <summary>Total MTP drafts considered (= total iterations).</summary>
    public long TotalDraftsEmitted => _totalDraftsEmitted;

    /// <summary>Acceptance rate over the cumulative run (0..1).</summary>
    public float AcceptanceRate => _totalDraftsEmitted > 0
        ? (float)_totalDraftsAccepted / _totalDraftsEmitted
        : 0f;

    /// <summary>
    /// Initialise the decoder after the forward pass has consumed the prompt.
    /// Call after <see cref="IForwardPass.Prefill"/> (or the final prompt-token
    /// <see cref="IForwardPass.Forward"/>) returns.
    /// </summary>
    /// <param name="nextPosition">Position of the first token to emit (= prompt length).</param>
    /// <param name="lastMainLogits">Logits from the final prompt-token forward (predicts <paramref name="nextPosition"/>).</param>
    public void Initialize(int nextPosition, ReadOnlySpan<float> lastMainLogits) =>
        Initialize(nextPosition, lastMainLogits, _fwd.LastHidden);

    internal void Initialize(int nextPosition, ReadOnlySpan<float> lastMainLogits, ReadOnlySpan<float> h)
    {
        if (lastMainLogits.Length != _savedMainLogits.Length)
            throw new ArgumentException(
                $"lastMainLogits length {lastMainLogits.Length} != vocab size {_savedMainLogits.Length}.",
                nameof(lastMainLogits));

        _nextPos = nextPosition;
        lastMainLogits.CopyTo(_savedMainLogits);
        _hasSavedArgmax = false;
        _pendingToken = -1;
        // Snapshot the main pass's current LastHidden so the first draft can use it.
        if (h.IsEmpty)
            throw new InvalidOperationException(
                "LastHidden is empty — the main forward pass has not produced any hidden " +
                "state yet. Call Prefill or Forward before Initialize.");
        if (_savedHidden.Length != h.Length)
            _savedHidden = new float[h.Length];
        h.CopyTo(_savedHidden);
        _totalDraftsEmitted = 0;
        _totalDraftsAccepted = 0;
        _specCommitted = false;
        _specOn = true;
        _probeStepsDone = 0;
        _probeAccepted = 0;
        _probeDrafted = 0;
        DraftMs = 0;
        VerifyMs = 0;
        CommitMs = 0;
    }

    /// <summary>
    /// Resolve the effective MTP draft-chain length (proposed tokens per step) from the
    /// llama.cpp-parity <c>--spec-draft-n-max</c> value. <c>&lt; 1</c> (unset) falls back
    /// to <c>STINGRAY_MTP_DRAFT_N</c>, then to the built-in default of 3 (a 4-token verify
    /// batch — the measured 27B optimum once the 4-input CPU FFN kernel landed (issue
    /// #209): the dominant CPU mmap FFN now amortizes its weight read across four draft
    /// tokens, moving the optimum out from the old pairwise k=2 to k=4. Deeper chains
    /// need ring slots too: <see cref="GdnStateCache.ResolveMtpBatchMax"/> defaults to 4
    /// (raise <c>STINGRAY_MTP_BATCH_MAX</c> together for k &gt; 4). The result is further
    /// clamped per step against <see cref="IForwardPass.MaxBatchVerifyTokens"/>.
    /// Shared by <see cref="InferenceEngine"/> and the CLI so both resolve identically.
    /// </summary>
    public static int ResolveDraftN(int specDraftNMax, SpeculationSettings spec)
    {
        if (specDraftNMax >= 1) return specDraftNMax;
        return spec.MtpDraftN >= 1 ? spec.MtpDraftN : 3;
    }

    /// <summary>
    /// As <see cref="ResolveDraftN(int, SpeculationSettings)"/>, but the CPU hybrid-GDN pass defaults to a single draft (a 2-token verify).
    /// Measured 2026-10-08 on Qwen3.8-27B UD-Q3_K_XL (IQ-quantised, Ryzen 5700G, forced MTP, 96 tokens): depth 1 = 2.7 t/s
    /// (76% accepted), depth 2 = 2.4, depth 3 = 2.2 (41% accepted, which the adaptive probe then abandons), plain = 2.4. A CPU
    /// verify step still costs ~1.5x a plain step per extra token, so deeper chains lose more to rejection than they gain.
    /// Explicit <c>--spec-draft-n-max</c> / <c>STINGRAY_MTP_DRAFT_N</c> still win.
    /// Qwen4ExpForwardPass (qwen4exp) also defaults to one draft. Measured 2026-12-19 on Qwen4-35B-A3B Q4_K_M, 200 tokens,
    /// --no-thinking: 3 drafts gave 29% acceptance, so the adaptive probe dropped MTP; 1 draft gave 78% and kept it.
    /// </summary>
    public static int ResolveDraftN(int specDraftNMax, SpeculationSettings spec, IForwardPass? fwd) =>
        specDraftNMax < 1 && spec.MtpDraftN < 1 && fwd is HybridGdnForwardPass or Qwen4ExpForwardPass ? 1 : ResolveDraftN(specDraftNMax, spec);

    /// <summary>
    /// Decode up to <paramref name="maxTokens"/> tokens. Calls <paramref name="emitToken"/>
    /// for every accepted or correction token. Stops when a token in
    /// <paramref name="stopTokenIds"/> is generated (and does NOT emit the stop token).
    /// Dispatches to the folded k-token batched verify path (<see cref="DecodeBatched"/>,
    /// issues #30/#207) when the underlying forward pass implements
    /// <see cref="IForwardPass.BatchVerify"/>; otherwise falls back to the sequential
    /// N=1 algorithm.
    /// </summary>
    /// <param name="pMin">Min draft probability for probabilistic accept under MTP
    /// verification (llama.cpp's <c>--spec-draft-p-min</c>, issue #38). <c>1.0</c>
    /// (default) is byte-perfect argmax-match — accept iff <c>draft == argmax(target)</c>.
    /// <c>p ∈ (0, 1)</c> also accepts when <c>softmax(target)[draft] &gt;= p</c>; the
    /// emitted token then equals the draft, which can differ from baseline greedy.
    /// <c>0.0</c> or negative is treated as <c>1.0</c>.</param>
    /// <param name="draftN">MTP draft-chain length: proposed tokens per step (the verify
    /// batch is <c>1 + draftN</c> wide — the certain token rides in the batch). Clamped
    /// per step to <see cref="IForwardPass.MaxBatchVerifyTokens"/>, the remaining token
    /// budget, and the context window. <c>1</c> reproduces the legacy N=2 behaviour.</param>
    /// <param name="sampling">With a temperature above 0, decode by sampling with distribution-exact speculative sampling
    /// (Leviathan et al.): each draft is drawn from the MTP head's filtered distribution q under the same parameters,
    /// accepted with probability min(1, p/q) where p is the verifier's filtered distribution, and a rejection draws the
    /// correction from the residual max(0, p - q). The emitted tokens are then distributed exactly as plain sampling with
    /// <paramref name="sampling"/> (not the same RNG draws). History penalties and logit constraints are not supported
    /// here (the caller keeps those requests on plain decode). Null or temperature 0 keeps greedy decoding.</param>
    /// <param name="rng">Random source for sampled mode (seeded by the caller for reproducible runs).</param>
    public void Decode(int maxTokens, ReadOnlySpan<int> stopTokenIds, Action<int> emitToken,
                       float pMin = 1f,
                       int draftN = 1,
                       CancellationToken ct = default,
                       SamplingParams? sampling = null,
                       Random? rng = null)
    {
        StopToken = -1;
        if (_copy is { } copy)
        {
            Action<int> emit = emitToken;
            emitToken = t => { copy.Append(t); emit(t); };
        }
        if (sampling is { Temperature: > 0f })
        {
            if (sampling.HasHistoryPenalty)
                throw new ArgumentException("Sampled MTP decoding does not support history penalties.", nameof(sampling));
            rng ??= Random.Shared;
            if (_fwd.SupportsBatchVerify && _batchVerifyAllowed)
                DecodeBatched(maxTokens, stopTokenIds, emitToken, 1f, Math.Max(1, draftN), ct, sampling, rng);
            else
                DecodePlainSampled(maxTokens, stopTokenIds, emitToken, sampling, rng, ct);
            return;
        }

        // Treat 0 and negative as the default (argmax-match) for back-compat with
        // callers that left SpecDraftPMin at the previous default of 0f.
        if (pMin <= 0f) pMin = 1f;
        draftN = Math.Max(1, draftN);
        // Initial dispatch; DecodeBatched additionally re-checks the capability per
        // step (#130: it flips false when the KV cache is SnapKV-compacted) and
        // hands off to the sequential loop if it ever turns off mid-decode.
        bool batched = _fwd.SupportsBatchVerify
            && _batchVerifyAllowed;
        if (Environment.GetEnvironmentVariable("STINGRAY_TRACE_MTP") == "1")
            Console.Error.WriteLine(
                $"[mtp] batched-verify {(batched ? $"ON (draftN={draftN}, maxBatch={_fwd.MaxBatchVerifyTokens})" : "OFF (cache compacted / unsupported config / disabled)")}");
        // Surface a silent capability clamp (the pre-#30 code threw for draftN > 1;
        // a server operator asking for a deeper chain than the snapshot ring allows
        // should see WHY throughput matches a shallower setting).
        if (batched && draftN > _fwd.MaxBatchVerifyTokens - 1)
            Console.Error.WriteLine(
                $"[mtp] requested draft chain {draftN} exceeds the snapshot-ring capacity; " +
                $"clamping to {_fwd.MaxBatchVerifyTokens - 1} draft(s)/step " +
                "(raise STINGRAY_MTP_BATCH_MAX to reserve more ring slots).");
        if (batched)
        {
            DecodeBatched(maxTokens, stopTokenIds, emitToken, pMin, draftN, ct);
            return;
        }
        DecodeSequential(maxTokens, stopTokenIds, emitToken, pMin, ct);
    }

    // The scheduler has already emitted the first token. Materialise it and its verified
    // successors, leaving the next prediction pending for the scheduler's normal stop checks.
    internal int DecodeGreedyBlock(int current, int limit, ReadOnlySpan<int> stops, List<int> accepted)
    {
        if (limit < 2 || !_batchVerifyAllowed || !_fwd.SupportsBatchVerify)
            throw new InvalidOperationException("A greedy block requires room for the pending token and a draft.");
        _savedMainArgmax = current;
        _hasSavedArgmax = true;
        StopToken = -1;
        accepted.Clear();
        bool first = true;
        DecodeBatched(limit, stops, token =>
        {
            NoteToken(token);
            if (!first) accepted.Add(token);
            first = false;
        }, 1f, 1, default, singleBlock: true);
        return StopToken >= 0 ? StopToken : _hasSavedArgmax ? _savedMainArgmax : ArgMax(_savedMainLogits);
    }

    /// <summary>
    /// Sampled counterpart of <see cref="DecodeGreedyBlock"/>: one block of distribution-exact speculative sampling for a request
    /// at temperature above 0. <paramref name="current"/> is the token the scheduler already drew and emitted; it is fed exactly
    /// once and never redrawn (it goes in as the pending token). Accepted drafts go to <paramref name="accepted"/>. Returns the
    /// stop token that ended the block (not accepted, not committed), or else the next certain token: the residual correction
    /// after a rejection, or a fresh draw from the verified logits. That token is handed back as <paramref name="current"/> next time.
    /// </summary>
    internal int DecodeSampledBlock(int current, int limit, ReadOnlySpan<int> stops, List<int> accepted, SamplingParams sp, Random rng)
    {
        if (limit < 2 || !_batchVerifyAllowed || !_fwd.SupportsBatchVerify)
            throw new InvalidOperationException("A sampled block requires room for the pending token and a draft.");
        if (sp.Temperature <= 0f || sp.HasHistoryPenalty)
            throw new ArgumentException("A sampled block needs a temperature above 0 and no history penalty.", nameof(sp));
        _pendingToken = current;
        StopToken = -1;
        accepted.Clear();
        bool first = true;
        DecodeBatched(limit, stops, token =>
        {
            NoteToken(token);
            if (!first) accepted.Add(token);
            first = false;
        }, 1f, 1, default, sp, rng, singleBlock: true);
        return StopToken >= 0 ? StopToken : NextSampled(sp, rng);
    }

    /// <summary>The next certain token in sampled mode: the pending correction, or a draw from the saved logits.</summary>
    private int NextSampled(SamplingParams sp, Random rng)
    {
        int t = _pendingToken >= 0 ? _pendingToken : Sampler.Sample(_savedMainLogits, sp, rng);
        _pendingToken = -1;
        return t;
    }

    /// <summary>Plain per-token sampled decoding (no drafts), for passes without batched verify.</summary>
    private void DecodePlainSampled(int maxTokens, ReadOnlySpan<int> stopTokenIds, Action<int> emitToken,
                                    SamplingParams sp, Random rng, CancellationToken ct)
    {
        int generated = 0;
        while (generated < maxTokens)
        {
            ct.ThrowIfCancellationRequested();
            int t = NextSampled(sp, rng);
            if (IsStop(t, stopTokenIds)) { StopToken = t; return; }
            emitToken(t); generated++;
            if (generated >= maxTokens) return;
            int P = _nextPos;
            ReadOnlySpan<float> lg = _fwd.Forward(t, P);
            lg.CopyTo(_savedMainLogits);
            _hasSavedArgmax = false;
            _fwd.LastHidden.CopyTo(_savedHidden);
            _nextPos = P + 1;
        }
    }

    private void DecodeSequential(int maxTokens, ReadOnlySpan<int> stopTokenIds, Action<int> emitToken,
                                  float pMin, CancellationToken ct)
    {
        bool trace = Environment.GetEnvironmentVariable("STINGRAY_TRACE_MTP") == "1";
        int generated = 0;
        while (generated < maxTokens)
        {
            ct.ThrowIfCancellationRequested();

            // Each iter emits up to 2 tokens.
            int remaining = maxTokens - generated;

            int t1 = _hasSavedArgmax ? _savedMainArgmax : ArgMax(_savedMainLogits);
            if (IsStop(t1, stopTokenIds)) { StopToken = t1; return; }
            emitToken(t1); generated++;
            if (generated >= maxTokens) return;

            // ── MTP draft (uses saved hidden + just-emitted t1) ──────
            int P = _nextPos;
            ReadOnlySpan<float> mtpLogits = _fwd.MtpForward(t1, P, _savedHidden);
            int t2Draft = ArgMax(mtpLogits);
            float t2DraftLogit = mtpLogits[t2Draft];
            _totalDraftsEmitted++;

            // ── Main verify (advances main caches through t1) ────────
            ReadOnlySpan<float> mainLogits = _fwd.Forward(t1, P);
            int t2Target = ArgMax(mainLogits);

            bool accept = AcceptDraft(t2Draft, t2Target, mainLogits, pMin,
                                      out float draftProbInMain);
            int t2 = accept ? t2Draft : t2Target;
            if (accept) _totalDraftsAccepted++;

            if (trace)
            {
                float draftLogitInMain = mainLogits[t2Draft];
                float mainTopLogit = mainLogits[t2Target];
                Console.Error.WriteLine(
                    $"[mtp] P={P} t1={t1} t2_draft={t2Draft}(draft_logit={t2DraftLogit:F3}, main_logit_at_draft={draftLogitInMain:F3}, p={draftProbInMain:F3}) " +
                    $"t2_target={t2Target}(main_logit={mainTopLogit:F3}) " +
                    $"{(accept ? "ACCEPT" : "reject")}");
            }

            if (IsStop(t2, stopTokenIds))
            {
                StopToken = t2;
                // Don't emit the stop, but DO sync the main pass's hidden +
                // logits so a follow-up call resumes from a consistent state.
                _fwd.LastHidden.CopyTo(_savedHidden);
                mainLogits.CopyTo(_savedMainLogits);
                _hasSavedArgmax = false;
                _nextPos = P + 1;
                return;
            }
            emitToken(t2); generated++;
            if (generated >= maxTokens)
            {
                _fwd.LastHidden.CopyTo(_savedHidden);
                mainLogits.CopyTo(_savedMainLogits);
                _hasSavedArgmax = false;
                _nextPos = P + 1;
                return;
            }

            // ── Commit t2 to BOTH caches so they stay in lockstep ────
            // Order matters: the MTP commit at position P+1 needs prev_hidden
            // = h@P (the hidden from BEFORE main consumed t2 at position P+1).
            // After the t1 verify Forward above, _fwd.LastHidden already holds
            // h@P — call MtpForward FIRST, then run main commit which will
            // overwrite LastHidden with h@P+1 for the next iter.
            //
            // The mismatch case still gets a valid MTP cache update at P+1:
            // it's conditioned on t2 (the actually-emitted token, draft or
            // target) so subsequent mtp forwards see consistent K/V history.
            _fwd.MtpAdvanceCache(t2, P + 1, _fwd.LastHidden);
            ReadOnlySpan<float> mainLogitsAfter = _fwd.Forward(t2, P + 1);

            // ── Update saved state for next iter ─────────────────────
            // After main.Forward(t2, P+1), LastHidden = h@P+1 — exactly the
            // "previous hidden" the next iter's MTP draft will want.
            _fwd.LastHidden.CopyTo(_savedHidden);
            mainLogitsAfter.CopyTo(_savedMainLogits);
            _hasSavedArgmax = false;
            _nextPos = P + 2;
        }
    }

    /// <summary>
    /// Folded k-token batched verify (issues #30 / #207 goal 4 — the llama.cpp /
    /// SpeculativeDecoder formulation). Per step, with k = 1 + min(draftN, budget):
    /// <code>
    ///   t1 = argmax(saved_main_logits); emit t1                       // CERTAIN token
    ///   tokens = [t1, d1..d_{k-1}]   d_i chained via MtpForward      // d1 from h@P-1,
    ///                                                                 // d_{i>1} from MtpLastHidden
    ///   batch = BatchVerify(tokens, P)        // ONE pass; batch[i] = logits after tokens[i]
    ///   a = count of leading d_i with Accept(d_i, batch[i-1])
    ///   if a &lt; k-1: RestoreBatchSnapshot(P + 1 + a)               // GDN ring + KV rewind
    ///   MtpTruncateTo(P+1); re-run MtpForward for d_1..d_a with trunk hiddens (HiddenAt)
    ///   emit d_1..d_a
    ///   saved_main_logits = batch[a]          // the correction (or next certain token)
    ///   _savedHidden = HiddenAt(P + a); _nextPos = P + 1 + a
    /// </code>
    /// The rejected-path correction token is argmax(batch[a]) — it rides into the NEXT
    /// step's batch as t1, so the trunk runs exactly one batched pass per step and no
    /// separate correction forward exists (the #207 lesson: a per-step commit forward
    /// erases the batching win). At draftN=1 this emits exactly the legacy N=2
    /// sequence: every emitted token is argmax of main logits when pMin == 1.
    /// </summary>
    private void DecodeBatched(int maxTokens, ReadOnlySpan<int> stopTokenIds, Action<int> emitToken,
                               float pMin, int draftN, CancellationToken ct,
                               SamplingParams? sp = null, Random? rng = null, bool singleBlock = false)
    {
        bool sampled = sp is { Temperature: > 0f };
        bool trace = Environment.GetEnvironmentVariable("STINGRAY_TRACE_MTP") == "1";
        // Draft-chain hidden scratch: MtpLastHidden points into pass scratch that the
        // next MtpForward overwrites, so the chain copies it out between calls.
        var chainHidden = new float[_savedHidden.Length];
        int generated = 0;
        while (generated < maxTokens && (!singleBlock || generated == 0))
        {
            ct.ThrowIfCancellationRequested();

            int P = _nextPos;
            // Adaptive: once the probe committed to plain decode, run a per-token step (no
            // draft/verify). Greedy-identical to the MTP path; just emits argmax(saved) and
            // advances one position via a single Forward. Keeps the saved-state contract
            // (saved logits predict _nextPos, _savedHidden = hidden at _nextPos-1).
            int maxBlock = Math.Min(Math.Min(maxTokens - generated, _fwd.MaxBatchVerifyTokens), _fwd.MaxSeqLen - P);
            // Past the pass's hidden history the head has nothing to draft from: off for the rest of the call, whatever pMin is.
            bool pastHistory = !HeadCanFollow(_fwd, P);
            if (pastHistory) DecodeWithoutHead();
            else maxBlock = Math.Min(maxBlock, _fwd.MtpHistoryLimit - P);
            // A block returns the next token, so it must not fall into the plain loops below (they draw and emit until the
            // budget is spent, leaving the last emitted token unfed). With no room for a draft, or no batched verify, the
            // block takes one plain step, with the head off for the rest of the request so its KV cache is not left behind.
            if (singleBlock && (maxBlock < 2 || !_fwd.SupportsBatchVerify)) DecodeWithoutHead();
            bool headOff = (pMin >= 1.0f || pastHistory) && _specCommitted && !_specOn;
            if (headOff && (_copy is null || maxBlock < 1 + CopyLengthMin || !_fwd.SupportsBatchVerify))
            {
                int tp = sampled ? NextSampled(sp!, rng!) : _hasSavedArgmax ? _savedMainArgmax : ArgMax(_savedMainLogits);
                if (IsStop(tp, stopTokenIds)) { StopToken = tp; return; }
                emitToken(tp); generated++;
                if (generated >= maxTokens) return;
                ReadOnlySpan<float> lg = _fwd.Forward(tp, P);
                lg.CopyTo(_savedMainLogits);
                _hasSavedArgmax = false;
                _fwd.LastHidden.CopyTo(_savedHidden);
                _nextPos = P + 1;
                continue;
            }
            // Step sizing: the batch holds t1 + the draft chain, bounded by the
            // remaining token budget (a step never verifies tokens it can't emit),
            // the pass's snapshot-ring capacity, and the context window.
            int kEff = Math.Min(1 + draftN, maxBlock);

            // Per-step capability re-check (#130: SnapKV compaction turns it off).
            // kEff < 2 also routes here: a 1-token "batch" is just a plain decode
            // step, which the sequential loop already implements. A single block
            // never gets here: the check above has already turned the head off for it.
            if (kEff < 2 || !_fwd.SupportsBatchVerify)
            {
                if (sampled) DecodePlainSampled(maxTokens - generated, stopTokenIds, emitToken, sp!, rng!, ct);
                else DecodeSequential(maxTokens - generated, stopTokenIds, emitToken, pMin, ct);
                return;
            }

            // ── Token 1: argmax of last main logits (greedy correctness), or in sampled mode the pending correction or a
            //    draw from them (distributed exactly as plain sampling) ──
            int t1 = sampled ? NextSampled(sp!, rng!) : _hasSavedArgmax ? _savedMainArgmax : ArgMax(_savedMainLogits);
            if (IsStop(t1, stopTokenIds)) { StopToken = t1; return; }
            emitToken(t1); generated++;

            // What followed the last tokens the previous time they occurred (empty without a match of CopyNgramMin or more).
            int[] copied = _copy is not null && maxBlock > CopyLengthMin
                ? ProposeCopy(Math.Min(_copyLength + (headOff ? 0 : 1), maxBlock - 1)) : [];
            if (headOff)
            {
                if (copied.Length < CopyLengthMin)
                {
                    // No head and nothing to copy: one plain step, as above, with t1 already emitted.
                    if (generated >= maxTokens) return;
                    ReadOnlySpan<float> one = _fwd.Forward(t1, P);
                    one.CopyTo(_savedMainLogits);
                    _hasSavedArgmax = false;
                    _fwd.LastHidden.CopyTo(_savedHidden);
                    _nextPos = P + 1;
                    continue;
                }
                kEff = 1;   // no head drafts; the copied tokens follow t1
            }

            var block = DraftBlock(t1, P, kEff, headOff, copied, sp, rng, argmaxAllowed: pMin >= 1.0f, chainHidden);
            int[] tokens = block.Tokens;

            // ── ONE batched main verify over tokens[0..kEff) ──────────
            // A pure-greedy verify can return just the per-position argmaxes
            // (k*8 bytes) instead of k full-vocab logits vectors. pMin < 1.0 still needs
            // the distributions (AcceptDraft's softmax branch), so it keeps the full download.
            bool argmaxFast = block.ArgmaxFast;
            _phaseSw.Restart();
            float[][]? batch = null;
            (int Index, float Value)[]? verifyArgmax = null;
            if (argmaxFast) verifyArgmax = _fwd.BatchVerifyArgmax(tokens, P);
            else            batch = _fwd.BatchVerify(tokens, P);
            VerifyMs += _phaseSw.Elapsed.TotalMilliseconds;

            int a = CommitBlock(block, batch, verifyArgmax, stopTokenIds, pMin, sp, rng, trace, out bool stopHit);
            for (int i = 1; i <= a; i++)
            {
                emitToken(tokens[i]); generated++;
            }
            if (stopHit) return;
        }
    }

    /// <summary>One verify block: the certain token, then the head's drafts, then any copied tokens.</summary>
    private sealed class Block
    {
        public int Position, HeadDrafts;
        public bool HeadOff, ArgmaxFast;
        public int[] Tokens = [];
        public float[][]? Proposals;   // sampled mode: the head's distribution per chain position
    }

    private Block? _shared;            // the block between BeginSharedBlock and EndSharedBlock
    private float[] _chainHidden = [];

    /// <summary>
    /// First half of a block whose verify is run by the caller, together with other requests' blocks: chooses the drafts that
    /// follow <paramref name="current"/> (already emitted by the scheduler) and returns the tokens to verify, one or more.
    /// The pass must be bound to this request here and in <see cref="EndSharedBlock"/>.
    /// </summary>
    internal int[] BeginSharedBlock(int current, int limit, SamplingParams sp, Random rng, out bool wantsWinners)
    {
        if (sp.HasHistoryPenalty) throw new ArgumentException("A draft block does not support history penalties.", nameof(sp));
        StopToken = -1;
        _pendingToken = -1;
        int P = _nextPos;
        int maxBlock = Math.Min(Math.Min(limit, _fwd.MaxBatchVerifyTokens), _fwd.MaxSeqLen - P);
        if (HeadCanFollow(_fwd, P)) maxBlock = Math.Min(maxBlock, _fwd.MtpHistoryLimit - P);
        else DecodeWithoutHead();
        if (maxBlock < 2) DecodeWithoutHead();
        bool headOff = _specCommitted && !_specOn;
        NoteToken(current);
        int[] copied = _copy is not null && maxBlock > CopyLengthMin
            ? ProposeCopy(Math.Min(_copyLength + (headOff ? 0 : 1), maxBlock - 1)) : [];
        if (headOff && copied.Length < CopyLengthMin) copied = [];
        if (_chainHidden.Length != _savedHidden.Length) _chainHidden = new float[_savedHidden.Length];
        _shared = DraftBlock(current, P, headOff ? 1 : 2, headOff, copied, sp.Temperature > 0f ? sp : null, rng, argmaxAllowed: true, _chainHidden);
        wantsWinners = _shared.ArgmaxFast;
        return _shared.Tokens;
    }

    /// <summary>
    /// Second half: accepts drafts by the same rule as <see cref="Decode"/>, rolls the request back to the last accepted one and
    /// returns the next certain token (or the stop token, not accepted).
    /// </summary>
    internal int EndSharedBlock(float[][]? batch, (int Index, float Value)[]? winners, ReadOnlySpan<int> stops, List<int> accepted,
        SamplingParams sp, Random rng)
    {
        var block = _shared ?? throw new InvalidOperationException("No shared block was begun.");
        _shared = null;
        bool sampled = sp.Temperature > 0f;
        int a = CommitBlock(block, batch, winners, stops, 1f, sampled ? sp : null, rng,
            Environment.GetEnvironmentVariable("STINGRAY_TRACE_MTP") == "1", out _);
        accepted.Clear();
        for (int i = 1; i <= a; i++)
        {
            NoteToken(block.Tokens[i]);
            accepted.Add(block.Tokens[i]);
        }
        if (StopToken >= 0) return StopToken;
        if (sampled) return NextSampled(sp, rng);
        return _hasSavedArgmax ? _savedMainArgmax : ArgMax(_savedMainLogits);
    }

    /// <summary>Drafts for the certain token <paramref name="t1"/> at <paramref name="P"/>: <paramref name="kEff"/> - 1 from the head,
    /// extended by <paramref name="copied"/> when it agrees with them.</summary>
    private Block DraftBlock(int t1, int P, int kEff, bool headOff, int[] copied, SamplingParams? sp, Random? rng, bool argmaxAllowed,
        float[] chainHidden)
    {
        bool sampled = sp is { Temperature: > 0f };
        int vocab = _savedMainLogits.Length;
        // ── MTP draft chain: kEff−1 proposals ─────────────────────
        // d1 is conditioned on the trunk's h@P-1; deeper drafts self-chain on
        // the MTP block's own output hidden (NEXTN/EAGLE-style — verification
        // corrects any quality loss, so this only affects acceptance rate).
        _phaseSw.Restart();
        var tokens = new int[kEff];
        tokens[0] = t1;
        // Sampled mode keeps each draft's proposal distribution q (the head's logits buffer is reused by the next call).
        float[][]? qDists = sampled ? new float[kEff][] : null;
        ReadOnlySpan<float> prevH = _savedHidden;
        for (int i = 1; i < kEff; i++)
        {
            ReadOnlySpan<float> mtpLogits = _fwd.MtpForward(tokens[i - 1], P + i - 1, prevH);
            if (sampled)
            {
                while (_qScratch.Count <= i) _qScratch.Add(new float[vocab]);
                qDists![i] = _qScratch[i];
                tokens[i] = Sampler.SampleWithDistribution(mtpLogits, sp!, qDists[i], rng);
            }
            else tokens[i] = ArgMax(mtpLogits);
            if (i < kEff - 1)
            {
                var selfH = _fwd.MtpLastHidden;
                if (selfH.Length != chainHidden.Length)
                    throw new InvalidOperationException(
                        $"MtpLastHidden length {selfH.Length} != EmbeddingDim {chainHidden.Length}; " +
                        "the forward pass must capture the MTP block output for chained drafting.");
                selfH.CopyTo(chainHidden);
                prevH = chainHidden;
            }
        }
        int headDrafts = kEff - 1;
        // Copied tokens extend the head's chain only when they agree with all of it.
        if (copied.Length > headDrafts && copied.AsSpan(0, headDrafts).SequenceEqual(tokens.AsSpan(1, headDrafts)))
        {
            kEff = 1 + copied.Length;
            Array.Resize(ref tokens, kEff);
            copied.CopyTo(tokens, 1);
        }
        _totalDraftsEmitted += kEff - 1;
        DraftMs += _phaseSw.Elapsed.TotalMilliseconds;
        return new Block
        {
            Position = P, HeadDrafts = headDrafts, HeadOff = headOff, Tokens = tokens, Proposals = qDists,
            ArgmaxFast = !sampled && argmaxAllowed && _fwd.SupportsBatchVerifyArgmax,
        };
    }

    /// <summary>
    /// Accepts a verified block's leading drafts, rolls the trunk back past them, refreshes the head's cache and saves the state
    /// the next step starts from. Returns the number accepted; the caller emits <c>Tokens[1..a]</c>.
    /// </summary>
    private int CommitBlock(Block block, float[][]? batch, (int Index, float Value)[]? verifyArgmax, ReadOnlySpan<int> stopTokenIds,
        float pMin, SamplingParams? sp, Random? rng, bool trace, out bool stopHit)
    {
        int[] tokens = block.Tokens;
        int P = block.Position, kEff = tokens.Length, headDrafts = block.HeadDrafts, t1 = tokens[0];
        bool headOff = block.HeadOff, argmaxFast = block.ArgmaxFast;
        float[][]? qDists = block.Proposals;
        bool sampled = sp is { Temperature: > 0f };
        int vocab = _savedMainLogits.Length;
        float[] pDist = sampled ? (_pDist ??= new float[vocab]) : [];
        float[] pointMass = sampled && _copy is not null ? (_pointMass ??= new float[vocab]) : [];
        // Verifier's greedy correction at draft position `pos` (argmax of the logits there).
        int Target(int pos) => argmaxFast ? verifyArgmax![pos].Index : ArgMax(batch![pos]);

        // ── Greedy accept: count leading agreeing drafts ──────────
        // An accepted STOP draft also ends the chain here, EXCLUDED from `a`:
        // like the sequential path, the stop token is neither emitted nor
        // committed — clamping acceptance before the rollback below keeps
        // every piece of state (trunk KV, GDN ring restore, MTP KV, hidden
        // history, _nextPos) consistent at newPos, where the pre-#208-review
        // emit-loop stop check returned with the caches stranded past _nextPos.
        int a = 0;
        stopHit = false;
        int correction = -1;
        for (int i = 1; i < kEff; i++)
        {
            bool accept;
            if (sampled)
            {
                // Speculative sampling: accept d with probability min(1, p(d) / q(d)); on rejection the correction is
                // drawn from the residual max(0, p - q), which keeps the emitted distribution equal to p.
                Sampler.BuildFilteredDistribution(batch![i - 1], sp!, pDist);
                // A copied token was proposed with certainty: its q is a point mass, so it is accepted with probability p(d).
                bool isCopy = i > headDrafts;
                float[] q = isCopy ? pointMass : qDists![i];
                if (isCopy) pointMass[tokens[i]] = 1f;
                float pd = pDist[tokens[i]], qd = q[tokens[i]];
                accept = qd > 0f && (pd >= qd || rng!.NextDouble() * qd < pd);
                if (!accept) correction = Sampler.ResampleResidual(pDist, q, rng!);
                if (isCopy) pointMass[tokens[i]] = 0f;
            }
            else
            {
                int target = Target(i - 1);
                accept = argmaxFast
                    ? tokens[i] == target                              // pMin>=1.0: argmax-match only
                    : AcceptDraft(tokens[i], target, batch![i - 1], pMin, out _);
            }
            if (!accept) break;
            if (IsStop(tokens[i], stopTokenIds)) { stopHit = true; StopToken = tokens[i]; break; }
            a++;
        }
        _totalDraftsAccepted += a;
        int newPos = P + 1 + a;

        int copyDrafts = kEff - 1 - headDrafts;
        if (copyDrafts > 0)
        {
            int copyAccepted = Math.Max(0, a - headDrafts);
            CopyDrafted += copyDrafts;
            CopyAccepted += copyAccepted;
            // Two successes at the intermediate length before risking a long block.
            // A miss wastes the tail and may need a short replay after the nearest checkpoint.
            int longest = Math.Max(CopyLengthMin, _fwd.MaxBatchVerifyTokens - 2);
            if (copyAccepted == copyDrafts)
            {
                if (_copyLength < CopyLengthUsual) _copyLength = Math.Min(_copyLength * 2, Math.Min(CopyLengthUsual, longest));
                else if (++_copyRuns >= 3)
                    _copyLength = _copyRuns >= 5 ? longest : Math.Min(Qwen4ExpForwardPass.NormalVerifyTokens - 2, longest);
            }
            else
            {
                _copyRuns = 0;
                _copyLength = copyAccepted * 2 < copyDrafts
                    ? Math.Max(CopyLengthMin, Math.Min(_copyLength, CopyLengthUsual) / 2) : Math.Min(_copyLength, CopyLengthUsual);
            }
        }

        // The probe judges the head's own drafts only.
        if (pMin >= 1.0f && !_specCommitted)
        {
            _probeAccepted += Math.Min(a, headDrafts);
            _probeDrafted += headDrafts;
            if (++_probeStepsDone >= _mtpProbeSteps)
            {
                float probeAcc = _probeDrafted > 0 ? (float)_probeAccepted / _probeDrafted : 0f;
                _specOn = _mtpMinAccept <= 0f || probeAcc >= _mtpMinAccept;
                _specCommitted = true;
                if (Environment.GetEnvironmentVariable("STINGRAY_TRACE_MTP") == "1")
                    Console.Error.WriteLine(
                        $"[mtp-adaptive] probe acceptance {probeAcc:P0} over {_probeStepsDone} steps → " +
                        (_specOn ? "KEEP MTP" : "switch to plain per-token decode"));
            }
        }

        if (EngineEvents.Enabled)
            EngineEvents.Emit(new(EngineEventKind.MtpStep, A: P, B: kEff - 1, C: a));

        if (trace)
            Console.Error.WriteLine(
                $"[mtp-batch] P={P} k={kEff} t1={t1} " +
                $"drafts=[{string.Join(",", tokens[1..])}] accepted={a}/{kEff - 1}" +
                (a < kEff - 1 ? $" correction={(sampled ? correction : Target(a))}" : ""));

        _phaseSw.Restart();
        // ── Roll back the rejected tail (no-op when fully accepted) ──
        if (newPos < P + kEff)
            _fwd.RestoreBatchSnapshot(newPos);
        CommitMs += _phaseSw.Elapsed.TotalMilliseconds;

        // ── MTP KV refresh ────────────────────────────────────────
        // The chain wrote MTP K/V at P (trunk-quality) and P+1..P+kEff-2
        // (self-hidden quality). Rewind to P+1 and rewrite the ACCEPTED
        // positions with the trunk hiddens the verify produced, so future
        // drafts attend over trunk-quality K/V — the same per-position
        // contract the legacy N=2 commit kept. The rejected-path correction's
        // MTP entry is written by the NEXT step's first chain call.
        _phaseSw.Restart();
        if (!headOff)
        {
            _fwd.MtpTruncateTo(P + 1);
            for (int i = 1; i <= a; i++)
                _fwd.MtpAdvanceCache(tokens[i], P + i, HiddenAtChecked(P + i - 1));
        }
        DraftMs += _phaseSw.Elapsed.TotalMilliseconds;

        // ── Saved state for the next step ─────────────────────────
        // batch[a] predicts position newPos: it is the next certain token —
        // the correction on a reject, the chain continuation on full accept,
        // or the (un-emitted, un-committed) stop on stopHit. All caches sit
        // exactly at newPos, so a follow-up call resumes consistently.
        if (argmaxFast) { _savedMainArgmax = verifyArgmax![a].Index; _hasSavedArgmax = true; }
        else            { batch![a].CopyTo(_savedMainLogits, 0); _hasSavedArgmax = false; }
        // Sampled mode: after a rejection the next certain token is the residual draw, not a fresh draw from batch[a]
        // (which predicts the same position). After an accepted stop draft nothing is pending.
        _pendingToken = sampled && !stopHit && a < kEff - 1 ? correction : -1;
        if (!headOff) HiddenAtChecked(newPos - 1).CopyTo(_savedHidden);
        _nextPos = newPos;
        return a;
    }

    /// <summary>
    /// <see cref="IForwardPass.HiddenAt"/> with an invariant check: the batched verify
    /// must have populated the hidden-history slot for every batch position.
    /// </summary>
    private ReadOnlySpan<float> HiddenAtChecked(int position)
    {
        var h = _fwd.HiddenAt(position);
        if (h.Length != _savedHidden.Length)
            throw new InvalidOperationException(
                $"HiddenAt({position}) returned {h.Length} floats, expected {_savedHidden.Length}. " +
                "BatchVerify must write the per-position trunk hiddens into the MTP hidden " +
                "history (the PrefillMtp contract, issue #33).");
        return h;
    }

    /// <summary>
    /// MTP draft acceptance check (issue #38). Always accepts when the draft is the
    /// verifier's argmax. Under <paramref name="pMin"/> &lt; 1.0, ALSO accepts when
    /// the draft's softmax probability under <paramref name="mainLogits"/> meets the
    /// threshold. The softmax is computed in numerically-stable max-shift form; only
    /// the draft's probability is materialised (no full distribution write).
    /// </summary>
    /// <param name="draft">Token id proposed by the MTP head.</param>
    /// <param name="target">Argmax of <paramref name="mainLogits"/> (= the greedy
    /// correction token).</param>
    /// <param name="mainLogits">Verifier logits at the position the draft predicts.</param>
    /// <param name="pMin">Acceptance threshold; <c>1.0</c> = argmax-match only.</param>
    /// <param name="draftProb">Computed <c>softmax(mainLogits)[draft]</c>, or <c>0</c>
    /// when no softmax was needed (pMin &gt;= 1.0). Surfaced for trace logging.</param>
    private static bool AcceptDraft(int draft, int target, ReadOnlySpan<float> mainLogits,
                                    float pMin, out float draftProb)
    {
        if (draft == target)
        {
            draftProb = 0f;
            return true;
        }
        if (pMin >= 1.0f)
        {
            draftProb = 0f;
            return false;
        }
        draftProb = SoftmaxProbAt(mainLogits, draft);
        return draftProb >= pMin;
    }

    /// <summary>
    /// Numerically-stable softmax probability of <paramref name="idx"/> under
    /// <paramref name="logits"/>: one max-pass, one exp-sum-pass, then the single
    /// ratio. O(2V) reads; vocab fits in L2 so latency is negligible per MTP iter.
    /// </summary>
    private static float SoftmaxProbAt(ReadOnlySpan<float> logits, int idx)
    {
        float max = logits[0];
        for (int i = 1; i < logits.Length; i++)
            if (logits[i] > max) max = logits[i];

        double sumExp = 0;
        for (int i = 0; i < logits.Length; i++)
            sumExp += Math.Exp(logits[i] - max);

        if (sumExp <= 0 || double.IsNaN(sumExp)) return 0f;
        return (float)(Math.Exp(logits[idx] - max) / sumExp);
    }

    // Greedy selection delegates to the engine's single argmax implementation —
    // spec-decode parity contracts hinge on draft selection, verification, and
    // production sampling all breaking ties identically (first max wins).
    private static int ArgMax(ReadOnlySpan<float> logits) => Sampler.Greedy(logits);

    private static bool IsStop(int token, ReadOnlySpan<int> stopTokenIds)
    {
        foreach (int s in stopTokenIds)
            if (token == s) return true;
        return false;
    }

}
