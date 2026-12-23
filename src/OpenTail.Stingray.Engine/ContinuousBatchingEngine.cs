using System.Diagnostics;
using System.Threading.Channels;
using OpenTail.Stingray.Core.Grammar;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Continuous batching inference engine: admits multiple concurrent requests and decodes them
/// in lock-step batches, amortizing weight reads across N sequences per decode step.
///
/// Flow:
///   1. Caller enqueues requests via <see cref="GenerateChunksAsync"/>.
///   2. Background batcher admits pending requests under a KV token budget (issue #183 Gap 3:
///      admission backpressure — a burst of long prompts queues instead of exhausting memory).
///   3. Admitted prompts prefill in chunks interleaved with decode steps (issue #183 Gap 1:
///      a long prompt no longer stalls every active sequence). When several prompts are
///      prefilling at once, their chunks run as one packed forward pass
///      (<see cref="ForwardPass.PrefillPackedMulti"/>, issue #183 Gap 2) so weight reads are
///      amortized across prompts exactly like decode batching.
///   4. Decode all active sequences together. The sequential Qwen4 adapter can verify a block per request.
///   5. Sequences that hit EOS or max tokens are retired; their caches are returned to the pool.
///
/// Requires a batching adapter for the model. TurboQuant KV cache is not supported.
///
/// Reasoning support: when constructed with <c>thinkTokenId</c> / <c>endThinkTokenId</c>,
/// the engine splits each sequence's output into <see cref="GenerateChunkKind.Thinking"/>
/// and <see cref="GenerateChunkKind.Text"/> chunks. Per-sequence state tracks the current
/// reasoning mode and uses independent UTF-8 decoders so multi-byte chars in either stream
/// reassemble cleanly.
/// </summary>
public sealed class ContinuousBatchingEngine : IInferenceEngine, IContinuousBatchingObservability, ISavedPrefixStateHost, IDisposable
{
    // A request may emit at most one chunk per generated token plus usage, stop and two UTF-8
    // decoder flush chunks. The transport remains non-blocking for the batcher, while this bound
    // prevents an abandoned reader from accumulating an unbounded response in its channel. 32,768 chunks are a few
    // megabytes, and match Qwen4's default context: a thinking model needs more than the 4,096 this was until 2026-12-22.
    private const int MaxBufferedOutputChunks = 32_768;

    /// <summary>The most new tokens one request may ask for: the output buffer less a margin. A larger request is refused by the
    /// engine with an exception, so the HTTP layer checks this first and answers 400 instead of 500.</summary>
    public const int MaxNewTokensLimit = MaxBufferedOutputChunks - 4;
    private readonly IBatchedForwardPass _fwd;
    private readonly IKvCache _kvCache;
    private readonly bool _ownsKvCache;
    private readonly ITokenizer _tokenizer;
    private readonly int _maxBatchSize;
    // Requests waiting for admission (see QueueDepth) may not exceed this; int.MaxValue when unlimited.
    private readonly int _maxQueuedRequests;
    private readonly int _thinkTokenId;
    private readonly int _endThinkTokenId;
    private readonly bool _thinkingEnabled;

    // Issue #183 Gap 1: tokens of prompt prefilled per batcher iteration. Between chunks
    // every active sequence advances one decode step. 0 disables chunking (a prompt
    // prefills in one blocking call — the pre-#183 behavior). SnapKV also disables
    // chunking: its prefill eviction only runs on a fresh full-prompt prefill.
    private readonly int _prefillChunkTokens;
    private readonly bool _chunkingEnabled;
    private readonly IPrefixCacheableBatchedForwardPass? _prefixFwd;
    private readonly long _prefixCacheBytes;
    private long _prefixCacheUsedBytes;
    private long _prefillTokensReused;
    private long _crossSessionPrefixTokensShared;
    private long _prefixCacheHits;
    private long _prefixCacheMisses;
    private long _prefixCacheHitTokens;
    private long _prefixCacheMissMatchedTokens;
    private int _prefixCacheLastHitLength;
    private int _prefixCacheLastMissLongestMatch;
    private long _prefixCacheEvictions;
    private int _prefixCacheEntryCount;
    // Accessed only by the batcher thread. MRU is at index 0.
    private readonly List<PrefixCacheEntry> _prefixCache = [];

    // Issue #183 Gap 3: max total KV tokens committed across admitted sequences. Each
    // sequence reserves promptTokens + MaxNewTokens (clamped to MaxSeqLen) at admission
    // and releases the reservation when it retires. long.MaxValue = unlimited.
    private readonly long _kvTokenBudget;
    private long _committedTokens; // batcher-thread only

    private readonly Channel<PendingRequest> _queue =
        Channel.CreateUnbounded<PendingRequest>(new UnboundedChannelOptions { SingleWriter = false, SingleReader = true });
    private readonly Task _batcherTask;
    private volatile bool _disposed;
    private volatile Exception? _failure; // set once, when the batcher loop dies on an unhandled error
    private readonly IExecutionTurnGate? _turnGate;
    private readonly CancellationTokenSource _lifetime = new();

    // Observability counters (updated via Interlocked).
    private int _pendingCount;
    private int _activeCount;
    private long _batchedArgmaxSteps;
    private long _batchedFullLogitsSteps;
    private long _batchedArgmaxSequences;
    private long _batchedFullLogitsSequences;

    private sealed class PendingRequest(string prompt, SamplingParams sp, CancellationToken ct, Channel<GenerateChunk> output,
        string? canonicalHistoryPrefix, RetainedSequenceState? retainedState = null,
        ISequenceKvCache? retainedCache = null, int turnStartPosition = 0,
        Func<int, bool>? reservationRenewer = null)
    {
        public readonly string Prompt = prompt;
        public readonly SamplingParams Sp = sp;
        public readonly CancellationToken Ct = ct;
        public readonly Channel<GenerateChunk> Output = output;
        public readonly string? CanonicalHistoryPrefix = canonicalHistoryPrefix;
        public readonly RetainedSequenceState? RetainedState = retainedState;
        public ISequenceKvCache? RetainedCache = retainedCache;
        public readonly int TurnStartPosition = turnStartPosition;
        public readonly Func<int, bool>? ReservationRenewer = reservationRenewer;
        public int[]? Tokens; // memoized tokenization (admission may retry under backpressure)
        /// <summary>Pictures in <see cref="Tokens"/>, in order. Empty for text.</summary>
        public PromptPicture[] Pictures = [];
        /// <summary>Timestamps and counts for telemetry; written by the batcher thread, read once by the consumer at the end.</summary>
        public readonly RequestTelemetry Telemetry = new();
    }

    /// <summary>
    /// Per-request measurements for stats and telemetry (counts and ticks only). Plain fields: the batcher thread writes
    /// them before it completes the output channel and the consumer reads them after, so the channel completion orders them.
    /// </summary>
    private sealed class RequestTelemetry
    {
        public readonly long StartTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        public long PrefillStartTicks, PrefillEndTicks;
        public int PromptTokens, ReusedTokens, OutputTokens;

        public GenerationStats Snapshot(int outputTokens)
        {
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            static long Ms(long from, long to) => (long)System.Diagnostics.Stopwatch.GetElapsedTime(from, to).TotalMilliseconds;
            bool prefilled = PrefillEndTicks > PrefillStartTicks && PrefillStartTicks != 0;
            return new GenerationStats(
                PromptTokens, ReusedTokens, outputTokens,
                EncodeMs: PrefillStartTicks != 0 ? Ms(StartTicks, PrefillStartTicks) : 0,
                PrefillMs: prefilled ? Ms(PrefillStartTicks, PrefillEndTicks) : 0,
                FirstTokenMs: PrefillEndTicks != 0 ? Ms(StartTicks, PrefillEndTicks) : -1,
                TotalMs: Ms(StartTicks, now));
        }
    }

    private sealed class PrefixCacheEntry(int[] tokens, ISequenceKvCache cache, long bytes)
    {
        public readonly int[] Tokens = tokens;
        public readonly ISequenceKvCache Cache = cache;
        public readonly long Bytes = bytes;
        /// <summary>A saved document cache loaded by the caller: never evicted, only released.</summary>
        public bool Pinned;
    }

    /// <summary>Work that must run on the batcher thread (the prefix list and the forward pass are its own).</summary>
    private sealed class ControlAction(Action run, Action<Exception> fail)
    {
        public readonly Action Run = run;
        public readonly Action<Exception> Fail = fail;
    }

    private readonly Channel<ControlAction> _control =
        Channel.CreateUnbounded<ControlAction>(new UnboundedChannelOptions { SingleWriter = false, SingleReader = true });

    /// <summary>A sequence whose prompt is being prefilled chunk-by-chunk.</summary>
    private sealed class PrefillingSeq
    {
        public required PendingRequest Req;
        public required int[] Tokens;
        public required ISequenceKvCache Cache;
        public required long ProjectedTokens; // KV budget reservation, released on retire
        public RetainedSequenceState? RetainedState;
        public int TurnStartPosition;
        public int StartPosition;
        public int Consumed;                  // prompt tokens prefilled so far
        public int InitialConsumed;           // reused immutable prefix; mixed snapshots are not promoted
        public int CacheablePrefixLength;     // aligned canonical/request prefix to retain after prefill
        public PrefixCacheEntry? RetainedEntry; // the prefix entry this request retained, if any
        /// <summary>Positions, ascending, whose state is also retained on the way: starts this prompt shares with others (exact-state adapters only).</summary>
        public Queue<int> SharedStarts = new();
        public Func<int, bool>? ReservationRenewer;
        /// <summary>The first picture not read yet, or null.</summary>
        public PromptPicture? NextPicture
        {
            get
            {
                foreach (var picture in Req.Pictures) if (picture.Start >= Consumed) return picture;
                return null;
            }
        }
    }

    private sealed class ActiveSeq
    {
        public RequestTelemetry? Telemetry;
        public required int CurrentToken;
        public required int Position;       // position at which CurrentToken will be decoded
        public required ISequenceKvCache Cache;
        public required SamplingParams Sp;
        public required Channel<GenerateChunk> Output;
        public required System.Collections.Immutable.ImmutableArray<int> StopIds;
        public required Random Rng;
        public required CancellationToken Ct;
        public required long ProjectedTokens;
        public RetainedSequenceState? RetainedState;
        public int TurnStartPosition;
        public List<int>? GeneratedTokenIds;
        // Final-state retention (TryRetainFinalState): the prompt and every sampled token, in order. Null when off.
        public int[]? RetainPrompt;
        public List<int>? RetainSampled;
        public PrefixCacheEntry? BoundaryEntry;   // the prompt-boundary entry this request retained, if any
        public Func<int, bool>? ReservationRenewer;
        /// <summary>
        /// Set when the rolling reservation cannot fund the token this step would produce. The
        /// step still runs so the pending token materialises; the newly sampled token is then
        /// discarded unlogged and unemitted via the `done` disjunction below.
        /// </summary>
        public bool StopAfterStep;
        /// <summary>
        /// Set with <see cref="StopAfterStep"/> when the context window, not the KV reservation, ends the sequence
        /// (A29). Such a stop is not a budget stop: it is reported with the length reason, as MaxNewTokens is.
        /// </summary>
        public bool StopAtContextEnd;
        // Per-sequence grammar/FSM constraint (issue #374/#377). Null = unconstrained decoding for
        // this sequence (the common case). When non-null the batcher advances it with every emitted
        // token via Accept and, while it reports IsConstraining, masks this sequence's logits row via
        // Filter before sampling — forcing tool-call arguments to satisfy the schema. The instance is
        // built per request (ChatTemplateRenderer.BuildToolArgumentConstraint) and is single-request.
        public ITokenConstraint? Constraint;
        // Per-sequence constrained-choice state (SamplingParams.AllowedChoices). Null = no choice
        // constraint (the common case). When non-null the batcher masks this sequence's logits row
        // to the trie's currently-allowed continuation tokens before sampling, advances it with the
        // chosen token via Advance, and stops the sequence the moment IsComplete is true — mirrors
        // the choice-constraint semantics the now-deleted InferenceSession implemented directly.
        public TokenChoiceTrie.ChoiceState? ChoiceState;
        /// <summary>
        /// Set when the choice constraint was already complete after the very first sampled token
        /// (e.g. "YES" is itself an allowed choice). That token's KV row is not yet materialised —
        /// materialising it still requires one more decode step, like the rolling-reservation
        /// off-by-one below — so this behaves like <see cref="StopAfterStep"/>: the step runs, the
        /// token it produces is discarded unlogged/unemitted, and the sequence retires as a natural
        /// completion (no truncation flag), not a stop token or a budget cutoff.
        /// </summary>
        public bool ChoiceAlreadyComplete;
        public MtpDecoder? Drafts;
        public List<int>? Accepted;
        public int? VerifiedNext;
        public int TokenCount;
        // Per-sequence stateful UTF-8 decoders: reassembles multi-byte characters
        // split across tokens (CJK, emoji, smart quotes). Independent decoders for
        // the answer stream and reasoning stream so neither pollutes the other.
        public Utf8StreamDecoder TextDec = new();
        public Utf8StreamDecoder ThinkDec = new();
        public bool InThinking;
        public int ThinkingCount;  // tokens accumulated in the current <think> block (resets on each <think> open)
        public List<int>? RecentTokens;
    }

    /// <param name="fwd">Forward pass implementation. Owned externally — caller disposes.</param>
    /// <param name="tokenizer">Tokenizer matching the model vocabulary.</param>
    /// <param name="modelId">Human-readable model identifier returned in API responses.</param>
    /// <param name="maxBatchSize">Maximum concurrent decode sequences. Clamped to ≥ 1.</param>
    /// <param name="thinkTokenId">
    /// Token ID of the model's <c>&lt;think&gt;</c> marker, or <c>-1</c> if the model has no reasoning
    /// stream. When <c>-1</c>, all chunks are emitted as <see cref="GenerateChunkKind.Text"/>.
    /// </param>
    /// <param name="endThinkTokenId">
    /// Token ID of the model's <c>&lt;/think&gt;</c> marker, or <c>-1</c>. Must be paired with
    /// a non-negative <paramref name="thinkTokenId"/> to enable reasoning-stream splitting.
    /// </param>
    /// <param name="prefillChunkTokens">
    /// Prompt tokens prefilled per batcher iteration (issue #183 Gap 1); active sequences
    /// decode one step between chunks. <c>0</c> = prefill each prompt in one blocking call.
    /// <c>-1</c> = auto (issue #189): <c>64</c> when the forward pass's dequant-once weight
    /// cache covers the model — small chunks are then nearly free, so a low decode-stall
    /// chunk is safe — otherwise <c>256</c> to keep the per-chunk re-dequant amortized.
    /// </param>
    /// <param name="kvBudgetBytes">
    /// KV-memory budget gating admission (issue #183 Gap 3). <c>0</c> = auto (half of
    /// available system RAM), negative = unlimited, positive = explicit byte budget.
    /// </param>
    /// <param name="prefixCacheBytes">
    /// Retained immutable prefix-KV budget. <c>0</c> disables it, negative is unlimited, and the
    /// default is 256 MiB. Only backends implementing <see cref="IPrefixCacheableBatchedForwardPass"/>
    /// use it; CUDA deliberately opts out until it has ref-counted device pages.
    /// </param>
    /// <param name="turnGate">
    /// Shared with the other models resident in the same compute domain, or <c>null</c> (the default: this engine never waits, and
    /// behaves exactly as before). When set, each batcher iteration (a prefill chunk plus one decode step) first takes a turn from
    /// the gate and gives it back before the next, so a busy model cannot starve another (plan 032, Phase 6).
    /// </param>
    public ContinuousBatchingEngine(
        IBatchedForwardPass fwd,
        ITokenizer tokenizer,
        string modelId,
        int maxBatchSize = 8,
        int thinkTokenId = -1,
        int endThinkTokenId = -1,
        int prefillChunkTokens = -1,
        long kvBudgetBytes = 0,
        long prefixCacheBytes = 256L * 1024 * 1024,
        IKvCache? kvCache = null,
        IExecutionTurnGate? turnGate = null,
        int? maxQueuedRequests = null)
    {
        ArgumentNullException.ThrowIfNull(fwd);
        ArgumentNullException.ThrowIfNull(tokenizer);
        if (maxQueuedRequests is < 1)
            throw new ArgumentOutOfRangeException(nameof(maxQueuedRequests), maxQueuedRequests, "A queue limit must be at least 1 when set.");
        _fwd = fwd;
        _turnGate = turnGate;
        _tokenizer = tokenizer;
        ModelId = modelId;
        _maxQueuedRequests = maxQueuedRequests ?? int.MaxValue;
        _maxBatchSize = Math.Max(1, maxBatchSize);
        _thinkTokenId = thinkTokenId;
        _endThinkTokenId = endThinkTokenId;
        _thinkingEnabled = thinkTokenId >= 0 && endThinkTokenId >= 0;

        // -1 = auto. Keep the larger chunk while the legacy dequant cache is dormant; small
        // chunks would repeatedly traverse the weights without a cache to amortize that work.
        _prefillChunkTokens = prefillChunkTokens >= 0
            ? prefillChunkTokens
            : (fwd.PrefillDequantCacheActive ? 64 : 256);
        _chunkingEnabled = _prefillChunkTokens > 0 && !fwd.SnapKvEnabled;
        _prefixFwd = fwd as IPrefixCacheableBatchedForwardPass;
        _prefixCacheBytes = _prefixFwd is null || fwd.SnapKvEnabled
            ? 0
            : prefixCacheBytes < 0 ? long.MaxValue : prefixCacheBytes;

        long budgetBytes = kvBudgetBytes switch
        {
            < 0 => long.MaxValue,
            0 => GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 2,
            _ => kvBudgetBytes,
        };
        _kvTokenBudget = budgetBytes == long.MaxValue
            ? long.MaxValue
            : Math.Max(1, budgetBytes / Math.Max(1, fwd.KvBytesPerToken));

        if (kvCache != null)
        {
            _kvCache = kvCache;
            _ownsKvCache = false;
        }
        else
        {
            // This cache is not consulted by real admission control (see the KvCache property
            // doc) — it exists only for callers that want to observe/compose with it directly.
            // Since nothing here writes to it, it must never be sized off _kvTokenBudget: the
            // default "auto" budget (half of available system RAM, see kvBudgetBytes above) is
            // a large but finite number, not long.MaxValue, so a budget-scaled placeholder here
            // eagerly allocates on the order of half the machine's RAM (CpuKvCache's constructor
            // is O(totalPages) — a billion-page cache does a billion-iteration enqueue loop in
            // the constructor itself) for a cache nothing ever reads from by default. A small
            // fixed placeholder is correct regardless of what the real budget resolves to.
            const int totalPages = 4_096;
            _kvCache = new CpuKvCache(totalPages, pageSizeTokens: 32, bytesPerToken: Math.Max(1, fwd.KvBytesPerToken));
            _ownsKvCache = true;
        }

        _batcherTask = Task.Run(BatcherLoop);
    }

    public string ModelId { get; }

    /// <summary>
    /// A paged KV cache instance sized from the same budget as real admission control, exposed for
    /// callers that want to observe/compose with it directly. <b>Not currently consulted by this
    /// engine's own admission control</b> — that runs entirely on <see cref="_committedTokens"/> /
    /// <see cref="_kvTokenBudget"/>, tracked independently. Reading <see cref="IKvCache.GetStatistics"/>
    /// here does not reflect this engine's real traffic.
    /// </summary>
    public IKvCache KvCache => _kvCache;

    /// <summary>Number of requests queued but not yet being generated.</summary>
    public int QueueDepth => _pendingCount;

    /// <summary>
    /// Refuses a request that would make the waiting count exceed the queue limit. The count already includes the
    /// request, and the caller's catch block undoes it. Requests that are running do not count.
    /// </summary>
    private void ThrowIfQueueFull()
    {
        if (Volatile.Read(ref _pendingCount) > _maxQueuedRequests)
            throw new EngineQueueFullException(ModelId, _maxQueuedRequests);
    }

    /// <summary>True once the batching loop has stopped on an unhandled error. Every later request is refused.</summary>
    public bool HasFailed => _failure is not null;

    private void ThrowIfFailed()
    {
        if (_failure is { } cause) throw new EngineFailedException(ModelId, cause);
    }

    /// <summary>Hands a request to the batcher, or refuses it at once when the queue is full or the loop has died.</summary>
    private async ValueTask EnqueueAsync(PendingRequest request, CancellationToken ct)
    {
        ThrowIfFailed();
        ThrowIfQueueFull();
        try { await _queue.Writer.WriteAsync(request, ct).ConfigureAwait(false); }
        catch (ChannelClosedException) when (_failure is not null) { throw new EngineFailedException(ModelId, _failure!); }
    }

    /// <summary>Number of requests currently being prefilled or decoded.</summary>
    public int ActiveRequests => _activeCount;

    /// <summary>Decode iterations that used the device-side greedy argmax tail.</summary>
    public long BatchedArgmaxSteps => Interlocked.Read(ref _batchedArgmaxSteps);

    /// <summary>Decode iterations that had to download full logits for sampling, constraints, or forced tokens.</summary>
    public long BatchedFullLogitsSteps => Interlocked.Read(ref _batchedFullLogitsSteps);

    /// <summary>Total sequence rows processed through the device-side greedy argmax tail.</summary>
    public long BatchedArgmaxSequences => Interlocked.Read(ref _batchedArgmaxSequences);

    /// <summary>Total sequence rows processed through the full-logits fallback path.</summary>
    public long BatchedFullLogitsSequences => Interlocked.Read(ref _batchedFullLogitsSequences);

    /// <summary>Total KV token budget gating admission (issue #183 Gap 3).</summary>
    public long KvTokenBudget => _kvTokenBudget;

    /// <summary>Backend-reported KV bytes per logical token, used by session residency planning.</summary>
    public long KvBytesPerToken => _fwd.KvBytesPerToken;

    /// <summary>Bytes every sequence holds regardless of length (see <see cref="IBatchedForwardPass.FixedBytesPerSequence"/>).</summary>
    public long FixedBytesPerSequence => _fwd.FixedBytesPerSequence;

    /// <summary>Whether a turn started after earlier positions keeps a snapshot (see <see cref="IBatchedForwardPass.KeepsTurnSnapshot"/>).</summary>
    public bool KeepsTurnSnapshot => _fwd.KeepsTurnSnapshot;

    /// <summary>Maximum logical sequence length accepted by the active backend.</summary>
    public int MaxSequenceLength => _fwd.MaxSeqLen;

    /// <inheritdoc/>
    /// <remarks>Tokenizes on the caller's thread and queues nothing. The same rule the batcher applies at admission
    /// (a prompt of <see cref="MaxSequenceLength"/> tokens or fewer is accepted).</remarks>
    public void CheckPromptFitsContext(string prompt)
    {
        int tokens = _tokenizer.Encode(prompt).Count;
        if (tokens > _fwd.MaxSeqLen)
            throw new ContextLimitExceededException(0, tokens, _fwd.MaxSeqLen);
    }

    /// <summary>
    /// docs/028 Phase 2: forks up to <paramref name="maxPrefixLength"/> leading positions off
    /// <paramref name="source"/>'s retained cache for a sibling session to seed from, using this
    /// engine's own <see cref="IPrefixCacheableBatchedForwardPass"/> — the same mechanism this
    /// engine's cross-request prefix cache already relies on for non-retained admissions, now
    /// reused for cross-session sharing rather than duplicated. Returns null when the active
    /// backend doesn't support prefix forking at all (the CPU forward pass does; CUDA
    /// deliberately opts out); <see cref="RetainedSequenceState.TryForkSharedPrefix"/> covers the
    /// remaining reasons (source in use, nothing retained, below one alignment block).
    /// </summary>
    internal (ISequenceKvCache Cache, int Length)? TryForkSharedPrefix(RetainedSequenceState source, int maxPrefixLength)
    {
        if (_prefixFwd is null) return null;
        var forked = source.TryForkSharedPrefix(_prefixFwd, maxPrefixLength);
        if (forked is { } result) Interlocked.Add(ref _crossSessionPrefixTokensShared, result.Length);
        return forked;
    }

    /// <inheritdoc/>
    public bool IsContinuousBatching => true;

    /// <summary>Configured upper bound for each incremental prefill work item.</summary>
    public int PrefillChunkTokens => _prefillChunkTokens;

    /// <summary>KV tokens currently reserved by admitted requests.</summary>
    public long CommittedKvTokens => Volatile.Read(ref _committedTokens);

    /// <summary>Configured prefix-cache capacity in bytes; <see cref="long.MaxValue"/> means unlimited.</summary>
    public long PrefixCacheBudgetBytes => _prefixCacheBytes;

    /// <summary>Bytes occupied by retained immutable prefix snapshots.</summary>
    public long PrefixCacheUsedBytes => Volatile.Read(ref _prefixCacheUsedBytes);

    /// <summary>Number of retained immutable prefix snapshots.</summary>
    public int PrefixCacheEntries => Volatile.Read(ref _prefixCacheEntryCount);

    /// <summary>Successful prefix-cache lookups.</summary>
    public long PrefixCacheHits => Interlocked.Read(ref _prefixCacheHits);

    /// <summary>Prefix-cache lookups which found no reusable prefix.</summary>
    public long PrefixCacheMisses => Interlocked.Read(ref _prefixCacheMisses);

    /// <summary>
    /// docs/028 Phase 2: total tokens shared via <see cref="TryForkSharedPrefix"/> (cross-session
    /// forking, driven by <c>HotSessionRuntime.CreateWithSharedPrefixHint</c>) — deliberately a
    /// separate counter from <see cref="PrefixCacheHits"/>/<see cref="PrefillTokensReused"/>, which
    /// track this engine's own LRU prefix cache for non-retained admissions, a related but
    /// distinct mechanism.
    /// </summary>
    public long CrossSessionPrefixTokensShared => Interlocked.Read(ref _crossSessionPrefixTokensShared);

    /// <summary>Prefix snapshots evicted to honour the configured cache capacity.</summary>
    public long PrefixCacheEvictions => Interlocked.Read(ref _prefixCacheEvictions);

    /// <summary>
    /// Total tokens served from retained prefixes — i.e. prefill work skipped. Hit COUNT alone
    /// does not say this: one hit reusing 4000 tokens and one reusing 8 are both "a hit".
    /// </summary>
    public long PrefixCacheHitTokens => Interlocked.Read(ref _prefixCacheHitTokens);

    /// <summary>Tokens reused by the most recent prefix-cache hit.</summary>
    public int PrefixCacheLastHitLength => Volatile.Read(ref _prefixCacheLastHitLength);

    /// <summary>
    /// Divergence point of the most recent MISS: how many leading tokens matched the best
    /// eligible retained prefix before the sequences differed. A miss with a long match means the
    /// retained prefixes are cut at the wrong granularity, not that the prompt was unrelated —
    /// two situations the miss counter cannot tell apart.
    /// </summary>
    public int PrefixCacheLastMissLongestMatch => Volatile.Read(ref _prefixCacheLastMissLongestMatch);

    /// <summary>Cumulative <see cref="PrefixCacheLastMissLongestMatch"/>: tokens that matched a
    /// retained prefix but were re-prefilled anyway. This is the recoverable-work estimate.</summary>
    public long PrefixCacheMissMatchedTokens => Interlocked.Read(ref _prefixCacheMissMatchedTokens);

    /// <summary>Whether this backend can retain and fork immutable KV-prefix pages.</summary>
    public bool PrefixCacheEnabled => _prefixCacheBytes > 0;

    /// <inheritdoc/>
    public long PrefillTokensReused => Interlocked.Read(ref _prefillTokensReused);

    /// <summary>
    /// Back-compat string-stream view of <see cref="GenerateChunksAsync"/>: yields only
    /// user-facing answer text, suppressing reasoning chunks. Equivalent to the default
    /// interface-method implementation on <see cref="IInferenceEngine"/> but callable
    /// directly on the concrete type.
    /// </summary>
    public async IAsyncEnumerable<string> GenerateAsync(
        string prompt,
        SamplingParams sp,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await foreach (var c in GenerateChunksAsync(prompt, sp, ct).WithCancellation(ct).ConfigureAwait(false))
        {
            if (c.Kind == GenerateChunkKind.Text)
                yield return c.Text;
        }
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<GenerateChunk> GenerateChunksAsync(
        string prompt,
        SamplingParams sp,
        CancellationToken ct = default,
        string? canonicalHistoryPrefix = null) => RunRequestAsync(prompt, sp, canonicalHistoryPrefix, null, [], ct);

    private Func<byte[], EncodedPicture>? _encodePicture;
    private int _picturePadId;
    private QwenVlVisionModel? _visionModel;
    private readonly SemaphoreSlim _visionGate = new(1, 1); // one picture at a time; also guards the model's disposal

    /// <summary>
    /// Enables picture input for qwen4exp. Call once at load, before any request. Takes ownership of <paramref name="model"/>.
    /// <paramref name="padId"/> is the <c>&lt;|image_pad|&gt;</c> token id.
    /// </summary>
    public void EnableQwenImageInput(QwenVlVisionModel model, int padId)
    {
        ArgumentNullException.ThrowIfNull(model);
        var encoder = new QwenVlVisionEncoder(model);
        EnablePictureInput(bytes => QwenPicturePrompt.Encode(encoder, bytes), padId);
        _visionModel = model;
    }

    internal void EnablePictureInput(Func<byte[], EncodedPicture> encode, int padId)
    {
        if (_fwd is not IPicturePrefillPass)
            throw new InvalidOperationException($"Image input in batching mode needs the qwen4exp forward pass, not {_fwd.GetType().Name}.");
        if (!_chunkingEnabled)
            throw new InvalidOperationException("Image input in batching mode needs chunked prefill (prefill chunk size above 0).");
        _picturePadId = padId;
        _encodePicture = new PictureReader(encode).Read;
    }

    /// <inheritdoc/>
    public bool SupportsImageInput => _encodePicture is not null;

    /// <summary>
    /// As <see cref="GenerateChunksAsync"/>, with one <c>&lt;|image|&gt;</c> marker in the prompt per picture. It uses the prefix cache
    /// as text does: a picture is matched by its content, so another question about the same one does not read it again.
    /// </summary>
    public async IAsyncEnumerable<GenerateChunk> GenerateImageChunksAsync(string prompt, IReadOnlyList<byte[]> imageBytes, SamplingParams sp,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(imageBytes);
        var encode = _encodePicture ?? throw new NotSupportedException("This engine is not configured for image input. Load the model's mmproj (STINGRAY_MMPROJ).");
        ValidateOutputBound(sp);
        prompt = prompt.Replace(QwenPicturePrompt.GenericMarker, QwenPicturePrompt.Markers, StringComparison.Ordinal);
        var tokens = _tokenizer.Encode(prompt);
        QwenPicturePrompt.CheckCount(tokens, _picturePadId, imageBytes.Count);
        var encoded = new EncodedPicture[imageBytes.Count];
        for (int i = 0; i < encoded.Length; i++)
        {
            await _visionGate.WaitAsync(ct).ConfigureAwait(false);
            try
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                byte[] bytes = imageBytes[i];
                encoded[i] = await Task.Run(() => encode(bytes), CancellationToken.None).ConfigureAwait(false);
            }
            finally { _visionGate.Release(); }
        }
        var (expanded, pictures) = QwenPicturePrompt.Expand(tokens, _picturePadId, encoded);
        await foreach (var chunk in RunRequestAsync(prompt, sp, null, expanded, pictures, ct).ConfigureAwait(false))
            yield return chunk;
    }

    private async IAsyncEnumerable<GenerateChunk> RunRequestAsync(string prompt, SamplingParams sp, string? canonicalHistoryPrefix,
        int[]? tokens, PromptPicture[] pictures, [EnumeratorCancellation] CancellationToken ct)
    {
        ValidateOutputBound(sp);
        // Grammar-constrained decoding (issue #374) is wired into the batched sampler (issue #377):
        // sp.Constraint flows through admission onto the per-sequence ActiveSeq, where the batcher
        // masks that sequence's logits row while it is constraining and advances it on every token.

        var channel = Channel.CreateUnbounded<GenerateChunk>(
            new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });

        var request = new PendingRequest(prompt, sp, ct, channel, canonicalHistoryPrefix) { Tokens = tokens, Pictures = pictures };
        // Telemetry is recorded once, here, whatever path ends the request. The caller's span context is captured
        // on the consumer's context and the span is emitted afterwards with its true start time, so Activity.Current
        // is never changed while the iterator is suspended between chunks.
        ActivityContext parentContext = Activity.Current?.Context ?? default;
        DateTimeOffset startedAt = DateTimeOffset.UtcNow;

        Interlocked.Increment(ref _pendingCount);
        try
        {
            try
            {
                await EnqueueAsync(request, ct).ConfigureAwait(false);
            }
            catch
            {
                // Disposed concurrently (writer completed) or caller-cancelled before the
                // write landed — undo the counter so QueueDepth doesn't drift.
                Interlocked.Decrement(ref _pendingCount);
                throw;
            }

            await foreach (var chunk in channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                yield return chunk;
        }
        finally
        {
            // The channel's completion state tells how the request ended: faulted = error, completed = success,
            // not completed (caller cancelled or abandoned the stream) = cancelled.
            var completion = channel.Reader.Completion;
            string outcome = completion.IsFaulted ? EngineTelemetry.OutcomeError
                : completion.IsCompletedSuccessfully ? EngineTelemetry.OutcomeSuccess
                : EngineTelemetry.OutcomeCancelled;
            EngineTelemetry.RecordBatchedRequest(
                request.Telemetry.Snapshot(request.Telemetry.OutputTokens), outcome, parentContext, startedAt);
        }
    }

    /// <summary>
    /// Generates one turn while retaining its backend-private cache in <paramref name="state"/>
    /// for a later appended turn. <paramref name="prompt"/> is an append-only suffix: callers
    /// own the authoritative execution log and must not repeat tokens already materialized by the
    /// state. The current implementation is intentionally limited to caches that implement
    /// <see cref="IRewindableSequenceKvCache"/>; unsupported backends fail closed.
    /// </summary>
    public async IAsyncEnumerable<GenerateChunk> GenerateRetainedChunksAsync(
        string prompt,
        SamplingParams sp,
        RetainedSequenceState state,
        [EnumeratorCancellation] CancellationToken ct = default,
        Func<int, bool>? reservationRenewer = null)
    {
        ArgumentNullException.ThrowIfNull(state);
        ValidateOutputBound(sp);
        var lease = state.Reserve();
        var channel = Channel.CreateUnbounded<GenerateChunk>(
            new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });

        Interlocked.Increment(ref _pendingCount);
        try
        {
            await EnqueueAsync(
                new PendingRequest(prompt, sp, ct, channel, canonicalHistoryPrefix: null, state,
                    lease.Cache, lease.TurnStartPosition, reservationRenewer), ct).ConfigureAwait(false);
        }
        catch
        {
            Interlocked.Decrement(ref _pendingCount);
            state.Fail(lease.Cache);
            throw;
        }

        // Read to completion, not to cancellation: the batcher retires a cancelled retained turn (rolling it back and
        // publishing its outcome) before it completes this channel. Only then does the caller see the cancellation,
        // so a rerun never finds the state still leased.
        await foreach (var chunk in channel.Reader.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
            yield return chunk;
        ct.ThrowIfCancellationRequested();
    }

    private static void ValidateOutputBound(SamplingParams sampling)
    {
        if (sampling.MaxNewTokens > MaxNewTokensLimit)
            throw new ArgumentOutOfRangeException(nameof(sampling),
                $"MaxNewTokens exceeds the non-blocking output limit of {MaxBufferedOutputChunks} chunks.");
    }

    private async Task BatcherLoop()
    {
        var pending = new Queue<PendingRequest>();
        var prefilling = new List<PrefillingSeq>();
        var active = new List<ActiveSeq>(_maxBatchSize);
        var tokensBuf = new int[_maxBatchSize];
        var posBuf = new int[_maxBatchSize];
        var cacheBuf = new ISequenceKvCache[_maxBatchSize];

        // An exception the per-request handlers didn't isolate (e.g. a backend failure
        // inside BatchForwardMulti) must not kill the batcher silently: without the
        // catch + finally-drain below, every in-flight caller would hang forever on a
        // never-completed channel and the per-sequence caches would leak.
        Exception? fatal = null;
        IDisposable? turn = null;   // this iteration's turn from the shared gate, when there is one
        try
        {
        while (!_disposed)
        {
            // Give the previous iteration's turn back before anything else, including the idle wait below: an engine with no work
            // must never hold the gate.
            turn?.Dispose();
            turn = null;

            // Issue #302: rebind the backend's thread-affine context (CUDA) before any forward
            // work this iteration. The loop's `await WaitToReadAsync().ConfigureAwait(false)` on
            // the idle path can resume the continuation on a different thread-pool thread than the
            // one that ran the previous step, so a single bind before the loop wouldn't hold. The
            // call is a no-op on CPU/Vulkan and free after the first call per thread.
            _fwd.BindToCurrentThread();

            // Pull everything queued so far into the local pending queue. Channels have
            // no peek, and admission backpressure needs to inspect the head request's
            // size without consuming it — hence the local FIFO.
            while (_queue.Reader.TryRead(out var queued))
                pending.Enqueue(queued);

            RunControlActions();

            PurgeCancelledPending(pending);
            AdmitPending(pending, prefilling, active);

            if (active.Count == 0 && prefilling.Count == 0)
            {
                // No active work — wait for a new request. (Admission always starts the
                // head request when nothing is running, so pending is empty here.)
                try
                {
                    // A control action (saved caches) also wakes the idle loop. WaitToReadAsync consumes nothing, so the
                    // wait left behind by the channel that did not fire is harmless.
                    var request = _queue.Reader.WaitToReadAsync().AsTask();
                    if (!request.IsCompleted)
                        await Task.WhenAny(request, _control.Reader.WaitToReadAsync().AsTask()).ConfigureAwait(false);
                    if (request.IsCompleted && !await request.ConfigureAwait(false)) break;
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                continue;
            }

            // There is work: wait for this model's turn in the shared compute domain (immediate when nobody else is waiting).
            // Disposal cancels the wait, which ends the loop the same way an empty queue does (callers see a truncated result).
            if (_turnGate is not null)
            {
                try { turn = await _turnGate.AcquireTurnAsync(ModelId, _lifetime.Token).ConfigureAwait(false); }
                catch (OperationCanceledException) when (_disposed) { break; }
                // The wait can resume on another thread-pool thread; rebind the backend's thread-affine context (CUDA, issue #302).
                _fwd.BindToCurrentThread();
            }

            // Advance prefilling prompts by one chunk, then give every active sequence
            // one decode step — the interleave that keeps decode from stalling.
            if (prefilling.Count > 0)
                RunPrefillStep(prefilling, active);

            // Rolling reservation renewal.
            //
            // THE OFF-BY-ONE THAT MAKES THIS SUBTLE: the decode loop always carries exactly one
            // sampled-but-unmaterialised token. A token sampled at step k has its KV written at
            // step k+1, when it is fed back as CurrentToken. So entering a step at Position P, the
            // step writes KV at P (materialising P+1 positions) and PRODUCES a token that will
            // occupy P+1 and only materialise on the following step — needing P+2.
            //
            // Renewing for P+1 and stopping immediately therefore leaves the pending token logged
            // and ALREADY EMITTED to the consumer but never materialised, so the log has to drop
            // it to keep accepted == materialized — and the caller has then seen text for a token
            // the execution log does not contain, which breaks the replay contract §8.1 rests on.
            //
            // Instead: ask for P+2 — "can I afford the token this step would produce?" — and on
            // failure mark the sequence to stop AFTER the step. The step still runs, materialising
            // the pending token, and the newly sampled token is discarded before it is logged or
            // emitted, exactly as the EOS and max-token paths already do. Nothing is emitted that
            // is not also logged, and no log surgery is needed.
            //
            // Entering a step at P, the reservation already covers P+1: either from the initial
            // reservation (prompt + 1) or from the previous step's successful renewal of P+2.
            //
            // CONTEXT WINDOW (A29): the same rule bounds EVERY decoding sequence, with or without a renewer.
            // A step at P writes KV at P, so P must be below MaxSeqLen. The token it samples is materialised
            // at P+1 on the next step, so it is kept only when P+2 <= MaxSeqLen. Two cases:
            //   - P >= MaxSeqLen: no step may run. This is reachable only at admission, when the prompt
            //     filled the window exactly (admission allows prompt == MaxSeqLen). Its first token came from
            //     the prefill logits and is already emitted, but it has no slot. The sequence retires now with
            //     the length reason, and that token is removed from its log: the KV never holds it, and a
            //     retained turn must log only what the cache materialised (HotSession checks that).
            //   - P+2 > MaxSeqLen: the step still runs (P is in range) and materialises the pending token. The
            //     token it samples is discarded by the StopAfterStep path, and the stop is reported as length.
            // The renewer is consulted only when the window allows the step, so it never funds a token past it.
            for (int i = active.Count - 1; i >= 0; i--)
            {
                var seq = active[i];
                if (seq.Position < _fwd.MaxSeqLen) continue;
                if (seq.GeneratedTokenIds is { Count: > 0 } logged) logged.RemoveAt(logged.Count - 1);
                RetireSeq(seq);
                FlushAndComplete(seq, truncatedByMaxTokens: true);
                active.RemoveAt(i);
            }
            for (int i = 0; i < active.Count; i++)
            {
                var seq = active[i];
                if (seq.Position + 2 > _fwd.MaxSeqLen)
                {
                    seq.StopAfterStep = true;
                    seq.StopAtContextEnd = true;
                }
                else if (seq.ReservationRenewer is not null && !seq.ReservationRenewer(seq.Position + 2))
                    seq.StopAfterStep = true;
            }

            if (active.Count == 0)
                continue;

            // Build batched inputs
            int n = active.Count;
            for (int i = 0; i < n; i++)
            {
                tokensBuf[i] = active[i].CurrentToken;
                posBuf[i] = active[i].Position;
                cacheBuf[i] = active[i].Cache;
            }

            // Batched decode step (shares weight reads across N sequences). When EVERY active
            // sequence is plain greedy this step (temp ≤ 0, not force-closing </think>), take the
            // on-device argmax tail (#205/#206): it returns just the per-seq (token, logit) and
            // skips the full N×vocab logits D2H + host split. A single sampled or force-closing
            // seq reverts the whole step to the full-logits path (the argmax buffer can't sample).
            // A sequence that is actively constraining (issue #377) also needs the full logits row to
            // mask, so it likewise reverts the step — but only WHILE constraining: a constraint-bearing
            // request keeps the fast path in its unconstrained spans (its tokens still flow through
            // Accept below from the argmax tail). With no constraint anywhere this is byte-identical.
            bool allGreedy = _fwd.SupportsBatchedGpuArgmax;
            for (int i = 0; i < n && allGreedy; i++)
            {
                var s = active[i];
                bool forcedClose = AtThinkingLimit(s);
                // The raw GPU argmax has no visibility of per-sequence token history.
                // Presence/frequency/repetition penalties can therefore change even a
                // temperature-zero choice, so those requests must use full logits.
                if (s.Sp.Temperature > 0f || s.Sp.HasHistoryPenalty || forcedClose || s.Constraint is { IsConstraining: true }
                    || s.ChoiceState is not null)
                    allGreedy = false;
            }

            // Tier-2 telemetry: one histogram sample per decode ITERATION (not per token); two timestamps only when a listener is attached.
            long iterationStart = EngineTelemetry.IterationEnabled ? Stopwatch.GetTimestamp() : 0;
            float[][]? logitsBatch = null;
            (int Token, float Logit)[]? argmaxBatch = null;
            if (_fwd is Qwen4ExpBatchedForwardPass qwen && active.Exists(static s => s.Drafts != null))
            {
                // This adapter already visits each sequence separately. Give each eligible
                // one a single verify block per turn, sharing the same rollback scratch.
                logitsBatch = new float[n][];
                // A request with drafts whose thinking limit is reached feeds its pending token by itself, and the close follows.
                for (int i = 0; i < n; i++)
                {
                    var s = active[i];
                    if (s.Drafts is null || !AtThinkingLimit(s) || DraftLimit(s) < 2) continue;
                    qwen.FeedWithoutDraft(s.Cache, s.Drafts, s.CurrentToken);
                    s.Accepted ??= [];
                    s.Accepted.Clear();
                    s.VerifiedNext = _endThinkTokenId;
                }
                var stepping = active.FindAll(static s => s.VerifiedNext is null);
                bool together = stepping.Count >= 2 && qwen.CanStepTogether;
                if (together)
                {
                    // Each request drafts, one pass verifies all of them, each accepts and rolls back by itself.
                    var step = new Qwen4ExpBatchedForwardPass.StepRequest[stepping.Count];
                    for (int i = 0; i < step.Length; i++)
                    {
                        var s = stepping[i];
                        int limit = DraftLimit(s);
                        step[i] = new()
                        {
                            Cache = s.Cache, Token = s.CurrentToken, Position = s.Position, Limit = limit,
                            Decoder = limit >= 2 ? s.Drafts : null, Stops = DraftStops(s), Accepted = s.Accepted ??= [], Sampling = s.Sp, Rng = s.Rng,
                        };
                    }
                    qwen.StepTogether(step);
                    for (int i = 0; i < step.Length; i++)
                    {
                        stepping[i].VerifiedNext = step[i].Next;
                        logitsBatch[active.IndexOf(stepping[i])] = step[i].Logits!;
                    }
                }
                for (int i = 0; i < n && !together; i++)
                {
                    var s = active[i];
                    if (s.VerifiedNext is not null) continue;   // fed above
                    int limit = DraftLimit(s);
                    if (s.Drafts is { } drafts && limit >= 2)
                    {
                        s.VerifiedNext = qwen.VerifyBlock(s.Cache, drafts, s.CurrentToken, limit, DraftStops(s), s.Accepted ??= [], s.Sp, s.Rng);
                    }
                    else
                    {
                        logitsBatch[i] = qwen.ForwardOne(s.CurrentToken, s.Position, s.Cache);
                    }
                }
                Interlocked.Increment(ref _batchedFullLogitsSteps);
                Interlocked.Add(ref _batchedFullLogitsSequences, n);
            }
            else if (allGreedy)
            {
                argmaxBatch = _fwd.BatchForwardMultiArgmax(tokensBuf[..n], posBuf[..n], cacheBuf[..n]);
                Interlocked.Increment(ref _batchedArgmaxSteps);
                Interlocked.Add(ref _batchedArgmaxSequences, n);
            }
            else
            {
                logitsBatch = _fwd.BatchForwardMulti(tokensBuf[..n], posBuf[..n], cacheBuf[..n]);
                Interlocked.Increment(ref _batchedFullLogitsSteps);
                Interlocked.Add(ref _batchedFullLogitsSequences, n);
            }
            if (iterationStart != 0) EngineTelemetry.RecordIteration(n, iterationStart, allGreedy);

            // Process results in reverse order so RemoveAt indices stay valid
            for (int i = n - 1; i >= 0; i--)
            {
                var seq = active[i];

                // Force-inject </think> on budget overrun. Mirrors InferenceEngine /
                // RunCommand.DecodeLoop: the forced close token threads through the
                // boundary branch below and is fed back as the next CurrentToken so the
                // model continues from its post-think state on the next batched step.
                int next;
                bool isChoiceDone = false;
                try
                {
                    if (seq.VerifiedNext is int prediction)
                    {
                        seq.VerifiedNext = null;
                        // Only unconstrained requests with drafts enter here (greedy or sampled). The decoder excluded
                        // stop tokens and rolled back all rejected positions before returning.
                        if (!seq.Ct.IsCancellationRequested)
                            foreach (int token in seq.Accepted!) EmitGenerated(seq, token);
                        // The block may have used up the thinking limit; the token after it is then the close, as below.
                        next = AtThinkingLimit(seq) ? _endThinkTokenId : prediction;
                    }
                    else if (argmaxBatch is not null)
                    {
                        // All-greedy fast path: the on-device argmax already picked each token (the
                        // gate above excluded any sampled / force-closing seq from this branch).
                        next = argmaxBatch[i].Token;
                    }
                    else if (AtThinkingLimit(seq))
                    {
                        next = _endThinkTokenId;
                    }
                    else
                    {
                        // While this sequence's constraint is inside a constrained region, sample from the
                        // masked logits (grammar-forbidden tokens set to -inf); otherwise sample the raw
                        // logits exactly as the unconstrained path would (issue #377). The gate above kept
                        // a constraining seq off the argmax fast path, so logitsBatch is populated here.
                        // A choice constraint masks first (in place — the row is this step's own fresh
                        // array), then the grammar constraint's own filter applies on top, matching the
                        // order ActivateSeq uses for the first token.
                        var row = logitsBatch![i];
                        if (seq.ChoiceState is not null)
                            seq.ChoiceState.MaskLogits(row);
                        var rowLogits = seq.Constraint is { IsConstraining: true } ctr
                            ? ctr.Filter(row)
                            : (ReadOnlySpan<float>)row;
                        var spWithHistory = seq.RecentTokens is { Count: > 0 }
                            ? seq.Sp with { PreviousTokens = seq.RecentTokens }
                            : seq.Sp;
                        next = seq.Sp.Temperature <= 0f && !spWithHistory.HasHistoryPenalty
                            ? Sampler.Greedy(rowLogits)
                            : Sampler.Sample(rowLogits, spWithHistory, seq.Rng);
                    }

                    // Advance the grammar constraint with the just-chosen token (every token, including the
                    // argmax-tail and force-close paths, so it can detect a tool-call boundary and
                    // begin/end constraining). No-op when this sequence has no constraint.
                    seq.Constraint?.Accept(next);
                    if (seq.ChoiceState is not null)
                    {
                        if (!seq.ChoiceState.Advance(next))
                            throw new InvalidOperationException($"Sampled token {next} is not permitted by choice constraint.");
                        isChoiceDone = seq.ChoiceState.IsComplete;
                    }
                }
                catch (Exception ex)
                {
                    // The error belongs to this request alone (its constraint or its sampling), so only this request ends.
                    // The forward pass has already returned, so the other sequences' caches are sound.
                    RetireSeq(seq, rollback: true);
                    seq.Output.Writer.TryComplete(ex);
                    active.RemoveAt(i);
                    continue;
                }
                seq.RecentTokens?.Add(next);

                bool stoppedByStopToken = seq.StopIds.Contains(next);
                bool cancelled = seq.Ct.IsCancellationRequested;
                // isChoiceDone does NOT end the turn on this same iteration: `next` was chosen but
                // its own KV row is not yet materialised (off-by-one, see the reservation-renewal
                // comment above), so it still needs to flow through the normal emit-and-advance path
                // below before the sequence can retire. Marking StopAfterStep there defers the
                // actual stop to the following step, exactly like a reservation running out.
                bool done = stoppedByStopToken
                    || seq.TokenCount >= seq.Sp.MaxNewTokens
                    || seq.StopAfterStep
                    || cancelled
                    || seq.ChoiceAlreadyComplete;

                if (done)
                {
                    // Only "not a stop token and not cancelled" can mean the MaxNewTokens
                    // disjunct fired — the three conditions are mutually exhaustive above.
                    //
                    // ORDER IS LOAD-BEARING: RetireSeq publishes the turn outcome
                    // (RetainedSequenceState.LastTurn); FlushAndComplete completes the output
                    // channel, which releases the consumer's `await foreach`. HotSession reads
                    // LastTurn the instant it resumes, so completing the channel first is a race
                    // it loses whenever the scheduler runs it before RetireSeq — surfacing as
                    // "The retained engine completed without a retained turn outcome" and a Failed
                    // operation on a turn that actually succeeded.
                    //
                    // Retiring first is safe: HotSession serialises turns behind its own gate and
                    // cannot begin another until RunTurnAsync returns, which is after the foreach
                    // ends — i.e. strictly after the channel completes below.
                    RetireSeq(seq, rollback: cancelled);
                    // Budget exhaustion is reported on its own flag. It used to fall into the
                    // max-tokens disjunct, telling the caller "you hit your token limit" when the
                    // truth was "the server could not fund another token" — opposite remedies.
                    // A context-window stop (StopAtContextEnd, A29) is not a budget stop: it falls to the length disjunct.
                    bool byBudget = seq.StopAfterStep && !seq.StopAtContextEnd && !stoppedByStopToken && !cancelled && !seq.ChoiceAlreadyComplete;
                    FlushAndComplete(seq,
                        truncatedByMaxTokens: !stoppedByStopToken && !cancelled && !byBudget && !seq.ChoiceAlreadyComplete,
                        truncatedByResourceBudget: byBudget);
                    active.RemoveAt(i);
                }
                else
                {
                    if (isChoiceDone)
                    {
                        // `next` completes the allowed choice and is emitted normally below; there
                        // is nothing left to mask/advance, and one more decode step is still needed
                        // to materialise `next`'s own KV row before the sequence can retire (see the
                        // `done` comment above).
                        seq.ChoiceState = null;
                        seq.ChoiceAlreadyComplete = true;
                    }
                    EmitGenerated(seq, next);
                }
            }
        }
        }
        catch (Exception ex)
        {
            fatal = ex;
            // Close the queue before the drain below: a request written from now on is refused at once, and one written
            // before is drained. Without this, later requests would wait for a reader that no longer exists.
            _failure = ex;
            _queue.Writer.TryComplete(ex);
        }
        finally
        {
            turn?.Dispose();

            _control.Writer.TryComplete();
            var stopped = fatal ?? new ObjectDisposedException(nameof(ContinuousBatchingEngine));
            while (_control.Reader.TryRead(out var action))
                action.Fail(stopped);

            // Drain: complete everything still in flight — with the fatal exception when
            // the loop died, so callers observe the failure instead of hanging. Pull any
            // requests still sitting in the channel first (written between our last
            // TryRead pass and the writer completing).
            while (_queue.Reader.TryRead(out var stranded))
                pending.Enqueue(stranded);
            foreach (var req in pending)
            {
                Interlocked.Decrement(ref _pendingCount);
                req.Output.Writer.TryComplete(fatal);
                req.RetainedState?.Fail(req.RetainedCache);
            }
            pending.Clear();
            foreach (var p in prefilling)
            {
                p.Req.Output.Writer.TryComplete(fatal);
                if (p.RetainedState is { } state && fatal is null)
                    state.RollbackAndComplete(p.Cache, p.TurnStartPosition);
                else
                {
                    p.RetainedState?.Fail(p.Cache);
                    if (p.RetainedState is null) p.Cache.Dispose();
                }
                Interlocked.Decrement(ref _activeCount);
            }
            prefilling.Clear();
            foreach (var seq in active)
            {
                // Engine shutdown mid-generation (e.g. Dispose()) cuts these sequences off
                // involuntarily, not via a natural stop token — report it as truncated so
                // the client doesn't see a false "stop"/"end_turn" for incomplete content.
                if (fatal is null) FlushAndComplete(seq, truncatedByMaxTokens: true);
                else seq.Output.Writer.TryComplete(fatal);
                if (seq.RetainedState is { } state && fatal is null)
                    state.RollbackAndComplete(seq.Cache, seq.TurnStartPosition);
                else
                {
                    seq.RetainedState?.Fail(seq.Cache);
                    if (seq.RetainedState is null) seq.Cache.Dispose();
                }
                Interlocked.Decrement(ref _activeCount);
            }
            active.Clear();
        }
    }

    private bool HasThinkingLimit(ActiveSeq s) => _thinkingEnabled && s.Sp.MaxThinkingTokens > 0 && _endThinkTokenId > 0;

    /// <summary>True when the request has used its thinking limit, so the next token is the end of thinking, not the model's choice.</summary>
    private bool AtThinkingLimit(ActiveSeq s) =>
        HasThinkingLimit(s) && s.InThinking && s.ThinkingCount >= s.Sp.MaxThinkingTokens;

    /// <summary>
    /// Most tokens a draft block may cover, the pending one included: what is left of the output, of the context, and, while
    /// thinking, of the thinking limit (a block never runs past the point where the close is forced).
    /// </summary>
    private int DraftLimit(ActiveSeq s)
    {
        int limit = Math.Min(s.Sp.MaxNewTokens - s.TokenCount + 1, _fwd.MaxSeqLen - s.Position - 1);
        if (HasThinkingLimit(s) && s.InThinking && s.ThinkingCount < s.Sp.MaxThinkingTokens)
            limit = Math.Min(limit, s.Sp.MaxThinkingTokens - s.ThinkingCount + 1);
        return limit;
    }

    /// <summary>With a thinking limit, a block also ends before a new start of thinking, so the limit applies from its first token.</summary>
    private System.Collections.Immutable.ImmutableArray<int> DraftStops(ActiveSeq s) =>
        HasThinkingLimit(s) && !s.InThinking && !s.StopIds.Contains(_thinkTokenId) ? s.StopIds.Add(_thinkTokenId) : s.StopIds;

    // Shared by ordinary predictions and already verified drafts, including reasoning boundaries.
    private void EmitGenerated(ActiveSeq seq, int next)
    {
        seq.GeneratedTokenIds?.Add(next);
        seq.RetainSampled?.Add(next);
        // Counter update mirrors RunCommand.DecodeLoop: reset on each <think>
        // open, otherwise increment whenever seq.InThinking was true on entry to
        // this step. That includes the </think> boundary token — so N reasoning
        // tokens trip the force-close on step N+1.
        if (_thinkingEnabled && next == _thinkTokenId) seq.ThinkingCount = 0;
        else if (seq.InThinking) seq.ThinkingCount++;

        // Reasoning boundary tokens are ALWAYS consumed and never emitted. State flips
        // only on a valid transition, so a malformed double-open or an orphan close is
        // swallowed rather than leaking its literal marker as text — e.g. a bare Gemma 4
        // <channel|> close with no preceding open (issue #304).
        if (_thinkingEnabled && next == _thinkTokenId)
        {
            if (!seq.InThinking)
            {
                var textTail = seq.TextDec.Flush();
                if (textTail.Length > 0)
                    seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, textTail));
                seq.InThinking = true;
            }
        }
        else if (_thinkingEnabled && next == _endThinkTokenId)
        {
            if (seq.InThinking)
            {
                var thinkTail = seq.ThinkDec.Flush();
                if (thinkTail.Length > 0)
                    seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, thinkTail));
                seq.InThinking = false;
            }
        }
        else
        {
            var bytes = _tokenizer.DecodeBytes(next);
            if (seq.InThinking)
            {
                var chunk = seq.ThinkDec.Append(bytes);
                if (chunk.Length > 0)
                    seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, chunk));
            }
            else
            {
                var chunk = seq.TextDec.Append(bytes);
                if (chunk.Length > 0)
                    seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, chunk));
            }
        }

        seq.CurrentToken = next;
        seq.Position++;
        seq.TokenCount++;
    }

    /// <summary>
    /// Completes waiting requests that were cancelled, wherever they sit in the queue, so their queue slots are freed
    /// now rather than when the head of the queue is next reached. Live requests keep their FIFO order.
    /// </summary>
    private void PurgeCancelledPending(Queue<PendingRequest> pending)
    {
        int n = pending.Count;
        for (int i = 0; i < n; i++)
        {
            var req = pending.Dequeue();
            if (!req.Ct.IsCancellationRequested)
            {
                pending.Enqueue(req);
                continue;
            }
            Interlocked.Decrement(ref _pendingCount);
            ReturnUnstartedRetainedState(req);
            CompleteCancelled(req.Output.Writer, req.Ct, retained: req.RetainedState is not null);
        }
    }

    /// <summary>
    /// Moves requests from the local pending queue into the prefilling set while batch
    /// slots are free and the KV token budget allows (issue #183 Gap 3). FIFO: a
    /// too-large head request blocks the queue until running sequences retire — except
    /// when nothing is running, where it is always admitted so a single oversized
    /// request can't deadlock the engine (it then fails in prefill if it truly can't fit).
    /// </summary>
    private void AdmitPending(Queue<PendingRequest> pending, List<PrefillingSeq> prefilling, List<ActiveSeq> active)
    {
        while (pending.Count > 0 && active.Count + prefilling.Count < _maxBatchSize)
        {
            var req = pending.Peek();
            if (req.Ct.IsCancellationRequested)
            {
                pending.Dequeue();
                Interlocked.Decrement(ref _pendingCount);
                ReturnUnstartedRetainedState(req);
                CompleteCancelled(req.Output.Writer, req.Ct, retained: req.RetainedState is not null);
                continue;
            }

            int[] tokens;
            try
            {
                tokens = req.Tokens ??= _tokenizer.Encode(req.Prompt).ToArray();
            }
            catch (Exception ex)
            {
                pending.Dequeue();
                Interlocked.Decrement(ref _pendingCount);
                req.Output.Writer.TryComplete(ex);
                ReturnUnstartedRetainedState(req);
                continue;
            }
            if (tokens.Length == 0)
            {
                pending.Dequeue();
                Interlocked.Decrement(ref _pendingCount);
                req.Output.Writer.TryComplete();
                ReturnUnstartedRetainedState(req);
                continue;
            }

            // A28: a prompt that cannot fit the context window is refused here, before it takes a KV reservation or any
            // prefill work. Without this the forward pass throws on the first position past MaxSeqLen, which reached
            // the client as a 500. Positions run TurnStartPosition..TurnStartPosition+len-1, so a fresh request
            // (TurnStartPosition 0) is refused exactly when its prompt is longer than the window.
            // A retained (session) turn that fills the window exactly is refused too: its first token would have no KV slot,
            // and a retained turn may log only what the cache materialised, so the token could not be stored (A29).
            if (req.TurnStartPosition + tokens.Length > _fwd.MaxSeqLen
                || (req.RetainedState is not null && req.TurnStartPosition + tokens.Length >= _fwd.MaxSeqLen))
            {
                pending.Dequeue();
                Interlocked.Decrement(ref _pendingCount);
                req.Output.Writer.TryComplete(
                    new ContextLimitExceededException(req.TurnStartPosition, tokens.Length, _fwd.MaxSeqLen));
                ReturnUnstartedRetainedState(req);
                continue;
            }

            long projected = Math.Min(
                req.TurnStartPosition + tokens.Length + Math.Max(0L, req.Sp.MaxNewTokens), _fwd.MaxSeqLen);
            if (_committedTokens + projected > _kvTokenBudget
                && (active.Count > 0 || prefilling.Count > 0))
            {
                break; // backpressure: re-evaluated next iteration as sequences retire
            }

            pending.Dequeue();
            Interlocked.Decrement(ref _pendingCount);

            ISequenceKvCache? cache = req.RetainedCache;
            int cacheablePrefixLength = req.RetainedState is null ? GetCacheablePrefixLength(req, tokens) : 0;
            int reused = 0;
            try
            {
                if (cache is not null)
                {
                    req.RetainedCache = null;
                    // Diagnostic guard (hot-session replay divergence investigation): the
                    // RetainedState path below already refuses to admit a rewindable cache whose
                    // LogicalPosition disagrees with the recorded turn boundary -- this in-process
                    // HotSession path reuses the cache object directly and had no equivalent check,
                    // so a drift between HotSession's own cursor bookkeeping and the cache's actual
                    // materialized position could silently write the next turn's tokens at the
                    // wrong position instead of failing loudly.
                    if (cache is IRewindableSequenceKvCache retainedRewindable
                        && retainedRewindable.LogicalPosition != req.TurnStartPosition)
                    {
                        throw new InvalidOperationException(
                            $"Retained cache logical position {retainedRewindable.LogicalPosition} does not " +
                            $"match turn start position {req.TurnStartPosition} (HotSession cursor drift at admission).");
                    }
                }
                else if (req.RetainedState is not null)
                {
                    cache = _fwd.CreateCache();
                    // A restored KV state is read from its body here, streamed where the backend streams (a cold restore's packs are read in order).
                    if (req.RetainedState.GetExportedKvBody() is { Length: > 0 } rawKv && cache is IPersistableSequenceKvCache persistable)
                    {
                        using var kvStream = rawKv.OpenRead();
                        persistable.ImportKvState(kvStream, rawKv.Length);
                    }
                    if (cache is IRewindableSequenceKvCache rewindable && req.TurnStartPosition > 0)
                    {
                        if (rewindable.CanRewindTo(req.TurnStartPosition))
                            rewindable.RewindTo(req.TurnStartPosition);
                    }
                }
                else if (cacheablePrefixLength > 0 && TryTakePrefix(tokens, cacheablePrefixLength, out var prefix))
                {
                    cache = _prefixFwd!.ForkPrefix(prefix.Cache);
                    reused = prefix.Tokens.Length;
                    Interlocked.Add(ref _prefillTokensReused, reused);
                }
                else
                {
                    cache = _fwd.CreateCache();
                }

                if (req.RetainedState is not null)
                {
                    if (cache is not IRewindableSequenceKvCache rewindable
                        || rewindable.LogicalPosition != req.TurnStartPosition)
                        throw new NotSupportedException(
                            "Retained sequence state requires an exact rewindable cache at its recorded turn boundary.");
                }
            }
            catch (Exception ex)
            {
                req.Output.Writer.TryComplete(ex);
                req.RetainedState?.Fail(req.RetainedCache ?? cache);
                continue;
            }

            // The draft head has no hidden rows for picture tokens, so a request with pictures decodes plainly.
            if (_fwd is Qwen4ExpBatchedForwardPass qwen && req.RetainedState is null && req.ReservationRenewer is null && req.Pictures.Length == 0)
                qwen.PrepareDrafts(cache!, req.Sp, tokens.Length - reused);
            _committedTokens += projected;
            // Surface the prompt-token count out-of-band so endpoints can report
            // usage.prompt_tokens / input_tokens without re-tokenizing (issue #150).
            // Emitted at admission, before any text/thinking chunk for this sequence.
            req.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Usage, "", tokens.Length));
            req.Telemetry.PromptTokens = tokens.Length;
            req.Telemetry.ReusedTokens = reused;
            req.Telemetry.PrefillStartTicks = System.Diagnostics.Stopwatch.GetTimestamp();
            prefilling.Add(new PrefillingSeq
            {
                SharedStarts = FindSharedStarts(tokens, req.Pictures, reused, cacheablePrefixLength),
                Req = req,
                Tokens = tokens,
                Cache = cache!,
                ProjectedTokens = projected,
                RetainedState = req.RetainedState,
                TurnStartPosition = req.TurnStartPosition,
                StartPosition = req.TurnStartPosition,
                Consumed = reused,
                InitialConsumed = reused,
                CacheablePrefixLength = cacheablePrefixLength,
                ReservationRenewer = req.ReservationRenewer,
            });
            Interlocked.Increment(ref _activeCount);
        }
    }

    private void RunControlActions()
    {
        while (_control.Reader.TryRead(out var action))
        {
            try { action.Run(); }
            catch (Exception ex) { action.Fail(ex); }
        }
    }

    private Task<T> RunOnBatcherAsync<T>(Func<T> work, CancellationToken ct)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfFailed();
        var done = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        var action = new ControlAction(
            () => { if (ct.IsCancellationRequested) done.TrySetCanceled(ct); else done.TrySetResult(work()); },
            ex => done.TrySetException(ex));
        if (!_control.Writer.TryWrite(action))
            throw new ObjectDisposedException(nameof(ContinuousBatchingEngine));
        return done.Task;
    }

    /// <summary>True when this engine can save and load retained states (exact-state models in batching mode).</summary>
    public bool SupportsSavedPrefixStates =>
        _prefixCacheBytes > 0 && _prefixFwd is { RequiresExactPrefixBoundary: true, PrefixCacheBlockSize: 1 };

    /// <summary>
    /// The exported state of the retained entry whose tokens are exactly <paramref name="prefixText"/>'s, or null when
    /// none is held. A request whose prompt starts with the text and whose canonical history prefix is the text leaves
    /// such an entry behind.
    /// </summary>
    public Task<SavedPrefixState?> ExportPrefixStateAsync(string prefixText, CancellationToken ct = default)
    {
        int[] tokens = _tokenizer.Encode(prefixText).ToArray();
        return RunOnBatcherAsync<SavedPrefixState?>(() =>
        {
            foreach (var e in _prefixCache)
                if (e.Tokens.AsSpan().SequenceEqual(tokens) && e.Cache is IPersistableSequenceKvCache persistable)
                    return new SavedPrefixState(e.Tokens.ToArray(), persistable.SnapshotKvState());
            return null;
        }, ct);
    }

    /// <summary>
    /// Loads a state saved by <see cref="ExportPrefixStateAsync"/> as a pinned retained entry: every request whose
    /// prompt starts with its tokens resumes from it. Fails when the saved caches would not fit the prefix-cache budget.
    /// </summary>
    public Task<bool> ImportPrefixStateAsync(SavedPrefixState state, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(state);
        if (!SupportsSavedPrefixStates)
            throw new NotSupportedException("Saved prefix states need an exact-state model with a prefix cache in batching mode.");
        return RunOnBatcherAsync(() =>
        {
            foreach (var e in _prefixCache)
                if (e.Tokens.AsSpan().SequenceEqual(state.Tokens)) { e.Pinned = true; return false; }
            long bytes = checked((long)state.Tokens.Length * _fwd.KvBytesPerToken + _fwd.FixedBytesPerSequence);
            long pinned = 0;
            foreach (var e in _prefixCache) if (e.Pinned) pinned += e.Bytes;
            if (pinned + bytes > _prefixCacheBytes)
                throw new InvalidOperationException(
                    $"The saved caches would need {(pinned + bytes) >> 20} MB, more than the prefix cache's {_prefixCacheBytes >> 20} MB.");
            var cache = _fwd.CreateCache();
            try
            {
                if (cache is not IPersistableSequenceKvCache persistable)
                    throw new NotSupportedException("This model's sequence caches cannot be restored.");
                using (Stream kvState = state.State.OpenRead())
                    persistable.ImportKvState(kvState, state.State.Length);
                if (cache is IRewindableSequenceKvCache r && r.LogicalPosition != state.Tokens.Length)
                    throw new InvalidOperationException(
                        $"The saved state stands at {r.LogicalPosition} tokens, its token list has {state.Tokens.Length}.");
            }
            catch
            {
                cache.Dispose();
                throw;
            }
            InsertPrefixEntry(new PrefixCacheEntry(state.Tokens.ToArray(), cache, bytes) { Pinned = true });
            return true;
        }, ct);
    }

    /// <summary>Drops the retained entry with exactly these tokens (pinned or not); false when none is held.</summary>
    public Task<bool> ReleasePrefixStateAsync(IReadOnlyList<int> tokens, CancellationToken ct = default)
    {
        int[] t = [.. tokens];
        return RunOnBatcherAsync(() =>
        {
            int at = _prefixCache.FindIndex(e => e.Tokens.AsSpan().SequenceEqual(t));
            if (at < 0) return false;
            var e = _prefixCache[at];
            _prefixCache.RemoveAt(at);
            _prefixCacheUsedBytes -= e.Bytes;
            e.Cache.Dispose();
            Volatile.Write(ref _prefixCacheEntryCount, _prefixCache.Count);
            return true;
        }, ct);
    }

    private int GetCacheablePrefixLength(PendingRequest req, int[] tokens)
    {
        if (_prefixCacheBytes <= 0 || _prefixFwd is null) return 0;
        int candidate = tokens.Length;
        if (!string.IsNullOrEmpty(req.CanonicalHistoryPrefix))
        {
            var canonical = _tokenizer.Encode(req.CanonicalHistoryPrefix).ToArray();
            bool hintMatches = canonical.Length > 0 && canonical.Length <= tokens.Length
                && tokens.AsSpan(0, canonical.Length).SequenceEqual(canonical);
            if (hintMatches) candidate = canonical.Length;
            // Never cache a caller hint that does not exactly match the request. Exact-state adapters (qwen4exp) then fall
            // back to the whole prompt, as InferenceEngine does: a lookup only ever reuses an entry whose tokens begin
            // this request, so it stays correct, and an agent turn whose rendered history tokenizes differently at the
            // boundary no longer loses all reuse. Paged adapters keep the old rule.
            else if (_prefixFwd is not { RequiresExactPrefixBoundary: true, PrefixCacheBlockSize: 1 }) return 0;
        }
        // Keep at least one uncached prompt token: prefill's final-token logits seed the first
        // sampled output, and a snapshot intentionally stores KV pages rather than a vocab row.
        candidate = Math.Min(candidate, tokens.Length - 1);
        return candidate / _prefixFwd.PrefixCacheBlockSize * _prefixFwd.PrefixCacheBlockSize;
    }

    private static void ReturnUnstartedRetainedState(PendingRequest req)
    {
        if (req.RetainedState is not { } state) return;
        if (req.RetainedCache is { } cache)
        {
            req.RetainedCache = null;
            state.RollbackAndComplete(cache, req.TurnStartPosition);
        }
        else
        {
            // The state was reserved before admission but no cache exists yet, so releasing the
            // reservation leaves it empty and available for a future first turn.
            state.Fail(null);
        }
    }

    /// <summary>Finished sequences go into the prefix cache (see <see cref="TryRetainFinalState"/>).</summary>
    private bool RetainsFinalState => _prefixCacheBytes > 0 && _prefixFwd is { RequiresExactPrefixBoundary: true, PrefixCacheBlockSize: 1 };

    private bool TryTakePrefix(int[] tokens, int maxLength, out PrefixCacheEntry entry)
    {
        // The longest eligible match: an agent conversation can hold both an earlier prompt and its finished reply.
        int bestIndex = -1;
        for (int i = 0; i < _prefixCache.Count; i++)
        {
            var c = _prefixCache[i];
            if (c.Tokens.Length <= maxLength && (bestIndex < 0 || c.Tokens.Length > _prefixCache[bestIndex].Tokens.Length)
                && tokens.AsSpan(0, c.Tokens.Length).SequenceEqual(c.Tokens))
                bestIndex = i;
        }
        if (bestIndex >= 0)
        {
            var candidate = _prefixCache[bestIndex];
            _prefixCache.RemoveAt(bestIndex);
            _prefixCache.Insert(0, candidate);
            Interlocked.Increment(ref _prefixCacheHits);
            Interlocked.Add(ref _prefixCacheHitTokens, candidate.Tokens.Length);
            Volatile.Write(ref _prefixCacheLastHitLength, candidate.Tokens.Length);
            entry = candidate;
            return true;
        }
        Interlocked.Increment(ref _prefixCacheMisses);
        // Divergence diagnostic. A miss counter alone cannot distinguish "an unrelated prompt" from
        // "matched 4000 of 4096 tokens and then diverged" — and those call for opposite responses:
        // the first is expected, the second means the retained prefixes are cut at the wrong
        // granularity and nearly all of the reusable work is being thrown away. Recorded only on
        // the miss path, so the hit path keeps its vectorised SequenceEqual untouched.
        int best = 0;
        for (int i = 0; i < _prefixCache.Count; i++)
        {
            // Only ELIGIBLE candidates, matching the population the hit loop above considered.
            // Counting a too-long entry's overlap would report a reuse that was never available.
            var c = _prefixCache[i].Tokens;
            if (c.Length > maxLength) continue;
            int n = Math.Min(c.Length, tokens.Length);
            int k = 0;
            while (k < n && tokens[k] == c[k]) k++;
            if (k > best) best = k;
        }
        Volatile.Write(ref _prefixCacheLastMissLongestMatch, best);
        Interlocked.Add(ref _prefixCacheMissMatchedTokens, best);
        entry = null!;
        return false;
    }

    /// <summary>
    /// Positions inside this prompt that other conversations are likely to share, so their state is worth keeping on its own: the
    /// end of the system part (system prompt and tools), the end of what the prompt has in common with a retained entry, and the
    /// end of its last picture, which is slow to read and is often asked about again. Only
    /// for adapters whose prefixes are exact deep-copied states (qwen4exp): an entry there serves only prompts that contain all
    /// of it, so a whole prompt or a finished conversation never helps a different one.
    /// </summary>
    private Queue<int> FindSharedStarts(int[] tokens, PromptPicture[] pictures, int reused, int cacheableLength)
    {
        var starts = new Queue<int>();
        if (!RetainsFinalState || cacheableLength <= 0) return starts;
        int system = ConversationBank.SystemPartEnd(tokens), common = 0;
        foreach (var e in _prefixCache) common = Math.Max(common, tokens.AsSpan().CommonPrefixLength(e.Tokens));
        int[] candidates = [system, common, pictures.Length > 0 ? pictures[^1].Start + pictures[^1].Picture.Count : 0];
        Array.Sort(candidates);
        int from = reused;
        foreach (int at in candidates)
        {
            if (pictures.Any(p => at > p.Start && at < p.Start + p.Picture.Count)) continue; // a picture is read whole
            if (at < from + ConversationBank.MinSharedTokens || at >= cacheableLength) continue;
            starts.Enqueue(at);
            from = at;
        }
        return starts;
    }

    /// <summary>Retains the state at the next shared start when the prefill has just reached it.</summary>
    private void RetainSharedStart(PrefillingSeq p)
    {
        if (p.SharedStarts.Count == 0 || p.SharedStarts.Peek() != p.Consumed) return;
        int length = p.SharedStarts.Dequeue();
        long bytes = checked((long)length * _fwd.KvBytesPerToken + _fwd.FixedBytesPerSequence);
        if (bytes > _prefixCacheBytes) return;
        foreach (var e in _prefixCache)
            if (e.Tokens.AsSpan().SequenceEqual(p.Tokens.AsSpan(0, length))) return;
        InsertPrefixEntry(new PrefixCacheEntry(p.Tokens[..length], _prefixFwd!.CapturePrefix(p.Cache, length), bytes));
    }

    private void RetainPrefix(PrefillingSeq p)
    {
        // A request that started from a retained prefix may still retain its own, longer boundary when the adapter
        // snapshots by deep copy at an exact position (qwen4exp): the new entry shares nothing with the one it came
        // from. Paged adapters keep the old rule (mixed snapshots are not promoted). Without this an agent conversation
        // kept only its first turn's prefix, every later turn re-reading its whole history (measured 2026-12-11:
        // 372 of 700+ tokens reused per turn).
        bool deepCopyPrefix = _prefixFwd is { RequiresExactPrefixBoundary: true, PrefixCacheBlockSize: 1 };
        if (p.RetainedState is not null || p.CacheablePrefixLength <= 0 || (p.InitialConsumed != 0 && !deepCopyPrefix)
            || p.InitialConsumed >= p.CacheablePrefixLength
            || _prefixFwd is null || _prefixCacheBytes <= 0) return;
        // An exact-boundary adapter can only snapshot while it stands at the boundary. Later calls (the
        // prompt finishing) must not capture: if the entry was evicted in the meantime, a missed entry is
        // just a cache miss, but a capture at the wrong position throws.
        if (_prefixFwd is { RequiresExactPrefixBoundary: true } && p.Consumed != p.CacheablePrefixLength) return;
        // A snapshot holds the per-token KV plus the sequence's fixed state (recurrent buffers); the fixed part
        // is charged too, or a model with large fixed state would be cached at near-zero cost per entry.
        long bytes = checked((long)p.CacheablePrefixLength * _fwd.KvBytesPerToken + _fwd.FixedBytesPerSequence);
        if (bytes > _prefixCacheBytes) return;
        // The prefix might have been populated from an existing snapshot. Keeping another copy
        // would waste a retained handle; the LRU hit above already moved that entry to MRU.
        for (int i = 0; i < _prefixCache.Count; i++)
            if (_prefixCache[i].Tokens.Length == p.CacheablePrefixLength
                && _prefixCache[i].Tokens.AsSpan().SequenceEqual(p.Tokens.AsSpan(0, p.CacheablePrefixLength)))
                return;

        ISequenceKvCache snapshot = _prefixFwd.CapturePrefix(p.Cache, p.CacheablePrefixLength);
        p.RetainedEntry = new PrefixCacheEntry(p.Tokens[..p.CacheablePrefixLength], snapshot, bytes);
        InsertPrefixEntry(p.RetainedEntry);
    }

    /// <summary>Adds an entry as most recently used and evicts least recently used entries past the budget.</summary>
    private void InsertPrefixEntry(PrefixCacheEntry entry)
    {
        long bytes = entry.Bytes;
        _prefixCache.Insert(0, entry);
        _prefixCacheUsedBytes += bytes;
        Volatile.Write(ref _prefixCacheEntryCount, _prefixCache.Count);
        while (_prefixCacheUsedBytes > _prefixCacheBytes)
        {
            int last = _prefixCache.FindLastIndex(e => !e.Pinned);
            if (last < 0) break;   // only saved caches left: they are released by the caller, never evicted
            var evicted = _prefixCache[last];
            _prefixCache.RemoveAt(last);
            _prefixCacheUsedBytes -= evicted.Bytes;
            evicted.Cache.Dispose();
            Interlocked.Increment(ref _prefixCacheEvictions);
        }
        Volatile.Write(ref _prefixCacheEntryCount, _prefixCache.Count);
    }

    /// <summary>
    /// Advances prefilling prompts by one chunk budget (issue #183 Gap 1). With several
    /// prompts in flight the chunk budget is split across them and run as one packed
    /// forward pass (Gap 2) so weight reads amortize across prompts. Prompts whose final
    /// chunk completes are sampled and promoted to the active decode set.
    /// </summary>
    private void RunPrefillStep(List<PrefillingSeq> prefilling, List<ActiveSeq> active)
    {
        // Cancellation sweep between chunks — a benefit chunking adds for free:
        // a cancelled long-prompt request stops mid-prefill instead of running to the end.
        for (int i = prefilling.Count - 1; i >= 0; i--)
        {
            var p = prefilling[i];
            if (p.Req.Ct.IsCancellationRequested)
            {
                DropPrefilling(prefilling, i);
                CompleteCancelled(p.Req.Output.Writer, p.Req.Ct, retained: p.RetainedState is not null);
            }
        }
        if (prefilling.Count == 0) return;

        if (!_chunkingEnabled)
        {
            // Unchunked path (prefillChunkTokens == 0, or SnapKV active — its prefill
            // eviction only runs on a whole-prompt startPos==0 prefill). One prompt per
            // iteration, blocking, exactly the pre-#183 behavior.
            var p = prefilling[0];
            float[] logits;
            try
            {
                while (p.SharedStarts.TryPeek(out int sharedStart))
                {
                    var shared = new ArraySegment<int>(p.Tokens, p.Consumed, sharedStart - p.Consumed);
                    _fwd.PrefillWithCache(shared, p.Cache, startPos: p.StartPosition + p.Consumed);
                    p.Consumed = sharedStart;
                    RetainSharedStart(p);
                }
                if (_prefixFwd is { RequiresExactPrefixBoundary: true } exact && p.CacheablePrefixLength > p.Consumed)
                {
                    var head = new ArraySegment<int>(p.Tokens, p.Consumed, p.CacheablePrefixLength - p.Consumed);
                    _fwd.PrefillWithCache(head, p.Cache, startPos: p.StartPosition + p.Consumed);
                    p.Consumed = p.CacheablePrefixLength;
                    RetainPrefix(p);
                }
                var remaining = new ArraySegment<int>(p.Tokens, p.Consumed, p.Tokens.Length - p.Consumed);
                logits = _fwd.PrefillWithCache(remaining, p.Cache, startPos: p.StartPosition + p.Consumed).ToArray();
            }
            catch (Exception ex)
            {
                p.Req.Output.Writer.TryComplete(ex);
                DropPrefilling(prefilling, 0);
                return;
            }
            prefilling.RemoveAt(0);
            RetainPrefix(p);
            ActivateSeq(p, logits, active);
            return;
        }

        // A prompt standing at a picture reads it whole, as this iteration's step.
        for (int i = 0; i < prefilling.Count; i++)
        {
            var p = prefilling[i];
            if (p.NextPicture is not { } next || next.Start != p.Consumed) continue;
            try
            {
                ((IPicturePrefillPass)_fwd).PrefillPicture(p.Cache, p.StartPosition + p.Consumed, next.Picture, _picturePadId);
                p.Consumed += next.Picture.Count;
                RetainSharedStart(p);
                if (p.Consumed == p.CacheablePrefixLength) RetainPrefix(p);
            }
            catch (Exception ex)
            {
                p.Req.Output.Writer.TryComplete(ex);
                DropPrefilling(prefilling, i);
            }
            return;
        }

        // Split this iteration's chunk budget across all prefilling prompts (≥1 token
        // each). The budget bounds the decode stall per iteration regardless of how
        // many prompts are prefilling, because the packed pass amortizes weights.
        int sCount = prefilling.Count;
        int perSeq = Math.Max(1, _prefillChunkTokens / sCount);

        var chunks = new ReadOnlyMemory<int>[sCount];
        var startPos = new int[sCount];
        var caches = new ISequenceKvCache[sCount];
        var wantLogits = new bool[sCount];
        var takes = new int[sCount];
        for (int s = 0; s < sCount; s++)
        {
            var p = prefilling[s];
            int take = Math.Min(p.Tokens.Length - p.Consumed, perSeq);
            if (_prefixFwd is { RequiresExactPrefixBoundary: true } && p.CacheablePrefixLength > p.Consumed)
                take = Math.Min(take, p.CacheablePrefixLength - p.Consumed);
            if (p.SharedStarts.TryPeek(out int nextShared)) take = Math.Min(take, nextShared - p.Consumed);
            if (p.NextPicture is { } picture) take = Math.Min(take, picture.Start - p.Consumed);
            chunks[s] = p.Tokens.AsMemory(p.Consumed, take);
            startPos[s] = p.StartPosition + p.Consumed;
            caches[s] = p.Cache;
            wantLogits[s] = p.Consumed + take == p.Tokens.Length;
            takes[s] = take;
        }

        float[]?[] logitsPerSeq;
        try
        {
            if (sCount == 1)
            {
                var p = prefilling[0];
                var segment = new ArraySegment<int>(p.Tokens, p.Consumed, takes[0]);
                var logits = _fwd.PrefillWithCache(segment, p.Cache, startPos: p.StartPosition + p.Consumed);
                logitsPerSeq = [wantLogits[0] ? logits.ToArray() : null];
            }
            else
            {
                logitsPerSeq = _fwd.PrefillPackedMulti(chunks, startPos, caches, wantLogits);
            }
        }
        catch (Exception ex)
        {
            // A failed packed pass leaves the involved caches in an indeterminate state;
            // fail every involved request rather than guessing which ones survived.
            for (int i = prefilling.Count - 1; i >= 0; i--)
            {
                prefilling[i].Req.Output.Writer.TryComplete(ex);
                DropPrefilling(prefilling, i);
            }
            return;
        }

        for (int s = sCount - 1; s >= 0; s--)
        {
            var p = prefilling[s];
            p.Consumed += takes[s];
            RetainSharedStart(p);
            if (_prefixFwd is { RequiresExactPrefixBoundary: true } && p.Consumed == p.CacheablePrefixLength)
                RetainPrefix(p);
            if (logitsPerSeq[s] is { } logits)
            {
                RetainPrefix(p);
                prefilling.RemoveAt(s);
                ActivateSeq(p, logits, active);
            }
        }
    }

    /// <summary>Removes prefilling[i], disposing its cache and releasing its budget reservation.</summary>
    private void DropPrefilling(List<PrefillingSeq> prefilling, int i)
    {
        var p = prefilling[i];
        if (p.RetainedState is { } state)
            state.RollbackAndComplete(p.Cache, p.TurnStartPosition);
        else
            p.Cache.Dispose();
        _committedTokens -= p.ProjectedTokens;
        prefilling.RemoveAt(i);
        Interlocked.Decrement(ref _activeCount);
    }

    /// <summary>
    /// Ends the output of a request that was cancelled before it produced a chunk (still queued, or between prefill chunks). A retained turn's caller must see
    /// the cancellation as an exception: the token is marked cancelled before its callbacks run, so the batcher can get here while the caller is parked on the
    /// channel and its own wake-up has not run yet, and a bare completion ends the caller's loop NORMALLY with no retained turn outcome to read (G6: the turn
    /// was recorded as Failed instead of Cancelled). Callers publish or release the retained state first, so a caller that wakes on this completion also finds
    /// it settled. A decode-time cancellation needs no such help: its final chunk is written first, and the caller's next wait sees the cancelled token.
    /// Non-retained requests keep the plain completion their callers already handle.
    /// </summary>
    private static void CompleteCancelled(ChannelWriter<GenerateChunk> output, CancellationToken ct, bool retained) =>
        output.TryComplete(retained ? new OperationCanceledException(ct) : null);

    /// <summary>Releases a retired decode sequence's cache and budget reservation.</summary>
    private void RetireSeq(ActiveSeq seq, bool rollback = false)
    {
        if (seq.RetainedState is { } state)
        {
            if (rollback) state.RollbackAndComplete(seq.Cache, seq.TurnStartPosition);
            else state.Complete(seq.Cache, seq.TurnStartPosition, seq.GeneratedTokenIds);
        }
        else if (rollback || !TryRetainFinalState(seq))
            seq.Cache.Dispose();
        _committedTokens -= seq.ProjectedTokens;
        Interlocked.Decrement(ref _activeCount);
    }

    /// <summary>
    /// Keeps a finished sequence's cache in the prefix cache, keyed by exactly the tokens it holds (the prompt and every
    /// generated token it has run, not the last sampled one). The next turn of an agent conversation repeats that reply,
    /// so it resumes after the reply instead of at the previous turn's prompt. Only for adapters whose prefixes are exact
    /// deep-copied states (qwen4exp); the cache is moved, not copied. False when it is not kept (the caller disposes it).
    /// </summary>
    private bool TryRetainFinalState(ActiveSeq seq)
    {
        if (seq.RetainPrompt is not { } prompt || seq.RetainSampled is not { } sampled || _prefixCacheBytes <= 0) return false;
        // The tokens the cache has run, by its own count: a sequence that ends on a stop token has already run the token
        // before it (one past Position), one that ends on a budget has not. The sampled list holds exactly the tokens fed
        // back, in order (the stop token itself is never added), so the held tokens are the prompt plus its first ones.
        if (seq.Cache is not IRewindableSequenceKvCache r) return false;
        int held = r.LogicalPosition;
        int generatedRun = held - prompt.Length;
        if (generatedRun < 0 || generatedRun > sampled.Count) return false;
        var tokens = new int[held];
        prompt.CopyTo(tokens, 0);
        sampled.CopyTo(0, tokens, prompt.Length, generatedRun);
        long bytes = checked((long)held * _fwd.KvBytesPerToken + _fwd.FixedBytesPerSequence);
        if (bytes > _prefixCacheBytes) return false;
        for (int i = 0; i < _prefixCache.Count; i++)
            if (_prefixCache[i].Tokens.AsSpan().SequenceEqual(tokens)) return false;
        InsertPrefixEntry(new PrefixCacheEntry(tokens, seq.Cache, bytes));
        // This request's prompt-boundary entry is now covered by the finished state for any turn that continues the
        // conversation; it stays only for a retry of the same prompt, so it goes first when memory runs short.
        if (seq.BoundaryEntry is { } boundary)
        {
            int at = _prefixCache.IndexOf(boundary);
            if (at >= 0 && at != _prefixCache.Count - 1)
            {
                _prefixCache.RemoveAt(at);
                _prefixCache.Add(boundary);
            }
        }
        return true;
    }

    private static void FlushAndComplete(ActiveSeq seq, bool truncatedByMaxTokens = false,
        bool truncatedByResourceBudget = false)
    {
        if (seq.Telemetry is { } telemetry) telemetry.OutputTokens = seq.TokenCount;
        var textTail = seq.TextDec.Flush();
        if (textTail.Length > 0)
            seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, textTail));
        var thinkTail = seq.ThinkDec.Flush();
        if (thinkTail.Length > 0)
            seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, thinkTail));
        seq.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Stop, "",
            TruncatedByMaxTokens: truncatedByMaxTokens,
            TruncatedByResourceBudget: truncatedByResourceBudget,
            Stats: seq.Telemetry?.Snapshot(seq.TokenCount)));
        seq.Output.Writer.TryComplete();
    }

    /// <summary>
    /// Promotes a fully prefilled prompt to the active decode set: samples the first
    /// token from the prefill logits, seeds the reasoning state machine, and emits the
    /// first chunk. A first token that is already a stop token completes the request
    /// immediately.
    /// </summary>
    private void ActivateSeq(PrefillingSeq p, float[] logits, List<ActiveSeq> active)
    {
        bool settled = false;
        try
        {
            ActivateSeqCore(p, logits, active, ref settled);
        }
        catch (Exception ex) when (!settled)
        {
            // The request has left the prefilling list and is not active yet, so nothing else would ever end it.
            if (p.RetainedState is { } state)
                state.RollbackAndComplete(p.Cache, p.TurnStartPosition);
            else
                p.Cache.Dispose();
            _committedTokens -= p.ProjectedTokens;
            Interlocked.Decrement(ref _activeCount);
            p.Req.Output.Writer.TryComplete(ex);
        }
    }

    /// <param name="settled">Set once the request has been released or handed to the active set.</param>
    private void ActivateSeqCore(PrefillingSeq p, float[] logits, List<ActiveSeq> active, ref bool settled)
    {
        var req = p.Req;

        // Stop on ANY end-of-generation token, not just the configured EOS — matches the
        // single-user InferenceEngine path. A model with an alternate end token (e.g. Gemma's
        // <eos>, distinct from its <turn|> EOS) would otherwise decode it as text and run on.
        // StopTokenIds replaces this set; AdditionalStopTokenIds is unioned on top (issue #304).
        System.Collections.Immutable.ImmutableArray<int> stopIds =
            req.Sp.ResolveStopSet(_tokenizer.EogTokenIds);
        var rng = req.Sp.Seed.HasValue ? new Random(req.Sp.Seed.Value) : new Random();

        // Per-request grammar constraint (issue #374/#377). Reset to its watching state so a reused
        // instance can't carry state across requests, then mask the first sampled token if it is
        // already constraining (rare — would require the prompt to end mid-call). Advance it with the
        // first token below, exactly as the decode loop does for every subsequent token.
        var constraint = req.Sp.Constraint;
        constraint?.Reset();

        // Per-request constrained-choice state (SamplingParams.AllowedChoices). Built fresh per
        // request from the trie (cheap: a handful of short strings), masked into firstLogits before
        // the grammar constraint's own filter so a choice-constrained request also respects a
        // grammar if both are set — matches the order the InferenceSession implementation used.
        var choiceState = req.Sp.AllowedChoices is { Count: > 0 } allowedChoices
            ? TokenChoiceTrie.Build(allowedChoices, _tokenizer).CreateState()
            : null;

        var firstLogits = logits;
        if (choiceState is not null)
            choiceState.MaskLogits(firstLogits);
        ReadOnlySpan<float> firstLogitsSpan = constraint is { IsConstraining: true } ctr
            ? ctr.Filter(firstLogits)
            : (ReadOnlySpan<float>)firstLogits;
        // Mirror the decode loop's guard. RecentTokens is seeded from this token, so the history is
        // normally empty here and Greedy is what Sample would do anyway — but a caller that supplied
        // PreviousTokens itself must not have those penalties honoured at temperature > 0 and
        // silently dropped at 0.
        int firstToken = req.Sp.Temperature <= 0f && !req.Sp.HasHistoryPenalty
            ? Sampler.Greedy(firstLogitsSpan)
            : Sampler.Sample(firstLogitsSpan, req.Sp, rng);
        constraint?.Accept(firstToken);
        bool choiceCompletedOnFirstToken = false;
        if (choiceState is not null)
        {
            if (!choiceState.Advance(firstToken))
                throw new InvalidOperationException($"Sampled token {firstToken} is not permitted by choice constraint.");
            choiceCompletedOnFirstToken = choiceState.IsComplete;
        }

        if (stopIds.Contains(firstToken))
        {
            // ORDER IS LOAD-BEARING: publish the turn outcome BEFORE completing the output
            // channel. `TryComplete` releases the consumer's `await foreach`, and HotSession reads
            // `RetainedSequenceState.LastTurn` the instant it resumes — so completing first is a
            // race the consumer loses whenever the scheduler runs it before `state.Complete`.
            // It surfaces as "The retained engine completed without a retained turn outcome" and a
            // Failed operation on a turn that actually succeeded.
            //
            // This is the "first sampled token is a stop token" path — an EOS immediately after
            // prefill — which is why it escaped: it needs a stop token as the very first sample AND
            // the losing interleaving. The ordinary retire path below already gets this right
            // (`state.Complete` then `TryComplete`); this branch was the odd one out.
            settled = true;
            if (p.RetainedState is { } state)
                state.Complete(p.Cache, p.TurnStartPosition);
            else
                p.Cache.Dispose();
            req.Output.Writer.TryComplete();
            _committedTokens -= p.ProjectedTokens;
            Interlocked.Decrement(ref _activeCount);
            return;
        }

        // Seed InThinking from the prompt itself (issue #92). Qwen3.6 and other
        // reasoning models append a bare `<think>` token to the generation prompt
        // via their chat template, so the model is already inside a reasoning
        // block before the first sampled token.
        bool promptInThinking = false;
        if (_thinkingEnabled)
        {
            foreach (int tok in p.Tokens)
            {
                if (tok == _thinkTokenId) promptInThinking = true;
                else if (tok == _endThinkTokenId) promptInThinking = false;
            }
        }

        req.Telemetry.PrefillEndTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        var seq = new ActiveSeq
        {
            Telemetry = req.Telemetry,
            Drafts = (_fwd as Qwen4ExpBatchedForwardPass)?.StartDrafts(p.Cache, p.Tokens, logits),
            CurrentToken = firstToken,
            Position = p.StartPosition + p.Tokens.Length,
            Cache = p.Cache,
            Sp = req.Sp,
            Output = req.Output,
            StopIds = stopIds,
            Rng = rng,
            Ct = req.Ct,
            ProjectedTokens = p.ProjectedTokens,
            RetainedState = p.RetainedState,
            TurnStartPosition = p.TurnStartPosition,
            GeneratedTokenIds = p.RetainedState is null ? null : [firstToken],
            RetainPrompt = RetainsFinalState && p.RetainedState is null && p.StartPosition == 0 ? p.Tokens : null,
            RetainSampled = RetainsFinalState && p.RetainedState is null && p.StartPosition == 0 ? [firstToken] : null,
            BoundaryEntry = p.RetainedEntry,
            Constraint = constraint,
            ChoiceState = choiceState,
            TokenCount = 1,
            InThinking = promptInThinking,
            ReservationRenewer = p.ReservationRenewer,
            RecentTokens = req.Sp.HasHistoryPenalty ? [firstToken] : null,
        };

        // Route the first sampled token through the same always-consume state machine as the
        // decode loop: a reasoning boundary token is consumed and never emitted, with the state
        // flip gated on the current InThinking. A bare `<channel|>` close (or a double-open) is
        // swallowed rather than leaking its literal marker as text — issue #304.
        if (_thinkingEnabled && firstToken == _thinkTokenId)
        {
            if (!seq.InThinking) seq.InThinking = true;
        }
        else if (_thinkingEnabled && firstToken == _endThinkTokenId)
        {
            if (seq.InThinking) seq.InThinking = false;
        }
        else
        {
            var bytes = _tokenizer.DecodeBytes(firstToken);
            if (seq.InThinking)
            {
                seq.ThinkingCount = 1;   // it counts towards the thinking limit, as in InferenceEngine
                var firstChunk = seq.ThinkDec.Append(bytes);
                if (firstChunk.Length > 0)
                    req.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, firstChunk));
            }
            else
            {
                var firstChunk = seq.TextDec.Append(bytes);
                if (firstChunk.Length > 0)
                    req.Output.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, firstChunk));
            }
        }

        // A choice constraint that is already complete after just the first sampled token (e.g.
        // "YES" is itself an allowed choice): unlike the stop-token branch above, the token IS
        // real content (already emitted above), but its own KV row is not yet materialised — that
        // still needs one more decode step. Clear ChoiceState (nothing left to mask/advance) and
        // let the ordinary StopAfterStep-style discard in the main loop retire it as a natural
        // completion once that step runs.
        if (choiceCompletedOnFirstToken)
        {
            seq.ChoiceState = null;
            seq.ChoiceAlreadyComplete = true;
        }

        active.Add(seq);
        settled = true;
    }

    /// <summary>
    /// Whether the batcher loop had actually exited by the time <see cref="Dispose"/> returned.
    ///
    /// <para>This is the signal an owner must consult before releasing anything the loop touches —
    /// the forward pass, the compute backend, the mapped model. Disposal completes either way,
    /// because a shutdown path that can hang is its own kind of bug; but when this is false the
    /// batcher is still running and freeing native, GPU or mmap'd memory underneath it is an
    /// access-violation-class race, not a leak. See <c>OwnedDisposableEngine.Dispose</c>.</para>
    /// </summary>
    public bool DrainedOnDispose { get; private set; }

    /// <summary>How long <see cref="Dispose"/> waits for the batcher to leave its current step.</summary>
    /// <remarks>
    /// The loop tests <c>_disposed</c> at the top of each iteration, so the wait only has to cover
    /// the step already in flight — but that step can be a full chunked prefill on a large model,
    /// which takes far longer than the five seconds this used to allow. The old timeout was short
    /// enough that an ordinary long prefill would routinely fall through it.
    /// </remarks>
    private static readonly TimeSpan BatcherDrainTimeout = TimeSpan.FromSeconds(60);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _queue.Writer.TryComplete();
        // A picture being encoded reads the projector's mapped file: wait for it, or leave the file mapped.
        if (_visionModel is { } vision && _visionGate.Wait(BatcherDrainTimeout))
        {
            vision.Dispose();
            _visionGate.Release();
        }
        _lifetime.Cancel();   // a batcher queued for a turn at a shared gate would otherwise wait for the other models to finish

        // Wait for the batcher to leave the loop before touching anything it uses. Completing the
        // writer wakes the idle path immediately (WaitToReadAsync returns false); a step already in
        // flight has to finish, since a forward pass cannot be cancelled part-way through.
        if (Task.CurrentId == _batcherTask.Id)
        {
            // Disposing from inside the batcher itself: it cannot wait for its own completion, and
            // it is by definition still on the stack, so nothing it uses may be released.
            DrainedOnDispose = false;
        }
        else
        {
            try { DrainedOnDispose = _batcherTask.Wait(BatcherDrainTimeout); }
            catch { DrainedOnDispose = _batcherTask.IsCompleted; } // faulted/cancelled still means exited
        }

        // The prefix caches are the batcher's own working set, so they are only safe to release once
        // it has exited. If it has not, leak them: process teardown reclaims the memory, whereas
        // freeing it now hands the still-running loop a dangling cache.
        if (!DrainedOnDispose) return;

        _lifetime.Dispose();

        foreach (var entry in _prefixCache)
            entry.Cache.Dispose();
        _prefixCache.Clear();
        _prefixCacheUsedBytes = 0;
        Volatile.Write(ref _prefixCacheEntryCount, 0);

        if (_ownsKvCache && _kvCache is IDisposable disposableCache)
        {
            disposableCache.Dispose();
        }
    }
}
