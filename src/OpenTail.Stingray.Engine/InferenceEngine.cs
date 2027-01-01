using System.Collections.Concurrent;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Top-level inference engine. Wraps a forward pass + tokenizer, applies pre-formatted
/// prompts (caller applies chat template), and provides serialized async generation.
/// One request runs at a time; concurrent callers block in arrival order.
///
/// Prefix caching: if successive prompts share a page-aligned token prefix, the KV cache
/// for those positions is reused and only the new suffix is prefilled — eliminating
/// redundant computation for repeated system prompts.
///
/// Reasoning support: when constructed with <c>thinkTokenId</c> / <c>endThinkTokenId</c>
/// for a model that emits <c>&lt;think&gt;...&lt;/think&gt;</c>, the engine splits output
/// into <see cref="GenerateChunkKind.Thinking"/> and <see cref="GenerateChunkKind.Text"/>
/// chunks. Boundary tokens themselves are consumed and never appear in chunk text.
/// </summary>
public sealed partial class InferenceEngine : IInferenceEngine, IDisposable, IAsyncDisposable
{
    private readonly IForwardPass _fwd;
    private readonly ITokenizer _tokenizer;
    private readonly IDisposable[] _owned;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly int _thinkTokenId;
    private readonly int _endThinkTokenId;

    // Cancelled by Dispose/DisposeAsync; linked into every generation's token so a
    // shutdown stops the in-flight background worker promptly rather than letting it
    // run to MaxNewTokens (issue #132).
    private readonly CancellationTokenSource _shutdownCts = new();

    // Issue #302: a single dedicated, long-lived thread that drives every forward pass for this
    // engine. CUDA contexts are thread-affine — running the forward pass on arbitrary Task.Run
    // pool threads (the old model) deadlocks the first CUDA call in a non-interactive session,
    // where the driver does not keep the device's primary context current on freshly-scheduled
    // worker threads. A stable thread binds the backend context once (the first request's
    // _fwd.BindToCurrentThread, idempotent thereafter) and keeps CUDA streams/graphs on one
    // consistent thread for the engine's lifetime. _gate already serializes requests to one at a
    // time, so a single engine thread per device is sufficient. The per-request streaming
    // Channel<GenerateChunk> is unchanged; only the producer's execution context moved off the
    // thread pool. Background so a leaked/undisposed engine never blocks process exit.
    private readonly BlockingCollection<Action> _engineWork = new();
    private readonly Thread _engineThread;

    // Prefix caching state (guarded by _gate — only accessed during generation).
    private int[]? _prevTokens;
    // Tokens of the forward pass's continuation snapshot (IForwardPass.ContinuationSnapshotLength),
    // exactly as long as that snapshot: the end of the previous reply on the canonical path. Only
    // trusted while the pass still reports the same length.
    private int[]? _contTokens;

    // Multi-slot prefix cache (issue #212), opt-in via STINGRAY_PREFIX_SLOTS=2. Non-null only
    // when the dense rewindable pass supports it AND the env requested 2 slots; otherwise the
    // engine stays exactly single-slot (byte-identical default path). Slot 0 = the pass's owned
    // cache (legacy _prevTokens semantics); slot 1 = a bounded scratch cache for short
    // interleaved requests so an aux call doesn't evict the long resident prefix in slot 0.
    // _slotTokens[s] mirrors _prevTokens for slot s. Engine owns/disposes the scratch slot(s).
    private readonly IMultiSlotKvCache? _multiSlot;
    private ISequenceKvCache[]? _slots;
    private int[]?[]? _slotTokens;
    private readonly int _scratchCap;

    // Image input (issue #253). Set once at load via EnableImageInput; the VisionModel is set
    // after construction (the loader opens it only once vision support is confirmed), so it
    // cannot join the fixed _owned array — DisposeCore frees _visionModel directly instead.
    // Image requests splice projected soft tokens at each placeholder during a fresh
    // (no-prefix-reuse) prefill.
    private GemmaUvVisionEmbedder? _visionEmbedder;
    // Generic single-block projector adapter for encoder-backed projectors that implement
    // IVisionEmbedder. Kept separate from the legacy Gemma path, which needs VisionModel
    // metadata and its specialized preprocessing.
    private IVisionEmbedder? _genericVisionEmbedder;
    // Qwen-VL projector for the qwen4exp pass (engine-owned); null unless EnableQwenImageInput ran.
    private QwenVlVisionModel? _qwenVision;
    private Func<QwenVideoInput, int, int, EncodedPicture>? _qwenVideoProject;
    private int _qwenVideoStride;
    private readonly QwenVideoChunkCache _qwenVideoChunks = new();
    private PictureReader? _qwenPictures;
    // DSpark draft head (PR #413 Phase 6) — attached post-construction by the loader;
    // engine-owned (disposed in DisposeCore before the forward pass it drafts against).
    private IDSparkDraft? _dspark;
    private VisionModel? _visionModel;
    private int _imgOpenId, _imgCloseId, _imgPlaceholderId;
    /// <summary>The one placeholder a prompt carries per video (see <see cref="SpliceQwenVideos"/>).</summary>
    private const string QwenVideoPadMarker = "<|video_pad|>";

    // Observability counters (updated via Interlocked).
    private int _pendingCount;
    private int _activeCount;
    private long _prefillTokensReused;

    // 0 = live, 1 = disposed. Interlocked so Dispose/DisposeAsync are single-shot even
    // if both are called (or called concurrently).
    private int _disposed;

    /// <summary>
    /// Mirrors <see cref="ContinuousBatchingEngine.DrainedOnDispose"/> for the sequential engine:
    /// <c>false</c> only when a dispose's drain wait timed out and <see cref="DisposeCore"/> therefore
    /// deliberately left the forward pass allocated under a possibly still-live worker. A caller that
    /// also owns the underlying <see cref="Model"/> (e.g. <c>ModelRuntime</c>) must check this before
    /// freeing the model's memory-mapped weights out from under that worker — the same reason
    /// <see cref="RuntimeInstance.Dispose"/> never frees the pass/backends here either. <c>true</c>
    /// before <see cref="Dispose"/>/<see cref="DisposeAsync"/> has ever run.
    /// </summary>
    public bool DrainedOnDispose { get; private set; } = true;

    // Upper bound on how long Dispose waits for an in-flight generation to drain before
    // giving up. The worker is cancelled (via _shutdownCts) and cooperatively checks
    // cancellation between decode tokens and prefill chunks, so the real wait is one
    // forward/prefill-chunk; this is only a backstop against a wedged backend or an
    // abandoned (never-disposed) enumerator stranding the gate. On timeout the forward
    // pass is leaked rather than freed (see DisposeCore). Overridable by tests via
    // InternalsVisibleTo to exercise the timeout path without a 10s wait.
    internal TimeSpan _disposeDrainTimeout = TimeSpan.FromSeconds(10);

    /// <summary>
    /// Optional logger for per-request diagnostics. Set by the DI registration from the host's
    /// <see cref="ILoggerFactory"/>; null in non-hosted use (CLI, tests) — calls are no-ops then.
    /// The per-request perf trace is emitted at <see cref="LogLevel.Debug"/>, so it's off unless
    /// the host enables Debug for this category (e.g. <c>"OpenTail.Stingray.Engine": "Debug"</c>).
    /// </summary>
    public ILogger? Logger { get; set; }

    public string ModelId { get; }

    /// <summary>Number of callers blocked waiting to acquire the generation gate.</summary>
    public int QueueDepth => _pendingCount;

    /// <summary>1 while a generation is in progress, 0 otherwise.</summary>
    public int ActiveRequests => _activeCount;

    /// <inheritdoc/>
    /// <remarks>
    /// True when the underlying pass supports partial rewind (page-aligned reuse across
    /// any matching prefix) OR a single-slot end-of-prefill snapshot (issue #21 / #102,
    /// used for chat-continuation reuse on GDN-hybrid passes via a caller-supplied
    /// canonical-history hint). A <c>false</c> here is the only configuration where the
    /// engine cannot reuse KV state across turns; reuse on a <c>true</c> backend is still
    /// gated per-request on a matching prefix being available.
    /// </remarks>
    public bool PrefixCacheEnabled => _fwd.SupportsPartialRewind || _fwd.SupportsSnapshot;

    /// <inheritdoc/>
    public long PrefillTokensReused => Interlocked.Read(ref _prefillTokensReused);

    /// <param name="fwd">Forward pass implementation (CPU / GPU / Hybrid). Owned by this engine.</param>
    /// <param name="tokenizer">Tokenizer matching the model vocabulary.</param>
    /// <param name="modelId">Human-readable model identifier returned in API responses.</param>
    /// <param name="thinkTokenId">
    /// Token ID of the model's <c>&lt;think&gt;</c> marker, or <c>-1</c> if the model has no reasoning
    /// stream. When <c>-1</c>, all chunks are emitted as <see cref="GenerateChunkKind.Text"/>.
    /// </param>
    /// <param name="endThinkTokenId">
    /// Token ID of the model's <c>&lt;/think&gt;</c> marker, or <c>-1</c>. Must be paired with
    /// a non-negative <paramref name="thinkTokenId"/> to enable reasoning-stream splitting.
    /// </param>
    /// <param name="owned">Additional disposable resources owned by this engine (backend, model handle, etc.).</param>
    public InferenceEngine(
        IForwardPass fwd,
        ITokenizer tokenizer,
        string modelId,
        int thinkTokenId,
        int endThinkTokenId,
        params IDisposable[] owned)
        : this(fwd, tokenizer, modelId, thinkTokenId, endThinkTokenId, EngineSettings.FromEnvironment(), owned)
    {
    }

    /// <summary>
    /// Plan-driven constructor: prefix-slot, prefill-chunk and speculation switches come from <paramref name="settings"/>
    /// (this instance only), never from the process environment.
    /// </summary>
    public InferenceEngine(
        IForwardPass fwd,
        ITokenizer tokenizer,
        string modelId,
        int thinkTokenId,
        int endThinkTokenId,
        EngineSettings settings,
        params IDisposable[] owned)
    {
        _settings = settings ?? throw new ArgumentNullException(nameof(settings));
        _prefillChunkSize = settings.Prefill.ChunkTokens > 0 ? settings.Prefill.ChunkTokens : 512;
        _fwd = fwd;
        _tokenizer = tokenizer;
        ModelId = modelId;
        _thinkTokenId = thinkTokenId;
        _endThinkTokenId = endThinkTokenId;
        _owned = owned;

        if (!fwd.SupportsPartialRewind)
        {
            // Issue #102: GDN-hybrid passes report SupportsPartialRewind=false but still
            // expose a single-slot snapshot via CaptureSnapshot/SnapshotLength. The engine
            // uses it for chat-continuation reuse when callers pass a canonicalHistoryPrefix,
            // so flagging the cache as universally "disabled" is misleading. Distinguish
            // the two flavours so server logs match what actually happens at request time.
            if (fwd.SupportsSnapshot)
            {
                Console.Error.WriteLine(
                    $"[InferenceEngine] partial-rewind prefix cache disabled — {fwd.GetType().Name} " +
                    "uses destructive recurrent state. Snapshot-based prefix reuse is available across " +
                    "chat turns when the caller supplies a canonical-history hint (chat completion endpoints do).");
            }
            else
            {
                Console.Error.WriteLine(
                    $"[InferenceEngine] prefix cache disabled — {fwd.GetType().Name} reports SupportsPartialRewind == false " +
                    "and exposes no snapshot facility. Multi-turn requests will re-prefill the full prompt.");
            }
        }

        // Multi-slot prefix cache (issue #212): opt-in via STINGRAY_PREFIX_SLOTS=2, dense
        // rewindable path only. A bounded scratch slot (STINGRAY_PREFIX_SCRATCH_TOKENS, default
        // 4096) holds short interleaved requests so they don't evict slot 0's long prefix.
        // Default (env unset / != 2) leaves _multiSlot null → exact single-slot behavior.
        _scratchCap = settings.Prefill.PrefixScratchTokens > 0 ? settings.Prefill.PrefixScratchTokens : 4096;

        if (settings.Prefill.PrefixSlots == 2
            && fwd.SupportsPartialRewind
            && fwd is IMultiSlotKvCache ms && ms.SupportsMultiSlotPrefix)
        {
            // The scratch tensor is clamped to the model's max context (AllocateScratchSlot caps at
            // _maxSeqLen); clamp the routing cap to match so SelectSlot's footprint gate can't pass
            // a request the (clamped) scratch allocation couldn't actually hold.
            _scratchCap = Math.Min(_scratchCap, fwd.MaxSeqLen);

            // Allocating the extra scratch KV region can OOM: auto-context sizes _maxSeqLen to
            // fit exactly one full KV cache in VRAM and doesn't budget the scratch slot. Since
            // the feature is opt-in, degrade to single-slot on a device-allocation failure rather
            // than aborting engine construction. (Logger is DI-set after construction, so it's
            // unavailable here — emit to stderr like the other STINGRAY_* opt-in traces.) A
            // NotSupportedException means the capability checks above disagree with
            // AllocateScratchSlot — a real bug, not an allocation failure — so let it propagate.
            try
            {
                var scratch = ms.AllocateScratchSlot(_scratchCap);
                _multiSlot = ms;
                _slots = [ms.OwnedSlot, scratch];
                _slotTokens = new int[]?[2];
            }
            catch (Exception ex) when (ex is not NotSupportedException and not OutOfMemoryException
                                       and not OperationCanceledException)
            {
                Console.Error.WriteLine(
                    $"[InferenceEngine] STINGRAY_PREFIX_SLOTS=2: could not allocate the " +
                    $"{_scratchCap}-token scratch KV slot ({ex.GetType().Name}: {ex.Message}); " +
                    "falling back to single-slot prefix cache.");
            }
        }

        // Issue #302: start the dedicated forward-pass thread. It binds the backend's thread-
        // affine context on the first work item and then serves generation work in arrival order
        // until Dispose completes the queue.
        _engineThread = new Thread(EngineThreadLoop)
        {
            IsBackground = true,
            Name = "opentail-llm-engine",
        };
        _engineThread.Start();
    }

    /// <summary>
    /// Body of the dedicated forward-pass thread (issue #302). Runs queued generation work items
    /// in arrival order until <see cref="Dispose"/> / <see cref="DisposeAsync"/> completes the
    /// queue. Each work item binds the CUDA context (idempotent; a no-op on CPU/Vulkan) and routes
    /// its own exceptions to its per-request channel, so this loop only needs a last-resort guard
    /// to keep a surprise escape from tearing down the shared thread and stranding later requests.
    /// </summary>
    private void EngineThreadLoop()
    {
        foreach (var work in _engineWork.GetConsumingEnumerable())
        {
            try
            {
                work();
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[InferenceEngine] forward-pass work item threw unexpectedly: {ex}");
            }
        }
    }

    /// <summary>
    /// Issue #302: queue <paramref name="work"/> onto the dedicated forward-pass thread and return
    /// a task that completes when it finishes. Replaces the old <c>Task.Run</c>, which dispatched
    /// the forward pass to an arbitrary pool thread the CUDA context wasn't bound to. The work item
    /// reports its own errors through the request's channel and never throws, so this only needs to
    /// signal completion (so the generation's drain in the <c>finally</c> can release the gate).
    /// </summary>
    /// <param name="onFault">
    /// Receives an exception that escapes <paramref name="work"/> — including one thrown before the
    /// work item's own try/catch can run, such as a FileNotFoundException for a missing dependency
    /// while the lambda is JIT-compiled. Without it such a fault only reached the loop's stderr
    /// guard and the caller's stream waited forever (found 2026-09-26: the 1.0.7 NuGet package
    /// lacked Microsoft.Extensions.Logging.Abstractions and GenerateAsync hung).
    /// </param>
    private Task RunOnEngineThread(Action work, Action<Exception>? onFault = null)
    {
        var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _engineWork.Add(() =>
        {
            try { work(); }
            catch (Exception ex) when (onFault is not null) { onFault(ex); }
            finally { tcs.TrySetResult(); }
        });
        return tcs.Task;
    }

    /// <summary>
    /// Issue #212: whether the 2-slot prefix cache is active for this engine. False when
    /// <c>STINGRAY_PREFIX_SLOTS</c> wasn't 2, the backend can't multi-slot, or the scratch
    /// allocation failed and the engine degraded to single-slot. Lets a host observe the
    /// degraded fallback (which otherwise only writes a one-shot stderr line at construction).
    /// </summary>
    public bool MultiSlotPrefixActive => _slots is not null;

    /// <summary>
    /// Convenience constructor that auto-resolves the reasoning-stream boundary tokens from the
    /// tokenizer (<see cref="ITokenizer.ReasoningTokens"/>) so an in-process consumer gets the
    /// same Thinking/Text split the server and CLI configure — without having to re-derive the
    /// model-family convention. A tokenizer that defines none (the default) yields
    /// <c>(-1, -1)</c>, leaving the engine in plain text-only mode exactly as before. Pass the
    /// explicit five-argument constructor with <c>thinkTokenId = -1</c> to force the split off.
    /// (Fixes issue #304: a Gemma 4 host using this constructor leaked <c>&lt;|channel&gt;</c>
    /// markers because the split was hardcoded off here.)
    /// </summary>
    public InferenceEngine(
        IForwardPass fwd,
        ITokenizer tokenizer,
        string modelId,
        params IDisposable[] owned)
        // Guard tokenizer before the base initializer dereferences ReasoningTokens, so a null
        // surfaces as a clear ArgumentNullException rather than an opaque NullReferenceException.
        : this(fwd ?? throw new ArgumentNullException(nameof(fwd)),
               tokenizer ?? throw new ArgumentNullException(nameof(tokenizer)),
               modelId,
               tokenizer.ReasoningTokens.Open, tokenizer.ReasoningTokens.Close, owned)
    {
    }

    /// <summary>
    /// Enable image (vision) input (issue #253). Call once at load time, before any request.
    /// Takes ownership of <paramref name="model"/>: <see cref="DisposeCore"/> disposes it
    /// directly, since it arrives after <c>_owned</c> is already fixed. <paramref name="openId"/>,
    /// <paramref name="closeId"/>, <paramref name="placeholderId"/> are the Gemma 4
    /// <c>&lt;|image&gt;</c> / <c>&lt;image|&gt;</c> / <c>&lt;|image|&gt;</c> token ids.
    /// </summary>
    public void EnableImageInput(GemmaUvVisionEmbedder embedder, VisionModel model,
        int openId, int closeId, int placeholderId)
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(InferenceEngine));
        ArgumentNullException.ThrowIfNull(embedder);
        ArgumentNullException.ThrowIfNull(model);
        if (_visionEmbedder is not null || _genericVisionEmbedder is not null || _qwenPictures is not null)
            throw new InvalidOperationException("Another image-input path is already configured.");
        _visionEmbedder = embedder;
        _visionModel = model;
        _imgOpenId = openId;
        _imgCloseId = closeId;
        _imgPlaceholderId = placeholderId;
    }

    /// <summary>
    /// Enable image input through a generic single-block projector adapter. The engine takes
    /// ownership of <paramref name="embedder"/> and inserts its embeddings between the supplied
    /// marker token ids when it sees the placeholder token. Ownership transfers only on success.
    /// This internal overload is intended for
    /// projectors whose preprocessing and encoding are encapsulated by <see cref="IVisionEmbedder"/>.
    /// </summary>
    internal void EnableImageInput(IVisionEmbedder embedder, int openId, int closeId, int placeholderId)
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(InferenceEngine));
        ArgumentNullException.ThrowIfNull(embedder);
        if (!_fwd.SupportsEmbeddingInput)
            throw new InvalidOperationException($"The {_fwd.GetType().Name} forward pass does not support embedding input.");
        if (_genericVisionEmbedder is not null || _visionEmbedder is not null || _qwenPictures is not null)
            throw new InvalidOperationException("Another image-input path is already configured.");
        if (embedder.EmbeddingDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(embedder), "The vision embedding dimension must be positive.");
        if (openId == closeId || openId == placeholderId || closeId == placeholderId)
            throw new ArgumentException("Image open, close, and placeholder token ids must be distinct.");
        if (openId < 0 || openId >= _fwd.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(openId), "The image open token id is outside the model vocabulary.");
        if (closeId < 0 || closeId >= _fwd.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(closeId), "The image close token id is outside the model vocabulary.");
        if (placeholderId < 0 || placeholderId >= _fwd.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(placeholderId), "The image placeholder token id is outside the model vocabulary.");

        _genericVisionEmbedder = embedder;
        _imgOpenId = openId;
        _imgCloseId = closeId;
        _imgPlaceholderId = placeholderId;
    }

    /// <summary>
    /// Enable Qwen-VL image input for the qwen4exp pass. Takes ownership of <paramref name="model"/>: <see cref="DisposeCore"/>
    /// disposes it. <paramref name="openId"/>, <paramref name="closeId"/>, <paramref name="placeholderId"/> are the
    /// <c>&lt;|vision_start|&gt;</c>, <c>&lt;|vision_end|&gt;</c> and <c>&lt;|image_pad|&gt;</c> token ids.
    /// </summary>
    public void EnableQwenImageInput(QwenVlVisionModel model, int openId, int closeId, int placeholderId)
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(InferenceEngine));
        ArgumentNullException.ThrowIfNull(model);
        if (_visionEmbedder is not null || _genericVisionEmbedder is not null || _qwenPictures is not null)
            throw new InvalidOperationException("Another image-input path is already configured.");
        if (_fwd is not Qwen4ExpForwardPass)
            throw new InvalidOperationException(
                $"Qwen image input needs the qwen4exp forward pass, not {_fwd.GetType().Name}.");
        _qwenVision = model;
        var encoder = new QwenVlVisionEncoder(model);
        EnableQwenVideoProjection(model.PatchSize * 2, (video, a, b) =>
        {
            float[] soft = encoder.ForwardVideo(video.FramesChw[a], video.FramesChw[b], video.Side, video.Side, out int count);
            int grid = video.Side / (model.PatchSize * 2);
            if (count != grid * grid)
                throw new InvalidOperationException($"Qwen video chunk has {count} soft tokens, expected {grid * grid}.");
            return new EncodedPicture(soft, grid, grid);
        });
        EnableQwenPictures(bytes => QwenPicturePrompt.Encode(encoder, bytes), placeholderId);
        _imgOpenId = openId;
        _imgCloseId = closeId;
    }

    internal void EnableQwenVideoProjection(int stride, Func<QwenVideoInput, int, int, EncodedPicture> project)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        ArgumentNullException.ThrowIfNull(project);
        if (_qwenVideoProject is not null) throw new InvalidOperationException("Qwen video projection is already configured.");
        _qwenVideoStride = stride;
        _qwenVideoProject = project;
    }

    internal void EnableQwenPictures(Func<byte[], EncodedPicture> encode, int placeholderId)
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(InferenceEngine));
        if (_visionEmbedder is not null || _genericVisionEmbedder is not null || _qwenPictures is not null)
            throw new InvalidOperationException("Another image-input path is already configured.");
        _qwenPictures = new PictureReader(encode);
        _imgPlaceholderId = placeholderId;
    }

    /// <summary>
    /// Attach a DSpark draft head (docs/dspark-plan.md Phase 6, PR #413) so greedy
    /// no-thinking requests decode through <see cref="DSparkDecoder"/>. The caller
    /// must have called <see cref="IForwardPass.EnableHiddenTaps"/> on the forward
    /// pass with the head's target layer ids BEFORE any request runs (the loader
    /// does this at setup — the tap buffer must cover every prompt position the
    /// decoder later replays). The engine takes ownership and disposes the draft.
    /// </summary>
    public void AttachDSparkDraft(IDSparkDraft draft)
    {
        ArgumentNullException.ThrowIfNull(draft);
        if (_dspark is not null)
            throw new InvalidOperationException("A DSpark draft is already attached.");
        if ((!_fwd.SupportsPartialRewind && !_fwd.SupportsBatchRollback) || !_fwd.SupportsHiddenTaps)
            throw new InvalidOperationException(
                $"DSpark requires a rewind or batch-rollback capable pass with hidden taps; {_fwd.GetType().Name} " +
                "reports SupportsPartialRewind=" + _fwd.SupportsPartialRewind +
                ", SupportsBatchRollback=" + _fwd.SupportsBatchRollback +
                ", SupportsHiddenTaps=" + _fwd.SupportsHiddenTaps + ".");
        if (_fwd.HiddenTapDim != draft.TapDim)
            throw new InvalidOperationException(
                $"Hidden taps not enabled for this head: target HiddenTapDim={_fwd.HiddenTapDim}, " +
                $"draft TapDim={draft.TapDim}. Call EnableHiddenTaps(head.TargetLayerIds) before attaching.");
        if (_fwd.VocabSize != draft.VocabSize)
            throw new InvalidOperationException(
                $"DSpark head vocab ({draft.VocabSize}) != model vocab ({_fwd.VocabSize}).");
        if (_multiSlot is not null)
            throw new InvalidOperationException(
                "DSpark is incompatible with the multi-slot prefix cache (STINGRAY_PREFIX_SLOTS=2): " +
                "the tap buffer is position-indexed against a single KV region, and a scratch-slot " +
                "request would overwrite tap rows the owned slot's cached prefix still needs. " +
                "Unset STINGRAY_PREFIX_SLOTS to use DSpark.");
        _dspark = draft;
    }

    /// <inheritdoc/>
    public bool SupportsImageInput => ((_visionEmbedder is not null || _genericVisionEmbedder is not null) && _fwd.SupportsEmbeddingInput) || _qwenPictures is not null;

    /// <inheritdoc/>
    public bool SupportsVideoInput => _qwenVideoProject is not null || UsesLfm3VideoInput || UsesMuseVideoInput;

    /// <summary>
    /// qwen4exp video prefill (Phase 5.3): one <c>&lt;|video_pad|&gt;</c> per video stands for the layout of its frames
    /// (<see cref="VideoPromptLayout"/>): text segments are ordinary tokens, and each frame pair is one
    /// <see cref="Qwen4ExpForwardPass.ForwardImageChunk"/> with M-RoPE positions wrapped in the vision markers. Returns the
    /// logits of the last token; <paramref name="endPos"/> is the next position.
    /// </summary>
    private ReadOnlySpan<float> SpliceQwenVideos(int[] tokens, IReadOnlyList<QwenVideoInput> videos,
        CancellationToken ct, out int endPos, out int reused, List<int>? replay = null, bool recordMtp = false, bool recordDSpark = false)
    {
        reused = 0;
        if (_bank is not null && (replay is null || recordMtp || recordDSpark))
            return PrefillCachedQwenVideos(tokens, videos, ct, out endPos, out reused, replay, recordMtp, recordDSpark);
        var pass = (Qwen4ExpForwardPass)_fwd;
        int videoPadId = SingleTokenId(QwenVideoPadMarker);
        int visionStartId = SingleTokenId("<|vision_start|>");
        int visionEndId = SingleTokenId("<|vision_end|>");

        int padCount = CountTokens(tokens, videoPadId);
        if (padCount != videos.Count)
            throw new InvalidOperationException(
                $"Video count mismatch: the rendered prompt has {padCount} <|video_pad|> placeholder(s) " +
                $"but {videos.Count} video(s) were supplied.");

        int pos = 0, videoIdx = 0;
        bool lastWasVideo = false;
        ReadOnlySpan<float> logits = default;
        foreach (int id in tokens)
        {
            ct.ThrowIfCancellationRequested();
            if (id != videoPadId)
            {
                replay?.Add(id);
                logits = pass.Forward(id, pos++);
                lastWasVideo = false;
                continue;
            }

            var video = videos[videoIdx++];
            int grid = video.Side / _qwenVideoStride;
            var segments = VideoPromptLayout.Segments(VideoPromptLayout.Parts(video.FramesChw.Count, video.Fps));
            _qwenVideoChunks.Begin(video);
            int chunkIndex = 0;
            foreach (var seg in segments)
            {
                if (seg.Text is not null)
                {
                    foreach (int t in _tokenizer.Encode(seg.Text))
                    {
                        replay?.Add(t);
                        logits = pass.Forward(t, pos++);
                    }
                    continue;
                }

                int a = seg.Frames![0], b = seg.Frames.Length > 1 ? seg.Frames[1] : a;
                var picture = ProjectQwenVideoChunk(video, a, b, grid, chunkIndex++);
                int nTok = picture.Count;

                replay?.Add(visionStartId);
                logits = pass.Forward(visionStartId, pos++);
                if (replay is not null)
                    for (int i = 0; i < nTok; i++) replay.Add(_imgPlaceholderId);
                pos = QwenPicturePrompt.Forward(pass, picture, pos, _imgPlaceholderId, pass.DefaultSequence, recordMtp);
                replay?.Add(visionEndId);
                logits = pass.Forward(visionEndId, pos++);
            }
            lastWasVideo = true;
        }
        if (lastWasVideo)
            throw new InvalidOperationException("The prompt must have text after the last video.");
        endPos = pos;
        return logits;
    }

    private EncodedPicture ProjectQwenVideoChunk(QwenVideoInput video, int a, int b, int grid, int index, int[]? key = null)
    {
        EncodedPicture Encode()
        {
            var picture = _qwenVideoProject!(video, a, b);
            if (picture.Nx != grid || picture.Ny != grid)
                throw new InvalidOperationException($"Qwen video chunk grid does not match {grid}x{grid}.");
            return picture;
        }
        return key is null ? _qwenVideoChunks.GetOrEncode(index, Encode) : _qwenVideoChunks.GetOrEncode(key, Encode);
    }

    // Use the picture prefill path's logical token keys and rotary-position accounting for video chunks.
    private ReadOnlySpan<float> PrefillCachedQwenVideos(int[] tokens, IReadOnlyList<QwenVideoInput> videos,
        CancellationToken ct, out int endPos, out int reused, List<int>? replay, bool recordMtp, bool recordDSpark)
    {
        int videoPad = SingleTokenId(QwenVideoPadMarker);
        int open = SingleTokenId("<|vision_start|>"), close = SingleTokenId("<|vision_end|>");
        if (CountTokens(tokens, videoPad) != videos.Count)
            throw new InvalidOperationException("The number of video placeholders must match the supplied videos.");
        if (tokens.Length > 0 && tokens[^1] == videoPad)
            throw new InvalidOperationException("The prompt must have text after the last video.");

        const int chunkMarker = -1; // internal only, replaced by content keys before prefill
        var flat = new List<int>();
        var pictures = new List<EncodedPicture>();
        var chunks = new List<(QwenVideoInput Video, int A, int B, int Grid, int Index, int[] Key)>();
        int videoIndex = 0;
        void Text(int token) { flat.Add(token); replay?.Add(token); }
        foreach (int token in tokens)
        {
            ct.ThrowIfCancellationRequested();
            if (token != videoPad) { Text(token); continue; }
            var video = videos[videoIndex++];
            int grid = video.Side / _qwenVideoStride;
            var segments = VideoPromptLayout.Segments(VideoPromptLayout.Parts(video.FramesChw.Count, video.Fps));
            int[][] keys = QwenVideoChunkCache.Describe(video);
            int index = 0;
            foreach (var segment in segments)
            {
                ct.ThrowIfCancellationRequested();
                if (segment.Text is { } text)
                {
                    foreach (int t in _tokenizer.Encode(text)) Text(t);
                    continue;
                }
                int a = segment.Frames![0], b = segment.Frames.Length > 1 ? segment.Frames[1] : a;
                // The bank can restore this chunk without projecting it. Its grid and content key
                // suffice to plan the logical positions before the actual projection is needed.
                pictures.Add(new EncodedPicture([], grid, grid) { Key = keys[index] });
                chunks.Add((video, a, b, grid, index, keys[index]));
                index++;
                Text(open);
                flat.Add(chunkMarker);
                if (replay is not null)
                    for (int i = 0; i < grid * grid; i++) replay.Add(_imgPlaceholderId);
                Text(close);
            }
        }
        var (sequence, placed) = QwenPicturePrompt.Expand(flat, chunkMarker, pictures);
        EncodedPicture Project(int pictureIndex)
        {
            var chunk = chunks[pictureIndex];
            return ProjectQwenVideoChunk(chunk.Video, chunk.A, chunk.B, chunk.Grid, chunk.Index, chunk.Key);
        }
        return PrefillWithPictures(sequence, placed, ct, out endPos, out reused, recordMtp: recordMtp, projectPicture: Project, recordDSpark: recordDSpark);
    }

    /// <summary>
    /// MTP with a thinking budget (qwen4exp, 2026-12-19): allowed when the prompt itself opens the thinking block (the
    /// template primes the open marker), so the budget is counted from the first generated token and the engine can stop the
    /// decoder exactly at the budget and feed the close marker. A budget with the block opened later by the model stays on the
    /// plain loop.
    /// </summary>
    private bool MtpThinkingBudgetOk(SamplingParams sp, int[] promptTokens, int thinkId, int endThinkId)
    {
        if (sp.MaxThinkingTokens <= 0 || sp.ThinkingDisabled || _fwd is not Qwen4ExpForwardPass || thinkId < 0 || endThinkId < 0)
            return false;
        bool inThinking = false;
        foreach (int t in promptTokens)
        {
            if (t == thinkId) inThinking = true;
            else if (t == endThinkId) inThinking = false;
        }
        return inThinking;
    }

    private static int CountTokens(int[] tokens, int id)
    {
        int n = 0;
        foreach (int t in tokens) if (t == id) n++;
        return n;
    }

    private int SingleTokenId(string text)
    {
        var ids = _tokenizer.Encode(text);
        if (ids.Count != 1)
            throw new InvalidOperationException($"'{text}' must be a single token for this model; it encodes to {ids.Count}.");
        return ids[0];
    }

    /// <summary>
    /// qwen4exp image prefill: <paramref name="sequence"/> is the prompt with every picture's tokens in place (<see cref="QwenPicturePrompt.Expand"/>).
    /// Each picture is one <see cref="Qwen4ExpForwardPass.ForwardImageChunk"/> call with M-RoPE positions (time = start position, rows and
    /// columns from the grid), and the text after it resumes at start + max(nx, ny). Starts from the longest saved conversation that begins
    /// this one; the same picture has the same tokens, so a further question about it does not read it again. Returns the logits of the last
    /// token; <paramref name="endPos"/> is the next position.
    /// </summary>
    private IEnumerable<IReadOnlyList<int>> EncodeCopyDocuments(IReadOnlyList<string> documents)
    {
        int remaining = 131072;
        foreach (string document in documents)
        {
            if (remaining == 0) yield break;
            int count = Math.Min(document.Length, remaining);
            if (count == 0) continue;
            remaining -= count;
            yield return _tokenizer.Encode(document[..count]);
        }
    }

    private ReadOnlySpan<float> PrefillWithPictures(int[] sequence, PromptPicture[] pictures, CancellationToken ct, out int endPos, out int reused, bool reuse = true, bool recordMtp = false, Func<int, EncodedPicture>? projectPicture = null, bool recordDSpark = false)
    {
        var pass = (Qwen4ExpForwardPass)_fwd;
        var stops = new Queue<int>();
        int at = 0;
        // Plain requests can populate the bank for a later DSpark request too.
        bool preserveTaps = recordDSpark || _dspark is not null;
        if (reuse && _bank is { } bank)
        {
            bool Eligible(ISavedConversation state) =>
                (!recordMtp || pass.CanReplayMtpPrefix(state)) && (!preserveTaps || pass.CanReplayDSparkPrefix(state));
            if (bank.TakeLongest(sequence, Eligible) is { } saved)
            {
                if (preserveTaps) pass.RestoreConversationWithTaps(saved);
                else pass.RestoreConversation(saved);
                _contTokens = null;
                at = saved.Length;
            }
            // Save what other prompts are likely to share: the system part, what a held conversation has in common, and all up to the last picture.
            int[] starts = [ConversationBank.SystemPartEnd(sequence), bank.LongestCommonStart(sequence), pictures[^1].Start + pictures[^1].Picture.Count];
            // A picture is read as one block. Never queue a snapshot inside it.
            for (int i = 0; i < starts.Length; i++)
                foreach (var picture in pictures)
                    if (starts[i] > picture.Start && starts[i] < picture.Start + picture.Picture.Count)
                        starts[i] = picture.Start;
            Array.Sort(starts);
            int from = at;
            foreach (int start in starts)
            {
                if (start < from + ConversationBank.MinSharedTokens || start >= sequence.Length
                    || (!preserveTaps && bank.Holds(sequence.AsSpan(0, start)))) continue;
                stops.Enqueue(from = start);
            }
        }
        reused = at;

        int next = 0, pos = at;
        for (; next < pictures.Length && pictures[next].Start < at; next++) pos += QwenPicturePrompt.PositionStep(pictures[next].Picture) - pictures[next].Picture.Count;
        ReadOnlySpan<float> logits = default;
        while (at < sequence.Length)
        {
            ct.ThrowIfCancellationRequested();
            if (next < pictures.Length && pictures[next].Start == at)
            {
                var picture = projectPicture?.Invoke(next) ?? pictures[next].Picture;
                next++;
                pos = QwenPicturePrompt.Forward(pass, picture, pos, _imgPlaceholderId, pass.DefaultSequence, recordMtp);
                at += picture.Count;
            }
            else
            {
                // The text up to the next picture or saved position, a chunk at a time.
                int end = next < pictures.Length ? pictures[next].Start : sequence.Length;
                if (stops.TryPeek(out int stop)) end = Math.Min(end, stop);
                int n = Math.Min(end - at, Qwen4ExpForwardPass.PrefillChunk);
                logits = pass.Prefill(new ArraySegment<int>(sequence, at, n), pos);
                pos += n;
                at += n;
            }
            if (stops.TryPeek(out int reached) && reached == at)
            {
                stops.Dequeue();
                if (preserveTaps)
                {
                    if (pass.SaveConversationWithTaps(_bank!.BudgetBytes) is { } state)
                        _bank.Add(sequence[..at], state, shared: true);
                }
                else if (pass.SaveConversationWithinBudget(_bank!.BudgetBytes) is { } state)
                    _bank.Add(sequence[..at], state, shared: true);
            }
        }
        endPos = pos;
        return logits;
    }

    /// <summary>
    /// Project each image to a soft-token block in request order, using the attached generic
    /// projector adapter or the Gemma-specific projector and preprocessor.
    /// </summary>
    private (float[] Soft, int NTok)[] ProjectPrefillImages(IReadOnlyList<byte[]> imageBytes, CancellationToken ct)
    {
        var vision = _visionModel;
        var embedder = _visionEmbedder;
        var genericEmbedder = _genericVisionEmbedder;
        int embDim = genericEmbedder?.EmbeddingDim ?? vision!.EmbeddingLength;

        // Project every image up front (decode → preprocess → embed), in request order.
        var blocks = new (float[] Soft, int NTok)[imageBytes.Count];
        for (int i = 0; i < imageBytes.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            byte[] rgb;
            int w, h;
            using (var ms = new MemoryStream(imageBytes[i], writable: false))
                rgb = ImageIO.LoadRgb(ms, out w, out h);
            float[] soft;
            int nTok;
            if (genericEmbedder is not null)
            {
                soft = genericEmbedder.EmbedImage(rgb, w, h, out nTok);
                if (nTok <= 0 || soft.Length != checked(nTok * embDim))
                    throw new InvalidOperationException(
                        $"Vision embedder returned {soft.Length} values for {nTok} tokens at embedding dimension {embDim}.");
                if (genericEmbedder.LastSegments is not null || genericEmbedder.LastTokenGrid != (0, 0))
                    throw new NotSupportedException(
                        "The generic image splice currently supports a single unsegmented token block without grid positions.");
            }
            else
            {
                var pre = ImagePreprocessor.Preprocess(rgb, w, h, vision!);
                soft = embedder!.Forward(pre.Chw, pre.Height, pre.Width, out nTok);
            }
            blocks[i] = (soft, nTok);
        }
        return blocks;
    }

    private static int ExpandedImageTokenCount(int tokenCount, IReadOnlyList<(float[] Soft, int NTok)> blocks)
    {
        long expanded = tokenCount;
        foreach (var block in blocks)
            expanded += block.NTok + 1L; // replace one placeholder with open + soft tokens + close
        if (expanded > int.MaxValue)
            throw new InvalidOperationException("The expanded image prompt exceeds the supported token-count range.");
        return (int)expanded;
    }

    /// <summary>
    /// Issue #253 image prefill: walk the prompt tokens — emitting ordinary tokens via
    /// <see cref="IForwardPass.Forward"/> and expanding each <c>&lt;|image|&gt;</c> placeholder to
    /// open-marker + per-soft-token <see cref="IForwardPass.ForwardEmbedding"/> + close-marker.
    /// Returns the final prefill logits; <paramref name="endPos"/> receives the post-prefill sequence length.
    /// Runs on the generation worker thread.
    /// </summary>
    private ReadOnlySpan<float> SplicePrefillImages(int[] tokens, IReadOnlyList<(float[] Soft, int NTok)> blocks,
        CancellationToken ct, out int endPos)
    {
        int placeholders = CountTokens(tokens, _imgPlaceholderId);
        if (placeholders != blocks.Count)
            throw new InvalidOperationException(
                $"Image count mismatch: the rendered prompt has {placeholders} <|image|> placeholder(s) " +
                $"but {blocks.Count} image(s) were supplied.");

        int embDim = _genericVisionEmbedder?.EmbeddingDim ?? _visionModel!.EmbeddingLength;

        int pos = 0;
        int imgIdx = 0;
        ReadOnlySpan<float> logits = default;
        foreach (int id in tokens)
        {
            ct.ThrowIfCancellationRequested();
            if (id == _imgPlaceholderId)
            {
                var (soft, nTok) = blocks[imgIdx++];
                logits = _fwd.Forward(_imgOpenId, pos++);
                for (int t = 0; t < nTok; t++)
                    logits = _fwd.ForwardEmbedding(soft.AsSpan(t * embDim, embDim), pos++);
                logits = _fwd.Forward(_imgCloseId, pos++);
            }
            else
            {
                logits = _fwd.Forward(id, pos++);
            }
        }
        endPos = pos;
        return logits;
    }

    /// <summary>
    /// Prompt-prefill batch size, in tokens. A single <see cref="IForwardPass.Prefill"/> call is
    /// opaque to the request's <see cref="CancellationToken"/> — the engine only checks <c>ct</c>
    /// between decode tokens — so a large-prompt prefill would otherwise run to completion even
    /// after the client has disconnected, pinning the engine gate and a CPU/GPU core for the dead
    /// request. Splitting the prompt into chunks and checking <c>ct</c> between them makes prefill
    /// cooperatively cancellable, bounding the post-disconnect compute to (at most) one chunk.
    /// <para>
    /// Chunking is numerically identical to a single prefill: a transformer forward produces one
    /// independent output row per token (GEMM output rows don't mix across the token batch) and the
    /// GDN recurrent state carries across calls via the cache — the same multi-call pattern the
    /// prefix-reuse and canonical-snapshot prefill paths already rely on. Tunable via
    /// <c>STINGRAY_PREFILL_CHUNK</c> (set very large to effectively disable chunking, e.g. for
    /// prefill throughput benchmarking).
    /// </para>
    /// </summary>
    private readonly int _prefillChunkSize;
    private readonly EngineSettings _settings;

    /// <summary>
    /// Prefill the absolute token range <c>[from, to)</c> (where <c>tokens[i]</c> sits at cache
    /// position <c>i</c>) in <see cref="_prefillChunkSize"/>-token chunks, checking
    /// <paramref name="ct"/> before each chunk so a client disconnect aborts prefill promptly.
    /// Returns the logits for the last processed token (the only ones a caller consumes).
    /// </summary>
    private ReadOnlySpan<float> PrefillChunked(int[] tokens, int from, int to, CancellationToken ct,
        Qwen4ExpForwardPass? streaming = null)
    {
        ReadOnlySpan<float> logits = default;
        int size = streaming is null ? _prefillChunkSize :
            Math.Min(_prefillChunkSize, streaming.DraftPrefillSize);
        for (int pos = from; pos < to; pos += size)
        {
            ct.ThrowIfCancellationRequested();
            int len = Math.Min(size, to - pos);
            var part = new ArraySegment<int>(tokens, pos, len);
            logits = streaming is null ? _fwd.Prefill(part, pos) :
                streaming.PrefillWithHead(part, pos, wantLogits: pos + len == to);
        }
        return logits;
    }

    /// <summary>
    /// Cancellation-checkpointed twin of <see cref="PrefillChunked"/> for the MTP attention KV
    /// cache (issue #33). Same chunking rationale; populates one chunk per call so a disconnect
    /// during MTP-prompt population is honored within one chunk.
    /// </summary>
    private void PrefillMtpChunked(int[] tokens, int from, int to, CancellationToken ct)
    {
        for (int pos = from; pos < to; pos += _prefillChunkSize)
        {
            ct.ThrowIfCancellationRequested();
            int len = Math.Min(_prefillChunkSize, to - pos);
            _fwd.PrefillMtp(new ArraySegment<int>(tokens, pos, len), pos);
        }
    }

    /// <summary>
    /// Finds the longest page-aligned prefix shared between the new token array and the cached
    /// previous token array, returning its length (0 if no reusable prefix exists).
    /// </summary>
    private int FindCacheablePrefix(int[] tokens) => PageAlignedSharedPrefix(tokens, _prevTokens, tokens.Length);

    /// <summary>
    /// Longest page-aligned token prefix shared between <paramref name="a"/> and a cached
    /// <paramref name="prev"/> array (0 if none). Factored out of <see cref="FindCacheablePrefix"/>
    /// so the issue-#212 multi-slot selector can score each resident slot with identical logic.
    /// </summary>
    private static int PageAlignedSharedPrefix(int[] a, int[]? prev, int newLen)
    {
        if (prev == null || newLen <= PagedKvCache.PageSize)
            return 0;

        // Compare up to all-but-last-page tokens (need at least one page to bother).
        int maxCompare = Math.Min(newLen - 1, prev.Length);
        int match = 0;
        while (match < maxCompare && a[match] == prev[match])
            match++;

        // Align down to page boundary (must be at least one full page).
        return (match / PagedKvCache.PageSize) * PagedKvCache.PageSize;
    }

    /// <summary>
    /// Issue #212 multi-slot selection: pick the resident slot to serve <paramref name="tokens"/>.
    /// Scores each slot's page-aligned shared prefix; reuses the slot with the largest match.
    /// On no match, picks a victim — the bounded scratch slot when the prompt fits its capacity
    /// (so a short interleaved request leaves slot 0's long prefix intact), otherwise the
    /// full-size owned slot. Returns the chosen slot index and the prefix length to reuse
    /// (0 for the victim). Only called when <see cref="_slots"/> is non-null.
    /// </summary>
    private (int SlotIdx, int PrefixLen) SelectSlot(int[] tokens, int maxNewTokens)
    {
        int[]?[] slotTokens = _slotTokens!;

        // Worst-case absolute positions this request will occupy: prompt + every decoded token
        // (decode appends KV at startPos+i for i in [0, maxNewTokens), so the highest written
        // offset is (footprint-1)*kvDim). A request may bind the BOUNDED scratch slot only if
        // its whole footprint fits the allocation — otherwise decode would append KV past the
        // scratch tensor (out-of-bounds VRAM write). The owned slot 0 is full-size (_maxSeqLen),
        // so it always fits and needs no such gate. Issue #212.
        long footprint = (long)tokens.Length + Math.Max(0, maxNewTokens);
        bool scratchFits = footprint <= _scratchCap;

        int bestSlot = -1, bestPrefix = 0;
        for (int s = 0; s < slotTokens.Length; s++)
        {
            // Skip a prefix match against the scratch slot when the request can't safely live
            // there — fall through to (re-prefilling on) the owned slot instead.
            if (s == ScratchSlotIdx && !scratchFits) continue;
            int p = PageAlignedSharedPrefix(tokens, slotTokens[s], tokens.Length);
            if (p > bestPrefix)
            {
                bestPrefix = p;
                bestSlot = s;
            }
        }
        if (bestSlot >= 0)
            return (bestSlot, bestPrefix);

        // No reusable prefix: pick a victim. Prefer the bounded scratch slot when the footprint
        // fits (so a short interleaved request leaves slot 0's long prefix intact); otherwise the
        // full-size owned slot absorbs it.
        int victim = scratchFits ? ScratchSlotIdx : OwnedSlotIdx;
        return (victim, 0);
    }

    // Issue #212 slot indices: slot 0 is the pass's owned (full-size) cache; slot 1 is the
    // bounded scratch cache. Named for clarity in SelectSlot's footprint gating.
    private const int OwnedSlotIdx = 0;
    private const int ScratchSlotIdx = 1;

    // Positions of several conversations, for a pass that can hold them (qwen4exp). Null when off. Guarded by the request lock.
    private ConversationBank? _bank;

    /// <summary>
    /// Memory for keeping several conversations (and the system prompts they share) ready to continue, in bytes; 0 turns it off
    /// and keeps only the last conversation. Only for a pass that implements <see cref="IConversationStateHost"/>. Set it before
    /// the first request.
    /// </summary>
    public long ConversationCacheBytes
    {
        get => _bank?.BudgetBytes ?? 0;
        set
        {
            _bank?.Dispose();
            _bank = value > 0 && _fwd is IConversationStateHost ? new ConversationBank(value) : null;
        }
    }

    /// <summary>Saved conversation positions currently held.</summary>
    public int ConversationCacheEntries => _bank?.Count ?? 0;

    /// <summary>
    /// <see cref="PrefillChunked"/> that also saves the starts this prompt is likely to share with other conversations: its system
    /// part (system prompt and tools), and whatever it has in common with a conversation already held.
    /// </summary>
    private ReadOnlySpan<float> PrefillSavingSharedStarts(int[] tokens, int from, int to, CancellationToken ct,
        Qwen4ExpForwardPass? streaming = null)
    {
        if (_bank is { } bank && _fwd is IConversationStateHost)
        {
            int message = ConversationBank.SystemPartEnd(tokens), common = bank.LongestCommonStart(tokens);
            foreach (int at in new[] { Math.Min(message, common), Math.Max(message, common) })
            {
                if (at < from + ConversationBank.MinSharedTokens || at >= to || bank.Holds(tokens.AsSpan(0, at))) continue;
                PrefillChunked(tokens, from, at, ct, streaming);
                if (SaveTextBankState() is { } state)
                    bank.Add(tokens[..at], state, shared: true);
                from = at;
            }
        }
        return PrefillChunked(tokens, from, to, ct, streaming);
    }

    // A restored trunk must also restore its taps whenever a DSpark head is attached.
    // Even a plain request can populate the bank for a later DSpark request.
    private bool CanRestoreTextBankState(ISavedConversation state) =>
        _dspark is null || _fwd is Qwen4ExpForwardPass qwen && qwen.CanReplayDSparkPrefix(state);

    private ISavedConversation? SaveTextBankState()
    {
        if (_bank is null || _fwd is not IConversationStateHost host) return null;
        if (_dspark is null)
            return host is Qwen4ExpForwardPass plain ? plain.SaveConversationWithinBudget(_bank.BudgetBytes) : host.SaveConversation();
        return _fwd is Qwen4ExpForwardPass qwen ? qwen.SaveConversationWithTaps(_bank.BudgetBytes) : null;
    }

    /// <summary>Keeps the state as it stands in the bank, under the first tokens of <paramref name="sequence"/> that it holds.</summary>
    private void BankConversation(IReadOnlyList<int> sequence, bool supersede)
    {
        if (_bank is null || SaveTextBankState() is not { } saved) return;
        if (saved.Length <= 0 || saved.Length > sequence.Count) { saved.Dispose(); return; }
        _bank.Add([.. sequence.Take(saved.Length)], saved, shared: false, supersede);
    }

    /// <inheritdoc/>
    public void Reset()
    {
        _bank?.Clear();
        _fwd.ResetCache();
        _prevTokens = null;
        _contTokens = null;
        if (_slotTokens is not null)
        {
            for (int i = 0; i < _slotTokens.Length; i++)
            {
                _slotTokens[i] = null;
            }
        }
    }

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
        string? canonicalHistoryPrefix = null)
        => GenerateCore(prompt, sp, ct, canonicalHistoryPrefix, imageBytes: null);

    /// <inheritdoc/>
    /// <remarks>Tokenizes on the caller's thread and runs nothing. A prompt of <see cref="IForwardPass.MaxSeqLen"/> tokens or
    /// fewer is accepted, the same rule <c>GenerateCore</c> applies before prefill (A28).</remarks>
    public void CheckPromptFitsContext(string prompt)
    {
        int tokens = _tokenizer.Encode(prompt).Count;
        if (tokens > _fwd.MaxSeqLen)
            throw new ContextLimitExceededException(0, tokens, _fwd.MaxSeqLen);
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<GenerateChunk> GenerateImageChunksAsync(
        string prompt,
        IReadOnlyList<byte[]> imageBytes,
        SamplingParams sp,
        CancellationToken ct = default)
    {
        if (!SupportsImageInput)
            throw new NotSupportedException(
                "This engine is not configured for image input. Load an mmproj (STINGRAY_MMPROJ / " +
                "OpenTailStingrayServerOptions.MmprojPath) for a Gemma 4 model on a CPU or full-CUDA backend.");
        ArgumentNullException.ThrowIfNull(imageBytes);
        return GenerateCore(prompt, sp, ct, canonicalHistoryPrefix: null, imageBytes);
    }

    /// <summary>
    /// qwen4exp video input (Phase 5.3): the prompt carries one <c>&lt;|video_pad|&gt;</c> per video, which prefill expands
    /// into the video's layout. Needs the Qwen projector (<see cref="EnableQwenImageInput"/>).
    /// </summary>
    public IAsyncEnumerable<GenerateChunk> GenerateVideoChunksAsync(
        string prompt,
        IReadOnlyList<QwenVideoInput> videos,
        SamplingParams sp,
        CancellationToken ct = default)
    {
        if (_qwenVideoProject is null && !UsesLfm3VideoInput && !UsesMuseVideoInput)
            throw new NotSupportedException("Video input needs the Qwen projector (EnableQwenImageInput).");
        ArgumentNullException.ThrowIfNull(videos);
        if (videos.Count == 0)
            throw new ArgumentException("At least one video is required.", nameof(videos));
        return GenerateCore(prompt, sp, ct, canonicalHistoryPrefix: null, imageBytes: null, videos);
    }

    private async IAsyncEnumerable<GenerateChunk> GenerateCore(
        string prompt,
        SamplingParams sp,
        [EnumeratorCancellation] CancellationToken ct,
        string? canonicalHistoryPrefix,
        IReadOnlyList<byte[]>? imageBytes,
        IReadOnlyList<QwenVideoInput>? videos = null,
        IReadOnlyList<float[]>? audio = null)
    {
        // The server writes the generic image marker; a Qwen projector needs its own marker sequence around the image pad.
        if (imageBytes is { Count: > 0 } && _genericVisionEmbedder is { } generic && generic.PlaceholderMarker != "<|image|>")
            prompt = prompt.Replace("<|image|>", generic.PlaceholderMarker, StringComparison.Ordinal);
        if (imageBytes is { Count: > 0 } && _qwenPictures is not null)
            prompt = prompt.Replace(QwenPicturePrompt.GenericMarker, QwenPicturePrompt.Markers, StringComparison.Ordinal);
        if (videos is { Count: > 0 } && UsesLfm3VideoInput)
            prompt = prompt.Replace(QwenVideoPadMarker, "<|vision_start|><|video|><|vision_end|>", StringComparison.Ordinal);
        else if (videos is { Count: > 0 } && UsesMuseVideoInput)
            prompt = prompt.Replace(QwenVideoPadMarker, MuseVideoFrames.VideoPlaceholder, StringComparison.Ordinal);

        // Link the caller's token with the engine-shutdown token so Dispose can stop this
        // generation's background worker (issue #132). Everything below uses `ct` — the
        // linked token — so cancellation from either source aborts decode and releases the
        // gate via the finally blocks. Reading _shutdownCts.Token can race a concurrent
        // Dispose that already disposed it (we passed the _disposed check above, then got
        // pre-empted); surface that as the engine's ObjectDisposedException, not the
        // CancellationTokenSource's, so callers see a consistent object name.
        CancellationTokenSource linkedCts;
        try
        {
            if (Volatile.Read(ref _disposed) != 0)
                throw new ObjectDisposedException(nameof(InferenceEngine));
            linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _shutdownCts.Token);
        }
        catch (ObjectDisposedException)
        {
            throw new ObjectDisposedException(nameof(InferenceEngine));
        }
        using var _linkedCts = linkedCts;
        ct = linkedCts.Token;

        Interlocked.Increment(ref _pendingCount);
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        Interlocked.Decrement(ref _pendingCount);
        Interlocked.Increment(ref _activeCount);
        try
        {
            var channel = Channel.CreateUnbounded<GenerateChunk>(
                new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });

            // Capture reasoning-token IDs into locals to avoid repeated field reads in the hot loop.
            // Two distinct concerns, deliberately separated:
            //  • thinkingEnabled — MODEL-STATIC: the model has reasoning boundary tokens, so the
            //    stream splitter must always consume them and route thinking to Thinking chunks
            //    (a model can emit <think> even when the template rendered reasoning off — e.g.
            //    Gemma 4's post-tool bare channel close, issue #304). Never per-request.
            //  • requestReasoningOff — PER-REQUEST: the template was rendered with
            //    enable_thinking=false (sp.ThinkingDisabled), so this request won't produce a
            //    reasoning phase and the greedy no-thinking fast paths (MTP, DSpark) may engage
            //    (CLI --no-thinking parity). Their decode blocks swallow any stray boundary
            //    token like the CLI's EmitToken does.
            int thinkId = _thinkTokenId;
            int endThinkId = _endThinkTokenId;
            bool thinkingEnabled = thinkId >= 0 && endThinkId >= 0;
            bool requestReasoningOff = sp.ThinkingDisabled || !thinkingEnabled;
            // MTP with a reasoning phase (qwen4exp only, 2026-12-19): the MTP emit callback routes thinking to Thinking chunks as
            // the plain loop does. A thinking budget needs a forced close token, which speculative decoding cannot insert, so a
            // request with MaxThinkingTokens stays on the plain loop.
            bool mtpReasoningOk = requestReasoningOff || (sp.MaxThinkingTokens <= 0 && _fwd is Qwen4ExpForwardPass);

            // Run the blocking generation on the engine's dedicated forward-pass thread (issue
            // #302), not an arbitrary thread-pool thread — CUDA contexts are thread-affine.
            // The engine thread does not inherit the caller's execution context, so Activity.Current is lost
            // there. Capture the caller's span context here (this runs on the consumer's context) and parent
            // the generation span explicitly. Default (no current activity) yields a root span.
            ActivityContext parentContext = Activity.Current?.Context ?? default;
            var genTask = RunOnEngineThread(() =>
            {
                // Per-request perf trace (issue: server feels slow on big agentic prompts).
                // Splits encode / prefill / decode so a huge-prompt request shows where the
                // wall time went. Emitted via ILogger at Debug, so enable
                // "OpenTail.Stingray.Engine": "Debug" in the host's Logging:LogLevel to see it.
                var swReq = Stopwatch.StartNew();
                // Capture the logger once: Logger has a public setter, so reading it twice
                // (IsEnabled check here, LogDebug in the finally) could race a concurrent set.
                var logger = Logger;
                bool logReq = logger?.IsEnabled(LogLevel.Debug) == true;
                int promptTokenCount = 0, reusedTokens = 0, decodeTokens = 0;
                long encodeMs = 0, prefillMs = 0, ttftMs = -1;
                // Telemetry: one record per request from the finally below (never per token).
                bool faulted = false;
                long startTicks = Stopwatch.GetTimestamp(), prefillStartTicks = 0, prefillEndTicks = 0, firstTokenTicks = 0;
                // Null (and free) unless an ActivityListener is attached. Parented by the context captured above.
                var telemetryActivity = EngineTelemetry.TryStartActivity(
                    "opentail.engine.generate", ActivityKind.Internal, parentContext);
                // One small allocation per request, referenced only from the final Stop chunk.
                GenerationStats Snapshot() => new(
                    promptTokenCount, reusedTokens, decodeTokens, encodeMs, prefillMs, ttftMs, swReq.ElapsedMilliseconds);
                // Issue #212: index of the multi-slot prefix slot bound for this request, or -1
                // when no non-owned slot is active (single-slot mode, or this request stayed on
                // the owned slot). -1 keeps the finally's DeactivateSlot a no-op.
                int activeSlotIdx = -1;
                // Index of the slot whose KV this request actually MUTATES, which is NOT always
                // the one it bound. The MTP path deliberately skips SelectSlot and runs on the
                // owned slot 0, leaving activeSlotIdx at -1; keying the shadow invalidate/write
                // pair off activeSlotIdx therefore skipped MTP entirely, while DSpark — which DOES
                // bind a slot — hard-coded slot 0 on the write side. Both directions produce the
                // same failure: a token shadow that describes a sequence the slot's KV no longer
                // holds, which the next request SelectSlot-matches and TruncateTo's into. Set once
                // the request knows which slot it runs on; -1 means "no slot shadow to maintain".
                int mutatedSlotIdx = -1;
                try
                {
                    // Issue #302: bind the backend's thread-affine context (CUDA) to this thread
                    // before the first CUDA call. No-op on CPU/Vulkan and free after the first
                    // call on the (stable) engine thread; kept inside the try so a bind failure
                    // surfaces through this request's channel instead of hanging the consumer.
                    _fwd.BindToCurrentThread();
                    var tokens = _tokenizer.Encode(prompt).ToArray();
                    // A Qwen picture is known by its content from here on: its tokens count, and a saved conversation can hold it.
                    int[]? withPictures = null;
                    PromptPicture[] pictures = [];
                    (float[] Soft, int NTok)[]? imageBlocks = null;
                    (float[] Soft, int NTok)[]? audioBlocks = null;
                    PreparedLfmVideo[]? lfmVideos = null;
                    PreparedMuseVideo[]? museVideos = null;
                    if (videos is { Count: > 0 } && UsesLfm3VideoInput)
                        lfmVideos = PrepareLfm3Videos(tokens, videos, ct);
                    else if (videos is { Count: > 0 } && UsesMuseVideoInput)
                        museVideos = PrepareMuseVideos(tokens, videos, ct);
                    if (audio is { Count: > 0 })
                    {
                        if (CountTokens(tokens, _audioPlaceholderId) != audio.Count)
                            throw new InvalidOperationException("Audio count does not match the rendered prompt.");
                        audioBlocks = ProjectPrefillAudio(audio, ct);
                    }
                    if (imageBytes is { Count: > 0 } && _qwenPictures is { } reader)
                    {
                        QwenPicturePrompt.CheckCount(tokens, _imgPlaceholderId, imageBytes.Count);
                        var encoded = new EncodedPicture[imageBytes.Count];
                        for (int i = 0; i < encoded.Length; i++)
                        {
                            ct.ThrowIfCancellationRequested();
                            encoded[i] = reader.Read(imageBytes[i]);
                        }
                        (withPictures, pictures) = QwenPicturePrompt.Expand(tokens, _imgPlaceholderId, encoded);
                    }
                    else if (imageBytes is { Count: > 0 })
                    {
                        int placeholders = CountTokens(tokens, _imgPlaceholderId);
                        if (placeholders != imageBytes.Count)
                            throw new InvalidOperationException(
                                $"Image count mismatch: the rendered prompt has {placeholders} <|image|> placeholder(s) " +
                                $"but {imageBytes.Count} image(s) were supplied.");
                        imageBlocks = ProjectPrefillImages(imageBytes, ct);
                    }
                    promptTokenCount = museVideos is not null
                        ? checked(tokens.Length + museVideos.Sum(v => v.TokenCount - 1))
                        : lfmVideos is not null
                        ? checked(tokens.Length + lfmVideos.Sum(v => v.TokenCount - 1))
                        : audioBlocks is not null
                        ? checked(tokens.Length + audioBlocks.Sum(b => b.NTok - 1) +
                            (imageBlocks?.Sum(b => b.NTok + 1) ?? 0))
                        : imageBlocks is null
                        ? (withPictures ?? tokens).Length
                        : ExpandedImageTokenCount(tokens.Length, imageBlocks);
                    if (_qwenVideoProject is not null && videos is { Count: > 0 } && lfmVideos is null && museVideos is null)
                    {
                        int patch = _qwenVideoStride;
                        foreach (var video in videos)
                        {
                            video.ValidateQwen(patch);
                            int grid = video.Side / patch;
                            int expanded = VideoPromptLayout.QwenTokenCount(
                                VideoPromptLayout.Parts(video.FramesChw.Count, video.Fps), checked(grid * grid),
                                text => _tokenizer.Encode(text).Count);
                            promptTokenCount = checked(promptTokenCount + expanded - 1);
                        }
                    }
                    encodeMs = swReq.ElapsedMilliseconds;
                    // A28/A29: a prompt longer than the window is refused before any prefill. Without this, prefill throws on
                    // the first position past MaxSeqLen, which reached the client as a 500. A prompt of exactly MaxSeqLen is
                    // admitted; the decode budget below is then zero, so it ends at the window with no output tokens.
                    if (promptTokenCount > _fwd.MaxSeqLen)
                        throw new ContextLimitExceededException(0, promptTokenCount, _fwd.MaxSeqLen);
                    // Surface the prompt-token count out-of-band so endpoints can report
                    // usage.prompt_tokens / input_tokens without re-tokenizing (issue #150).
                    // Emitted before any text/thinking chunk; consumers that only read text
                    // ignore the Usage kind.
                    channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Usage, "", promptTokenCount));
                    var rng = sp.Seed.HasValue ? new Random(sp.Seed.Value) : new Random();
                    // Explicit StopTokenIds REPLACE the EOG set; AdditionalStopTokenIds are unioned
                    // on top so a caller can add a stop (e.g. a tool-boundary token) without dropping
                    // EOG — issue #304.
                    System.Collections.Immutable.ImmutableArray<int> stopIds =
                        sp.ResolveStopSet(_tokenizer.EogTokenIds);

                    // Issue #102: canonical-history prefix resolution. The endpoint passes a
                    // chat-template render of just the message history (add_generation_prompt=false);
                    // tokenize it and verify it's a strict token-level prefix of the generating
                    // prompt. The validated boundary becomes (a) the position at which to capture
                    // the GDN snapshot mid-prefill, and (b) the tokens stored as _prevTokens so the
                    // next turn's generating prompt — which starts with that same canonical history
                    // and then appends scrubbed assistant content + the next user turn — matches.
                    // Empty / mismatched canonical → fall through to legacy behavior (snapshot at
                    // end-of-decode, _prevTokens stores generating + decoded).
                    int canonicalLen = 0;
                    if (!string.IsNullOrEmpty(canonicalHistoryPrefix))
                    {
                        var canonTokens = _tokenizer.Encode(canonicalHistoryPrefix).ToArray();
                        if (canonTokens.Length > 0
                            && canonTokens.Length < tokens.Length
                            && tokens.AsSpan(0, canonTokens.Length).SequenceEqual(canonTokens))
                        {
                            canonicalLen = canonTokens.Length;
                        }
                        else if (Environment.GetEnvironmentVariable("STINGRAY_TRACE_SNAPSHOT") == "1")
                        {
                            Console.Error.WriteLine(
                                $"[InferenceEngine] canonical-history prefix is not a strict token prefix of the generating prompt " +
                                $"(canon.Len={canonTokens.Length}, prompt.Len={tokens.Length}); " +
                                "falling back to end-of-decode snapshot.");
                        }
                    }

                    // Track the full generated sequence (prompt + decoded tokens) so the
                    // next turn's prefix match has the right baseline — issue #21. Sized
                    // up front: prompt + MaxNewTokens is a safe upper bound. List<int> is
                    // cheap (vs. native alloc) and just shadows the tokens we'd lose to
                    // the channel writer.
                    var fullSeq = new List<int>(promptTokenCount + Math.Max(1, sp.MaxNewTokens));
                    fullSeq.AddRange(withPictures ?? tokens);

                    // MTP self-speculative decoding (issue #25): when the forward pass
                    // ships an MTP head AND we're in greedy, non-reasoning mode AND
                    // sp.SpecType doesn't forbid it, drive decode through MtpDecoder
                    // instead of the per-token sampling loop below. The MTP path
                    // emits one extra MTP-drafted token per main forward.
                    //
                    // Decided BEFORE prefix-reuse (issue #33): MTP requires the MTP KV
                    // cache to cover every prompt position via PrefillMtp, which only
                    // works when Prefill starts from position 0. Prefix reuse is
                    // therefore skipped on MTP runs.
                    //
                    // sp.SpecType wires the llama.cpp-compatible --spec-type flag:
                    //   Auto  → enable when HasMtpHead && greedy && !thinking
                    //   None  → off (always)
                    //   Mtp   → on; surface a clear error if any prerequisite is missing
                    //
                    // STINGRAY_DISABLE_MTP=1 is a back-compat off-switch that wins over Auto
                    // and Mtp (so existing benchmarking scripts that set it keep working).
                    bool mtpEnvDisabled = !_settings.Speculation.MtpEnabled;
                    bool useMtp;
                    bool useDSpark = false;
                    switch (sp.SpecType)
                    {
                        case SpecType.None:
                            useMtp = false;
                            break;
                        case SpecType.DSpark:
                            if (_dspark is null)
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=DSpark but no DSpark draft head is attached. " +
                                    "Configure one at load time (STINGRAY_DSPARK_MODEL / DSparkModelPath) or " +
                                    "use SpecType.Auto/None.");
                            if (sp.Temperature > 0f)
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=DSpark requires greedy sampling (Temperature=0). " +
                                    "DSpark verification is greedy (argmax match).");
                            if (!requestReasoningOff)
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=DSpark is incompatible with reasoning mode. " +
                                    "Render the chat template with enable_thinking=false " +
                                    "(SamplingParams.ThinkingDisabled).");
                            useDSpark = true;
                            useMtp = false;
                            break;
                        case SpecType.Mtp:
                            if (mtpEnvDisabled)
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=Mtp conflicts with STINGRAY_DISABLE_MTP=1. " +
                                    "Unset the env var or use SpecType.None.");
                            if (!_fwd.HasMtpHead)
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=Mtp requires a model with an MTP head. " +
                                    $"{_fwd.GetType().Name} reports HasMtpHead=false (no nextn tensors in the GGUF).");
                            if (sp.HasHistoryPenalty)
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=Mtp requires sampling without history penalties. Greedy decoding is " +
                                    "argmax-matched; Temperature > 0 uses distribution-exact speculative sampling, which has no penalties.");
                            if (!(mtpReasoningOk || MtpThinkingBudgetOk(sp, tokens, thinkId, endThinkId)))
                                throw new InvalidOperationException(
                                    "SamplingParams.SpecType=Mtp is incompatible with reasoning mode here (a thinking budget, or a model " +
                                    "other than qwen4exp). Pass --no-thinking (or render the chat template with enable_thinking=false).");
                            useMtp = true;
                            break;
                        default: // Auto
                            // An attached DSpark head is an explicit operator choice, so it
                            // outranks the model's innate MTP head when both are eligible.
                            useDSpark = _dspark is not null
                                && sp.Temperature <= 0f
                                && !sp.HasHistoryPenalty
                                && requestReasoningOff;
                            // Greedy everywhere; sampled requests (distribution-exact speculative sampling in MtpDecoder) only on
                            // qwen4exp, where it measured faster than plain sampling (2026-12-19, levers plan B5). Other passes
                            // are unmeasured with sampling (GPU passes would also lose the argmax-only verify download).
                            useMtp = !useDSpark
                                && _fwd.MtpAutoEligible
                                && !mtpEnvDisabled
                                && (sp.Temperature <= 0f || _fwd is Qwen4ExpForwardPass)
                                && !sp.HasHistoryPenalty
                                && (mtpReasoningOk || MtpThinkingBudgetOk(sp, tokens, thinkId, endThinkId));
                            break;
                    }
                    // Media speculation requires logical-position history or taps.
                    bool audioReplayable = audioBlocks is not null && imageBlocks is null;
                    bool mediaMtp = useMtp && _fwd is Qwen4ExpForwardPass
                        && Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP_MEDIA") == "1"
                        && (audioReplayable || withPictures is not null || (videos is { Count: > 0 } && _qwenVideoProject is not null));
                    bool mediaDSpark = useDSpark && _fwd is Qwen4ExpForwardPass
                        && Environment.GetEnvironmentVariable("STINGRAY_Q4E_DSPARK_MEDIA") == "1"
                        && (audioReplayable || withPictures is not null || (videos is { Count: > 0 } && _qwenVideoProject is not null));
                    List<int>? videoReplay = (mediaMtp || mediaDSpark) && videos is { Count: > 0 } ? [] : null;
                    List<int>? audioReplay = (mediaMtp || mediaDSpark) && audioReplayable ? [] : null;
                    if (imageBytes is { Count: > 0 } || videos is { Count: > 0 } || audioBlocks is not null)
                    {
                        useMtp = mediaMtp;
                        useDSpark = mediaDSpark;
                    }

                    // Grammar-constrained decoding (#374) masks logits per token, which the
                    // batched-verify paths don't model — fall back to per-token decode so the
                    // constraint sees and gates every sampled token.
                    var constraint = sp.Constraint;
                    if (constraint is not null) { useMtp = false; useDSpark = false; constraint.Reset(); }

                    // AllowedChoices on the sequential path (previously honoured only by
                    // ContinuousBatchingEngine, silently ignored here): same token trie,
                    // masked per step below; speculative paths don't model it.
                    var choiceState = sp.AllowedChoices is { Count: > 0 } allowedChoices
                        ? TokenChoiceTrie.Build(allowedChoices, _tokenizer).CreateState()
                        : null;
                    if (choiceState is not null) { useMtp = false; useDSpark = false; }

                    // --spec-draft-n-max parity with llama.cpp (issue #30): the MTP
                    // draft-chain length per step. Unset (0) resolves via
                    // STINGRAY_MTP_DRAFT_N → built-in default; MtpDecoder clamps per
                    // step against the pass's snapshot-ring capacity
                    // (MaxBatchVerifyTokens), so over-asking degrades gracefully.
                    int mtpDraftN = MtpDecoder.ResolveDraftN(sp.SpecDraftNMax, _settings.Speculation, _fwd);

                    // Prefix cache decision: two branches.
                    //   (a) Rewindable attention pass — existing FindCacheablePrefix path,
                    //       page-aligned KV reuse.
                    //   (b) Non-rewindable GDN hybrid with a snapshot — issue #21: try
                    //       exact-match against the most-recent snapshot length so the
                    //       held GDN recurrent state can be restored. Works for MTP
                    //       runs too (issue #106) — PrefillMtp accepts startPos > 0 and
                    //       TruncateTo soft-truncates the MTP KV alongside the trunk.
                    // If neither branch hits, fall back to a full ResetCache + Prefill.
                    // startPos = the sequence length after prefill. For text it equals
                    // tokens.Length; for an image request each <|image|> placeholder expands to
                    // open + soft tokens + close, so startPos > tokens.Length and the decode
                    // below must advance positions from there.
                    Qwen4ExpForwardPass? streaming = null;
                    int startPos;
                    int prefixLen = 0;      // cached-prefix length; 0 for the image path (no reuse)
                    int[] suffixTokens;     // suffix after any cached prefix; reused by the MTP path
                    bool useCanonicalSnapshot = false;
                    long prefillStartMs = swReq.ElapsedMilliseconds;
                    prefillStartTicks = Stopwatch.GetTimestamp();
                    ReadOnlySpan<float> logits;

                    if (imageBytes is { Count: > 0 } || videos is { Count: > 0 } || audioBlocks is not null)
                    {
                        // Image input (#253): no prefix reuse but for a Qwen picture (PrefillWithPictures) — project each image and splice its
                        // soft tokens in place of its placeholder during a fresh prefill.
                        // Invalidate _prevTokens BEFORE prefilling: the image cache holds soft-token
                        // KV at expanded positions that don't correspond to plain token positions, so
                        // a later text request must NOT match this sequence in FindCacheablePrefix and
                        // TruncateTo into it. Nulling it up front also covers a mid-prefill throw,
                        // which leaves the cache partially written (the end-of-decode snapshot below
                        // is already skipped for image requests).
                        _prevTokens = null;
                        // Issue #212: the image path runs on the owned cache (slot 0, no slot
                        // bind) and ResetCache wipes its KV — invalidate slot 0's token shadow so
                        // a later text request can't SelectSlot-match the now-overwritten prefix.
                        // (The bounded scratch slot 1 is untouched and stays valid.)
                        if (_slotTokens is not null) _slotTokens[0] = null;
                        _fwd.ResetCache();
                        suffixTokens = tokens;
                        if (withPictures is not null)
                        {
                            logits = PrefillWithPictures(withPictures, pictures, ct, out startPos, out reusedTokens, recordMtp: mediaMtp, recordDSpark: mediaDSpark);
                            Interlocked.Add(ref _prefillTokensReused, reusedTokens);
                        }
                        else if (museVideos is not null)
                            logits = SpliceMuseVideos(tokens, museVideos, ct, out startPos);
                        else if (lfmVideos is not null)
                            logits = SpliceLfm3Videos(tokens, lfmVideos, ct, out startPos);
                        else if (audioBlocks is not null && imageBlocks is null && _fwd is Qwen4ExpForwardPass
                            && _bank is not null && audioBlocks.All(a => a.NTok >= 8))
                        {
                            logits = PrefillCachedQwenAudio(tokens, audioBlocks, ct, out startPos, out reusedTokens, audioReplay, mediaMtp, mediaDSpark);
                            Interlocked.Add(ref _prefillTokensReused, reusedTokens);
                        }
                        else if (audioBlocks is not null)
                            logits = SplicePrefillAudio(tokens, audioBlocks, imageBlocks, ct, out startPos, audioReplay);
                        else logits = videos is { Count: > 0 }
                            ? SpliceQwenVideos(tokens, videos, ct, out startPos, out reusedTokens, videoReplay, recordMtp: mediaMtp, recordDSpark: mediaDSpark)
                            : SplicePrefillImages(tokens, imageBlocks!, ct, out startPos);
                        if (videos is { Count: > 0 } && _qwenVideoProject is not null && lfmVideos is null && museVideos is null)
                            Interlocked.Add(ref _prefillTokensReused, reusedTokens);
                        if (mediaMtp || mediaDSpark)
                        {
                            // The trunk uses M-RoPE positions after media. Verification uses logical
                            // token positions and this offset restores the trunk's rotary positions.
                            int logicalLength = videoReplay?.Count ?? audioReplay?.Count ?? withPictures!.Length;
                            ((Qwen4ExpForwardPass)_fwd).DefaultSequence.RopeDelta = startPos - logicalLength;
                            startPos = logicalLength;
                        }
                    }
                    else
                    {
                        // Issue #212: multi-slot prefix cache. On the dense rewindable path, pick
                        // the resident slot (owned slot 0 or bounded scratch slot 1) with the best
                        // page-aligned prefix, bind it as the active KV region, and point the
                        // engine's working _prevTokens at that slot's cached tokens so the existing
                        // FindCacheablePrefix/TruncateTo block below operates on it unchanged. The
                        // bind is released in this request's finally (DeactivateSlot).
                        if (_slots is not null && _fwd.SupportsPartialRewind)
                        {
                            if (useMtp)
                            {
                                // MTP stays single-slot (slot 0 / owned cache) — no slot bind. But
                                // _prevTokens may still mirror a prior scratch request, so realign
                                // it to slot 0's shadow so prefix reuse matches the owned KV.
                                _prevTokens = _slotTokens![0];
                            }
                            else
                            {
                                (activeSlotIdx, _) = SelectSlot(tokens, sp.MaxNewTokens);
                                _multiSlot!.ActivateSlot(_slots[activeSlotIdx]);
                                _prevTokens = _slotTokens![activeSlotIdx];
                            }
                        }

                        if (_fwd.SupportsPartialRewind)
                        {
                            int candidate = FindCacheablePrefix(tokens);
                            // TurboQuant compresses KV in place once it leaves the FP32 recent
                            // window, so a rewind below MinRewindLength is unrepresentable and
                            // TruncateTo throws. A shared prefix shorter than the compressed
                            // region therefore means no reuse at all: fall through to the
                            // ResetCache + full-prefill path below. (Plain caches report 0 and
                            // are unaffected.) Without this, a long conversation whose prompt
                            // diverges early — a system prompt carrying injected memory or a
                            // timestamp — crashed the request once the compressed region grew
                            // past the divergence point.
                            if (candidate > 0 && candidate >= _fwd.MinRewindLength)
                            {
                                _fwd.TruncateTo(candidate);
                                prefixLen = candidate;
                            }
                        }
                        else if (_fwd.SupportsSnapshot && (_fwd.SnapshotLength > 0 && _prevTokens != null || _contTokens != null))
                        {
                            int snapLen = _prevTokens != null ? _fwd.SnapshotLength : -1;
                            // The pair (snapshot @ snapLen, _prevTokens) is maintained as an
                            // invariant: on the canonical path both are written together immediately
                            // after CaptureSnapshot, on the legacy path both are written together at
                            // end-of-decode. snapLen must be a strict prefix of the new prompt (need
                            // at least one suffix token to drive the decoder) AND a token-level
                            // prefix of _prevTokens — the latter is the actual reuse precondition.
                            if (snapLen > 0 && snapLen <= tokens.Length - 1 && snapLen <= _prevTokens!.Length
                                && tokens.AsSpan(0, snapLen).SequenceEqual(_prevTokens.AsSpan(0, snapLen)))
                            {
                                prefixLen = snapLen;
                            }
                            // The continuation snapshot (end of the previous reply) wins when this
                            // prompt repeats that whole reply: an agent loop sending back the tool
                            // call it was given. Its tokens extend the canonical history the main
                            // snapshot holds, so the (snapshot, _prevTokens) pairing below still
                            // holds for the main one.
                            int contLen = _fwd.ContinuationSnapshotLength;
                            if (_contTokens is { } cont && contLen == cont.Length && contLen > prefixLen
                                && contLen <= tokens.Length - 1
                                && tokens.AsSpan(0, contLen).SequenceEqual(cont))
                            {
                                prefixLen = contLen;
                            }
                            if (prefixLen > 0) _fwd.TruncateTo(prefixLen);
                        }
                        // Another conversation, or the system prompt it shares with one, may be held further along than the
                        // pass's own snapshots. Restoring it drops those snapshots, so nothing is left to pair them with.
                        if (_bank?.TakeLongest(tokens, CanRestoreTextBankState) is { } saved && saved.Length > prefixLen)
                        {
                            if (_dspark is not null && _fwd is Qwen4ExpForwardPass qwenWithTaps)
                                qwenWithTaps.RestoreConversationWithTaps(saved);
                            else
                                ((IConversationStateHost)_fwd).RestoreConversation(saved);
                            _contTokens = null;
                            prefixLen = saved.Length;
                        }
                        if (prefixLen == 0)
                        {
                            _fwd.ResetCache();
                        }
                        else
                        {
                            // Issue #22 observability: account reused tokens regardless of
                            // mechanism (attention partial-rewind or GDN snapshot).
                            reusedTokens = prefixLen;
                            Interlocked.Add(ref _prefillTokensReused, prefixLen);
                        }

                        // Issue #212: from here the request mutates KV — ResetCache wiped it, or
                        // the upcoming prefill overwrites positions >= prefixLen. A mid-prefill /
                        // mid-decode throw or cancel skips the end-of-decode write, so a token
                        // shadow left describing the PRIOR sequence would let the next request
                        // TruncateTo into KV (and, under DSpark, replay tap rows) that this
                        // request already overwrote — a silent prefix-reuse corruption.
                        //
                        // Only positions >= prefixLen are ever touched, though, so downgrade the
                        // shadows to the retained prefix instead of clearing them: what
                        // TruncateTo(prefixLen) kept is exactly tokens[..prefixLen], and it stays
                        // valid for the rest of this request no matter how it ends. An aborted
                        // request therefore leaves the next one the prefix it started from rather
                        // than nothing — the unconditional null forced a full re-prefill on every
                        // retry after a client disconnect. prefixLen == 0 means ResetCache wiped
                        // everything, so there is nothing to retain. A complete decode re-pairs
                        // the shadows with the full transcript.
                        //
                        // Invalidate the shadow of the slot this request MUTATES, not the one it
                        // bound. On the MTP path no bind happens (activeSlotIdx == -1) yet slot 0's
                        // KV is reset/overwritten all the same, so the old `activeSlotIdx >= 0`
                        // gate left _slotTokens[0] describing the PRIOR sequence. _prevTokens was
                        // downgraded correctly, but the next MTP request reads the stale
                        // _slotTokens[0] straight back into _prevTokens (the realign above),
                        // resurrecting a prefix whose KV this request destroyed. Reaching here with
                        // a slot table but no bind means MTP, which always runs on the owned slot —
                        // hence OwnedSlotIdx as the fallback.
                        mutatedSlotIdx = activeSlotIdx >= 0 ? activeSlotIdx : OwnedSlotIdx;
                        int[]? retainedPrefix = prefixLen > 0 ? tokens[..prefixLen] : null;
                        if (_slotTokens is not null) _slotTokens[mutatedSlotIdx] = retainedPrefix;
                        _prevTokens = retainedPrefix;

                        // Prefill: process all prompt tokens (or just the suffix after the cached prefix).
                        //
                        // Issue #102 split: when a canonical-history boundary lies strictly between
                        // prefixLen and the end of the prompt, run the prefill in two stages with a
                        // CaptureSnapshot in between. That snapshot sits at the canonical boundary so
                        // the next turn — whose generating prompt starts with the same canonical
                        // history plus a scrubbed assistant response and a fresh user turn — can
                        // restore it. Issue #106: also applies on MTP runs; the sticky hidden
                        // history buffer + MTP KV soft-truncate make PrefillMtp(startPos=snapLen)
                        // viable. Skipped for backends that don't expose a snapshot (the snapshot
                        // call is a no-op, but skipping the split keeps the prefill in one shot
                        // for cache efficiency).
                        useCanonicalSnapshot =
                            canonicalLen > prefixLen
                            && canonicalLen < tokens.Length
                            && _fwd.SupportsSnapshot;

                        suffixTokens = prefixLen > 0 ? tokens[prefixLen..] : tokens;
                        if (useMtp && _fwd is Qwen4ExpForwardPass qwen &&
                            !MtpDecoder.HeadCanFollow(qwen, tokens.Length) && qwen.CanStreamHead(prefixLen) &&
                            MtpDecoder.CanAmortizeReplay(sp, tokens.Length - qwen.MtpCacheLength))
                        {
                            // Saved short prefixes can predate the head replay. Catch up
                            // before discarding any of the trunk's earlier hidden rows.
                            PrefillMtpChunked(tokens, qwen.MtpCacheLength, prefixLen, ct);
                            streaming = qwen;
                        }

                        if (useCanonicalSnapshot)
                        {
                            PrefillSavingSharedStarts(tokens, prefixLen, canonicalLen, ct, streaming);
                            _fwd.CaptureSnapshot();
                            BankConversation(tokens, supersede: true);
                            // Pair _prevTokens with the snapshot atomically: stage-2 failure or
                            // mid-decode cancellation now leaves snapshot + _prevTokens consistent
                            // with each other (both describe this turn's canonical state). Without
                            // the immediate write, a stage-2 throw would leave the snapshot pointing
                            // at this turn's canonical while _prevTokens still described the prior
                            // turn — the next request could pass the snapshot-match check and
                            // TruncateTo to state that doesn't correspond to its prefix.
                            _prevTokens = tokens[..canonicalLen];
                            logits = PrefillChunked(tokens, canonicalLen, tokens.Length, ct, streaming);
                        }
                        else
                        {
                            if (suffixTokens.Length > 0)
                                logits = PrefillSavingSharedStarts(tokens, prefixLen, tokens.Length, ct, streaming);
                            else
                                logits = _fwd.Forward(tokens[^1], tokens.Length - 1);

                            // Prefill completed, so KV [0, tokens.Length) is now valid and decode
                            // only ever appends at positions >= tokens.Length. Widen the shadows
                            // from the retained prefix to the WHOLE prompt: a request aborted
                            // mid-decode — the overwhelmingly common abort point, since the client
                            // either got enough tokens or disconnected — then hands the next
                            // request the full prompt instead of just the prefix it happened to
                            // inherit. For a long agentic conversation that is the difference
                            // between re-prefilling one turn's suffix and re-prefilling nothing.
                            // A prefill that throws or cancels part-way never reaches this line, so
                            // the conservative retainedPrefix above still covers that case.
                            //
                            // Deliberately NOT applied on the useCanonicalSnapshot branch: that
                            // path pins _prevTokens at the canonical boundary to stay paired with
                            // the snapshot captured there (issue #102), and widening past the
                            // boundary would change what a COMPLETED decode leaves behind on
                            // snapshot backends — a different blast radius than this abort-path fix.
                            _prevTokens = tokens;
                            if (_slotTokens is not null && mutatedSlotIdx >= 0)
                                _slotTokens[mutatedSlotIdx] = tokens;
                        }
                        startPos = tokens.Length;
                    }
                    prefillMs = swReq.ElapsedMilliseconds - prefillStartMs;
                    prefillEndTicks = Stopwatch.GetTimestamp();

                    if (useDSpark)
                    {
                        // DSpark block-speculative decode (PR #413 Phase 6). Initialize
                        // copies the prefill logits and replays the tap buffer's rows
                        // [0, promptLen) into the draft's context — cached-prefix
                        // positions were captured by the earlier request that owns the
                        // matching KV (tap validity tracks KV validity: both describe
                        // the last processed sequence, and prefix reuse already
                        // guarantees the tokens match).
                        var dsDec = new DSparkDecoder(_fwd, _dspark!);
                        dsDec.Initialize(startPos, logits);

                        var textDecDs = new Utf8StreamDecoder();
                        dsDec.Decode(sp.MaxNewTokens, stopIds.AsSpan(), tok =>
                        {
                            if (ttftMs < 0) { ttftMs = swReq.ElapsedMilliseconds; firstTokenTicks = Stopwatch.GetTimestamp(); }
                            decodeTokens++;
                            fullSeq.Add(tok);
                            // Reasoning boundary tokens are consumed, never emitted (the
                            // ITokenizer contract; CLI EmitToken parity) — a no-thinking
                            // request can still see a stray marker (e.g. an orphan close).
                            if (thinkingEnabled && (tok == thinkId || tok == endThinkId)) return;
                            var bytes = _tokenizer.DecodeBytes(tok);
                            var chunk = textDecDs.Append(bytes);
                            if (chunk.Length > 0)
                                channel.Writer.TryWrite(
                                    new GenerateChunk(GenerateChunkKind.Text, chunk));
                        },
                            minConfidence: DSparkDecoder.ResolveMinConfidence(-1f, _settings.Speculation),
                            verifyLenCap: DSparkDecoder.ResolveVerifyLen(0, _settings.Speculation),
                            ct: ct);

                        var textFlushDs = textDecDs.Flush();
                        if (textFlushDs.Length > 0)
                            channel.Writer.TryWrite(
                                new GenerateChunk(GenerateChunkKind.Text, textFlushDs));

                        if (Environment.GetEnvironmentVariable("STINGRAY_TRACE_DSPARK") == "1"
                            && dsDec.VerificationSteps > 0)
                        {
                            Console.Error.WriteLine(
                                $"[InferenceEngine] DSpark: {dsDec.TotalDraftsAccepted}/{dsDec.TotalDraftsEmitted} " +
                                $"drafts accepted ({dsDec.AcceptanceRate:P1}); " +
                                $"proposed={dsDec.TotalDraftsProposed} verify-steps={dsDec.VerificationSteps}; " +
                                $"phase ms draft={dsDec.DraftMs:F0} verify={dsDec.VerifyMs:F0} commit={dsDec.CommitMs:F0}");
                        }

                        // End-of-decode snapshot — see the non-MTP twin below for the
                        // !useCanonicalSnapshot rationale. DSpark requires a rewindable
                        // pass, so CaptureSnapshot is a no-op and only the _prevTokens
                        // pairing matters (prefix reuse for the next turn).
                        if (!mediaDSpark && !useCanonicalSnapshot && !ct.IsCancellationRequested)
                        {
                            _fwd.CaptureSnapshot();
                            var snapDs = fullSeq.ToArray();
                            _prevTokens = snapDs;
                            // DSpark is NOT exempt from the slot bind the way MTP is — it goes
                            // through SelectSlot like any other rewindable request, so a short
                            // DSpark request can run entirely in the bounded scratch slot. The old
                            // hard-coded [0] then claimed slot 0 held this transcript when slot 0
                            // was never touched, and left slot 1 understating what it really held.
                            // The next request's SelectSlot scored that bogus slot-0 shadow and
                            // TruncateTo'd into a different sequence's KV.
                            if (_slotTokens is not null && mutatedSlotIdx >= 0)
                                _slotTokens[mutatedSlotIdx] = snapDs;
                        }
                        if (!mediaDSpark && !ct.IsCancellationRequested)
                            BankConversation(fullSeq, supersede: false);
                        // DSparkDecoder.Decode never emits the stop token itself, so
                        // decodeTokens reaching MaxNewTokens means budget exhaustion.
                        channel.Writer.TryWrite(new GenerateChunk(
                            GenerateChunkKind.Stop, "", TruncatedByMaxTokens: decodeTokens >= sp.MaxNewTokens, Stats: Snapshot()));
                        channel.Writer.TryComplete();
                        return;
                    }

                    if (useMtp)
                    {
                        // Initialize captures the main logits + LastHidden BEFORE
                        // PrefillMtp's MtpForward calls overwrite the shared _logits
                        // scratch buffer (issue #33). PrefillMtp does not touch
                        // _lastHidden, so the captured hidden remains h_{N-1}.
                        // Bounded by the context as the plain loop below is: the decoder caps a draft block at MaxSeqLen, then
                        // carries on one token at a time until this budget is spent.
                        int mtpBudget = (int)Math.Min(sp.MaxNewTokens, Math.Max(0L, _fwd.MaxSeqLen - startPos));
                        var mtpDec = new MtpDecoder(_fwd, _settings.Speculation);
                        int[] mtpTokens = videoReplay?.ToArray() ?? audioReplay?.ToArray() ?? (mediaMtp ? (int[])withPictures!.Clone() : tokens);
                        if (mediaMtp && withPictures is not null)
                            foreach (var picture in pictures)
                                Array.Fill(mtpTokens, _imgPlaceholderId, picture.Start, picture.Picture.Count);
                        mtpDec.Initialize(mtpTokens.Length, logits);
                        if (!mediaMtp && MtpDecoder.CopyDraftsByDefault(_fwd))
                        {
                            var docs = sp.CopyDraftDocuments is null ? null : EncodeCopyDocuments(sp.CopyDraftDocuments);
                            mtpDec.EnableCopyDrafts(mtpTokens, docs);
                        }

                        // Issue #33: populate the MTP KV cache for the prompt so the
                        // first decode-step MTP attention sees the full prompt context.
                        // ~1.6%/token overhead — only paid on MTP-enabled runs.
                        // A state saved during a prefill holds less of the head's cache than of the trunk's (the head replays
                        // the prompt after the trunk has read all of it), so the replay starts where the head's cache ends.
                        if (!MtpDecoder.HeadCanFollow(_fwd, mtpTokens.Length)) mtpDec.DecodeWithoutHead();
                        else if (streaming is null)
                        {
                            int replayStart = mediaMtp ? 0 : _fwd is IMtpCachePosition head ? Math.Min(prefixLen, head.MtpCacheLength) : prefixLen;
                            if (replayStart < mtpTokens.Length)
                                PrefillMtpChunked(mtpTokens, replayStart, mtpTokens.Length, ct);
                        }

                        var textDecMtp = new Utf8StreamDecoder();
                        var thinkDecMtp = new Utf8StreamDecoder();
                        // A reasoning request routes its thinking as the plain loop does: seeded from the prompt (a template that
                        // primes <think> starts inside it), boundary tokens consumed and never emitted, state flipped only on a
                        // valid transition. A no-thinking request keeps everything as text and swallows stray markers.
                        bool mtpRouteThinking = thinkingEnabled && !requestReasoningOff;
                        bool mtpInThinking = false;
                        if (mtpRouteThinking)
                            foreach (int pt in tokens)
                            {
                                if (pt == thinkId) mtpInThinking = true;
                                else if (pt == endThinkId) mtpInThinking = false;
                            }

                        void MtpEmit(int tok)
                        {
                            if (ttftMs < 0) { ttftMs = swReq.ElapsedMilliseconds; firstTokenTicks = Stopwatch.GetTimestamp(); }
                            decodeTokens++;
                            fullSeq.Add(tok);
                            // Reasoning boundary tokens are consumed, never emitted (the
                            // ITokenizer contract; CLI EmitToken parity) — a no-thinking
                            // request can still see a stray marker (e.g. an orphan close).
                            if (thinkingEnabled && (tok == thinkId || tok == endThinkId))
                            {
                                if (!mtpRouteThinking) return;
                                if (tok == thinkId && !mtpInThinking)
                                {
                                    var tail = textDecMtp.Flush();
                                    if (tail.Length > 0) channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, tail));
                                    mtpInThinking = true;
                                }
                                else if (tok == endThinkId && mtpInThinking)
                                {
                                    var tail = thinkDecMtp.Flush();
                                    if (tail.Length > 0) channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, tail));
                                    mtpInThinking = false;
                                }
                                return;
                            }
                            var bytes = _tokenizer.DecodeBytes(tok);
                            if (mtpRouteThinking && mtpInThinking)
                            {
                                var thinkChunk = thinkDecMtp.Append(bytes);
                                if (thinkChunk.Length > 0)
                                    channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, thinkChunk));
                                return;
                            }
                            var chunk = textDecMtp.Append(bytes);
                            if (chunk.Length > 0)
                                channel.Writer.TryWrite(
                                    new GenerateChunk(GenerateChunkKind.Text, chunk));
                        }

                        SamplingParams? mtpSampling = sp.Temperature > 0f ? sp : null;
                        if (sp.MaxThinkingTokens > 0 && mtpRouteThinking && mtpInThinking)
                        {
                            // Thinking budget (the prompt opened the thinking block): phase 1 decodes at most the budget with the
                            // close marker as a stop, so it ends exactly where the plain loop would force the close, or earlier
                            // when the model closes it itself. The close is then fed by hand (trunk forward plus the MTP head's
                            // cache entry) and phase 2 decodes the answer.
                            mtpDec.Decode(Math.Min(sp.MaxThinkingTokens, mtpBudget), stopIds.Add(endThinkId).AsSpan(), MtpEmit,
                                pMin: sp.SpecDraftPMin, draftN: mtpDraftN, ct: ct, sampling: mtpSampling, rng: rng);
                            bool realStop = mtpDec.StopToken >= 0 && stopIds.Contains(mtpDec.StopToken);
                            if (!realStop && decodeTokens < mtpBudget && !ct.IsCancellationRequested)
                            {
                                // A phase that ended on a plain step has emitted its last token without running it through the
                                // model (the decoder returns as soon as the budget is spent). Run it first, or the close would
                                // take its position and the model would never see that token.
                                if (mtpDec.NextPosition < fullSeq.Count) Feed(fullSeq[^1]);
                                MtpEmit(endThinkId);
                                mtpDec.NoteToken(endThinkId);
                                Feed(endThinkId);

                                void Feed(int token)
                                {
                                    int pos = mtpDec.NextPosition;
                                    bool headCanFollow = MtpDecoder.HeadCanFollow(_fwd, pos + 1);
                                    float[] hPrev = _fwd.HiddenAt(pos - 1).ToArray();
                                    float[] after = _fwd.Forward(token, pos).ToArray();
                                    if (headCanFollow) _fwd.MtpAdvanceCache(token, pos, hPrev);
                                    mtpDec.Initialize(pos + 1, after);
                                    if (!headCanFollow) mtpDec.DecodeWithoutHead();
                                }
                                mtpDec.Decode(mtpBudget - decodeTokens, stopIds.AsSpan(), MtpEmit,
                                    pMin: sp.SpecDraftPMin, draftN: mtpDraftN, ct: ct, sampling: mtpSampling, rng: rng);
                            }
                        }
                        else
                        {
                            mtpDec.Decode(mtpBudget, stopIds.AsSpan(), MtpEmit, pMin: sp.SpecDraftPMin, draftN: mtpDraftN, ct: ct,
                                sampling: mtpSampling, rng: rng);
                        }

                        var textFlushMtp = textDecMtp.Flush();
                        if (textFlushMtp.Length > 0)
                            channel.Writer.TryWrite(
                                new GenerateChunk(GenerateChunkKind.Text, textFlushMtp));
                        var thinkFlushMtp = thinkDecMtp.Flush();
                        if (thinkFlushMtp.Length > 0)
                            channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, thinkFlushMtp));

                        if (Environment.GetEnvironmentVariable("STINGRAY_TRACE_MTP") == "1"
                            && mtpDec.TotalDraftsEmitted > 0)
                        {
                            Console.Error.WriteLine(
                                $"[InferenceEngine] MTP: {mtpDec.TotalDraftsAccepted}/{mtpDec.TotalDraftsEmitted} " +
                                $"drafts accepted ({mtpDec.AcceptanceRate:P1}); " +
                                $"copied {mtpDec.CopyAccepted}/{mtpDec.CopyDrafted}; " +
                                $"phase ms draft={mtpDec.DraftMs:F0} verify={mtpDec.VerifyMs:F0} commit={mtpDec.CommitMs:F0}");
                        }

                        // End-of-decode snapshot — see the non-MTP twin below for the
                        // !useCanonicalSnapshot rationale.
                        if (!mediaMtp && !useCanonicalSnapshot && !ct.IsCancellationRequested)
                        {
                            _fwd.CaptureSnapshot();
                            var snapMtp = fullSeq.ToArray();
                            _prevTokens = snapMtp;
                            // Issue #212: MTP ran single-slot on the owned slot — record the
                            // transcript against it so the next turn's SelectSlot can rematch.
                            // mutatedSlotIdx resolves to OwnedSlotIdx here (no bind); using it
                            // rather than a literal keeps this paired with the invalidate above.
                            if (_slotTokens is not null && mutatedSlotIdx >= 0)
                                _slotTokens[mutatedSlotIdx] = snapMtp;
                        }
                        else if (useCanonicalSnapshot && !ct.IsCancellationRequested && _fwd.SupportsSnapshot)
                        {
                            // As in the plain loop below: also keep the end of this reply.
                            _fwd.CaptureContinuationSnapshot();
                            int contLen = _fwd.ContinuationSnapshotLength;
                            _contTokens = contLen > 0 && contLen <= fullSeq.Count ? fullSeq.GetRange(0, contLen).ToArray() : null;
                        }
                        if (!mediaMtp && !ct.IsCancellationRequested) BankConversation(fullSeq, supersede: false);
                        // MtpDecoder.Decode never invokes emitToken for the stop token itself
                        // (documented contract), so decodeTokens reaching MaxNewTokens here means
                        // the budget was exhausted before a stop token was seen.
                        channel.Writer.TryWrite(new GenerateChunk(
                            GenerateChunkKind.Stop, "", TruncatedByMaxTokens: decodeTokens >= mtpBudget, Stats: Snapshot()));
                        channel.Writer.TryComplete();
                        return;
                    }

                    // Decode loop. Separate stateful UTF-8 decoders for the answer stream and
                    // the thinking stream so multi-byte characters in either stream reassemble
                    // independently — the two streams never share decoder state.
                    var textDec = new Utf8StreamDecoder();
                    var thinkDec = new Utf8StreamDecoder();

                    // Seed inThinking from the prompt itself (issue #92). Qwen3.6 and other
                    // reasoning models append a bare `<think>` token to the generation prompt
                    // via their chat template, so the model is already inside a reasoning
                    // block before the first sampled token. Without this scan the engine
                    // would route the model's "Here's a thinking process:" preamble into
                    // the content stream instead of the reasoning stream.
                    var addressed = AddressedReply.For(_tokenizer, tokens);
                    bool inThinking = addressed?.InThought ?? false;
                    if (thinkingEnabled && addressed is null)
                    {
                        foreach (int tok in tokens)
                        {
                            if (tok == thinkId) inThinking = true;
                            else if (tok == endThinkId) inThinking = false;
                        }
                    }
                    int thinkingCount = 0;
                    var recentTokens = sp.HasHistoryPenalty ? new List<int>(Math.Min(sp.MaxNewTokens, 64)) : null;

                    // #219: on the pure-greedy path (temp 0, no logit bias) with a pass that can
                    // argmax on-device, carry just the next token id instead of downloading the full
                    // vocab logits every step. gpuNext holds the argmax of the most recent forward;
                    // the first comes from the prefill logits already on the host.
                    // A constraint masks logits before sampling, so the device-side argmax fast path
                    // (which never downloads the full vocab) can't be used while one is attached.
                    bool useGpuArgmax = sp.Temperature <= 0f
                        && _fwd.SupportsGpuArgmax
                        && sp.LogitBias is not { Count: > 0 }
                        && !sp.HasHistoryPenalty
                        && constraint is null
                        && choiceState is null
                        && !(sp.ThinkingDisabled && thinkingEnabled);
                    int gpuNext = useGpuArgmax ? Sampler.Greedy(logits) : 0;

                    // Assume the budget was exhausted unless the loop finds an explicit stop
                    // token below; that's the only other way out of the loop (cancellation
                    // throws and skips the Stop-chunk write entirely).
                    bool hitMaxTokens = true;

                    // max_tokens arrives straight from the client (SamplingParamsBuilder applies no
                    // upper bound), and decode writes position startPos+i. ForwardPass sizes its
                    // attention-score and RoPE scratch from the context ceiling while its KV cache
                    // is far larger, so an unclamped budget walks off the end of those buffers.
                    // SelectSlot's footprint gate guards this only for the bounded scratch slot —
                    // it exempts the full-size owned slot — so the bound has to be applied here
                    // too. Stopping at the ceiling reports finish_reason "length", which is the
                    // truthful answer; ContinuousBatchingEngine already clamps the same way.
                    int decodeBudget = (int)Math.Min(sp.MaxNewTokens, Math.Max(0L, _fwd.MaxSeqLen - startPos));

                    for (int i = 0; i < decodeBudget; i++)
                    {
                        ct.ThrowIfCancellationRequested();

                        // Force-inject </think> when the model has burned through its reasoning
                        // budget. Mirrors the CLI's --max-thinking-tokens path: the forced close
                        // token still routes through the boundary branch below and is fed back
                        // into forward(...) so the model continues from its post-think state.
                        if (choiceState is { IsComplete: true }) { hitMaxTokens = false; break; }
                        int next;
                        if (inThinking && sp.ThinkingDisabled && thinkingEnabled && endThinkId > 0)
                        {
                            // EnableThinking=false wired, not just filtered: close a
                            // prompt-primed thinking block immediately instead of burning
                            // the token budget reasoning and discarding it.
                            next = endThinkId;
                        }
                        else if (inThinking && sp.MaxThinkingTokens > 0 && thinkingCount >= sp.MaxThinkingTokens
                            && thinkingEnabled && endThinkId > 0)
                        {
                            next = endThinkId;
                        }
                        else if (useGpuArgmax)
                        {
                            next = gpuNext;
                        }
                        else
                        {
                            // While the constraint is inside a constrained region, sample from the
                            // masked logits (grammar-forbidden tokens set to -inf); otherwise sample
                            // the raw logits exactly as the unconstrained path would.
                            var sampleLogits = constraint is { IsConstraining: true }
                                ? constraint.Filter(logits)
                                : logits;
                            // An addressed reply needs its message marker for the answer as well; there a thought is closed at once instead (above).
                            bool banThought = sp.ThinkingDisabled && thinkingEnabled && thinkId >= 0 && addressed is null;
                            if (choiceState is not null || banThought)
                            {
                                // Mask on a copy: logits is the pass's scratch span.
                                var masked = sampleLogits.ToArray();
                                choiceState?.MaskLogits(masked);
                                if (banThought && thinkId < masked.Length)
                                    masked[thinkId] = float.NegativeInfinity;
                                sampleLogits = masked;
                            }
                            var spWithHistory = recentTokens is { Count: > 0 }
                                ? sp with { PreviousTokens = recentTokens }
                                : sp;
                            next = sp.Temperature <= 0f && !spWithHistory.HasHistoryPenalty
                                ? Sampler.Greedy(sampleLogits)
                                : Sampler.Sample(sampleLogits, spWithHistory, rng);
                        }

                        // Advance the grammar constraint with the just-chosen token (every token,
                        // so it can detect a tool-call boundary and begin/end constraining).
                        constraint?.Accept(next);
                        if (choiceState is not null && !stopIds.Contains(next)
                            && !(thinkingEnabled && (next == thinkId || next == endThinkId))
                            && !choiceState.Advance(next))
                            throw new InvalidOperationException(
                                "AllowedChoices constraint violated by sampled token; refusing to emit unconstrained text.");

                        // Record every emitted/consumed token (stop tokens included) so the
                        // post-decode snapshot of _prevTokens reflects the full transcript.
                        // Issue #21: chat-continuation prompts for turn N+1 typically extend
                        // turn N's full transcript, not just turn N's prompt.
                        fullSeq.Add(next);
                        recentTokens?.Add(next);
                        if (ttftMs < 0) { ttftMs = swReq.ElapsedMilliseconds; firstTokenTicks = Stopwatch.GetTimestamp(); }
                        decodeTokens++;

                        if (stopIds.Contains(next)) { hitMaxTokens = false; decodeTokens--; break; }

                        // Counter update mirrors RunCommand.DecodeLoop: reset on each <think>
                        // open, otherwise increment whenever inThinking was true on entry to
                        // this iteration. That includes the </think> boundary token itself —
                        // so N content tokens of reasoning trips the force-close on iteration N+1.
                        if (thinkingEnabled && next == thinkId) thinkingCount = 0;
                        else if (inThinking) thinkingCount++;

                        if (addressed is not null && addressed.Hides(next))
                        {
                            if (useGpuArgmax) gpuNext = _fwd.ForwardArgmax(next, startPos + i).Token;
                            else logits = _fwd.Forward(next, startPos + i);
                            continue;
                        }

                        // Reasoning boundary tokens are ALWAYS consumed and never emitted (the
                        // documented contract). State flips only on a valid transition, so a
                        // malformed double-open or an orphan close is swallowed instead of leaking
                        // its literal marker as text — e.g. Gemma 4's post-tool generation prompt
                        // primes <|channel>, so the answer pass can emit a bare <channel|> close
                        // with no preceding open (issue #304).
                        if (thinkingEnabled && next == thinkId)
                        {
                            if (!inThinking)
                            {
                                // Flush any pending text bytes before entering thinking mode.
                                var textTail = textDec.Flush();
                                if (textTail.Length > 0)
                                    channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, textTail));
                                inThinking = true;
                            }
                            if (useGpuArgmax) gpuNext = _fwd.ForwardArgmax(next, startPos + i).Token;
                            else logits = _fwd.Forward(next, startPos + i);
                            continue;
                        }
                        if (thinkingEnabled && next == endThinkId)
                        {
                            if (inThinking)
                            {
                                // Flush thinking-decoder tail as a final Thinking chunk.
                                var thinkTail = thinkDec.Flush();
                                if (thinkTail.Length > 0)
                                    channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, thinkTail));
                                inThinking = false;
                            }
                            if (useGpuArgmax) gpuNext = _fwd.ForwardArgmax(next, startPos + i).Token;
                            else logits = _fwd.Forward(next, startPos + i);
                            continue;
                        }

                        var bytes = _tokenizer.DecodeBytes(next);
                        if (inThinking)
                        {
                            var chunk = thinkDec.Append(bytes);
                            if (chunk.Length > 0)
                                channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, chunk));
                        }
                        else
                        {
                            var chunk = textDec.Append(bytes);
                            if (chunk.Length > 0)
                                channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, chunk));
                        }

                        if (useGpuArgmax) gpuNext = _fwd.ForwardArgmax(next, startPos + i).Token;
                        else logits = _fwd.Forward(next, startPos + i);
                    }

                    // End-of-loop: flush both decoders defensively (whichever was active).
                    var textFlush = textDec.Flush();
                    if (textFlush.Length > 0)
                        channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Text, textFlush));
                    var thinkFlush = thinkDec.Flush();
                    if (thinkFlush.Length > 0)
                        channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Thinking, thinkFlush));

                    // End-of-decode snapshot for the legacy path only — the canonical path
                    // already captured + paired _prevTokens during the split prefill above.
                    // ct.ThrowIfCancellationRequested earlier ensures we don't reach here on a
                    // cancelled token; skip capture in that case to avoid stale state.
                    // Image requests run fresh each time (no prefix reuse) and their positions
                    // don't correspond to plain token positions, so don't snapshot them.
                    if (!useCanonicalSnapshot && !ct.IsCancellationRequested && imageBytes is null && videos is null && audio is null)
                    {
                        _fwd.CaptureSnapshot();
                        var snap = fullSeq.ToArray();
                        _prevTokens = snap;
                        // Issue #212: record the transcript against the slot this request ran on so
                        // the next turn's SelectSlot can rematch it (slot 0 = owned long prefix,
                        // slot 1 = scratch). In single-slot mode _slotTokens is null and
                        // _prevTokens carries the state as before; on the image path
                        // mutatedSlotIdx stays -1, but that case is already excluded above.
                        if (_slotTokens is not null && mutatedSlotIdx >= 0)
                            _slotTokens[mutatedSlotIdx] = snap;
                    }
                    else if (useCanonicalSnapshot && !ct.IsCancellationRequested && _fwd.SupportsSnapshot)
                    {
                        // The main snapshot stays at the canonical boundary; also keep the end of
                        // this reply, so a next turn that sends the reply back verbatim skips it.
                        // fullSeq ends with the stop token, which was never run through the model:
                        // pair the snapshot with exactly the tokens it holds.
                        _fwd.CaptureContinuationSnapshot();
                        int contLen = _fwd.ContinuationSnapshotLength;
                        _contTokens = contLen > 0 && contLen <= fullSeq.Count ? fullSeq.GetRange(0, contLen).ToArray() : null;
                    }
                    if (!ct.IsCancellationRequested && !mediaMtp && !mediaDSpark && (withPictures is not null || (imageBytes is null && videos is null && audio is null))) BankConversation(fullSeq, supersede: false);

                    channel.Writer.TryWrite(new GenerateChunk(GenerateChunkKind.Stop, "", TruncatedByMaxTokens: hitMaxTokens, Stats: Snapshot()));
                    channel.Writer.TryComplete();
                }
                catch (Exception ex)
                {
                    faulted = ex is not OperationCanceledException;
                    channel.Writer.TryComplete(ex);
                }
                finally
                {
                    string telemetryOutcome = faulted ? EngineTelemetry.OutcomeError
                        : ct.IsCancellationRequested ? EngineTelemetry.OutcomeCancelled
                        : EngineTelemetry.OutcomeSuccess;
                    EngineTelemetry.EndActivity(telemetryActivity, telemetryOutcome, promptTokenCount, reusedTokens, decodeTokens);
                    if (EngineTelemetry.Enabled)
                    {
                        long endTicks = Stopwatch.GetTimestamp();
                        EngineTelemetry.RecordGeneration(
                            _fwd.GetType().Name,
                            telemetryOutcome,
                            promptTokenCount - reusedTokens,
                            prefillEndTicks > prefillStartTicks ? Stopwatch.GetElapsedTime(prefillStartTicks, prefillEndTicks).TotalSeconds : 0,
                            decodeTokens,
                            firstTokenTicks > 0 ? Stopwatch.GetElapsedTime(startTicks, firstTokenTicks).TotalSeconds : -1,
                            Stopwatch.GetElapsedTime(startTicks, endTicks).TotalSeconds);
                    }
                    // Issue #212: always release a bound non-owned slot, even on exception or
                    // cancellation, so a scratch bind can't leak into the next request's
                    // owned-cache state (mirrors how RestoreOwned is always in a finally).
                    if (activeSlotIdx >= 0) _multiSlot!.DeactivateSlot();
                    if (logReq)
                    {
                        long totalMs = swReq.ElapsedMilliseconds;
                        int newTokens = promptTokenCount - reusedTokens;
                        double prefTps = prefillMs > 0 ? newTokens * 1000.0 / prefillMs : 0;
                        // Decode wall = everything after the first token landed. total-ttft
                        // also folds in the end-of-decode snapshot, a negligible tail.
                        double decTps = (ttftMs >= 0 && totalMs > ttftMs)
                            ? decodeTokens * 1000.0 / (totalMs - ttftMs) : 0;
                        logger!.LogDebug(
                            "request prompt={PromptTokens}tok (reused={ReusedTokens} new={NewTokens}) " +
                            "encode={EncodeMs}ms prefill={PrefillMs}ms ({PrefillTps:F0} tok/s) " +
                            "ttft={TtftMs}ms decode={DecodeTokens}tok ({DecodeTps:F0} tok/s) total={TotalMs}ms",
                            promptTokenCount, reusedTokens, newTokens,
                            encodeMs, prefillMs, prefTps,
                            ttftMs >= 0 ? ttftMs : totalMs, decodeTokens, decTps, totalMs);
                    }
                }
            }, onFault: ex => channel.Writer.TryComplete(ex));

            try
            {
                await foreach (var chunk in channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                    yield return chunk;
            }
            finally
            {
                // Issue #109: the background generation task drives the (non-thread-safe)
                // forward pass + shared KV cache. We must wait for it to fully stop before
                // releasing the gate — otherwise a cancelled/abandoned consumer (e.g. an
                // agentic client that disconnects mid-decode and immediately fires the next
                // request) would throw out of the await foreach above and release the gate
                // while genTask is still inside _fwd.Forward(...), letting the next request
                // reset/prefill the same cache concurrently and corrupt it (observed hang).
                // genTask routes all exceptions through the channel (surfaced by the foreach),
                // so awaiting it here only re-throws on the unobserved cancellation path,
                // which we swallow — the original cause already propagates from the foreach.
                try
                {
                    await genTask.ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                }
            }
        }
        finally
        {
            Interlocked.Decrement(ref _activeCount);
            _gate.Release();
        }
    }

    /// <summary>
    /// Synchronous dispose. Prefer <see cref="DisposeAsync"/> on async shutdown paths
    /// (e.g. a Generic Host's <c>StopAsync</c>); this overload blocks the calling thread
    /// while the in-flight generation drains.
    /// </summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        // Stop any in-flight worker, then wait for it to release the gate before freeing
        // _fwd — see DrainNote on DisposeAsync.
        _shutdownCts.Cancel();
        // Don't release after acquiring: we're about to dispose the gate, and releasing it
        // would let a queued waiter whose cancellation hasn't yet propagated slip in and
        // touch _fwd as it's freed. Holding the permit guarantees exclusivity through teardown.
        bool drained = _gate.Wait(_disposeDrainTimeout);
        DisposeCore(drained);
    }

    /// <summary>
    /// Asynchronous dispose. Signals shutdown and awaits the in-flight generation worker's
    /// completion before freeing the engine-owned <see cref="IForwardPass"/>, so a host
    /// that cancels and disposes mid-decode gets a clean teardown instead of an access
    /// violation from the worker touching freed KV-cache memory (issue #132).
    /// </summary>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _shutdownCts.Cancel();
        // DrainNote: the gate is held for the entire lifetime of a GenerateChunksAsync call
        // — across the background worker AND its drain (the finally awaits genTask before
        // releasing) — so re-acquiring it guarantees no worker is still inside _fwd.Forward /
        // the shared PagedKvCache. Cancelling _shutdownCts above makes the active worker exit
        // at its next per-token / per-prefill-chunk cancellation checkpoint, so this normally
        // returns in well under one forward. The timeout is only a backstop against a wedged
        // backend or a consumer that abandoned its enumerator without disposing it (which
        // would otherwise strand the gate forever).
        // See Dispose(): keep the permit held through teardown rather than releasing it.
        bool drained = await _gate.WaitAsync(_disposeDrainTimeout).ConfigureAwait(false);
        DisposeCore(drained);
    }

    /// <summary>
    /// Frees engine-owned resources. <paramref name="drained"/> is <c>false</c> only when the
    /// dispose drain timed out — i.e. a worker may still be live inside <c>_fwd</c> / the KV
    /// cache. In that case we deliberately leak the forward pass and owned handles rather than
    /// free them out from under the worker, which is the very access violation (#132) this fix
    /// exists to prevent: a leaked allocation on a shutdown that is already wedged is strictly
    /// better than a native crash.
    /// </summary>
    private void DisposeCore(bool drained)
    {
        _bank?.Dispose();
        DrainedOnDispose = drained;
        if (!drained)
        {
            Console.Error.WriteLine(
                $"[InferenceEngine] dispose timed out after {_disposeDrainTimeout.TotalSeconds:0}s waiting " +
                "for the in-flight generation to drain; leaking the forward pass instead of freeing it under a " +
                "live worker. Ensure consumers dispose their generation enumerators and that the backend is responsive.");
            return;
        }
        // Issue #302: stop the dedicated forward-pass thread before freeing the pass it drives.
        // Safe here because `drained` means the gate was re-acquired — no work item is running,
        // and request admission is gated by that same gate, so none can be enqueued after this.
        // CompleteAdding ends the thread's consuming loop; Join awaits its exit (it is idle, so
        // this returns at once) before the forward pass is disposed below.
        _engineWork.CompleteAdding();
        _engineThread.Join();
        _engineWork.Dispose();

        // Issue #302: the teardown below frees thread-affine backend resources (CUDA device
        // buffers / streams / modules) on this disposing thread, not the now-exited engine
        // thread. Bind the context here too, so a host that disposes from an unbound pool thread
        // (e.g. StopAsync) frees cleanly instead of failing on an invalid current context. The
        // engine thread has already been joined, so the context is no longer current there.
        // No-op on CPU/Vulkan; idempotent. Best-effort: a bind failure here must not abort
        // teardown (the frees below may then fail, but we still free everything we can).
        try { _fwd.BindToCurrentThread(); }
        catch (Exception ex)
        {
            Console.Error.WriteLine(
                $"[InferenceEngine] could not bind backend context for teardown ({ex.GetType().Name}: {ex.Message}); " +
                "freeing anyway.");
        }

        // DSpark draft (PR #413): a CUDA draft frees device buffers through the shared
        // backend, so dispose it while the backend is still live (before _fwd/_owned).
        _dspark?.Dispose();

        // Issue #212: dispose the scratch slot(s) the engine allocated (slot 0 is the pass's
        // OwnedSlot — owned/freed by _fwd.Dispose, never disposed here). Done before _fwd.Dispose
        // so the scratch tensors free while the backend is still live.
        if (_slots is not null)
            for (int s = 1; s < _slots.Length; s++)
                _slots[s].Dispose();

        _fwd.Dispose();
        foreach (var d in _owned)
            d.Dispose();
        _genericVisionEmbedder?.Dispose();
        _audioOwner?.Dispose();
        _visionModel?.Dispose();
        _qwenVision?.Dispose();
        _gate.Dispose();
        _shutdownCts.Dispose();
    }
}
