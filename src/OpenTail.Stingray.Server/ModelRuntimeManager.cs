namespace OpenTail.Stingray.Server;

/// <summary>
/// Production model-residency manager (docs/3-product-and-runtime/032-multi-model-inference-runtime-plan.md
/// §"IModelRuntimeManager"). Owns model identity, single-flight loading, residency, and eviction
/// for <see cref="ModelRuntime"/> instances — the successor to
/// <see cref="OpenTail.Stingray.Core.SharedModelCache"/> for production use, not a second
/// ownership system next to it.
/// </summary>
public interface IModelRuntimeManager
{
    /// <summary>
    /// Runtime-mutable residency policy (docs/032 §"Single-slot mode"). Changing this wakes any
    /// acquisition currently blocked waiting on the previous policy.
    /// </summary>
    ModelResidencyMode ResidencyMode { get; set; }

    /// <summary>
    /// Optional resource-pressure gate on <em>new</em> loads (docs/032 §"Resource admission").
    /// <c>null</c> (default) disables admission checking entirely — every acquisition behaves
    /// exactly as before this existed. When set, a cold acquisition first evicts idle/evictable
    /// resident runtimes if needed and re-checks; if the candidate still doesn't fit, it throws
    /// <see cref="InsufficientResourcesException"/> rather than overcommitting host memory.
    /// Already-resident acquisitions are never affected — admission only gates starting a new
    /// physical load.
    /// </summary>
    IResourceBudget? ResourceBudget { get; set; }

    /// <summary>
    /// Optional bounded wait for resource-pressure admission failures — the "queue" step in
    /// docs/032's eviction hierarchy (unused → idle → drain → KV suspension → queue → hard
    /// failure). <c>null</c> (default): a candidate that fails admission even after evicting idle
    /// resident runtimes throws <see cref="InsufficientResourcesException"/> immediately — today's
    /// exact, unchanged behavior; <see cref="ResourceBudget"/> being set doesn't imply this is too.
    /// When set, that failure instead waits up to this duration for a residency change (a handle
    /// released, another runtime evicted, <see cref="ResidencyMode"/> switched) before retrying
    /// the whole acquisition from scratch — cancelling the caller's own token still stops the wait
    /// immediately regardless (invariant 9 unaffected). This bounds wait time <em>per admission
    /// attempt</em>, not total: a candidate that repeatedly almost-fits can retry across several
    /// timeouts before either succeeding or a wait finally elapses with nothing having changed.
    /// Bounded by wait duration and by <see cref="MaxQueuedAdmissions"/> together — see there for
    /// the depth bound.
    /// </summary>
    TimeSpan? AdmissionWaitTimeout { get; set; }

    /// <summary>
    /// Caps how many callers may simultaneously be queued under <see cref="AdmissionWaitTimeout"/>
    /// (docs/032 invariant 11: "every admission queue... is bounded... overflow is an explicit
    /// rejection, never unbounded growth"). Ignored when <see cref="AdmissionWaitTimeout"/> is
    /// <c>null</c>. A caller that would exceed this limit is rejected immediately — the same
    /// <see cref="InsufficientResourcesException"/> it would have received with queueing off,
    /// not a distinct "queue full" error, since from the caller's perspective the outcome is
    /// identical (it doesn't get the model). Default 16, matching this codebase's existing
    /// <c>OpenTailStingrayServerOptions.MaxQueuedRequests</c> default for the same shape of
    /// "how many callers may wait" question elsewhere in the server.
    /// </summary>
    int MaxQueuedAdmissions { get; set; }

    /// <summary>
    /// Returns a lease on the resident runtime for <paramref name="model"/>, loading it first if
    /// necessary. Concurrent cold acquisitions for the same <paramref name="model"/> single-flight
    /// onto one physical load. The returned handle must be disposed by the caller when the work
    /// requiring residency is done (see <see cref="ModelRuntimeHandle"/>).
    /// </summary>
    ValueTask<ModelRuntimeHandle> AcquireAsync(ModelId model, CancellationToken cancellationToken = default);

    /// <summary>Non-blocking lookup of an already-resident runtime. Does not acquire a handle —
    /// only use this for observability; acquiring a real lease requires <see cref="AcquireAsync"/>.</summary>
    bool TryGetResident(ModelId model, out ModelRuntime? runtime);

    /// <summary>Point-in-time snapshot of every currently resident OR currently-loading model.
    /// A model mid-load appears with <see cref="ModelRuntimeState.Loading"/>, an estimated
    /// (pre-load) <c>EstimatedModelBytes</c>, zeroed <c>HandleCount</c>/<c>ActiveRequests</c>
    /// (nothing can hold a handle to a runtime that doesn't exist yet), and <c>LastUsed</c> set
    /// to when the load started rather than "last used".</summary>
    IReadOnlyList<ModelRuntimeStats> Snapshot();

    /// <summary>System-wide activity snapshot (docs/032 §"Metrics that matter") — resident/active
    /// counts plus cumulative load/eviction/admission-reject counters since construction.</summary>
    MultiModelRuntimeStats GetStats();
}

/// <inheritdoc cref="IModelRuntimeManager"/>
public sealed class ModelRuntimeManager : IModelRuntimeManager, IDisposable
{
    /// <summary>A load in flight, plus when it started — the latter exists purely so
    /// <see cref="ModelRuntimeManager.Snapshot"/> can report something meaningful for
    /// <c>LastUsed</c> on a model that doesn't have a <see cref="ModelRuntime"/> yet.</summary>
    private sealed class PendingLoad
    {
        public required TaskCompletionSource<ModelRuntime> Tcs { get; init; }
        public required DateTimeOffset StartedAt { get; init; }
        /// <summary>Receives the <c>model.load</c> span's context from the loader, for span links from requests that waited.</summary>
        public OpenTail.Stingray.Engine.EngineTelemetry.LoadContextHolder Holder { get; } = new();
        /// <summary>Callers currently awaiting this load (guarded by <see cref="_lock"/>): incremented when a
        /// caller joins, decremented exactly once when it takes its result or leaves. A successful load with
        /// callers still counted is protected in <see cref="_awaitingClaim"/>.</summary>
        public int AwaitingCallers { get; set; }
    }

    /// <summary>A caller queued under <see cref="AdmissionWaitTimeout"/> (docs/032 Phase 6
    /// "admission fairness" slice). One instance is reused across every retry of the <em>same</em>
    /// <see cref="AcquireAsync"/> call — <see cref="EnqueuedAt"/> is set once, at first queue entry,
    /// and never refreshed, so a waiter that wakes, re-checks, and fails again keeps its original
    /// place in line rather than going to the back. Only <see cref="WakeSignal"/> is replaced per
    /// retry (a fresh, not-yet-completed signal to wait on next).</summary>
    private sealed class AdmissionWaiter
    {
        public required ModelId Model { get; init; }
        public required long CandidateBytes { get; init; }
        public required long CandidateAcceleratorBytes { get; init; }
        public required AcceleratorTarget? CandidateAcceleratorTarget { get; init; }
        public required DateTimeOffset EnqueuedAt { get; init; }
        public TaskCompletionSource WakeSignal { get; set; } = null!;

        /// <summary>The load <see cref="WakeOldestAdmissibleQueuedWaiter"/> reserved for this waiter. It is already
        /// counted in the load's <see cref="PendingLoad.AwaitingCallers"/>. The waiter's next attempt takes it, or
        /// <see cref="ReleaseReservedLocked"/> gives it back if the wait ends first.</summary>
        public PendingLoad? ReservedLoad { get; set; }
    }

    private readonly Func<ModelId, LoadedEngine> _loader;
    private readonly Func<ModelId, long> _estimateBytes;
    private readonly Func<ModelId, long> _estimateAcceleratorBytes;
    private readonly Func<ModelId, AcceleratorTarget?> _estimateAcceleratorTarget;
    private readonly object _lock = new();
    private readonly Dictionary<ModelId, ModelRuntime> _resident = new();
    private readonly Dictionary<ModelId, PendingLoad> _pendingLoads = new();
    /// <summary>Successfully loaded models that still have callers awaiting them, mapped to the load that
    /// set the entry (guarded by <see cref="_lock"/>). Such a model is not evictable and counts as busy for
    /// a SingleSlot waiter on another model. Otherwise that waiter, woken by the load's completion, evicts
    /// the model before its caller takes the handle, and the caller reloads it. The entry is removed when
    /// the first awaiting caller takes the result, or when the last one leaves without one. Only the load
    /// that set an entry may remove it (ReferenceEquals), so a stale caller of an earlier load cannot drop
    /// a later load's protection.</summary>
    private readonly Dictionary<ModelId, PendingLoad> _awaitingClaim = new();
    /// <summary>
    /// Test seam for the lost-wake-up window (A17), null in production. Runs inside <c>_lock</c> when a single-slot caller has decided
    /// to wait, just before it takes the residency signal, so a test can release a handle at exactly that point.
    /// </summary>
    internal Action? SingleSlotWaitHookForTests { get; set; }

    /// <summary>
    /// Test seam for the wake-then-evict race (M3, 2026-11-26), null in production. Runs inside <c>_lock</c> in
    /// <see cref="RunLoad"/> right after a successful load is published and before any caller has claimed it, so a
    /// test can make a competing caller arrive at exactly that point.
    /// </summary>
    internal Action<ModelId>? LoadPublishedHookForTests { get; set; }

    private TaskCompletionSource _residencyChanged = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private ModelResidencyMode _residencyMode;
    private bool _disposed;

    // Cumulative activity counters (docs/032 §"Metrics that matter") — never reset, read via
    // GetStats(). Incremented at the exact points the corresponding event actually happens, not
    // inferred after the fact.
    private long _modelLoads;
    private long _modelLoadFailures;
    private long _modelEvictions;
    private long _admissionRejects;
    private long _residencyPressureEvents;
    private long _admissionQueueOverflows;

    // Admission-fairness queue (docs/032 Phase 6) — every currently-queued AdmissionWaiter,
    // mutated only while holding _lock. Order in this list is NOT wake order (see
    // WakeOldestAdmissibleQueuedWaiter): each waiter's own AdmissionWaiter.EnqueuedAt is the real
    // ordering key, so a waiter that's re-queued after a failed retry keeps its original position
    // in line regardless of where it lands in this list.
    private readonly List<AdmissionWaiter> _admissionQueue = new();

    /// <summary>Off by default (see interface doc) — deliberately not passed by the server DI
    /// wiring yet, so production behavior for the existing single-model path is unchanged until
    /// this is explicitly opted into.</summary>
    public IResourceBudget? ResourceBudget { get; set; }

    /// <summary>Off by default (see interface doc) — an admission failure hard-fails immediately
    /// unless this is explicitly opted into.</summary>
    public TimeSpan? AdmissionWaitTimeout { get; set; }

    /// <summary>Default 16 (see interface doc). Only meaningful when <see cref="AdmissionWaitTimeout"/>
    /// is set.</summary>
    public int MaxQueuedAdmissions { get; set; } = 16;

    public ModelResidencyMode ResidencyMode
    {
        get => _residencyMode;
        set
        {
            _residencyMode = value;
            // A mode flip must be able to unblock anyone already waiting under the old policy
            // (docs/032: "ask to be single or multi later" is a runtime toggle, not a restart).
            NotifyResidencyChanged();
        }
    }

    public ModelRuntimeManager(
        Func<ModelId, LoadedEngine> loader,
        ModelResidencyMode residencyMode = ModelResidencyMode.MultiSlot,
        Func<ModelId, long>? estimateBytes = null,
        Func<ModelId, long>? estimateAcceleratorBytes = null,
        Func<ModelId, AcceleratorTarget?>? estimateAcceleratorTarget = null)
    {
        _loader = loader ?? throw new ArgumentNullException(nameof(loader));
        _estimateBytes = estimateBytes ?? DefaultEstimateBytes;
        // No default estimator: whether a candidate is expected to land on an accelerator is
        // caller-specific policy (backend selection lives in whatever OpenTailStingrayServerOptions
        // the loader closure captures) that this manager has no way to infer on its own. Absent an
        // estimator, every candidate is treated as 0 accelerator bytes — i.e. accelerator admission
        // is never consulted, exactly matching behavior before this parameter existed.
        _estimateAcceleratorBytes = estimateAcceleratorBytes ?? (_ => 0);
        // Absent a target the candidate's bytes are compared with the legacy single (Vulkan) capacity, as before per-device accounting existed.
        _estimateAcceleratorTarget = estimateAcceleratorTarget ?? (_ => null);
        _residencyMode = residencyMode;
    }

    public bool TryGetResident(ModelId model, out ModelRuntime? runtime)
    {
        lock (_lock) return _resident.TryGetValue(model, out runtime);
    }

    public IReadOnlyList<ModelRuntimeStats> Snapshot()
    {
        lock (_lock)
        {
            var list = new List<ModelRuntimeStats>(_resident.Count + _pendingLoads.Count);
            foreach (var rt in _resident.Values)
                list.Add(new ModelRuntimeStats(rt.Id, rt.State, rt.EstimatedModelBytes, rt.HandleCount,
                    rt.ActiveRequests, rt.IsPinned, rt.LastUsed, rt.IsAcceleratorResident,
                    rt.AcceleratorResidentBytesEstimate, rt.Accelerator, rt.LiveAcceleratorResidentBytes));
            // A model mid-load has no ModelRuntime yet (that's only created once RunLoad
            // succeeds) — without this, it's invisible to every observer between "acquisition
            // started" and "acquisition finished", which for a large GGUF can be a long window.
            // Backend isn't known yet either at this point, so accelerator fields stay at their
            // not-yet-resolved default (false / 0) rather than guessing.
            foreach (var (id, pending) in _pendingLoads)
                list.Add(new ModelRuntimeStats(id, ModelRuntimeState.Loading, _estimateBytes(id),
                    HandleCount: 0, ActiveRequests: 0, Pinned: false, pending.StartedAt,
                    IsAcceleratorResident: false, AcceleratorResidentBytesEstimate: 0));
            return list;
        }
    }

    public MultiModelRuntimeStats GetStats()
    {
        lock (_lock)
        {
            int active = 0;
            long estimatedBytes = 0;
            long acceleratorBytes = 0;
            long? liveAcceleratorBytes = null;
            foreach (var rt in _resident.Values)
            {
                if (rt.HandleCount > 0) active++;
                estimatedBytes += rt.EstimatedModelBytes;
                acceleratorBytes += rt.AcceleratorResidentBytesEstimate;
                // Measured figures only: a runtime with no measurement is left out of the sum, and the sum stays null when none was measured.
                if (rt.LiveAcceleratorResidentBytes is { } live)
                    liveAcceleratorBytes = (liveAcceleratorBytes ?? 0) + live;
            }
            int pendingLoads = _pendingLoads.Count;

            DateTimeOffset? oldestQueued = null;
            foreach (var waiter in _admissionQueue)
            {
                if (oldestQueued is null || waiter.EnqueuedAt < oldestQueued.Value)
                    oldestQueued = waiter.EnqueuedAt;
            }

            return new MultiModelRuntimeStats(
                KnownModels: _resident.Count + pendingLoads,
                ResidentModels: _resident.Count,
                ActiveModels: active,
                EstimatedResidentModelBytes: estimatedBytes,
                EstimatedAcceleratorResidentBytes: acceleratorBytes,
                PendingLoads: pendingLoads,
                ModelLoads: Interlocked.Read(ref _modelLoads),
                ModelLoadFailures: Interlocked.Read(ref _modelLoadFailures),
                ModelEvictions: Interlocked.Read(ref _modelEvictions),
                AdmissionRejects: Interlocked.Read(ref _admissionRejects),
                ResidencyPressureEvents: Interlocked.Read(ref _residencyPressureEvents),
                QueuedAdmissions: _admissionQueue.Count,
                OldestQueuedAdmissionAge: oldestQueued is { } since ? DateTimeOffset.UtcNow - since : null,
                AdmissionQueueOverflows: Interlocked.Read(ref _admissionQueueOverflows),
                LiveAcceleratorResidentBytes: liveAcceleratorBytes);
        }
    }

    public async ValueTask<ModelRuntimeHandle> AcquireAsync(ModelId model, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        // Persists across retries of this one AcquireAsync call so a waiter that wakes, re-checks,
        // and fails again keeps its original queue position (see AdmissionWaiter's doc) instead of
        // being treated as a brand-new arrival on every retry.
        AdmissionWaiter? myWaiter = null;

        while (true)
        {
            Task<ModelRuntime>? pendingLoad = null;
            PendingLoad? waitedLoad = null;   // the load this call waits on (started here or joined), for the wait telemetry
            Task? waitForResidencyChange = null;
            InsufficientResourcesException? admissionFailure = null;

            lock (_lock)
            {
                // Every attempt, not only the first: a waiter woken by Dispose must fail here, not start a load on a manager that has shut down.
                ObjectDisposedException.ThrowIf(_disposed, this);

                // Captured before any busy check below. A handle released after this point completes this task (see
                // NotifyResidencyChanged), so a waiter that sees the handle still held cannot miss the release.
                var residencyChanged = Volatile.Read(ref _residencyChanged).Task;

                // The load WakeOldestAdmissibleQueuedWaiter reserved for this waiter. It is already counted in
                // AwaitingCallers, so this attempt joins it without counting again. It is taken before the fast paths
                // so the reservation is always consumed, even when the model is already resident.
                if (myWaiter?.ReservedLoad is { } reserved)
                {
                    myWaiter.ReservedLoad = null;
                    pendingLoad = reserved.Tcs.Task;
                    waitedLoad = reserved;
                }
                // Fast path: already resident. Handle creation happens while still holding the
                // lock (via the ctor's OnHandleAcquired) so this can never race the eviction path
                // below, which also mutates _resident only under this same lock — the
                // acquire-vs-evict linearization point docs/032 calls for.
                else if (_resident.TryGetValue(model, out var resident) && resident.State != ModelRuntimeState.Disposed)
                    return new ModelRuntimeHandle(this, resident);
                else if (_pendingLoads.TryGetValue(model, out var pending))
                {
                    pendingLoad = pending.Tcs.Task;
                    waitedLoad = pending;
                    pending.AwaitingCallers++;
                }
                else if (_residencyMode == ModelResidencyMode.SingleSlot
                    && (HasBlockingOtherResident(model) || HasPendingOtherLoad(model)))
                {
                    // A different model is resident and busy (live handles, or pinned), or a
                    // different model is still loading. Never evict active work to satisfy
                    // single-slot residency (invariant 10), and never load a second model alongside
                    // an in-flight one — wait for it to free up instead. RunLoad notifies on both
                    // success and failure, so this wait always ends.
                    SingleSlotWaitHookForTests?.Invoke();
                    waitForResidencyChange = residencyChanged;
                }
                else
                {
                    if (_residencyMode == ModelResidencyMode.SingleSlot)
                        EvictIdleOthersLocked(keep: model);

                    if (ResourceBudget is { } budget && !TryEnsureAdmissibleLocked(model, budget, out admissionFailure))
                    {
                        if (AdmissionWaitTimeout is null)
                        {
                            Interlocked.Increment(ref _admissionRejects);
                            throw admissionFailure!;
                        }
                        // A waiter re-queueing after a failed retry (myWaiter already set) is the
                        // same logical wait continuing, not a new arrival — it never counts against
                        // capacity a second time, even if new callers filled the queue in the
                        // meantime, since it already legitimately holds its slot.
                        if (myWaiter is null && _admissionQueue.Count >= MaxQueuedAdmissions)
                        {
                            // Queue is at capacity — explicit rejection, never unbounded growth
                            // (invariant 11). Same exception the caller would see with queueing
                            // off entirely: the outcome ("didn't get the model") is identical.
                            Interlocked.Increment(ref _admissionRejects);
                            Interlocked.Increment(ref _admissionQueueOverflows);
                            throw admissionFailure!;
                        }
                        // Queue step (docs/032 eviction hierarchy): wait for a residency change
                        // and retry the whole acquisition from scratch, rather than failing
                        // immediately. admissionFailure is kept so the wait below can surface the
                        // real reason if the timeout elapses with nothing having changed.
                        myWaiter ??= new AdmissionWaiter
                        {
                            Model = model,
                            CandidateBytes = _estimateBytes(model),
                            CandidateAcceleratorBytes = _estimateAcceleratorBytes(model),
                            CandidateAcceleratorTarget = _estimateAcceleratorTarget(model),
                            EnqueuedAt = DateTimeOffset.UtcNow,
                        };
                        myWaiter.WakeSignal = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                        _admissionQueue.Add(myWaiter);
                        waitForResidencyChange = myWaiter.WakeSignal.Task;
                    }
                    else
                    {
                        pendingLoad = StartLoadLocked(model, out waitedLoad);
                        waitedLoad!.AwaitingCallers++;
                    }
                }
            }

            if (waitForResidencyChange is not null)
            {
                bool woke = false;
                try
                {
                    // Cancelling THIS wait only stops this caller from waiting — it never touches
                    // the shared load/residency state, so other waiters on the same thing are
                    // unaffected (invariant 9).
                    if (admissionFailure is null)
                    {
                        await waitForResidencyChange.WaitAsync(cancellationToken).ConfigureAwait(false);
                    }
                    else
                    {
                        // Bounded (per-attempt) wait: TimeoutException means nothing changed in
                        // time — surface the real admission reason instead of a generic timeout.
                        // A caller cancellation still throws OperationCanceledException straight
                        // through, uncaught here, exactly like the unbounded SingleSlot wait above.
                        try
                        {
                            await waitForResidencyChange.WaitAsync(AdmissionWaitTimeout!.Value, cancellationToken)
                                .ConfigureAwait(false);
                        }
                        catch (TimeoutException)
                        {
                            Interlocked.Increment(ref _admissionRejects);
                            throw admissionFailure;
                        }
                    }
                    woke = true;
                }
                finally
                {
                    // Only admission-queue waits (never SingleSlot's) ever add to _admissionQueue
                    // in the first place — remove this waiter on every exit path (retry, timeout,
                    // or cancellation) so it never lingers as "queued" after this wait ends. A
                    // successful wake already removed it via WakeOldestAdmissibleQueuedWaiter, so
                    // this is a harmless no-op in that case (List<T>.Remove on a reference type
                    // that's no longer present just returns false).
                    bool wakeWaiters = false;
                    lock (_lock)
                    {
                        if (admissionFailure is not null) _admissionQueue.Remove(myWaiter!);
                        // A waiter that leaves without being woken gives back any load WakeOldest reserved for it. This is
                        // under the same lock as the queue removal, so no reservation can be made after this point.
                        if (!woke && myWaiter is not null) wakeWaiters = ReleaseReservedLocked(myWaiter);
                    }
                    if (wakeWaiters) NotifyResidencyChanged(mayHaveFreedResources: true);
                }
                continue;
            }

            // The load this caller joined or started. The caller leaves it exactly once, below.
            var joinedLoad = waitedLoad!;
            ModelRuntime runtime;
            try
            {
                runtime = await AwaitLoadAsync(pendingLoad!, joinedLoad, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                // Leaving without a result (cancelled, the load failed, or the manager shut down). If this was
                // the last caller awaiting a load that protects its model, drop the protection and wake waiters:
                // nobody is left to take the model, so it must become evictable.
                bool wakeWaiters = false;
                lock (_lock)
                {
                    joinedLoad.AwaitingCallers--;
                    if (joinedLoad.AwaitingCallers == 0 && _awaitingClaim.TryGetValue(model, out var claim)
                        && ReferenceEquals(claim, joinedLoad))
                    {
                        _awaitingClaim.Remove(model);
                        wakeWaiters = true;
                    }
                }
                if (wakeWaiters) NotifyResidencyChanged(mayHaveFreedResources: false);
                throw;
            }

            lock (_lock)
            {
                joinedLoad.AwaitingCallers--;
                // Taking the result ends the protection: from here the handle below protects the model.
                if (_awaitingClaim.TryGetValue(model, out var claim) && ReferenceEquals(claim, joinedLoad))
                    _awaitingClaim.Remove(model);
                // Re-check under the lock: nothing evicts a Ready runtime in Phase 1, but this
                // guards the same race for whenever resource-pressure eviction (Phase 3) lands,
                // without needing to touch this method again.
                if (_resident.TryGetValue(model, out var rt) && ReferenceEquals(rt, runtime) && rt.State != ModelRuntimeState.Disposed)
                    return new ModelRuntimeHandle(this, runtime);
            }
            // Lost the race to eviction between load completion and re-acquiring the lock; retry.
            NotifyResidencyChanged(mayHaveFreedResources: false); // a waiter may have been held back by the claim
        }
    }

    /// <summary>Caller must hold <see cref="_lock"/>. Registers a new pending load for
    /// <paramref name="model"/> and kicks off <see cref="RunLoad"/> in the background, returning
    /// the shared task every concurrent caller for this cold model awaits (single-flight).
    /// Factored out so <see cref="WakeOldestAdmissibleQueuedWaiter"/> can reserve a winner's load
    /// atomically with picking it, not just <see cref="AcquireAsync"/>'s own cold-load path.</summary>
    private Task<ModelRuntime> StartLoadLocked(ModelId model) => StartLoadLocked(model, out _);

    private Task<ModelRuntime> StartLoadLocked(ModelId model, out PendingLoad load)
    {
        var tcs = new TaskCompletionSource<ModelRuntime>(TaskCreationOptions.RunContinuationsAsynchronously);
        load = new PendingLoad { Tcs = tcs, StartedAt = DateTimeOffset.UtcNow };
        _pendingLoads[model] = load;
        var holder = load.Holder;
        _ = Task.Run(() => RunLoad(model, tcs, holder));
        return tcs.Task;
    }

    /// <summary>Called by <see cref="ModelRuntimeHandle.Dispose"/> whenever a handle is released,
    /// by the <see cref="ResidencyMode"/> setter, and by <see cref="RunLoad"/> on both success and
    /// failure — all events that can unblock a SingleSlot acquisition waiting for another model to
    /// go idle. <paramref name="mayHaveFreedResources"/> additionally gates the admission-fairness
    /// scan (see <see cref="WakeOldestAdmissibleQueuedWaiter"/>): a completed load — success or
    /// failure — never frees host/accelerator budget (it only ever consumes it, or consumes
    /// nothing), so <see cref="RunLoad"/> passes <c>false</c>. Critically, a just-succeeded load's
    /// own <see cref="_resident"/> entry is briefly idle/evictable (no handle exists for it yet —
    /// that's created by the awaiting caller, one lock acquisition later) — if the scan ran here
    /// too, it would see its own freshly-loaded model as "idle" and evict it via
    /// <see cref="EvictIdleOthersLocked"/>, which the caller then reloads, gets evicted again, and
    /// so on forever. Handle release and the mode switch don't have this hazard: neither coincides
    /// with a model being mid-handoff between "just loaded" and "claimed by a handle."</summary>
    internal void NotifyResidencyChanged(bool mayHaveFreedResources = true)
    {
        var old = Interlocked.Exchange(ref _residencyChanged, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
        old.TrySetResult();
        if (mayHaveFreedResources) WakeOldestAdmissibleQueuedWaiter();
    }

    /// <summary>Admission-fairness slice (docs/032 Phase 6): picks at most ONE queued waiter to
    /// wake per residency-change event — deliberately not "wake every admissible waiter in one
    /// pass". <see cref="EstimateAdmissionLocked"/> counts the in-flight <see cref="_pendingLoads"/> of
    /// other models, but a waiter woken from the same snapshot does not see the other winners' loads
    /// until they are reserved, so waking two waiters at once could let both pass against the same
    /// headroom. Waking one at a time means the next candidate's check (on the NEXT notify, e.g. once the winner
    /// finishes loading and itself calls this) sees a state that already reflects the winner
    /// having claimed its share — conservative, not maximally throughput-optimal, but correct
    /// against that accounting gap.
    ///
    /// Selection is oldest-<em>admissible</em>, not strictly oldest: a candidate that can never fit
    /// (e.g. larger than total capacity) would otherwise permanently head-of-line-block every
    /// smaller, genuinely-serviceable waiter behind it. Every queued candidate is evaluated against
    /// the same post-eviction snapshot (eviction runs once for the whole scan, not once per
    /// candidate — none of the queued models are resident to begin with, so which one eventually
    /// wins doesn't change what's evictable), and the admissible one with the smallest
    /// <see cref="AdmissionWaiter.EnqueuedAt"/> wins. An older waiter can therefore never be
    /// overtaken by a newer one that is <em>also</em> queued.
    ///
    /// The winner's load is reserved right here, atomically with picking it (via
    /// <see cref="StartLoadLocked"/>, still under <see cref="_lock"/>) rather than merely signalling
    /// the winner and letting it re-run <see cref="AcquireAsync"/>'s own admission check on its own
    /// time. Without this, a brand new caller arriving fresh through <see cref="AcquireAsync"/>
    /// between the wake and the winner's continuation actually resuming (which, on a
    /// <c>RunContinuationsAsynchronously</c> TCS, is never immediate) could observe the
    /// just-freed budget first and steal it — the winner would then lose the race it had already
    /// won and go back to the end of its own bounded wait. Reserving here closes that window: the
    /// winner's model is counted as pending (via <see cref="Snapshot"/>, which already includes
    /// in-flight loads) before this method's lock scope — and therefore before any concurrently
    /// racing fresh caller's own admission check — can run.</summary>
    private void WakeOldestAdmissibleQueuedWaiter()
    {
        if (ResourceBudget is not { } budget) return;

        AdmissionWaiter? winner = null;
        lock (_lock)
        {
            if (_admissionQueue.Count == 0) return;

            EvictIdleOthersLocked(keep: null);

            foreach (var candidate in _admissionQueue)
            {
                if (winner is not null && candidate.EnqueuedAt >= winner.EnqueuedAt) continue;
                if (EstimateAdmissionLocked(candidate.Model, budget, candidate.CandidateBytes, candidate.CandidateAcceleratorBytes, candidate.CandidateAcceleratorTarget)
                    == ResourceAdmission.Allowed)
                {
                    winner = candidate;
                }
            }

            if (winner is null) return;
            _admissionQueue.Remove(winner);

            // Reserve immediately unless something else already resolved this model in the
            // meantime (already resident, or another waiter for the same model already started
            // its load) — in that case the winner's own retry will just attach via the normal
            // fast paths in AcquireAsync, and starting a second concurrent load here would break
            // single-flight.
            if (!_resident.ContainsKey(winner.Model) && !_pendingLoads.ContainsKey(winner.Model))
            {
                // The winner's own claim is taken with the reservation, before the load can publish. A finished load
                // with no claim is evictable, so without this a fresh caller could evict it in the gap before the
                // winner rejoins, and the winner would then be re-queued with nothing left to wake it (M3).
                StartLoadLocked(winner.Model, out PendingLoad reserved);
                reserved.AwaitingCallers++;
                winner.ReservedLoad = reserved;
            }
        }

        winner.WakeSignal.TrySetResult();
    }

    /// <summary>Caller must hold <see cref="_lock"/>. Gives back the load that <see cref="WakeOldestAdmissibleQueuedWaiter"/>
    /// reserved for <paramref name="waiter"/>, when the waiter leaves its wait without taking it. The load still finishes
    /// and stays resident. Its protection is dropped once no caller counts it, which is the state of a load with no caller
    /// at all. Returns true when the claim was dropped, so the caller runs the admission scan after releasing the lock.</summary>
    private bool ReleaseReservedLocked(AdmissionWaiter waiter)
    {
        if (waiter.ReservedLoad is not { } reserved) return false;
        waiter.ReservedLoad = null;
        reserved.AwaitingCallers--;
        if (reserved.AwaitingCallers == 0 && _awaitingClaim.TryGetValue(waiter.Model, out var claim)
            && ReferenceEquals(claim, reserved))
        {
            _awaitingClaim.Remove(waiter.Model);
            return true;
        }
        return false;
    }

    /// <summary>Caller must hold <see cref="_lock"/>.</summary>
    private bool HasBlockingOtherResident(ModelId requested)
    {
        foreach (var kv in _resident)
        {
            if (kv.Key.Equals(requested)) continue;
            if (kv.Value.HandleCount > 0 || kv.Value.IsPinned || _awaitingClaim.ContainsKey(kv.Key)) return true;
        }
        return false;
    }

    /// <summary>Caller must hold <see cref="_lock"/>. True when a load of a model other than
    /// <paramref name="requested"/> is in flight. A SingleSlot cold acquire waits on it rather than
    /// starting a second load alongside it.</summary>
    private bool HasPendingOtherLoad(ModelId requested)
    {
        foreach (var key in _pendingLoads.Keys)
        {
            if (!key.Equals(requested)) return true;
        }
        return false;
    }

    /// <summary>SingleSlot/resource-admission enforcement: evict every idle, non-pinned resident
    /// runtime other than <paramref name="keep"/> (or, when <c>null</c>, every idle non-pinned
    /// resident runtime with no exception — used by <see cref="WakeOldestAdmissibleQueuedWaiter"/>,
    /// where none of the candidates being considered are themselves resident, so nothing needs
    /// protecting from this pass). Caller must hold <see cref="_lock"/>. Busy/pinned runtimes are
    /// never touched here — <see cref="HasBlockingOtherResident"/> already routed those callers
    /// into the wait path instead of reaching this method.</summary>
    private void EvictIdleOthersLocked(ModelId? keep)
    {
        List<ModelRuntime>? toDispose = null;
        foreach (var key in _resident.Keys.ToArray())
        {
            if (keep is { } k && key.Equals(k)) continue;
            var rt = _resident[key];
            if (!rt.IsEvictable || _awaitingClaim.ContainsKey(key)) continue;
            rt.State = ModelRuntimeState.Evicting;
            _resident.Remove(key);
            (toDispose ??= new List<ModelRuntime>()).Add(rt);
        }
        if (toDispose is null) return;
        Interlocked.Add(ref _modelEvictions, toDispose.Count);
        // Disposing while holding _lock mirrors SharedModelCache.Dispose's existing precedent in
        // this codebase (synchronous disposal under the same lock) rather than introducing a new
        // async-disposal pattern for Phase 1.
        foreach (var rt in toDispose) rt.Dispose();
        // Released arrays leave committed free space on the managed heap, and ordinary collections keep it (measured 2026-12-01 with
        // the stage probe on qwen2.5-0.5b: 44 to 66 MiB committed after each release). Only an aggressive compacting collection hands
        // it back: 1.0 MiB committed afterwards. Its cost follows the live managed objects of the process, not its bytes (scratch
        // benchmark, 2026-12-01: 0.2 ms with no live entries, 5.1 ms with 150,000 string and dictionary entries, the scale of one
        // tokenizer vocabulary, and 49 ms with 1,500,000). The stage probe measured about 12 ms per release on the real model.
        GC.Collect(2, GCCollectionMode.Aggressive, blocking: true, compacting: true);
    }

    /// <summary>Resource-pressure admission gate for a fresh cold load. Caller must hold
    /// <see cref="_lock"/>. Reentrant-safe: <paramref name="budget"/>'s
    /// <c>GetCurrent()</c>/<c>EstimateAdmission</c> calls back into this same manager's
    /// <see cref="Snapshot"/>, which re-enters <see cref="_lock"/> — safe because <c>Monitor</c>
    /// (what <c>lock</c> compiles to) is reentrant per-thread, and this is always called
    /// synchronously from the same thread that already holds it.
    ///
    /// Best-effort, not exact: eviction disposes memory-mapped GGUF handles, which typically
    /// frees host pages promptly, but nothing here waits for the OS to actually reflect it before
    /// re-checking — see docs/032 §"Resource admission" on why Phase 1/3's admission story is
    /// conservative rather than exact.
    ///
    /// Returns <c>false</c> (with <paramref name="failure"/> populated, not thrown) rather than
    /// throwing directly — the caller decides whether that's an immediate hard failure or a
    /// bounded queue wait depending on <see cref="AdmissionWaitTimeout"/>, so this method stays
    /// policy-free and doesn't need to know which one applies. Does NOT increment
    /// <see cref="_admissionRejects"/> itself for the same reason: only a caller that actually
    /// gives up (immediately, or after a queue timeout) counts as a rejection — one that
    /// successfully queues-and-retries never should, even though this method returned false for
    /// that same attempt.</summary>
    private bool TryEnsureAdmissibleLocked(ModelId model, IResourceBudget budget, out InsufficientResourcesException? failure)
    {
        long candidateBytes = _estimateBytes(model);
        long candidateAcceleratorBytes = _estimateAcceleratorBytes(model);
        var candidateTarget = _estimateAcceleratorTarget(model);

        var admission = EstimateAdmissionLocked(model, budget, candidateBytes, candidateAcceleratorBytes, candidateTarget);
        if (admission == ResourceAdmission.Allowed)
        {
            failure = null;
            return true;
        }

        // Doesn't fit as things stand — this is "under pressure" regardless of whether eviction
        // below, or a later queue retry, manages to resolve it, so it's counted separately from
        // AdmissionRejects (which only counts the harder, unresolved case).
        Interlocked.Increment(ref _residencyPressureEvents);

        // Free whatever's safely reclaimable (idle, non-pinned, never the candidate itself) and
        // re-check once before giving up.
        EvictIdleOthersLocked(keep: model);
        admission = EstimateAdmissionLocked(model, budget, candidateBytes, candidateAcceleratorBytes, candidateTarget);
        if (admission == ResourceAdmission.Allowed)
        {
            failure = null;
            return true;
        }

        failure = new InsufficientResourcesException(
            model, candidateBytes, candidateAcceleratorBytes, admission, budget.GetCurrent(), candidateTarget);
        return false;
    }

    /// <summary>
    /// <see cref="IResourceBudget.EstimateAdmission(long, long, AcceleratorTarget?)"/> for <paramref name="model"/>, with the in-flight loads
    /// of every OTHER model counted too. Those loads are not resident yet, so the budget cannot see their bytes. Each one is counted at the
    /// same pre-load estimate that <see cref="Snapshot"/> reports for it. The candidate's own pending entry is skipped, so it is never counted
    /// twice. The in-flight bytes go into the same host and accelerator figures as the candidate's, so the budget's own margin applies to both.
    /// Caller must hold <see cref="_lock"/>.
    /// </summary>
    private ResourceAdmission EstimateAdmissionLocked(
        ModelId model, IResourceBudget budget, long candidateBytes, long candidateAcceleratorBytes, AcceleratorTarget? candidateTarget)
    {
        long inFlightBytes = 0;
        long inFlightAcceleratorBytes = 0;
        foreach (var key in _pendingLoads.Keys)
        {
            if (key.Equals(model)) continue;
            inFlightBytes += _estimateBytes(key);
            // A candidate with no accelerator footprint is never refused on accelerator grounds, so in-flight accelerator loads matter only to an accelerator candidate.
            if (candidateAcceleratorBytes > 0 && IsOnTarget(_estimateAcceleratorTarget(key), candidateTarget))
                inFlightAcceleratorBytes += _estimateAcceleratorBytes(key);
        }
        return budget.EstimateAdmission(candidateBytes + inFlightBytes, candidateAcceleratorBytes + inFlightAcceleratorBytes, candidateTarget);
    }

    /// <summary>A load of unknown target counts against every target, because it may sit on any of them.</summary>
    private static bool IsOnTarget(AcceleratorTarget? loadTarget, AcceleratorTarget? candidateTarget) =>
        candidateTarget is null || loadTarget is null || loadTarget == candidateTarget;

    /// <summary>
    /// Waits for a (possibly shared) model load and records how long this caller waited, with a span that links to the
    /// <c>model.load</c> trace, so one shared load is never attributed to an arbitrary request. Telemetry only; the wait
    /// itself behaves exactly as before.
    /// </summary>
    private static async Task<ModelRuntime> AwaitLoadAsync(Task<ModelRuntime> load, PendingLoad? info, CancellationToken cancellationToken)
    {
        var parent = System.Diagnostics.Activity.Current?.Context ?? default;
        var startedAt = DateTimeOffset.UtcNow;
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        string outcome = "success";
        try
        {
            return await load.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            outcome = "cancelled";
            throw;
        }
        catch
        {
            outcome = "error";
            throw;
        }
        finally
        {
            ServerMetrics.RecordLoadWait(System.Diagnostics.Stopwatch.GetElapsedTime(started), outcome, info?.Holder.Context ?? default, parent, startedAt);
        }
    }

    private void RunLoad(ModelId model, TaskCompletionSource<ModelRuntime> tcs,
        OpenTail.Stingray.Engine.EngineTelemetry.LoadContextHolder? holder = null)
    {
        try
        {
            // Lets the engine's model.load span hand its context back, so waiters can link to it.
            OpenTail.Stingray.Engine.EngineTelemetry.LoadHolder.Value = holder;
            // Estimate before loading: a throwing estimator must not leave a loaded engine (engine,
            // RuntimeInstance, GGUF mapping) that nothing owns. _estimateBytes takes only the ModelId.
            long estimate = _estimateBytes(model);
            var loaded = _loader(model);
            var runtime = new ModelRuntime(model, loaded, estimate, loaded.Instance);
            bool managerDisposed;
            lock (_lock)
            {
                _pendingLoads.Remove(model, out var finished);
                // Dispose() may have run while the loader was working; publishing now would leave an engine
                // nobody owns and hand a waiter a runtime of a manager that has shut down.
                managerDisposed = _disposed;
                if (!managerDisposed)
                {
                    _resident[model] = runtime;
                    // A caller is awaiting this load and must claim it before anything may evict it.
                    if (finished is not null && finished.AwaitingCallers > 0) _awaitingClaim[model] = finished;
                    LoadPublishedHookForTests?.Invoke(model);
                }
            }
            if (managerDisposed)
            {
                runtime.Dispose();
                tcs.TrySetException(new ObjectDisposedException(nameof(ModelRuntimeManager)));
                return;
            }
            Interlocked.Increment(ref _modelLoads);
            NotifyResidencyChanged(mayHaveFreedResources: false); // a successful load only ever
            // consumes budget — see NotifyResidencyChanged's doc for why the fairness scan must
            // not run here specifically.
            tcs.TrySetResult(runtime);
        }
        catch (Exception ex)
        {
            // A failed load must not poison the single-flight table forever — remove the entry
            // so a later acquisition retries instead of awaiting a permanently-faulted task.
            lock (_lock) { _pendingLoads.Remove(model); }
            Interlocked.Increment(ref _modelLoadFailures);
            NotifyResidencyChanged(mayHaveFreedResources: false); // a failed load never held any
            // budget to begin with (pending loads aren't counted as resident) — nothing freed.
            tcs.TrySetException(ex);
        }
    }

    private static long DefaultEstimateBytes(ModelId model)
    {
        try
        {
            if (File.Exists(model.Value)) return new FileInfo(model.Value).Length;
            if (Directory.Exists(model.Value))
            {
                long total = 0;
                foreach (var f in Directory.EnumerateFiles(model.Value, "*", SearchOption.AllDirectories))
                    total += new FileInfo(f).Length;
                return total;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best-effort estimate — fall through to 0.
        }
        return 0;
    }

    /// <summary>Unconditionally disposes every resident runtime that is NOT <see cref="ModelRuntime.IsPinned"/>,
    /// regardless of outstanding handles. Pinned runtimes are deliberately left untouched — the
    /// caller who pinned them (e.g. the server DI wiring's always-on configured model) owns their
    /// disposal, so this can't race a second disposal of the same underlying engine. Call at
    /// process/host shutdown only, same contract as <see cref="OpenTail.Stingray.Core.SharedModelCache.Dispose"/>.</summary>
    public void Dispose()
    {
        AdmissionWaiter[] queued;
        List<TaskCompletionSource<ModelRuntime>> pending;
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var rt in _resident.Values)
            {
                if (!rt.IsPinned) rt.Dispose();
            }
            _resident.Clear();
            queued = [.. _admissionQueue];
            _admissionQueue.Clear();
            pending = [.. _pendingLoads.Values.Select(p => p.Tcs)];
        }

        // Nothing that is waiting may be left waiting: a SingleSlot waiter behind a pinned runtime, an admission waiter and a joiner of an
        // unfinished load would otherwise depend on an event that can no longer happen. Each wakes, rechecks _disposed and throws.
        foreach (var waiter in queued) waiter.WakeSignal?.TrySetResult();
        var disposed = new ObjectDisposedException(nameof(ModelRuntimeManager));
        foreach (var load in pending) load.TrySetException(disposed);
        NotifyResidencyChanged(mayHaveFreedResources: false);
    }
}
