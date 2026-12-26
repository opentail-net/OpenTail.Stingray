#nullable enable

using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Cuda;
using OpenTail.Stingray.Engine.Packaging;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine.Runtime;

/// <summary>
/// Authoritative concrete execution resource boundary for an ExecutionPlan (§5.1 of plan).
/// Owns the active backend instances, forward pass, tokenizer, and inference engine.
/// Guarantees that once an ExecutionPlan is resolved, execution never rediscovers policy.
/// </summary>
public sealed class RuntimeInstance : IDisposable
{
    private readonly List<IDisposable> _ownedDisposables;
    private bool _disposed;

    public ExecutionPlan Plan { get; }
    public Model Model { get; }
    public IInferenceEngine Engine { get; }
    public IForwardPass ForwardPass { get; }
    public ITokenizer Tokenizer { get; }
    public CpuBackend? CpuBackend { get; }
    public CudaBackend? CudaBackend { get; }
    public VulkanBackend? VulkanBackend { get; }
    public IReadOnlyList<IDisposable> OwnedDisposables => _ownedDisposables;

    private RuntimeInstance(
        ExecutionPlan plan,
        Model model,
        IInferenceEngine engine,
        IForwardPass forwardPass,
        ITokenizer tokenizer,
        CpuBackend? cpuBackend,
        CudaBackend? cudaBackend,
        VulkanBackend? vulkanBackend,
        List<IDisposable> ownedDisposables)
    {
        Plan = plan;
        Model = model;
        Engine = engine;
        ForwardPass = forwardPass;
        Tokenizer = tokenizer;
        CpuBackend = cpuBackend;
        CudaBackend = cudaBackend;
        VulkanBackend = vulkanBackend;
        _ownedDisposables = ownedDisposables;
    }

    /// <summary>The descriptor's word on batching: the fine rule (experts, gate, compressed cache) is about the dense processor pass; Qwen4 has its own adapter.</summary>
    private static bool CanBatch(ArchitectureDescriptor descriptor, IForwardPass pass, ModelHyperparams hp, bool turboQuant) =>
        pass is Qwen4ExpForwardPass || (pass is ForwardPass ? descriptor.CanBatch(hp, turboQuant) : descriptor.SupportsContinuousBatching);

    /// <summary>
    /// Constructs a RuntimeInstance from a pre-loaded, caller-owned Model and ExecutionPlan.
    /// Strictly validates plan invariants, backend operational status, and architecture admission.
    /// Never reads execution policy from <see cref="Model.Parameters"/>.
    /// </summary>
    /// <remarks>
    /// Never disposes <paramref name="model"/>, on success or failure: <see cref="Model"/> is
    /// explicitly designed to be reused across multiple <see cref="ModelContext"/>s (and callers
    /// such as <see cref="OpenTail.Stingray.Server.InferenceEngineLoader"/> that load their own
    /// model), so disposing a caller-supplied model here on one failed construction would break
    /// every other context/caller still holding it. A caller that loaded the model itself for
    /// this one call is responsible for disposing it on failure. See <see cref="Create(ExecutionPlan)"/>
    /// for the overload that owns the model it loads.
    /// </remarks>
    public static RuntimeInstance Create(ExecutionPlan plan, Model model, IExecutionTurnGate? turnGate = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        long createStart = System.Diagnostics.Stopwatch.GetTimestamp();
        ArgumentNullException.ThrowIfNull(model);
        // A load is its own operation (its own trace), never a child of whichever request triggered it.
        using var loadScope = EngineTelemetry.StartModelLoad();
        var loadActivity = loadScope.Activity;

        if (plan.BackendPlan?.ThreadCount > 0)
        {
            SimdKernels.CpuThreads = plan.BackendPlan.ThreadCount;
        }

        // The plan is the single source of execution policy. Per-instance settings (KV, MoE, speculation, prefill, SnapKV)
        // travel as EngineSettings through ArchitectureLoadContext and the engine constructors; nothing is written to the
        // process environment. CUDA device selection is the one process-level constraint (see GpuDeviceSelection).
        try { GpuDeviceSelection.PinCudaDevice(plan.BackendPlan?.DeviceIndex ?? -1); }
        catch (InvalidOperationException ex) { throw new PlanNotExecutableException(ex.Message, ex, plan); }
        var settings = EngineSettings.FromPlan(plan);

        var effectiveHp = model.Hyperparams;
        if (plan.State?.EffectiveRopeTheta is { } ropeTheta and > 0)
        {
            effectiveHp = effectiveHp with { RopeTheta = ropeTheta };
        }

        // 1. Validate plan executability
        if (!plan.IsExecutable)
        {
            throw new PlanNotExecutableException($"Plan for model '{plan.ModelPath}' is marked as non-executable.", plan);
        }

        // 2. Validate format
        if (plan.ModelFormat == ModelFormat.SafeTensors && model.IsGguf)
        {
            throw new PlanNotExecutableException($"Plan specifies SafeTensors format, but model '{model.ModelPath}' is GGUF.", plan);
        }
        if (plan.ModelFormat == ModelFormat.Gguf && !model.IsGguf)
        {
            throw new PlanNotExecutableException($"Plan specifies GGUF format, but model '{model.ModelPath}' is not GGUF.", plan);
        }

        // 3. Validate architecture descriptor and admission
        var descriptor = ArchitectureRegistry.Find(model.Architecture)
            ?? throw new PlanNotExecutableException($"Architecture '{model.Architecture}' is not supported.", plan);

        if (!descriptor.IsUsable())
        {
            throw new PlanNotExecutableException(descriptor.GetRefusalMessage(model.Architecture), plan);
        }

        if (!string.IsNullOrEmpty(plan.Provenance?.TargetArchitecture)
            && !string.Equals(plan.Provenance.TargetArchitecture, model.Architecture, StringComparison.OrdinalIgnoreCase))
        {
            throw new PlanNotExecutableException(
                $"Plan target architecture '{plan.Provenance.TargetArchitecture}' does not match model architecture '{model.Architecture}'.", plan);
        }

        // 4. Validate backend operational availability (Zero silent fallbacks!)
        var backend = plan.BackendPlan?.Backend
            ?? (Enum.TryParse<ForwardPassBackend>(plan.Backend, true, out var b) ? b : ForwardPassBackend.Cpu);

        if (backend == ForwardPassBackend.Cuda && !CudaBackend.IsAvailable())
        {
            throw new PlanNotExecutableException("Planned CUDA backend is not operational or available on this system.", plan);
        }

        var ownedDisposables = new List<IDisposable>();
        CpuBackend? cpuBackend = null;
        CudaBackend? cudaBackend = null;
        VulkanBackend? vulkanBackend = null;
        ForwardPass? cpuDensePass = null;
        // Hoisted so the catch below can reach whatever the factory tracked even when
        // ConstructForwardPass itself threw (see the catch's comment).
        ArchitectureLoadContext? loadContext = null;

        try
        {
            // 5. Allocate required backends
            bool needsCpu = backend == ForwardPassBackend.Cpu
                || plan.ForwardPassKind is ForwardPassKind.CpuDense or ForwardPassKind.SafeTensorsCpu or ForwardPassKind.CpuHybridGdn
                || (plan.Placement != null && plan.Placement.CpuLayers > 0)
                || plan.ForwardPassKind is ForwardPassKind.CudaHybrid or ForwardPassKind.VulkanHybrid;

            if (needsCpu)
            {
                cpuBackend = new CpuBackend();
                ownedDisposables.Add(cpuBackend);
            }

            if (backend == ForwardPassBackend.Cuda
                || plan.ForwardPassKind is ForwardPassKind.CudaDense or ForwardPassKind.CudaHybrid or ForwardPassKind.CudaHybridGdn)
            {
                try
                {
                    cudaBackend = CudaBackend.Create();
                    ownedDisposables.Add(cudaBackend);
                }
                catch (Exception ex)
                {
                    throw new PlanNotExecutableException("Planned CUDA backend failed to initialize or is not operational on this system.", ex, plan);
                }
            }

            if (backend == ForwardPassBackend.Vulkan
                || plan.ForwardPassKind is ForwardPassKind.VulkanDense or ForwardPassKind.VulkanHybrid or ForwardPassKind.VulkanLayerSplit or ForwardPassKind.VulkanHybridGdn)
            {
                try
                {
                    vulkanBackend = new VulkanBackend(plan.BackendPlan?.DeviceIndex ?? -1);
                    ownedDisposables.Add(vulkanBackend);
                }
                catch (Exception ex)
                {
                    throw new PlanNotExecutableException("Planned Vulkan backend failed to initialize or is not operational on this system.", ex, plan);
                }
            }

            // 6. Allocate baseline CPU dense pass for hybrid configurations if needed
            if (plan.ForwardPassKind is ForwardPassKind.CudaHybrid or ForwardPassKind.VulkanHybrid)
            {
                if (!effectiveHp.IsHybridSsm && model.IsGguf)
                {
                    cpuDensePass = new ForwardPass(
                        model.Gguf,
                        cpuBackend ?? new CpuBackend(),
                        effectiveHp,
                        maxContextLength: plan.ContextSize,
                        prefillDequantCacheBytes: 0,
                        settings: settings);
                    ownedDisposables.Add(cpuDensePass);
                }
            }

            // 7. Construct forward pass via plan-driven ArchitectureLoadContext
            var probe = new ArchitectureProbe
            {
                Path = model.ModelPath,
                Architecture = model.Architecture,
                TensorSource = model.TensorSource,
                IsGguf = model.IsGguf,
                Gguf = model.IsGguf ? model.Gguf : null,
            };

            loadContext = new ArchitectureLoadContext
            {
                Probe = probe,
                Hyperparams = effectiveHp,
                Plan = plan,
                CpuBackend = cpuBackend,
                CudaBackend = cudaBackend,
                VulkanBackend = vulkanBackend,
                CpuDensePass = cpuDensePass,
            };

            var forwardPass = descriptor.ConstructForwardPass(loadContext);
            ownedDisposables.AddRange(loadContext.OwnedDisposables);

            // 8. Construct tokenizer
            ITokenizer tokenizer;
            if (model.IsGguf)
            {
                tokenizer = GgufTokenizer.FromGgufModel(model.Gguf);
            }
            else
            {
                var tokResult = HuggingFaceTokenizerSource.Load(model.ModelPath);
                if (!tokResult.IsUsable || tokResult.Source is null)
                {
                    throw new PlanNotExecutableException($"Failed to load tokenizer from '{model.ModelPath}'.", plan);
                }
                tokenizer = GgufTokenizer.FromSource(tokResult.Source);
            }

            var (thinkTokenId, endThinkTokenId) = tokenizer.ReasoningTokens;

            // 9. Construct inference engine
            IInferenceEngine engine;
            string name = ModelName.Of(model.ModelPath, model.Architecture);
            // The descriptor's rule was dropped on 2026-10-06 (69550a8d): a mixture-of-experts or gated model then got the batching engine, whose first
            // decode step threw and stopped the server's engine for good. As before that, such a model answers one request after the other.
            bool batching = plan.Batching?.Mode == BatchingMode.Continuous;
            if (batching && !CanBatch(descriptor, forwardPass, effectiveHp, plan.State?.TurboQuant ?? false))
            {
                batching = false;
                Console.Error.WriteLine($"[RuntimeInstance] '{model.Architecture}' cannot answer several requests in one batch here; it answers them one after the other.");
            }
            if (batching)
            {
                // qwen4exp runs under continuous batching through its adapter (one Qwen4ExpSequenceState per request, the
                // weights shared). The server never wrapped it, so STINGRAY_MAX_BATCH > 1 failed to load qwen4exp at all.
                IBatchedForwardPass? qwen4Batched = forwardPass is Qwen4ExpForwardPass q4
                    ? new Qwen4ExpBatchedForwardPass(q4, q4.Hyperparameters, settings.Speculation)
                    : null;
                if ((qwen4Batched ?? forwardPass as IBatchedForwardPass) is not IBatchedForwardPass batchedPass)
                {
                    throw new PlanNotExecutableException(
                        $"Continuous batching planned but forward pass '{forwardPass.GetType().Name}' does not implement IBatchedForwardPass.", plan);
                }
                int batchSize = plan.Batching!.MaxBatchSize > 0 ? plan.Batching.MaxBatchSize : 8;
                // The plan's chunk size (STINGRAY_PREFILL_CHUNK or the server option) was never handed to this engine, so the setting was dead;
                // 0 means "not specified" in the plan and must stay the engine's automatic size (-1), not "chunking off".
                int prefillChunk = settings.Prefill.ChunkTokens > 0 ? settings.Prefill.ChunkTokens : -1;
                // Automatic when unset: qwen4exp keeps whole sequence states (about 100 MB each, mostly recurrent state),
                // so it gets min(4 GiB, 8% of RAM) to hold a few agent conversations; other models keep the 256 MiB default.
                long prefixCacheMb = plan.Batching.PrefixCacheMb
                    ?? (forwardPass is Qwen4ExpForwardPass
                        ? Qwen4PrefixCacheMb()
                        : 256);
                long prefixCacheBytes = prefixCacheMb < 0 ? -1 : prefixCacheMb * 1024L * 1024L;
                // The plan's KV budget (STINGRAY_KV_BUDGET_MB, or the automatic value from AutomaticMemoryBudget) reached no
                // engine before 2026-12-17: the engine's kvBudgetBytes was never passed, so it always used total RAM / 2.
                long kvBudgetBytes = plan.Batching.KvBudgetMb is { } kvMb ? (kvMb < 0 ? -1 : kvMb * 1024L * 1024L) : 0;
                engine = new ContinuousBatchingEngine(batchedPass, tokenizer, name, batchSize, thinkTokenId, endThinkTokenId,
                    prefillChunkTokens: prefillChunk, prefixCacheBytes: prefixCacheBytes, kvBudgetBytes: kvBudgetBytes, turnGate: turnGate);
            }
            else
            {
                // Ownership is explicit: InferenceEngine frees its forward pass itself, then this list (backends and auxiliary
                // passes, newest first, each exactly once and never the pass it already owns). RuntimeInstance.Dispose must not repeat it.
                var engineOwned = new List<IDisposable>();
                var seen = new HashSet<IDisposable>(ReferenceEqualityComparer.Instance) { forwardPass };
                for (int i = ownedDisposables.Count - 1; i >= 0; i--)
                    if (seen.Add(ownedDisposables[i])) engineOwned.Add(ownedDisposables[i]);
                var single = new InferenceEngine(forwardPass, tokenizer, name, thinkTokenId, endThinkTokenId, settings, owned: [.. engineOwned]);
                // Several conversations held at once, with the same budget rule as the batching engine's prefix cache above.
                if (forwardPass is Qwen4ExpForwardPass)
                {
                    long conversationMb = plan.Batching?.PrefixCacheMb ?? Qwen4PrefixCacheMb();
                    single.ConversationCacheBytes = conversationMb < 0 ? long.MaxValue : conversationMb * 1024L * 1024L;
                }
                engine = single;
            }

            static long Qwen4PrefixCacheMb() => Math.Min(4096, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (1024 * 1024) * 8 / 100);

            var created = new RuntimeInstance(
                plan,
                model,
                engine,
                forwardPass,
                tokenizer,
                cpuBackend,
                cudaBackend,
                vulkanBackend,
                ownedDisposables);
            EngineTelemetry.RecordModelLoad(loadActivity, model.Architecture, plan.ForwardPassKind.ToString(), EngineTelemetry.OutcomeSuccess, System.Diagnostics.Stopwatch.GetElapsedTime(createStart).TotalSeconds, EngineTelemetry.BackendLabel(plan));
            EngineTelemetry.RecordPlacement(plan);
            if (EngineEvents.Enabled)
                EngineEvents.Emit(new(EngineEventKind.ModelLoaded, model.Architecture, Ms: System.Diagnostics.Stopwatch.GetElapsedTime(createStart).TotalMilliseconds, Detail: $"forwardPass={plan.ForwardPassKind}"));
            return created;
        }
        catch
        {
            EngineTelemetry.RecordModelLoad(loadActivity, model.Architecture, plan.ForwardPassKind.ToString(), EngineTelemetry.OutcomeError, System.Diagnostics.Stopwatch.GetElapsedTime(createStart).TotalSeconds, EngineTelemetry.BackendLabel(plan));
            DisposeOnConstructionFailure(ownedDisposables, loadContext);
            // model is caller-owned (see the Create(plan, model, ...) remarks above) — never
            // disposed here, regardless of outcome.
            throw;
        }
    }

    /// <summary>
    /// Cleans up after a failed construction inside <see cref="Create(ExecutionPlan, Model, IExecutionTurnGate?)"/>.
    /// Merges in whatever the factory tracked on <paramref name="loadContext"/> even when
    /// <c>ConstructForwardPass</c> itself threw before that method's own
    /// <c>ownedDisposables.AddRange(loadContext.OwnedDisposables)</c> ran — e.g.
    /// <c>CommonForwardPassFactory.CreateDense</c> tracks the forward pass it just built via
    /// <c>ctx.TrackDisposable()</c> before calling <c>EnableTurboQuant()</c>, so a throw inside
    /// <c>EnableTurboQuant</c> leaves that forward pass registered on <paramref name="loadContext"/>
    /// but never merged into <paramref name="ownedDisposables"/>. Disposes in reverse-dependency
    /// order: newest-constructed resources (the forward pass, and anything layered on top of it)
    /// before the backends underneath them — the same order <see cref="Dispose"/> uses for a
    /// successful construction's own teardown. Insertion order would dispose backends first,
    /// which could free a CudaBackend/VulkanBackend/CpuBackend out from under a forward pass still
    /// holding live handles into it.
    /// </summary>
    internal static void DisposeOnConstructionFailure(List<IDisposable> ownedDisposables, ArchitectureLoadContext? loadContext)
    {
        var toDispose = new List<IDisposable>(ownedDisposables);
        if (loadContext is not null)
        {
            foreach (var d in loadContext.OwnedDisposables)
                if (!toDispose.Contains(d)) toDispose.Add(d);
        }
        for (int i = toDispose.Count - 1; i >= 0; i--)
        {
            try { toDispose[i].Dispose(); } catch { }
        }
    }

    /// <summary>
    /// Loads the model from <see cref="ExecutionPlan.ModelPath"/> and creates a RuntimeInstance.
    /// This overload owns the model it loads: a failed construction disposes it, since nothing
    /// else holds a reference to a model this call loaded itself.
    /// </summary>
    public static RuntimeInstance Create(ExecutionPlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var model = Model.Load(plan.ModelPath);
        try
        {
            return Create(plan, model);
        }
        catch
        {
            try { model.Dispose(); } catch { }
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        (Engine as IDisposable)?.Dispose();

        // A batching engine that could not drain its worker must not have its pass/backends freed underneath it.
        if (Engine is ContinuousBatchingEngine { DrainedOnDispose: false })
            return;

        // InferenceEngine owns and has already freed the forward pass and every backend; releasing them again
        // would rely on accidental idempotence.
        if (Engine is InferenceEngine)
            return;

        // Batching engines own nothing: free the pass and each backend exactly once, backends last.
        var released = new HashSet<IDisposable>(ReferenceEqualityComparer.Instance);
        if (released.Add(ForwardPass))
        {
            try { ForwardPass.Dispose(); } catch { }
        }

        for (int i = _ownedDisposables.Count - 1; i >= 0; i--)
        {
            if (!released.Add(_ownedDisposables[i])) continue;
            try { _ownedDisposables[i].Dispose(); } catch { }
        }
    }
}
