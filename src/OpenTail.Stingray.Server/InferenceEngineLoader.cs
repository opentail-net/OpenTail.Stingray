#nullable enable

using OpenTail.Stingray.Core;
using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Server.SavedCaches;
using OpenTail.Stingray.Core.Grammar;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Cuda;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Packaging;
using OpenTail.Stingray.Engine.Planning;
using OpenTail.Stingray.Engine.Runtime;
using OpenTail.Stingray.Sessions;
using OpenTail.Stingray.Vision;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Server;

public static class InferenceEngineLoader
{
    /// <summary>
    /// Constructs an inference engine directly from an immutable <see cref="ExecutionPlan"/> (§5.3 of plan).
    /// Guarantees that runtime execution consumes the plan rather than rediscovering execution policy.
    /// </summary>
    public static LoadedEngine LoadFromPlan(ExecutionPlan plan, string? sessionStorageDirectory = null, IExecutionTurnGate? turnGate = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var detectedFormat = DetectModelFormat(plan.ModelPath);
        if (plan.ModelFormat != detectedFormat)
            throw new InvalidOperationException(
                $"Execution plan declares model format '{plan.ModelFormat}', but '{plan.ModelPath}' resolves as '{detectedFormat}'.");

        // Memory check before the weights are touched, same evaluator as scout/chat/run. CPU-only GGUF plans only (GPU placement is not
        // estimated). Only a KNOWN over-budget estimate refuses; STINGRAY_IGNORE_PREFLIGHT=1 loads anyway.
        if (plan.GpuLayers == 0 && detectedFormat == ModelFormat.Gguf)
        {
            var preflight = OpenTail.Stingray.Engine.Scout.LoadPreflight.EvaluateFile(plan.ModelPath, plan.ContextSize);
            bool ignore = Environment.GetEnvironmentVariable("STINGRAY_IGNORE_PREFLIGHT") == "1";
            if (!OpenTail.Stingray.Engine.Scout.LoadPreflight.ShouldProceed(preflight, ignore, out string? note))
                throw new InvalidOperationException("Not loading: " + note + " (set STINGRAY_IGNORE_PREFLIGHT=1 to override)");
        }

        var model = Model.Load(new ModelParams(plan.ModelPath)
        {
            Backend = plan.Backend,
            GpuLayerCount = plan.GpuLayers
        });

        RuntimeInstance instance;
        try
        {
            instance = RuntimeInstance.Create(plan, model, turnGate);
        }
        catch
        {
            // RuntimeInstance.Create(plan, model, ...) never disposes model itself (that overload
            // treats the model as caller-owned, since ModelContext reuses a Model across several
            // RuntimeInstance.Create calls and must not have one invalidated by another's failure).
            // This call loaded model for itself alone, so it is the one that must free it here.
            try { model.Dispose(); } catch { }
            throw;
        }
        try
        {
            return BuildLoadedEngine(plan, model, instance, sessionStorageDirectory);
        }
        catch
        {
            // Everything after RuntimeInstance.Create() succeeds (vision setup, DSpark attach) can
            // throw; nothing else holds a reference to instance/model at that point, so this is the
            // only place that can free them. instance.Dispose() frees the engine/forward pass/backends
            // it owns, but never the model (that stays the caller's job on the success path), so both
            // are disposed explicitly here.
            try { instance.Dispose(); } catch { }
            try { model.Dispose(); } catch { }
            throw;
        }
    }

    private static LoadedEngine BuildLoadedEngine(ExecutionPlan plan, Model model, RuntimeInstance instance, string? sessionStorageDirectory)
    {
        HotSessionRuntime? sessionRuntime = null;
        ColdSessionRuntime? coldSessionRuntime = null;
        if (plan.Batching?.EnableSessions == true && instance.Engine is ContinuousBatchingEngine batchingEngine)
        {
            sessionRuntime = new HotSessionRuntime(batchingEngine, instance.Tokenizer);
            if (!string.IsNullOrWhiteSpace(sessionStorageDirectory))
            {
                coldSessionRuntime = new ColdSessionRuntime(sessionRuntime, batchingEngine,
                    sessionStorageDirectory, plan.ModelFormat);
            }
        }

        string targetArch = plan.Provenance?.TargetArchitecture ?? model.Architecture;

        if (!string.IsNullOrWhiteSpace(plan.Modality?.MmprojPath) && instance.Engine is ContinuousBatchingEngine batching)
        {
            if (ArchitectureRegistry.Find(targetArch)?.ImageProjector != ImageProjectorKind.QwenVl)
                throw new InvalidOperationException(
                    $"Image input (STINGRAY_MMPROJ) in batching mode (STINGRAY_MAX_BATCH > 1) works with qwen4exp only; this model is '{targetArch}'. " +
                    "Set STINGRAY_MAX_BATCH to 1 for images.");
            if (!instance.Tokenizer.SpecialTokens.TryGetValue("<|image_pad|>", out int padId))
                throw new InvalidOperationException("The tokenizer does not define <|image_pad|>; image input cannot be placed.");
            var batchVision = QwenVlVisionModel.Open(ResolvePath(plan.Modality.MmprojPath, "mmproj projector", "STINGRAY_MMPROJ", "MmprojPath"));
            try
            {
                batching.EnableQwenImageInput(batchVision, padId);
            }
            catch
            {
                batchVision.Dispose();
                throw;
            }
        }
        else if (!string.IsNullOrWhiteSpace(plan.Modality?.MmprojPath) && instance.Engine is InferenceEngine ieVision)
        {
            var imageDescriptor = ArchitectureRegistry.Find(targetArch);
            var projector = imageDescriptor?.ImageProjector ?? ImageProjectorKind.None;
            bool qwenVision = projector == ImageProjectorKind.QwenVl;
            if (imageDescriptor?.SupportsImageInput != true && !qwenVision)
                throw new InvalidOperationException(
                    "Image input (MmprojPath / STINGRAY_MMPROJ) is only supported for architectures that declare image input (Gemma 4, Qwen4 and LFM3) " +
                    $"text models; this model's architecture is '{targetArch}'.");
            if (!qwenVision && !instance.ForwardPass.SupportsEmbeddingInput)
                throw new InvalidOperationException(
                    "MmprojPath / STINGRAY_MMPROJ is set but image input requires a forward pass that accepts " +
                    "precomputed-embedding input: CPU (NGpuLayers=0) or a supported full CUDA offload " +
                    $"(NGpuLayers=-1 when the planner fits every layer in VRAM). The configured pass ({instance.ForwardPass.GetType().Name}) does not support it.");

            var mmprojPath = ResolvePath(plan.Modality.MmprojPath, "mmproj projector", "STINGRAY_MMPROJ", "MmprojPath");
            if (projector == ImageProjectorKind.MuseGlimmer)
            {
                var embedder = new MuseGlimmerVisionEmbedder(mmprojPath);
                try
                {
                    var specials = instance.Tokenizer.SpecialTokens;
                    if (embedder.EmbeddingDim != model.EmbeddingLength ||
                        !specials.TryGetValue(embedder.ImageOpenMarker, out int open) ||
                        !specials.TryGetValue(embedder.ImageCloseMarker, out int close) ||
                        !specials.TryGetValue(embedder.PlaceholderMarker, out int placeholder))
                        throw new InvalidOperationException("Muse-Glimmer requires matching projection width and image markers.");
                    ieVision.EnableImageInput(embedder, open, close, placeholder);
                }
                catch
                {
                    embedder.Dispose();
                    throw;
                }
                if (embedder.SupportsVideo && instance.Tokenizer.SpecialTokens.TryGetValue("<|video|>", out int video) &&
                    instance.Tokenizer.SpecialTokens.ContainsKey("<|vid_start|>") &&
                    instance.Tokenizer.SpecialTokens.ContainsKey("<|vid_end|>") &&
                    instance.Tokenizer.SpecialTokens.ContainsKey("<|vid_frame_separator|>"))
                    ieVision.EnableMuseVideoInput(video);
            }
            else if (projector == ImageProjectorKind.Lfm3Vl)
            {
                var embedder = new Lfm3VisionEmbedder(mmprojPath);
                try
                {
                    if (embedder.EmbeddingDim != model.EmbeddingLength)
                        throw new InvalidOperationException("LFM3 projector width does not match the text model.");
                    var specials = instance.Tokenizer.SpecialTokens;
                    if (!specials.TryGetValue(embedder.ImageOpenMarker, out int open)
                        || !specials.TryGetValue(embedder.ImageCloseMarker, out int close)
                        || !specials.TryGetValue(embedder.PlaceholderMarker, out int placeholder))
                        throw new InvalidOperationException("The LFM3 tokenizer lacks the required vision markers.");
                    ieVision.EnableImageInput(embedder, open, close, placeholder);
                }
                catch
                {
                    embedder.Dispose();
                    throw;
                }
                if (imageDescriptor?.SupportsAudioInput == true)
                {
                    var specials = instance.Tokenizer.SpecialTokens;
                    if (model.EmbeddingLength != 2048 ||
                        !specials.TryGetValue("<|vision_start|>", out int open) ||
                        !specials.TryGetValue("<|vision_end|>", out int close) ||
                        !specials.TryGetValue("<|audio|>", out int placeholder))
                        throw new InvalidOperationException("LFM3 audio requires a 2048-wide model and the audio span markers.");
                    var audioEncoder = Lfm3AudioEncoder.Open(mmprojPath);
                    try
                    {
                        var mel = new Lfm3MelExtractor();
                        ieVision.EnableAudioInput(samples =>
                        {
                            float[] features = mel.Extract(samples, out int frames);
                            float[] soft = audioEncoder.Forward(features, frames, out int rows);
                            return (soft, rows);
                        }, audioEncoder, open, close, placeholder, 2048);
                    }
                    catch
                    {
                        audioEncoder.Dispose();
                        throw;
                    }
                    if (specials.TryGetValue("<|video|>", out int videoPlaceholder))
                        ieVision.EnableLfm3VideoInput(videoPlaceholder);
                    using var speechProjector = GgufModel.Open(mmprojPath);
                    if (instance.ForwardPass is ForwardPass && speechProjector.GetMetadata("clip.gen.audio.projector_type", "") == "lfm3a_gen")
                        ieVision.Lfm3SpeechProjectorPath = mmprojPath;
                }
            }
            else if (qwenVision)
            {
                var specials = instance.Tokenizer.SpecialTokens;
                if (!specials.TryGetValue("<|vision_start|>", out int qOpen) || !specials.TryGetValue("<|vision_end|>", out int qClose)
                    || !specials.TryGetValue("<|image_pad|>", out int qPad))
                    throw new InvalidOperationException(
                        "The qwen4exp tokenizer does not define <|vision_start|>, <|vision_end|> and <|image_pad|>; image input cannot be placed.");
                var qwenModel = QwenVlVisionModel.Open(mmprojPath);
                try
                {
                    ieVision.EnableQwenImageInput(qwenModel, qOpen, qClose, qPad);
                }
                catch
                {
                    qwenModel.Dispose();
                    throw;
                }
            }
            else
            {
                var visionModel = VisionModel.Open(mmprojPath);
                try
                {
                    var visionEmbedder = new GemmaUvVisionEmbedder(visionModel);
                    int imgOpen = instance.Tokenizer.SpecialTokens.TryGetValue("<|image>", out var o) ? o : 255999;
                    int imgClose = instance.Tokenizer.SpecialTokens.TryGetValue("<image|>", out var c) ? c : 258882;
                    int imgPlaceholder = instance.Tokenizer.SpecialTokens.TryGetValue("<|image|>", out var p) ? p : 258880;
                    ieVision.EnableImageInput(visionEmbedder, visionModel, imgOpen, imgClose, imgPlaceholder);
                }
                catch
                {
                    visionModel.Dispose();
                    throw;
                }
            }
        }

        if (plan.Speculation is { DSparkEnabled: true } && !string.IsNullOrWhiteSpace(plan.Speculation.DSparkModelPath) && instance.Engine is InferenceEngine ieDspark && model.IsGguf)
        {
            AttachDSpark(ieDspark, instance.ForwardPass, plan.Speculation, instance.OwnedDisposables.ToList());
        }

        var chatTemplate = (instance.Tokenizer as GgufTokenizer)?.ChatTemplate;
        var grammarVocab = new GrammarVocabulary(instance.Tokenizer);
        var toolBoundaryMarkers = ToolCallAdapterRegistry.Get(targetArch).ToolBoundaryStopMarkers;
        var toolBoundaryStopTokenIds = toolBoundaryMarkers
            .Select(m => instance.Tokenizer.SpecialTokens.TryGetValue(m, out int id) ? id : -1)
            .Where(id => id > 0)
            .Distinct()
            .ToArray();

        var runtimeRes = DescribeRuntime(instance.ForwardPass, plan.ModelFormat) with { GpuLayers = plan.GpuLayers, DeviceIndex = plan.BackendPlan?.DeviceIndex };
        long? gpuWeightBytes = plan.Placement is null ? null : PlannedAcceleratorBytes(plan);
        // Measured, not planned: device-local bytes the Vulkan backend this instance owns holds now that the load has completed.
        // CUDA has no live figure here (no measurement path), so it stays null, as does any non-accelerator engine.
        long? liveAcceleratorBytes = runtimeRes.Backend == "vulkan" ? instance.VulkanBackend?.LiveDeviceLocalBytes : null;
        var engine = instance.Engine is ContinuousBatchingEngine cbe
            ? new OwnedDisposableEngine(cbe, instance)
            : instance.Engine;

        return new LoadedEngine(
            engine,
            targetArch,
            chatTemplate,
            toolBoundaryStopTokenIds,
            grammarVocab,
            instance.Tokenizer,
            sessionRuntime,
            coldSessionRuntime,
            instance.ForwardPass is ForwardPass cpuFwd ? cpuFwd.GetBatchedPrefillCapability() : null,
            runtimeRes,
            gpuWeightBytes,
            instance,
            liveAcceleratorBytes,
            model.IsGguf ? ModelSamplingDefaults.FromMetadata(model.Gguf.Metadata) : null);
    }

    private static ModelFormat DetectModelFormat(string modelPath) =>
        Directory.Exists(modelPath)
        || modelPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
        || modelPath.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase)
            ? ModelFormat.SafeTensors
            : ModelFormat.Gguf;

    /// <summary>
    /// Opens the model referenced by <paramref name="opts"/>, resolves execution policy via
    /// <see cref="ExecutionPlanner"/> into an immutable <see cref="ExecutionPlan"/>, and constructs
    /// the runtime via <see cref="LoadFromPlan(ExecutionPlan, string)"/>.
    /// </summary>
    public static LoadedEngine Load(OpenTailStingrayServerOptions opts)
    {
        if (opts.MinBatchBlas > 0)
            SimdKernels.MinBatchForBlas = opts.MinBatchBlas;
        if (opts.CpuThreads > 0)
            SimdKernels.CpuThreads = opts.CpuThreads;

        var plan = BuildPlan(opts);
        return LoadFromPlan(plan, opts.SessionStorageDirectory, opts.ExecutionTurnGate);
    }

    /// <summary>
    /// The execution plan <see cref="Load"/> would run for <paramref name="opts"/>: opens the model package (metadata only, no weights are read) and runs the
    /// pure <see cref="ExecutionPlanner"/>. <see cref="Load"/> and the pre-load resource estimate (<see cref="EstimateAcceleratorBytes"/>) both go through it,
    /// so an estimate and the load it predicts cannot disagree about what was asked for.
    /// </summary>
    internal static ExecutionPlan BuildPlan(OpenTailStingrayServerOptions opts)
    {
        var modelPath = ResolvePath(opts.ModelPath, "model", "STINGRAY_MODEL", "ModelPath");

        bool isPackage = Directory.Exists(modelPath)
            || modelPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
            || modelPath.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase);

        if (opts.EnableSessions && isPackage)
            throw new InvalidOperationException(
                "EnableSessions currently supports only the proven CPU-dense GGUF lane; " +
                "SafeTensors session/cache conformance is not available yet.");

        IModelPackage package = isPackage
            ? SafeTensorsModelPackage.Open(modelPath)
            : LooseGgufModelPackage.Open(modelPath);

        var modelDesc = ModelDescription.FromPackage(package);
        // A CPU-pinned load never uses an accelerator, so it skips the Vulkan/CUDA probe (which creates and destroys a device).
        var capabilities = BackendCapabilities.Detect(noGpuProbe: opts.Backend == ServerBackend.Cpu);

        // Companion bytes beside the chat model (plan 7.5): the image checkpoint and the files its family needs beside it, and the
        // default transcription model that the voice route keeps resident. Both come from configuration or the install, not from a
        // load, because the automatic budgets are derived here, before either model's first request.
        var companions = new HostMemoryLedger();
        companions.Register("image", ServerImageGenerator.FootprintBytes(opts.ImageModelPath));
        companions.Register("transcribe", InstalledWhisperPipelineProvider.ResidentBytes());
        var request = new ExecutionRequest
        {
            ModelPath = modelPath,
            Goal = "balanced",
            PinnedBackend = opts.Backend switch
            {
                ServerBackend.Cuda => "cuda",
                ServerBackend.Vulkan => "vulkan",
                ServerBackend.Cpu => "cpu",
                _ => "auto"
            },
            PinnedGpuLayers = opts.NGpuLayers != -1 ? opts.NGpuLayers : (int?)null,
            PinnedContextSize = opts.ContextSize > 0 ? opts.ContextSize : null,
            PinnedKvDtype = opts.KvType,
            TurboQuant = opts.TurboQuant,
            TurboQuantMode = opts.TqMode ?? "auto",
            FlashAttention = true,
            ThreadCount = opts.CpuThreads,
            BatchingMode = (opts.MaxBatchSize > 1 || opts.EnableSessions) ? BatchingMode.Continuous : BatchingMode.Sequential,
            MaxBatchSize = opts.MaxBatchSize > 0 ? opts.MaxBatchSize : 1,
            EnableSessions = opts.EnableSessions,
            PrefixCacheMb = opts.PrefixCacheMb,
            // 0 means automatic (the planner derives it); negative unlimited; positive explicit MiB.
            KvBudgetMb = opts.KvBudgetMb != 0 ? opts.KvBudgetMb : null,
            ChatWeightBytes = File.Exists(modelPath) ? new FileInfo(modelPath).Length : 0,
            CompanionReservedBytes = companions.ReservedBytes,
            // Saved caches on disk: the automatic prefix cache is raised to hold them, so they load after a restart (plan 7.5).
            SavedCacheBytes = SavedCacheStore.OnDiskBytes(opts),
            DSparkModelPath = !string.IsNullOrWhiteSpace(opts.DSparkModelPath)
                ? opts.DSparkModelPath
                : Environment.GetEnvironmentVariable("STINGRAY_DSPARK_MODEL"),
            MmprojPath = opts.MmprojPath,
            DSparkPlace = opts.DSparkPlace,
            // The server never silently drops a configured head: required only when one is configured. Required
            // unconditionally, the planner refused every request ("--spec-type dspark requires --dspark-model").
            // Local investigation only: the same diagnostic switch that bypasses the text-generation allowlist also lets the
            // planner execute an un-admitted architecture. Never set in a served or production context.
            AllowUnverifiedArchitecture = Environment.GetEnvironmentVariable("STINGRAY_DIAGNOSTIC_ALLOW_UNSUPPORTED_ARCH") == "1",
            DSparkRequired = !string.IsNullOrWhiteSpace(opts.DSparkModelPath)
                || !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("STINGRAY_DSPARK_MODEL")),
            CpuMoe = opts.CpuMoe,
            GpuMoePrefill = opts.GpuMoePrefill,
            MoeWarmPin = opts.MoeWarmPin,
            MoeWarmPinAfter = opts.MoeWarmPinAfter > 0 ? (int)opts.MoeWarmPinAfter : null,
            MoePredictPrefetch = opts.MoePredictPrefetch ? null : false,
            PrefillChunkTokens = opts.PrefillChunkTokens > 0 ? opts.PrefillChunkTokens : null,   // 0 and -1 leave the engine's automatic size
            ExpertStatsPath = string.IsNullOrEmpty(opts.ExpertStatsPath) ? null : opts.ExpertStatsPath,
        };

        return ExecutionPlanner.Plan(modelDesc, ExecutionRequestEnvironment.ApplyTo(request), capabilities);
    }

    /// <summary>
    /// What a plan expects to put on an accelerator: the weights it places there PLUS the KV cache and scratch for the configured context. The weight figure
    /// alone left the KV out (112 MiB for Qwen3-0.6B at context 512, about 54 MiB of KV and recurrent state for Qwen3.5-0.8B), so an admission decision made on it
    /// was too optimistic. One function feeds both the pre-load candidate estimate and the figure the loaded runtime records, so the two stay comparable.
    /// A lower bound on what the device holds, not an exact count: on Vulkan the output head is dequantised to F32 (Q4_K, Q6_K and Q3_K stay raw), which the
    /// planner's facts do not model yet (plan 6 F2); CUDA keeps Q8_0 raw, so that correction cannot be made backend-neutrally.
    /// </summary>
    internal static long PlannedAcceleratorBytes(ExecutionPlan plan)
    {
        if (plan.Placement is not { } placement) return 0;
        if (plan.Memory is not { } memory) return placement.GpuWeightBytes;
        long withKv = (long)Math.Ceiling(memory.EstimatedVramMb * 1048576.0) + memory.ScratchBytes;
        return Math.Max(placement.GpuWeightBytes, withKv);
    }

    /// <summary>
    /// Bytes the plan for <paramref name="opts"/> expects to put on an accelerator (<see cref="PlannedAcceleratorBytes"/>), the figure the model manager hands to
    /// <see cref="IResourceBudget.EstimateAdmission"/> before it loads anything. 0 for a CPU-only plan, and 0 when no estimate can be made (the model is
    /// missing or unreadable): an unknown size is not grounds to refuse a model, and the load itself reports the real error. Same quantity the loaded
    /// runtime records afterwards, so the candidate and the resident figures are comparable.
    /// </summary>
    internal static long EstimateAcceleratorBytes(OpenTailStingrayServerOptions opts, Func<OpenTailStingrayServerOptions, ExecutionPlan>? buildPlan = null) =>
        EstimateAcceleratorPlacement(opts, buildPlan).Bytes;

    /// <summary>
    /// <see cref="EstimateAcceleratorBytes"/> together with the backend and device the plan puts those bytes on, so admission compares them with that
    /// device's capacity and with what else already sits there. The target is null when the bytes are 0 (a CPU plan, or no estimate).
    /// </summary>
    internal static (long Bytes, AcceleratorTarget? Target) EstimateAcceleratorPlacement(
        OpenTailStingrayServerOptions opts, Func<OpenTailStingrayServerOptions, ExecutionPlan>? buildPlan = null)
    {
        try
        {
            var plan = buildPlan is null ? BuildPlan(opts) : buildPlan(opts);
            long bytes = PlannedAcceleratorBytes(plan);
            if (bytes <= 0) return (0, null);
            string? backend = plan.BackendPlan?.Backend switch { ForwardPassBackend.Cuda => "cuda", ForwardPassBackend.Vulkan => "vulkan", _ => null };
            return (bytes, AcceleratorTarget.From(backend, plan.BackendPlan?.DeviceIndex));
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ArgumentException or NotSupportedException or InvalidDataException)
        {
            return (0, null);
        }
    }

    // ── DSpark draft head (docs/dspark-plan.md Phase 6, PR #413) ─────────────
    /// <summary>
    /// Execution-only: loads the draft head and attaches it exactly as the plan recorded. Placement (GPU/CPU/off)
    /// was decided by <see cref="ExecutionPlanner"/>; nothing here consults TierPlanner or DSparkPlacementPlanner,
    /// and a plan that cannot be honoured fails loudly instead of being re-planned.
    /// </summary>
    private static void AttachDSpark(InferenceEngine ie, IForwardPass fwd, SpeculationPlan spec, List<IDisposable> owned)
    {
        if (!spec.DSparkEnabled || spec.DSparkPlacement == DSparkPlacement.Off)
            throw new InvalidOperationException(
                "DSpark was configured (STINGRAY_DSPARK_MODEL / DSparkModelPath) but placement " +
                $"resolved to Off — {spec.DSparkPlacementReason}. Free resources, pass DSparkPlace=cpu/gpu " +
                "explicitly, or unset the head.");
        if (!fwd.SupportsHiddenTaps)
            throw new InvalidOperationException(
                "DSpark requires a tap-capable dense forward pass (CPU, NGpuLayers=0, or full " +
                "CUDA offload, NGpuLayers=-1 with every layer fitting VRAM; no MoE / Gemma-4 / TurboQuant / SnapKV). " +
                $"The configured pass ({fwd.GetType().Name}) can't capture hidden taps.");

        string stPath = spec.DSparkModelPath!;
        if (Directory.Exists(stPath)) stPath = Path.Combine(stPath, "model.safetensors");
        string cfgPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(stPath))!, "config.json");
        var cfg = DSparkConfig.FromJsonFile(cfgPath);

        CudaBackend? cuda = null;
        if (spec.DSparkPlacement == DSparkPlacement.Gpu)
        {
            foreach (var d in owned)
                if (d is CudaBackend cb) { cuda = cb; break; }
            if (fwd is not CudaForwardPass || cuda is null)
                throw new InvalidOperationException(
                    "The plan places the DSpark draft on GPU but the runtime has no full-CUDA target backend.");
        }

        Console.Error.WriteLine($"[InferenceEngine] DSpark placement: {spec.DSparkPlacement} — {spec.DSparkPlacementReason}");
        fwd.EnableHiddenTaps(cfg.TargetLayerIds);
        using var st = SafetensorsLoader.Open(stPath);
        IDSparkDraft draft = spec.DSparkPlacement == DSparkPlacement.Gpu
            ? new CudaDSparkDraftModel(cfg, st, cuda!, fwd.MaxSeqLen)
            : new DSparkDraftModel(cfg, st, fwd.MaxSeqLen);
        try
        {
            ie.AttachDSparkDraft(draft);
        }
        catch
        {
            draft.Dispose();
            throw;
        }
        Console.Error.WriteLine(
            $"[InferenceEngine] DSpark draft attached: {cfg.NumLayers}L block-{cfg.BlockSize} " +
            $"({spec.DSparkPlacement}) from {stPath}");
    }

    private static ServerRuntimeResolution DescribeRuntime(IForwardPass forwardPass, ModelFormat format)
    {
        (string backend, string route) = forwardPass switch
        {
            ForwardPass => ("cpu", "cpu-dense"),
            HybridGdnForwardPass => ("cpu", "cpu-hybrid-gdn"),
            CudaForwardPass => ("cuda", "cuda-full"),
            CudaHybridForwardPass => ("cuda", "cuda-hybrid"),
            CudaHybridGdnForwardPass => ("cuda", "cuda-hybrid-gdn"),
            GpuForwardPass => ("vulkan", "vulkan-full"),
            HybridForwardPass => ("vulkan", "vulkan-hybrid"),
            VulkanHybridGdnForwardPass => ("vulkan", "vulkan-hybrid-gdn"),
            _ => ("unknown", forwardPass.GetType().Name),
        };
        return new ServerRuntimeResolution(backend, route, format.ToString().ToLowerInvariant(), forwardPass.MaxSeqLen);
    }

    private static bool PathExists(string p) => File.Exists(p) || Directory.Exists(p);

    private static string ResolvePath(string? path, string what, string envVar, string configKey)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new InvalidOperationException(
                $"OpenTailStingrayServerOptions.{configKey} ({what} path) is required. " +
                $"Set it via Configure(o => o.{configKey} = ...) or the {envVar} environment variable.");

        if (Path.IsPathRooted(path) && PathExists(path))
            return path;

        if (PathExists(path))
            return Path.GetFullPath(path);

        var candidates = new List<string>
        {
            Path.Combine(Directory.GetCurrentDirectory(), path),
            Path.Combine(AppContext.BaseDirectory, path),
        };
        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        for (int i = 0; i < 5 && dir is not null; i++, dir = dir.Parent)
            candidates.Add(Path.Combine(dir.FullName, path));

        var resolved = candidates.FirstOrDefault(PathExists);
        if (resolved is not null) return resolved;

        throw new InvalidOperationException(
            $"{char.ToUpperInvariant(what[0])}{what[1..]} file not found: '{path}'. " +
            $"Set OpenTailStingrayServerOptions.{configKey}, the {envVar} environment variable, " +
            $"or the OpenTail.Stingray:{configKey} configuration key.");
    }
}

internal sealed class OwnedDisposableEngine(IInferenceEngine inner, RuntimeInstance owner)
    : IInferenceEngine, IContinuousBatchingObservability, ISavedPrefixStateHost, IDisposable
{
    private IContinuousBatchingObservability? Batching => inner as IContinuousBatchingObservability;

    // Saved document caches (/v1/caches) reach the batching engine through this wrapper; without the forwarding every cache
    // route answered 501 on a real server (found by the live Qwen4 run, 2026-12-12).
    private ISavedPrefixStateHost? Saved => inner as ISavedPrefixStateHost;
    public bool SupportsSavedPrefixStates => Saved?.SupportsSavedPrefixStates ?? false;
    public Task<SavedPrefixState?> ExportPrefixStateAsync(string prefixText, CancellationToken ct = default) =>
        Saved?.ExportPrefixStateAsync(prefixText, ct) ?? Task.FromResult<SavedPrefixState?>(null);
    public Task<bool> ImportPrefixStateAsync(SavedPrefixState state, CancellationToken ct = default) =>
        Saved?.ImportPrefixStateAsync(state, ct) ?? throw new NotSupportedException("This engine cannot load saved states.");
    public Task<bool> ReleasePrefixStateAsync(IReadOnlyList<int> tokens, CancellationToken ct = default) =>
        Saved?.ReleasePrefixStateAsync(tokens, ct) ?? Task.FromResult(false);
    public string ModelId             => inner.ModelId;
    public int QueueDepth             => inner.QueueDepth;
    public int ActiveRequests         => inner.ActiveRequests;
    // Forwarded, not defaulted: the interface default would report every loaded engine as healthy.
    public bool HasFailed             => inner.HasFailed;
    public bool PrefixCacheEnabled    => inner.PrefixCacheEnabled;
    public long PrefillTokensReused   => inner.PrefillTokensReused;
    public bool IsContinuousBatching => Batching?.IsContinuousBatching ?? false;
    public int PrefillChunkTokens => Batching?.PrefillChunkTokens ?? 0;
    public long KvTokenBudget => Batching?.KvTokenBudget ?? 0;
    public long CommittedKvTokens => Batching?.CommittedKvTokens ?? 0;
    public long PrefixCacheBudgetBytes => Batching?.PrefixCacheBudgetBytes ?? 0;
    public long PrefixCacheUsedBytes => Batching?.PrefixCacheUsedBytes ?? 0;
    public int PrefixCacheEntries => Batching?.PrefixCacheEntries ?? 0;
    public long PrefixCacheHits => Batching?.PrefixCacheHits ?? 0;
    public long PrefixCacheMisses => Batching?.PrefixCacheMisses ?? 0;
    public long PrefixCacheEvictions => Batching?.PrefixCacheEvictions ?? 0;
    public long BatchedArgmaxSteps => Batching?.BatchedArgmaxSteps ?? 0;
    public long BatchedFullLogitsSteps => Batching?.BatchedFullLogitsSteps ?? 0;
    public long BatchedArgmaxSequences => Batching?.BatchedArgmaxSequences ?? 0;
    public long BatchedFullLogitsSequences => Batching?.BatchedFullLogitsSequences ?? 0;

    public IAsyncEnumerable<GenerateChunk> GenerateChunksAsync(
        string prompt, SamplingParams sp, CancellationToken ct = default, string? canonicalHistoryPrefix = null)
        => inner.GenerateChunksAsync(prompt, sp, ct, canonicalHistoryPrefix);

    public bool SupportsImageInput => inner.SupportsImageInput;
    public bool SupportsVideoInput => inner.SupportsVideoInput;
    public bool UsesLfm3VideoInput => inner.UsesLfm3VideoInput;
    public bool UsesMuseVideoInput => inner.UsesMuseVideoInput;
    public bool SupportsAudioInput => inner.SupportsAudioInput;

    public IAsyncEnumerable<GenerateChunk> GenerateAudioChunksAsync(
        string prompt, IReadOnlyList<float[]> audio, IReadOnlyList<byte[]> images, SamplingParams sp, CancellationToken ct = default)
        => inner.GenerateAudioChunksAsync(prompt, audio, images, sp, ct);

    public IAsyncEnumerable<GenerateChunk> GenerateImageChunksAsync(
        string prompt, IReadOnlyList<byte[]> imageBytes, SamplingParams sp, CancellationToken ct = default)
        => inner.GenerateImageChunksAsync(prompt, imageBytes, sp, ct);

    public IAsyncEnumerable<GenerateChunk> GenerateVideoChunksAsync(
        string prompt, IReadOnlyList<QwenVideoInput> videos, SamplingParams sp, CancellationToken ct = default)
        => inner.GenerateVideoChunksAsync(prompt, videos, sp, ct);

    // Forwarded, not defaulted: the interface's no-op default would silently skip the context check for every loaded model.
    public void CheckPromptFitsContext(string prompt) => inner.CheckPromptFitsContext(prompt);

    // RuntimeInstance is the single owner: it disposes the engine, applies the drain guard, then frees backends once.
    public void Dispose() => owner.Dispose();
}
