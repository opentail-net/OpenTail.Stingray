using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class ForwardPassSelectionTests
{
    public static TheoryData<string, ForwardPassRequest, ForwardPassKind?, string?> MatrixCases => new()
    {
        { "Safetensors-supported", new() { IsSafeTensors = true }, ForwardPassKind.SafeTensorsCpu, null },
        { "Safetensors-profile-refusal", new() { IsSafeTensors = true, PackageSupported = false }, null, "Model package is not supported by its SafeTensors profile." },
        { "Safetensors-gpu-refusal", new() { IsSafeTensors = true, IsSafeTensorsGpuRequested = true }, null, "GPU offload is not yet supported for SafeTensors packages." },
        { "Safetensors-tq-refusal", new() { IsSafeTensors = true, TurboQuant = true }, null, "--tq (TurboQuant) is not supported for SafeTensors packages." },
        { "Safetensors-draft-refusal", new() { IsSafeTensors = true, IsSafeTensorsDraftRequested = true }, null, "Speculative decoding is not supported for SafeTensors packages." },
        { "Safetensors-dspark-refusal", new() { IsSafeTensors = true, IsSafeTensorsDSparkRequested = true }, null, "DSpark is not supported for SafeTensors packages." },
        { "unsupported-architecture-refusal", new() { Architecture = "unverified", ArchitectureSupported = false, ArchitectureRefusal = "architecture denied" }, null, "architecture denied" },
        { "unsupported-architecture-override", new() { Architecture = "unverified", ArchitectureSupported = false, AllowUnverifiedArchitecture = true }, ForwardPassKind.CpuDense, null },
        { "cpu-dense", new(), ForwardPassKind.CpuDense, null },
        { "cpu-hybrid-gdn", new() { IsHybridSsm = true }, ForwardPassKind.CpuHybridGdn, null },
        { "cuda-hybrid-gdn", new() { IsHybridSsm = true, GpuLayers = -1, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.CudaHybridGdn, null },
        { "vulkan-hybrid-gdn", new() { IsHybridSsm = true, GpuLayers = -1, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.VulkanHybridGdn, null },
        { "rwkv-cpu", new() { Architecture = "rwkv7", GpuLayers = -1, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.RwkvCpu, null },
        { "rwkv-tq-refusal-cli", new() { Architecture = "rwkv6", TurboQuant = true }, null, "rwkv6 is recurrent (no KV cache) and supports neither TurboQuant nor speculative decoding." },
        { "rwkv-spec-refusal-cli", new() { Architecture = "rwkv7", HasDraftModel = true }, null, "rwkv7 is recurrent (no KV cache) and supports neither TurboQuant nor speculative decoding." },
        { "gpt-oss-cpu", new() { Architecture = "gpt-oss" }, ForwardPassKind.GptOssCpu, null },
        { "gpt-oss-vulkan", new() { Architecture = "gpt-oss", GpuLayers = -1, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.GptOssVulkan, null },
        { "gpt-oss-cuda-cli-fallback", new() { Architecture = "gpt-oss", GpuLayers = -1, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.GptOssCpu, null },
        { "gpt-oss-cuda-server-fallback", new() { Architecture = "gpt-oss", GpuLayers = -1, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.GptOssCpu, null },
        { "gpt-oss-spec-refusal", new() { Architecture = "gpt-oss", HasDraftModel = true }, null, "gpt-oss runs on its own CPU forward pass, which supports neither TurboQuant nor speculative decoding." },
        { "deepseek2-mla-vulkan", new() { Architecture = "deepseek2", KvLoraRank = 1, HasMlaTensors = true, GpuLayers = -1, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.DeepSeek2Vulkan, null },
        { "deepseek2-mla-cuda-fallback", new() { Architecture = "deepseek2", KvLoraRank = 1, HasMlaTensors = true, GpuLayers = -1, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.CpuDense, null },
        { "deepseek2-mla-server-auto", new() { Architecture = "deepseek2", KvLoraRank = 1, HasMlaTensors = true, GpuLayers = -1, Backend = ForwardPassBackend.Auto }, ForwardPassKind.DeepSeek2Vulkan, null },
        { "deepseek2-mla-cli-spec-divergence", new() { Architecture = "deepseek2", KvLoraRank = 1, HasMlaTensors = true, GpuLayers = -1, PlannedGpuLayers = 2, NumLayers = 4, Backend = ForwardPassBackend.Vulkan, HasDraftModel = true }, ForwardPassKind.VulkanHybrid, null },
        { "unsupported-gpu-to-cpu", new() { GpuLayers = -1, Backend = ForwardPassBackend.Vulkan, UnsupportedGpuPath = true, HasCpuHybridGdnPass = true }, ForwardPassKind.CpuHybridGdn, null },
        { "cuda-partial-unsupported-to-cpu", new() { GpuLayers = 2, NumLayers = 4, Backend = ForwardPassBackend.Cuda, UnsupportedPartialCudaPath = true }, ForwardPassKind.CpuDense, null },
        { "cuda-dense", new() { GpuLayers = -1, PlannedGpuLayers = 4, NumLayers = 4, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.CudaDense, null },
        { "cuda-hybrid", new() { GpuLayers = 2, NumLayers = 4, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.CudaHybrid, null },
        { "vulkan-dense", new() { GpuLayers = -1, PlannedGpuLayers = 4, NumLayers = 4, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.VulkanDense, null },
        { "vulkan-hybrid", new() { GpuLayers = 2, NumLayers = 4, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.VulkanHybrid, null },
        { "vulkan-layer-split", new() { GpuLayers = 2, NumLayers = 4, Backend = ForwardPassBackend.Vulkan, UnsupportedPartialVulkanPath = true }, ForwardPassKind.VulkanLayerSplit, null },
        { "vulkan-large-moe-split-cap", new() { GpuLayers = -1, PlannedGpuLayers = 12, NumLayers = 16, Backend = ForwardPassBackend.Vulkan, IsMoE = true, LayerSplitOnly = true, AutoPlan = true, LayerSplitOnlyLargeMoe = true }, ForwardPassKind.VulkanLayerSplit, null },
        { "muse-glimmer-cuda-fallback", new() { Architecture = "muse-glimmer", GpuLayers = -1, PlannedGpuLayers = 1, Backend = ForwardPassBackend.Cuda }, ForwardPassKind.CpuDense, null },
        { "muse-glimmer-vulkan-fallback", new() { Architecture = "muse-glimmer", GpuLayers = -1, PlannedGpuLayers = 1, Backend = ForwardPassBackend.Vulkan }, ForwardPassKind.CpuDense, null },
        { "cli-hybrid-tq-refusal", new() { IsHybridSsm = true, TurboQuant = true }, null, "TurboQuant is not supported for hybrid GDN models (no KV cache on GDN layers)." },
        { "server-hybrid-tq-refusal", new() { IsHybridSsm = true, TurboQuant = true }, null, "TurboQuant is not supported for hybrid GDN models (no KV cache on GDN layers)." },
        { "cli-hybrid-spec-refusal", new() { IsHybridSsm = true, HasDraftModel = true }, null, "Speculative decoding is not supported for hybrid GDN models (GDN state is destructively updated and cannot be rewound)." },
        { "tq-unknown-mode-cli", new() { TurboQuantMode = "other" }, null, "Unknown --tq-mode value 'other'. Expected one of: auto, lloydmax, kvarn." },
        { "tq-explicit-kvarn-without-enable", new() { TurboQuantMode = "kvarn" }, null, "--tq-mode kvarn requires --tq." },
        { "tq-lloydmax-bad-head-cli", new() { TurboQuant = true, TurboQuantMode = "lloydmax", HeadDim = 64 }, null, "TurboQuant requires head dimension 128 or 256; this model has head dim 64. Remove --tq to run without KV compression." },
        { "tq-kvarn-bad-head", new() { TurboQuant = true, TurboQuantMode = "kvarn", HeadDim = 6 }, null, "--tq-mode kvarn requires a power-of-2 head dimension in [8, 1024]; this model has head dim 6." },
        { "tq-kvarn-snapkv-cli", new() { TurboQuant = true, TurboQuantMode = "kvarn", KVarNSnapKvBlocked = true }, null, "--tq-mode kvarn does not compose with SnapKV eviction yet (issue #180 follow-up); unset STINGRAY_SNAPKV_BUDGET." },
        { "tq-kvarn-vulkan-cli", new() { TurboQuant = true, TurboQuantMode = "kvarn", Backend = ForwardPassBackend.Vulkan, GpuLayers = -1 }, null, "--tq-mode kvarn is not supported on the Vulkan backend; use --backend cuda -g -1 (full offload) or -g 0 (CPU)." },
        { "tq-kvarn-cuda-unavailable", new() { TurboQuant = true, TurboQuantMode = "kvarn", GpuLayers = -1, Backend = ForwardPassBackend.Cuda, CudaAvailable = false }, null, "--tq-mode kvarn with GPU offload requires a CUDA device (issue #180 Task 5a); use -g 0 for the CPU path." },
        { "tq-kvarn-moe-cuda", new() { TurboQuant = true, TurboQuantMode = "kvarn", GpuLayers = -1, Backend = ForwardPassBackend.Cuda, CudaAvailable = true, IsMoE = true, KVarNCudaMoeBlocked = true }, null, "--tq-mode kvarn on CUDA supports dense models only (issue #180 Task 5a); use -g 0 for MoE." },
        { "tq-kvarn-partial-cuda", new() { TurboQuant = true, TurboQuantMode = "kvarn", GpuLayers = 2, NumLayers = 4, Backend = ForwardPassBackend.Cuda, CudaAvailable = true, KVarNPartialCudaBlocked = true, PlannedGpuLayersForKVarN = 2 }, null, "--tq-mode kvarn requires full CUDA offload, but only 2/4 layers fit this GPU. Use -g 0 for the CPU path." },
        { "tq-kvarn-cuda-dim-cap", new() { TurboQuant = true, TurboQuantMode = "kvarn", HeadDim = 512, GpuLayers = -1, Backend = ForwardPassBackend.Cuda, CudaAvailable = true }, null, "--tq-mode kvarn on CUDA requires head dim ≤ 256 (shared-memory WHT cap); this model has head dim 512. Use -g 0 for the CPU path." },
        { "cli-draft-model-and-lookup", new() { HasDraftModel = true, DraftLookup = true }, null, "--draft-model and --draft-lookup are mutually exclusive." },
        { "cli-draft-file-missing", new() { HasDraftModel = true, DraftModelExists = false, DraftModelPath = "draft.gguf" }, null, "Draft model not found: draft.gguf." },
        { "cli-draft-token-constraint-fallback", new() { HasDraftModel = true, HasTokenConstraint = true }, ForwardPassKind.CpuDense, null },
        { "cli-sampled-draftlookup-fallback", new() { DraftLookup = true, IsSampled = true }, ForwardPassKind.CpuDense, null },
        { "server-standard-spec-option-absent", new() { HasDraftModel = true }, ForwardPassKind.CpuDense, null },
        { "cli-dspark-model-missing", new() { DsParkRequested = true }, null, "--spec-type dspark requires --dspark-model <path-to-model.safetensors>." },
        { "cli-dspark-mutually-exclusive", new() { DsParkRequested = true, HasDSparkModel = true, HasDraftModel = true }, null, "--dspark-model and --draft-model/--draft-lookup are mutually exclusive." },
        { "cli-dspark-mtp-conflict", new() { DsParkRequested = true, HasDSparkModel = true, HasMtpSpecType = true }, null, "--spec-type mtp conflicts with --dspark-model; pick one." },
        { "cli-dspark-confidence", new() { DsParkRequested = true, HasDSparkModel = true, DSparkMinConfidence = 1.1f }, null, "--dspark-min-confidence must be in [0, 1]." },
        { "cli-dspark-target-fallback", new() { DsParkRequested = true, HasDSparkModel = true, DSparkTargetSupported = false }, ForwardPassKind.CpuDense, null },
        { "cli-dspark-no-single-prompt-fallback", new() { DsParkRequested = true, HasDSparkModel = true, HasSinglePrompt = false }, ForwardPassKind.CpuDense, null },
        { "cli-dspark-placement-off", new() { DsParkRequested = true, HasDSparkModel = true, DSparkPlacementOff = true }, ForwardPassKind.CpuDense, null },
        { "server-dspark-model-path-missing", new() { DsParkRequested = true, HasDSparkModel = true, DSparkModelPathExists = false }, null, "DSpark model not found: configured DSpark path." },
        { "server-dspark-batching", new() { DsParkRequested = true, HasDSparkModel = true, IsContinuousBatching = true, SupportsContinuousBatching = true }, null, "DSpark (DSparkModelPath / STINGRAY_DSPARK_MODEL) is not supported with continuous batching (MaxBatchSize > 1) — the tap buffer is single-sequence. Set MaxBatchSize=1." },
        { "server-image-batching", new() { Architecture = "gemma4", IsGemma4 = true, HasImageInput = true, HasImageBatching = true }, null, "Image input (STINGRAY_MMPROJ) cannot run in batching mode (STINGRAY_MAX_BATCH > 1), which saved document caches need. Choose one: unset STINGRAY_MMPROJ to keep caches, or set STINGRAY_MAX_BATCH to 1 for images." },
        { "server-image-batching-qwen4", new() { Architecture = "qwen4exp", HasImageInput = true, HasImageBatching = true, HasHybridGdnLayers = true, HasCpuHybridGdnPass = true }, ForwardPassKind.CpuHybridGdn, null },
        { "flag-validate-tq-mode-only-refusal", new() { ValidateTurboQuantModeOnly = true, TurboQuantMode = "invalid" }, null, "Unknown --tq-mode value 'invalid'. Expected one of: auto, lloydmax, kvarn." },
        { "flag-validate-tq-head-dim-only-refusal", new() { ValidateTurboQuantHeadDimOnly = true, TurboQuant = true, TurboQuantMode = "lloydmax", HeadDim = 64 }, null, "TurboQuant requires head dimension 128 or 256; this model has head dim 64. Remove --tq to run without KV compression." },
        { "flag-skip-family-refusals-bypass", new() { Architecture = "gpt-oss", TurboQuant = true, SkipFamilyRefusals = true }, ForwardPassKind.GptOssCpu, null },
        { "flag-skip-turbo-quant-shape-validation-refusal", new() { Architecture = "gpt-oss", TurboQuant = true, HeadDim = 64, SkipTurboQuantShapeValidation = true }, null, "gpt-oss runs on its own CPU forward pass, which supports neither TurboQuant nor speculative decoding." },
        { "image-no-embedding-refusal", new() { Architecture = "gemma4", IsGemma4 = true, HasImageInput = true, SupportsEmbeddingInput = false }, null, "Image input requires a forward pass that accepts precomputed-embedding input." },
        { "flag-unsupported-backend-refusal", new() { UnsupportedBackendName = "bogus" }, null, "Unknown --backend value 'bogus'. Expected one of: auto, vulkan, cuda, mlx." },
    };

    [Theory]
    [MemberData(nameof(MatrixCases))]
    public void Select_MatchesMatrixCase(string caseId, ForwardPassRequest request, ForwardPassKind? expectedKind, string? expectedRefusal)
    {
        var decision = ForwardPassSelection.Select(request);

        Assert.Equal(expectedKind, decision.Kind);
        Assert.True(expectedRefusal == decision.Refusal, caseId);
        Assert.Equal(expectedRefusal is not null, decision.IsRefused);
    }

    [Fact]
    public void Request_HasNoFrontendDiscriminator()
    {
        // Execution policy must not depend on which frontend asked: CLI, server and ModelContext share one planner.
        Assert.DoesNotContain(typeof(ForwardPassRequest).GetProperties(), p => p.Name.Contains("Frontend", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// The MLX routing branch (docs/4-performance/gpu/2026-11-06-mlx-metal-backend-plan.md) is
    /// isolated from the matrix above -- deliberately not a MatrixCases row, since it needs
    /// per-case STINGRAY_MLX_DENSE env var setup/teardown the shared matrix doesn't support.
    /// ForwardPassSelection.Select has zero native calls (it's a pure planning function), so this
    /// is fully, really tested, not just "fails predictably."
    /// </summary>
    public sealed class MlxBackendRoutingTests : IDisposable
    {
        private const string FlagVar = "STINGRAY_MLX_DENSE";
        private readonly string? _originalFlag = Environment.GetEnvironmentVariable(FlagVar);

        public void Dispose() => Environment.SetEnvironmentVariable(FlagVar, _originalFlag);

        [Fact]
        public void Mlx_FlagNotSet_Refuses()
        {
            Environment.SetEnvironmentVariable(FlagVar, null);
            var decision = ForwardPassSelection.Select(new() { Backend = ForwardPassBackend.Mlx });
            Assert.True(decision.IsRefused);
            Assert.Contains("STINGRAY_MLX_DENSE=1", decision.Refusal);
        }

        [Fact]
        public void Mlx_FlagSet_DenseArchitecture_SelectsMlxDense()
        {
            Environment.SetEnvironmentVariable(FlagVar, "1");
            var decision = ForwardPassSelection.Select(new() { Backend = ForwardPassBackend.Mlx, Architecture = "llama" });
            Assert.Equal(ForwardPassKind.MlxDense, decision.Kind);
            Assert.False(decision.IsRefused);
        }

        [Fact]
        public void Mlx_FlagSet_NonDenseArchitecture_Refuses()
        {
            Environment.SetEnvironmentVariable(FlagVar, "1");
            var decision = ForwardPassSelection.Select(new() { Backend = ForwardPassBackend.Mlx, Architecture = "gpt-oss" });
            Assert.True(decision.IsRefused);
            Assert.Contains("only supports dense", decision.Refusal);
        }

        [Theory]
        [InlineData("mistral")]
        [InlineData("unregistered-dense")]
        public void Mlx_FlagSet_ArchitectureOutsideAllowlist_Refuses(string architecture)
        {
            Environment.SetEnvironmentVariable(FlagVar, "1");
            var decision = ForwardPassSelection.Select(new()
            {
                Backend = ForwardPassBackend.Mlx,
                Architecture = architecture,
                ArchitectureSupported = true,
                AllowUnverifiedArchitecture = true,
            });
            Assert.True(decision.IsRefused);
            Assert.Contains("verified 'llama'", decision.Refusal);
        }

        [Fact]
        public void Mlx_SafeTensorsRequest_RefusesInsteadOfFallingBackToCpu()
        {
            Environment.SetEnvironmentVariable(FlagVar, "1");
            var decision = ForwardPassSelection.Select(new() { Backend = ForwardPassBackend.Mlx, IsSafeTensors = true });
            Assert.True(decision.IsRefused);
            Assert.Contains("GGUF Llama", decision.Refusal);
        }

        [Theory]
        [InlineData("TurboQuant")]
        [InlineData("DSpark")]
        [InlineData("DraftModel")]
        [InlineData("Sessions")]
        [InlineData("ImageInput")]
        [InlineData("Batching")]
        [InlineData("SnapKV")]
        [InlineData("NonFp32Kv")]
        [InlineData("DisabledFlashAttention")]
        [InlineData("RopeOverride")]
        [InlineData("ChunkedPrefill")]
        [InlineData("PrefixCache")]
        [InlineData("NonDefaultDevice")]
        public void Mlx_UnsupportedFeatures_RefuseWithSpecificReason(string feature)
        {
            Environment.SetEnvironmentVariable(FlagVar, "1");
            ForwardPassRequest request = new() { Backend = ForwardPassBackend.Mlx, Architecture = "llama" };
            request = feature switch
            {
                "TurboQuant" => request with { TurboQuant = true },
                "DSpark" => request with { DsParkRequested = true },
                "DraftModel" => request with { HasDraftModel = true },
                "Sessions" => request with { SessionsRequested = true },
                "ImageInput" => request with { HasImageInput = true },
                "Batching" => request with { MaxBatchSizeGreaterThanOne = true },
                "SnapKV" => request with { SnapKvEnabled = true },
                "NonFp32Kv" => request with { PinnedKvDtype = "q8_0" },
                "DisabledFlashAttention" => request with { FlashAttention = false },
                "RopeOverride" => request with { RopeFrequencyBase = 5000 },
                "ChunkedPrefill" => request with { PrefillChunkingRequested = true },
                "PrefixCache" => request with { PrefixCacheRequested = true },
                "NonDefaultDevice" => request with { DeviceIndex = 1 },
                _ => throw new ArgumentOutOfRangeException(nameof(feature)),
            };

            var decision = ForwardPassSelection.Select(request);

            Assert.True(decision.IsRefused);
            Assert.Contains(feature switch
            {
                "TurboQuant" => "TurboQuant",
                "DSpark" => "DSpark",
                "DraftModel" => "Speculative decoding",
                "Sessions" => "Sessions",
                "ImageInput" => "Image or multimodal",
                "Batching" => "Batching",
                "SnapKV" => "SnapKV",
                "NonFp32Kv" => "FP32 KV cache",
                "DisabledFlashAttention" => "scaled-dot-product attention",
                "RopeOverride" => "RoPE frequency overrides",
                "ChunkedPrefill" => "Chunked prefill",
                "PrefixCache" => "Prefix-cache",
                "NonDefaultDevice" => "device index 0",
                _ => feature,
            }, decision.Refusal);
        }

        [Fact]
        public void Mlx_DoesNotAffectOtherBackendRouting()
        {
            // Zero risk to existing CPU/CUDA/Vulkan dispatch: a plain request with no Backend ==
            // Mlx must route exactly as it did before this enum value existed.
            Environment.SetEnvironmentVariable(FlagVar, "1"); // even with the flag set
            var decision = ForwardPassSelection.Select(new());
            Assert.Equal(ForwardPassKind.CpuDense, decision.Kind);
        }
    }
}
