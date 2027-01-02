namespace OpenTail.Stingray.Engine;

internal static class Qwen4ExpArchitecture
{
    public const string ArchitectureId = "qwen4exp";
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = ArchitectureId,
        Status = AdmissionStatus.Admitted,
        EvidenceDoc = "docs/2-coverage/2026-11-08-qwen38-remaining-work-plan.md",
        StatusAnchor = "Qwen 3.8 Flash Next (`qwen4exp`)",
        ForwardPassFamily = ForwardPassFamily.HybridGdn, // Gated-DeltaNet hybrid, like qwen35
        RetainsWholeSequenceStates = true, // about 100 MB per retained prefix (plan 7.5)
        ThinkingLeavesAnswerRoom = true,
        DefaultContextTokens = 32_768, // state grows with use, about 57 KB a token (1.8 GB when full); the longest length measured
        PrefillChunkTokens = Qwen4ExpForwardPass.PrefillChunk, // a long prompt's scratch is one chunk (scout's estimate)
        ImageProjector = ImageProjectorKind.QwenVl, // the server takes an mmproj through this; SupportsImageInput is not used for Qwen
        // Admitted 2026-11-09 for text and tool calls (Qwen 3.8 Flash Next, UD-IQ1_S). Images, video and MTP came after;
        // docs/models/qwen4.md has what works on Qwen4-35B-A3B.
        CreateForwardPass = BuildForwardPass,
    };

    /// <summary>Loads the qwen4exp trunk, and the MTP head when the file holds one.</summary>
    private static OpenTail.Stingray.Core.IForwardPass BuildForwardPass(ArchitectureLoadContext ctx)
    {
        var model = ctx.Probe.TensorSource;
        int totalLayers = (int)Convert.ToInt64(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, totalLayers);
        string? reduced = Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4_WEIGHTS");
        if (reduced is not null && reduced is not ("" or "0"))
        {
            var owner = new Qwen4ExpReducedWeights();
            ctx.TrackDisposable(owner);
            tensors = owner.ApplyConfigured(tensors);
        }
        var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: ctx.ContextSize);
        bool allGpu = Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN") == "1";
        bool gpuRouter = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTER") == "1";
        bool gpuPle = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_PLE") == "1";
        bool gpuHc = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_HC") == "1";
        bool gpuQsa = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_QSA") == "1";
        bool gpuIndexer = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_INDEXER") == "1";
        bool gpuQsaCache = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_QSA_CACHE") == "1";
        bool gpuGdn = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_GDN") == "1";
        bool gpuGdnCache = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_GDN_CACHE") == "1";
        bool gpuOutput = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_OUTPUT") == "1";
        bool gpuExperts = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_EXPERTS") == "1";
        bool gpuMixers = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_MIXERS") == "1";
        bool gpuShared = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_SHARED") == "1";
        bool gpuSharedPrefill = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_SHARED_PREFILL") == "1";
        bool gpuExpertPrefill = allGpu || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_EXPERT_PREFILL") == "1";
        if (gpuRouter || gpuPle || gpuHc || gpuQsa || gpuIndexer || gpuQsaCache || gpuGdn || gpuGdnCache || gpuOutput || gpuExperts || gpuMixers || gpuShared || gpuSharedPrefill || gpuExpertPrefill)
        {
            var gpu = ctx.VulkanBackend ?? new OpenTail.Stingray.Vulkan.VulkanBackend();
            if (ctx.VulkanBackend is null) ctx.TrackDisposable(gpu);
            if (gpuRouter)
            {
                var router = new Qwen4VulkanRouter(gpu);
                ctx.TrackDisposable(router);
                pass.AttachVulkanRouter(router);
            }
            if (gpuPle)
            {
                var ple = new Qwen4VulkanPle(gpu);
                ctx.TrackDisposable(ple);
                pass.AttachVulkanPle(ple);
            }
            if (gpuHc)
            {
                var hc = new Qwen4VulkanHc(gpu, roundQ8Activations:
                    Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_HC_ROUND") == "1");
                ctx.TrackDisposable(hc);
                pass.AttachVulkanHc(hc);
            }
            if (gpuQsa || gpuIndexer || gpuQsaCache)
            {
                var qsa = new Qwen4VulkanQsa(gpu, gpuIndexer, gpuQsaCache);
                ctx.TrackDisposable(qsa);
                pass.AttachVulkanQsa(qsa);
            }
            if (gpuGdn || gpuGdnCache)
            {
                var gdn = new Qwen4VulkanGdn(gpu, gpuGdnCache);
                ctx.TrackDisposable(gdn);
                pass.AttachVulkanGdn(gdn);
            }
            if (gpuOutput)
            {
                var projection = new Qwen4VulkanProjection(gpu, tensors.Output);
                ctx.TrackDisposable(projection);
                pass.AttachVulkanProjection(projection);
            }
            if (gpuExperts)
            {
                int capacity = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_EXPERT_CACHE"), out int n)
                    ? Math.Clamp(n, 1, 1024) : Qwen4VulkanExperts.DefaultCapacity;
                var experts = new Qwen4VulkanExperts(gpu, capacity,
                    deviceActivation: Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_DEVICE_ACT") == "1");
                ctx.TrackDisposable(experts);
                pass.AttachVulkanExperts(experts);
            }
            if (gpuMixers || gpuShared || gpuSharedPrefill || gpuExpertPrefill)
            {
                long mib = long.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_MIXER_MIB"), out long n)
                    ? Math.Clamp(n, 1, 8192) : 512;
                var mixers = new Qwen4VulkanMixers(gpu, mib * 1024 * 1024,
                    reuseRoutedUploads: Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_PREFILL_SCRATCH") == "1"
                        || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_CPU_SINGLE") == "1");
                ctx.TrackDisposable(mixers);
                if (gpuMixers) pass.AttachVulkanMixers(mixers);
                if (gpuShared) pass.AttachVulkanShared(mixers);
                if (gpuSharedPrefill) pass.AttachVulkanSharedPrefill(mixers);
                if (gpuExpertPrefill) pass.AttachVulkanExpertPrefill(mixers);
            }
        }
        ctx.TrackDisposable(pass);
        if (ctx.Probe.Gguf is { } gguf) AttachInFileMtpHead(pass, gguf, hp, tensors);
        return pass;
    }

    /// <summary>
    /// Files that keep the MTP block after the trunk (bartowski's Qwen4: block_count 41, nextn_predict_layers 1, the head
    /// in blk.40) get the head attached, so <c>--spec-type mtp</c> and SpecType.Mtp can use it. Before 2026-12-11 only
    /// tests attached a head, so MTP was not reachable from the CLI or the server. A separate MTP GGUF is not loaded here.
    /// </summary>
    private static void AttachInFileMtpHead(Qwen4ExpForwardPass pass, OpenTail.Stingray.Core.GgufModel model,
        Qwen4ExpHyperparams hp, Qwen4ExpTensorSet tensors)
    {
        if (hp.NumLayerNextn <= 0 || Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP") == "0") return;
        int block = hp.NumLayer - hp.NumLayerNextn;
        if (model.FindTensor($"blk.{block}.nextn.eh_proj.weight") is null) return;
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, blockIndex: block, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount, hp));
    }
}
