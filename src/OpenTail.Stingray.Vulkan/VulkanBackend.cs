using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using static Vortice.Vulkan.Vulkan;

namespace OpenTail.Stingray.Vulkan;

/// <summary>
/// Vulkan compute backend using Vortice.Vulkan.
/// Selects a discrete GPU, creates a compute-only queue, and manages
/// VRAM buffers for inference tensor operations.
/// </summary>
public sealed unsafe class VulkanBackend : IComputeBackend, IImageOpsBackend, IVisionOpsBackend, IDisposable
{
    private readonly VkInstance _instance;
    private readonly VkInstanceApi _vki;
    private readonly VkPhysicalDevice _physicalDevice;
    private readonly VkDevice _device;
    private readonly VkDeviceApi _vkd;
    private readonly VkQueue _computeQueue;
    private readonly uint _computeQueueFamily;
    private readonly VkPhysicalDeviceProperties _deviceProperties;
    private readonly VkPhysicalDeviceMemoryProperties _memoryProperties;
    private readonly VkCommandPool _commandPool;
    private readonly VkCommandBuffer _transferCmd; // main-thread staging transfers
    private readonly VkFence _fence; // main-thread fence

    // Diagnostic GPU timestamps (STINGRAY_VULKAN_GPU_TIMESTAMPS=1, off by default). A mark written into a decode
    // recording closes the segment that ends there; ReadTimestamps turns the marks into per-segment GPU nanoseconds.
    public static readonly bool GpuTimestampsEnabled = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_GPU_TIMESTAMPS") == "1";
    private const int TimestampCapacity = 512;
    private VkQueryPool _tsPool;
    private readonly List<string> _tsLabels = new();
    private readonly List<(string Label, double Ns)> _tsSegments = new();

    /// <summary>GPU segments of the most recent recording that carried timestamp marks: (label, nanoseconds). Empty unless
    /// <see cref="GpuTimestampsEnabled"/>.</summary>
    public IReadOnlyList<(string Label, double Ns)> LastTimestampSegments => _tsSegments;

    private readonly List<(string Label, double Ns)> _tsAccum = new();
    private bool _accumulateTs;
    private long _tsAccumulatedEpoch = -1;

    /// <summary>Segments of every submit since <see cref="BeginTimestampAccumulation"/>. A forward with several batch chunks
    /// submits several times, and <see cref="LastTimestampSegments"/> only holds the last of them.</summary>
    public IReadOnlyList<(string Label, double Ns)> TimestampSegmentsSinceBegin => _tsAccum;

    /// <summary>Starts collecting the segments of every submit (diagnostic; off by default).</summary>
    public void BeginTimestampAccumulation()
    {
        _tsAccum.Clear();
        _tsAccumulatedEpoch = _recordingEpoch;   // the next transfer reads the marks of the recording before this again: they do not count
        _accumulateTs = true;
    }

    // Separate command pool/buffer/fence for background (prefetcher) uploads.
    // Vulkan requires all cmd buffer operations from a single thread per pool;
    // giving the prefetcher its own pool makes concurrent uploads safe.
    private readonly VkCommandPool _asyncPool;
    private readonly VkCommandBuffer _asyncCmd;
    private readonly VkFence _asyncFence;
    private GpuBuffer? _asyncStaging;
    private ulong _asyncStagingSize;
    private readonly object _asyncCmdLock = new(); // serializes concurrent UploadBackground calls

    // Serializes vkQueueSubmit from both main and background threads.
    private readonly object _queueLock = new();

    // Opt-in Vulkan validation layers (STINGRAY_VULKAN_VALIDATION=1). Used to turn
    // flaky native access-violations into deterministic validation diagnostics
    // (issue #153). Null when validation is off (the default).
    private VkDebugUtilsMessengerEXT _debugMessenger;
    private readonly bool _validationEnabled;

    private bool _disposed;

    public string Name { get; }
    public uint ComputeQueueFamily => _computeQueueFamily;
    public VkInstanceApi Vki => _vki;
    public VkDeviceApi Vkd => _vkd;
    public VkDevice Device => _device;
    public VkQueue ComputeQueue => _computeQueue;
    public VkCommandBuffer TransferCmd => _transferCmd;

    // Device-local bytes held by live allocations made through THIS backend instance (see GpuBuffer.Create /
    // GpuBuffer.Dispose). Per instance, not process-wide. Host-visible staging memory is not counted.
    private long _liveDeviceLocalBytes;

    /// <summary>
    /// Device-local memory, in bytes, currently held by live buffers allocated through this backend instance: the actual
    /// allocation size the driver returned (not the requested size), summed over buffers that have not been disposed.
    /// On integrated graphics that includes uploads, which live in shared memory. Host-visible staging and fallback memory is excluded. A measured figure, read with no lock; it is a snapshot, not a
    /// reservation. Only meaningful while the backend is alive.
    /// </summary>
    public long LiveDeviceLocalBytes => Interlocked.Read(ref _liveDeviceLocalBytes);

    internal void TrackDeviceLocalAllocation(ulong allocatedBytes) =>
        Interlocked.Add(ref _liveDeviceLocalBytes, (long)allocatedBytes);

    internal void TrackDeviceLocalFree(ulong allocatedBytes) =>
        Interlocked.Add(ref _liveDeviceLocalBytes, -(long)allocatedBytes);

    // Batched recording mode: record multiple dispatches, submit once
    private bool _recording;

    // A buffer freed while an image-ops batch is recorded goes back to the pool at once: every dispatch of a batch is followed by a barrier,
    // so a later tensor of the same batch can have it. The processor cannot write into one meanwhile: uploads need the command buffer being
    // recorded, so they happen outside a batch. Destroying one has to wait until the batch has run.
    private bool _recordingImageBatch;
    private readonly List<GpuBuffer> _destroyAfterBatch = [];
    // Buffers freed during image-ops batches, by exact size, with the time of a size's last use. A full pool gives up the size that has been idle longest: a picture
    // converter goes through sizes of up to 1 GB, and those of its earlier stages used to fill the pool for good.
    private readonly Dictionary<ulong, (Stack<GpuBuffer> Buffers, long LastUse)> _devicePool = new();
    private ulong _devicePoolBytes;
    private long _devicePoolClock;
    private const ulong DevicePoolCapBytes = 2UL << 30;

    private long _recordingEpoch;

    /// <summary>
    /// Monotonically-increasing counter incremented on every <see cref="BeginRecord"/>.
    /// <see cref="ComputePipeline.RecordWith"/> reads this to recycle its per-recording
    /// descriptor sets when a new session starts — see the comment on RecordWith for why
    /// per-dispatch descriptor sets are required for correctness.
    /// </summary>
    public long RecordingEpoch => _recordingEpoch;

    /// <summary>Begin recording a batch of compute dispatches.</summary>
    public void BeginRecord()
    {
        VkCommandBufferBeginInfo begin = new() { flags = VkCommandBufferUsageFlags.OneTimeSubmit };
        RefuseBesideUploads();
        _vkd.vkBeginCommandBuffer(_transferCmd, &begin).CheckResult();
        _recording = true;
        _recordingEpoch++;
        if (GpuTimestampsEnabled && _tsPool.Handle != 0)
        {
            _vkd.vkCmdResetQueryPool(_transferCmd, _tsPool, 0, TimestampCapacity);
            _tsLabels.Clear();
        }
    }

    /// <summary>
    /// Diagnostic: write a GPU timestamp into the current recording. The first mark of a recording is the baseline;
    /// each later mark closes the segment labelled <paramref name="label"/>. A no-op unless
    /// <c>STINGRAY_VULKAN_GPU_TIMESTAMPS=1</c> (so the default recording is unchanged).
    /// </summary>
    public void TimestampMark(string label)
    {
        if (!GpuTimestampsEnabled || !_recording || _tsPool.Handle == 0 || _tsLabels.Count >= TimestampCapacity) return;
        _vkd.vkCmdWriteTimestamp(_transferCmd, VkPipelineStageFlags.ComputeShader, _tsPool, (uint)_tsLabels.Count);
        _tsLabels.Add(label);
    }

    /// <summary>Reads the marks of the submitted recording (after its fence) into <see cref="LastTimestampSegments"/>.</summary>
    private void ReadTimestamps()
    {
        int count = _tsLabels.Count;
        _tsSegments.Clear();
        if (count < 2) return;
        var ticks = new ulong[count];
        fixed (ulong* p = ticks)
            _vkd.vkGetQueryPoolResults(_tsPool, 0, (uint)count, (nuint)(count * sizeof(ulong)), p, sizeof(ulong),
                VkQueryResultFlags.Bit64 | VkQueryResultFlags.Wait).CheckResult();
        double periodNs = _deviceProperties.limits.timestampPeriod;
        for (int i = 1; i < count; i++)
            _tsSegments.Add((_tsLabels[i], (ticks[i] - ticks[i - 1]) * periodNs));
        // Every transfer re-reads the marks of the current recording, so accumulate each recording once (per epoch).
        if (_accumulateTs && _tsAccumulatedEpoch != _recordingEpoch)
        {
            _tsAccum.AddRange(_tsSegments);
            _tsAccumulatedEpoch = _recordingEpoch;
        }
    }

    /// <summary>Insert a compute→compute memory barrier (all writes visible to later reads and writes).</summary>
    public void RecordBarrier()
    {
        _barrierCounter++;
        VkMemoryBarrier barrier = new()
        {
            srcAccessMask = VkAccessFlags.ShaderWrite,
            dstAccessMask = VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite,
        };
        _vkd.vkCmdPipelineBarrier(_transferCmd,
            VkPipelineStageFlags.ComputeShader, VkPipelineStageFlags.ComputeShader,
            0, 1, &barrier, 0, null, 0, null);
    }

    /// <summary>Insert a compute→transfer barrier (shader writes visible to transfer reads).</summary>
    public void RecordComputeToTransferBarrier()
    {
        VkMemoryBarrier barrier = new()
        {
            srcAccessMask = VkAccessFlags.ShaderWrite,
            dstAccessMask = VkAccessFlags.TransferRead,
        };
        _vkd.vkCmdPipelineBarrier(_transferCmd,
            VkPipelineStageFlags.ComputeShader, VkPipelineStageFlags.Transfer,
            0, 1, &barrier, 0, null, 0, null);
    }

    /// <summary>
    /// Insert a compute→host barrier so subsequent host reads of host-visible (pinned/BAR)
    /// memory observe the latest compute-shader writes after the next submit completes.
    /// Fence wait alone is insufficient on some drivers; an explicit Host-stage barrier is required.
    /// </summary>
    public void RecordComputeToHostBarrier()
    {
        VkMemoryBarrier barrier = new()
        {
            srcAccessMask = VkAccessFlags.ShaderWrite,
            dstAccessMask = VkAccessFlags.HostRead,
        };
        _vkd.vkCmdPipelineBarrier(_transferCmd,
            VkPipelineStageFlags.ComputeShader, VkPipelineStageFlags.Host,
            0, 1, &barrier, 0, null, 0, null);
    }

    /// <summary>
    /// Record a GPU→staging copy into the current command buffer.
    /// Call before <see cref="EndRecordAndSubmit"/>, then <see cref="ReadFromStaging"/>
    /// after the fence fires — eliminates a second command-buffer submission for logits download.
    /// </summary>
    public void RecordDownloadToStaging(Tensor src, int floatCount)
    {
        var gpuBuf = GetBuffer(src);
        ulong byteSize = (ulong)((long)floatCount * sizeof(float));

        EnsureDownloadStaging(byteSize);

        VkBufferCopy copyRegion = new() { size = byteSize };
        _vkd.vkCmdCopyBuffer(_transferCmd, gpuBuf.Buffer, _downloadStaging!.Buffer, 1, &copyRegion);
    }

    /// <summary>Record two equally sized downloads into adjacent regions of staging.</summary>
    public void RecordDownloadPairToStaging(Tensor first, Tensor second, int floatCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(floatCount);
        ulong byteSize = checked((ulong)floatCount * sizeof(float));
        var firstBuffer = GetBuffer(first);
        var secondBuffer = GetBuffer(second);
        if (byteSize > firstBuffer.Size || byteSize > secondBuffer.Size)
            throw new ArgumentOutOfRangeException(nameof(floatCount));
        EnsureDownloadStaging(checked(byteSize * 2));

        VkBufferCopy copyRegion = new() { size = byteSize };
        _vkd.vkCmdCopyBuffer(_transferCmd, firstBuffer.Buffer, _downloadStaging!.Buffer, 1, &copyRegion);
        copyRegion.dstOffset = byteSize;
        _vkd.vkCmdCopyBuffer(_transferCmd, secondBuffer.Buffer, _downloadStaging!.Buffer, 1, &copyRegion);

        VkMemoryBarrier barrier = new()
        {
            srcAccessMask = VkAccessFlags.TransferWrite,
            dstAccessMask = VkAccessFlags.HostRead,
        };
        _vkd.vkCmdPipelineBarrier(_transferCmd,
            VkPipelineStageFlags.Transfer, VkPipelineStageFlags.Host,
            0, 1, &barrier, 0, null, 0, null);
    }

    /// <summary>CPU map-and-copy from the staging buffer populated by <see cref="RecordDownloadToStaging"/>.</summary>
    public void ReadFromStaging(Span<float> dst)
    {
        float* mapped = (float*)_downloadStaging!.Map();
        new Span<float>(mapped, dst.Length).CopyTo(dst);
        _downloadStaging!.Unmap();
    }

    /// <summary>Read both regions of a completed paired download with one mapping.</summary>
    public void ReadPairFromStaging(Span<float> first, Span<float> second)
    {
        if (first.Length != second.Length) throw new ArgumentException("Paired downloads must have equal lengths.");
        ulong end = checked((ulong)first.Length * 2 * sizeof(float));
        if (_downloadStaging is null || end > _downloadStagingSize)
            throw new ArgumentOutOfRangeException(nameof(first));
        float* mapped = (float*)_downloadStaging.Map();
        try
        {
            new ReadOnlySpan<float>(mapped, first.Length).CopyTo(first);
            new ReadOnlySpan<float>(mapped + first.Length, second.Length).CopyTo(second);
        }
        finally { _downloadStaging.Unmap(); }
    }

    /// <summary>Insert a transfer→compute barrier (copy finished before shader reads).</summary>
    public void RecordTransferBarrier()
    {
        VkMemoryBarrier barrier = new()
        {
            srcAccessMask = VkAccessFlags.TransferWrite,
            dstAccessMask = VkAccessFlags.ShaderRead,
        };
        _vkd.vkCmdPipelineBarrier(_transferCmd,
            VkPipelineStageFlags.Transfer, VkPipelineStageFlags.ComputeShader,
            0, 1, &barrier, 0, null, 0, null);
    }

    /// <summary>End recording and submit all dispatches. Synchronous wait via fence.</summary>
    public void EndRecordAndSubmit()
    {
        _recording = false;
        _vkd.vkEndCommandBuffer(_transferCmd).CheckResult();
        SubmitAndWait();
    }

    /// <summary>End recording and submit without waiting. Call <see cref="WaitForGpu"/> before reading results.</summary>
    public void EndRecordAndSubmitAsync()
    {
        _recording = false;
        _vkd.vkEndCommandBuffer(_transferCmd).CheckResult();
        VkCommandBuffer cmd = _transferCmd;
        VkSubmitInfo submit = new() { commandBufferCount = 1, pCommandBuffers = &cmd };
        var fence = _fence;
        _vkd.vkResetFences(1, &fence).CheckResult();
        _vkd.vkQueueSubmit(_computeQueue, 1, &submit, _fence).CheckResult();
    }

    /// <summary>Wait for a previously submitted async batch to complete.</summary>
    public void WaitForGpu()
    {
        var fence = _fence;
        _vkd.vkWaitForFences(1, &fence, true, ulong.MaxValue).CheckResult();
        FlushPendingScratchFrees();
    }

    // ── Image-ops batch recording (IImageOpsBackend) ──────────────────────

    /// <summary>
    /// Begin recording an image-ops batch. All dispatches until <see cref="EndBatch"/> are
    /// recorded into one command buffer and submitted together.
    /// A tensor freed during the batch must not be used by a later dispatch of it: its buffer may already belong to another tensor.
    /// </summary>
    public void BeginBatch()
    {
        _recordingImageBatch = true;
        BeginRecord();
    }

    /// <summary>
    /// Insert a compute→compute memory barrier.
    /// Required between dependent dispatches within a batch recording.
    /// No-op outside batch recording.
    /// </summary>
    public void BatchBarrier()
    {
        if (_recording) RecordBarrier();
    }

    /// <summary>
    /// End the image-ops batch: submit all recorded dispatches and wait for the device.
    /// </summary>
    public void EndBatch()
    {
        EndRecordAndSubmit();
        _recordingImageBatch = false;
        foreach (var buffer in _destroyAfterBatch) buffer.Dispose();
        _destroyAfterBatch.Clear();
    }

    /// <summary>Submit the transfer command buffer and wait for completion via fence.</summary>
    private void SubmitAndWait()
    {
        var sw = s_profGpuSplit ? System.Diagnostics.Stopwatch.StartNew() : null;
        VkCommandBuffer cmd = _transferCmd;
        VkSubmitInfo submit = new() { commandBufferCount = 1, pCommandBuffers = &cmd };
        var fence = _fence;
        lock (_queueLock)
        {
            _vkd.vkResetFences(1, &fence).CheckResult();
            _vkd.vkQueueSubmit(_computeQueue, 1, &submit, _fence).CheckResult();
        }
        _vkd.vkWaitForFences(1, &fence, true, ulong.MaxValue).CheckResult();
        FlushPendingScratchFrees();
        if (GpuTimestampsEnabled && _tsPool.Handle != 0) ReadTimestamps();
        if (sw is not null)
        {
            s_profSubmitWaitMs += sw.Elapsed.TotalMilliseconds;
            Interlocked.Increment(ref s_profDispatchCount);
        }
    }

    /// <summary>Submit the async command buffer (background thread) and wait via its fence.</summary>
    private void SubmitAndWaitAsync()
    {
        VkCommandBuffer cmd = _asyncCmd;
        VkSubmitInfo submit = new() { commandBufferCount = 1, pCommandBuffers = &cmd };
        var fence = _asyncFence;
        lock (_queueLock)
        {
            _vkd.vkResetFences(1, &fence).CheckResult();
            _vkd.vkQueueSubmit(_computeQueue, 1, &submit, _asyncFence).CheckResult();
        }
        _vkd.vkWaitForFences(1, &fence, true, ulong.MaxValue).CheckResult();
    }

    /// <param name="deviceIndex">
    /// Physical-device index to select (from <c>--device</c>), or -1 to auto-select
    /// (prefer a discrete GPU, fall back to any compute-capable device).
    /// </param>
    public VulkanBackend(int deviceIndex = -1)
    {
        // 1. Initialize Vulkan loader
        vkInitialize().CheckResult();

        // Opt-in validation layers (issue #153): when STINGRAY_VULKAN_VALIDATION=1 we
        // enable the Khronos validation layer + VK_EXT_debug_utils so invalid buffer/
        // descriptor/pipeline usage is reported deterministically (even on runs that
        // don't crash). Default (env unset/0) keeps the instance exactly as before —
        // no extra layers, no debug-utils, zero validation overhead.
        var validationEnv = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_VALIDATION");
        _validationEnabled =
            validationEnv is "1" || string.Equals(validationEnv, "true", StringComparison.OrdinalIgnoreCase);

        // 2. Create instance (Vulkan 1.3+)
        VkApplicationInfo appInfo = new()
        {
            apiVersion = VkVersion.Version_1_3, // Vortice may not have 1.4 constant yet
        };

        // A messenger create-info chained into pNext also catches validation errors
        // raised *during* vkCreateInstance/vkDestroyInstance themselves.
        VkDebugUtilsMessengerCreateInfoEXT dbgCI = MakeDebugMessengerCreateInfo();

        // Validation-layer name + debug-utils extension name (null-terminated UTF-8 literals
        // → no heap allocation; only consumed when validation is enabled).
        fixed (byte* pValidationLayer = "VK_LAYER_KHRONOS_validation\0"u8)
        fixed (byte* pDebugUtilsExt   = "VK_EXT_debug_utils\0"u8)
        {
            byte** layerPtrs = stackalloc byte*[1];
            byte** instExtPtrs = stackalloc byte*[1];
            layerPtrs[0] = pValidationLayer;
            instExtPtrs[0] = pDebugUtilsExt;

            VkInstanceCreateInfo instanceCI = new()
            {
                pApplicationInfo = &appInfo,
                pNext = _validationEnabled ? &dbgCI : null,
                enabledLayerCount = _validationEnabled ? 1u : 0u,
                ppEnabledLayerNames = _validationEnabled ? layerPtrs : null,
                enabledExtensionCount = _validationEnabled ? 1u : 0u,
                ppEnabledExtensionNames = _validationEnabled ? instExtPtrs : null,
            };
            vkCreateInstance(in instanceCI, out _instance).CheckResult();
        }
        _vki = new VkInstanceApi(in _instance);

        // Register the standalone debug messenger now that we have an instance + loaded
        // instance-extension entry points. Errors/warnings go to Console.Error.
        if (_validationEnabled)
        {
            VkDebugUtilsMessengerEXT messenger;
            var res = _vki.vkCreateDebugUtilsMessengerEXT(&dbgCI, &messenger);
            if (res == VkResult.Success)
            {
                _debugMessenger = messenger;
                Console.Error.WriteLine("[VK-VALIDATION] Vulkan validation layers ENABLED (STINGRAY_VULKAN_VALIDATION=1)");
            }
            else
            {
                Console.Error.WriteLine($"[VK-VALIDATION] WARNING: vkCreateDebugUtilsMessengerEXT failed ({res}); " +
                    "validation messages from pNext-chained create/destroy still fire, standalone messenger disabled.");
            }
        }

        // 3. Select physical device (prefer discrete GPU)
        _physicalDevice = SelectPhysicalDevice(deviceIndex);
        _vki.vkGetPhysicalDeviceProperties(_physicalDevice, out _deviceProperties);
        VkPhysicalDeviceMemoryProperties memProps;
        _vki.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, &memProps);
        _memoryProperties = memProps;

        fixed (byte* namePtr = _deviceProperties.deviceName)
            Name = $"Vulkan GPU ({new string((sbyte*)namePtr)})";

        // Real device ceiling for a single VkBuffer/descriptor binding (issue: oversized
        // embedding/output tensors on large-vocab models, e.g. qwen35 hybrid-GDN). Callers
        // that need to decide whether a tensor must be sharded across multiple VkBuffers
        // MUST read this instead of assuming a fixed 2 GiB limit — drivers vary (some report
        // 0xFFFFFFFF / 4 GiB-1, others less).
        MaxStorageBufferRange = _deviceProperties.limits.maxStorageBufferRange;
        MaxMemoryAllocationCount = _deviceProperties.limits.maxMemoryAllocationCount;
        MaxComputeGroupsX = _deviceProperties.limits.maxComputeWorkGroupCount[0];
        Console.Error.WriteLine(
            $"[VulkanBackend] Device limits: maxStorageBufferRange={MaxStorageBufferRange:N0} bytes " +
            $"({MaxStorageBufferRange / (1024.0 * 1024 * 1024):F2} GiB), " +
            $"maxMemoryAllocationCount={MaxMemoryAllocationCount:N0}.");

        // 4. Find best compute queue family (prefer dedicated compute over shared graphics+compute)
        _computeQueueFamily = FindComputeQueueFamily();

        // 5. Detect supported device extensions (must happen before device creation to enable them)
        uint extCount = 0;
        _vki.vkEnumerateDeviceExtensionProperties(_physicalDevice, null, &extCount, null);
        var exts = new VkExtensionProperties[extCount];
        fixed (VkExtensionProperties* p = exts)
            _vki.vkEnumerateDeviceExtensionProperties(_physicalDevice, null, &extCount, p);
        var extNames = new HashSet<string>();
        for (int i = 0; i < (int)extCount; i++)
        {
            fixed (byte* namePtr = exts[i].extensionName)
                extNames.Add(new string((sbyte*)namePtr));
        }

        bool hasFloat16Int8   = extNames.Contains("VK_KHR_shader_float16_int8");
        bool has16BitStorage  = extNames.Contains("VK_KHR_16bit_storage");
        bool has8BitStorage   = extNames.Contains("VK_KHR_8bit_storage");
        bool hasIntDot        = extNames.Contains("VK_KHR_shader_integer_dot_product");
        bool hasBfloat16      = extNames.Contains("VK_KHR_shader_bfloat16");
        bool hasFloat8        = extNames.Contains("VK_EXT_shader_float8");
        HasShaderFloat16Int8    = hasFloat16Int8;
        Has16BitStorage         = has16BitStorage;
        Has8BitStorage          = has8BitStorage;
        HasShaderIntegerDotProduct = hasIntDot;
        HasCooperativeMatrix    = extNames.Contains("VK_KHR_cooperative_matrix");
        HasSubgroupSizeControl  = extNames.Contains("VK_EXT_subgroup_size_control");
        HasShaderBfloat16       = hasBfloat16;
        HasShaderFloat8         = hasFloat8;
        bool hasSubgroupSizeControl = HasSubgroupSizeControl;

        // 5b. Query the supported subgroup-size range (issue #318). The reduction shaders pack
        // "8 rows × 32 lanes" per workgroup and assume the subgroup is exactly 32 wide; on AMD
        // Wave64 a subgroup would span two row groups and corrupt subgroupAdd/subgroupElect.
        // We pin requiredSubgroupSize=32 at pipeline creation (ComputePipeline) when the device
        // could pick a non-32 subgroup (see ComputePipeline.ShouldPinSubgroupSize32). If the
        // extension is absent these stay 0 → pinning disabled.
        if (hasSubgroupSizeControl)
        {
            VkPhysicalDeviceSubgroupSizeControlProperties sgProps = new();
            VkPhysicalDeviceProperties2 props2 = new()
            {
                pNext = &sgProps,
            };
            _vki.vkGetPhysicalDeviceProperties2(_physicalDevice, &props2);
            MinSubgroupSize = sgProps.minSubgroupSize;
            MaxSubgroupSize = sgProps.maxSubgroupSize;
        }
        if (hasFloat16Int8)
        {
            VkPhysicalDeviceFloatControlsProperties floatProps = new();
            VkPhysicalDeviceProperties2 props2 = new() { pNext = &floatProps };
            _vki.vkGetPhysicalDeviceProperties2(_physicalDevice, &props2);
            RoundsFloat16ToNearest = floatProps.shaderRoundingModeRTEFloat16;
            KeepsFloat16Subnormals = floatProps.shaderDenormPreserveFloat16;
        }

        // 6. Create logical device with one compute queue, enabling detected extensions
        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueCI = new()
        {
            queueFamilyIndex = _computeQueueFamily,
            queueCount = 1,
            pQueuePriorities = &queuePriority,
        };

        // Build null-terminated UTF-8 extension name arrays
        byte[] f16Int8NameBytes  = System.Text.Encoding.UTF8.GetBytes("VK_KHR_shader_float16_int8\0");
        byte[] storage16NameBytes = System.Text.Encoding.UTF8.GetBytes("VK_KHR_16bit_storage\0");
        byte[] storage8NameBytes  = System.Text.Encoding.UTF8.GetBytes("VK_KHR_8bit_storage\0");
        byte[] intDotNameBytes    = System.Text.Encoding.UTF8.GetBytes("VK_KHR_shader_integer_dot_product\0");
        byte[] bf16NameBytes      = System.Text.Encoding.UTF8.GetBytes("VK_KHR_shader_bfloat16\0");
        byte[] fp8NameBytes       = System.Text.Encoding.UTF8.GetBytes("VK_EXT_shader_float8\0");
        byte[] sgSizeNameBytes    = System.Text.Encoding.UTF8.GetBytes("VK_EXT_subgroup_size_control\0");

        int enabledExtCount = (hasFloat16Int8 ? 1 : 0) + (has16BitStorage ? 1 : 0)
                            + (has8BitStorage ? 1 : 0) + (hasIntDot ? 1 : 0)
                            + (hasBfloat16 ? 1 : 0) + (hasFloat8 ? 1 : 0)
                            + (hasSubgroupSizeControl ? 1 : 0);
        int extIdx = 0;

        fixed (byte* pF16Int8   = f16Int8NameBytes,
                     pStorage16 = storage16NameBytes,
                     pStorage8  = storage8NameBytes,
                     pIntDot    = intDotNameBytes,
                     pBf16      = bf16NameBytes,
                     pFp8       = fp8NameBytes,
                     pSgSize    = sgSizeNameBytes)
        {
            byte** extPtrs = stackalloc byte*[enabledExtCount > 0 ? enabledExtCount : 1];
            if (hasFloat16Int8)  extPtrs[extIdx++] = pF16Int8;
            if (has16BitStorage) extPtrs[extIdx++] = pStorage16;
            if (has8BitStorage)  extPtrs[extIdx++] = pStorage8;
            if (hasIntDot)       extPtrs[extIdx++] = pIntDot;
            if (hasBfloat16)     extPtrs[extIdx++] = pBf16;
            if (hasFloat8)       extPtrs[extIdx++] = pFp8;
            if (hasSubgroupSizeControl) extPtrs[extIdx++] = pSgSize;

            // Build pNext feature chain (back to front so earlier structs point to later ones)
            VkPhysicalDevice8BitStorageFeatures storage8Features = new()
            {
                storageBuffer8BitAccess = VkBool32.True,
            };
            VkPhysicalDevice16BitStorageFeatures storage16Features = new()
            {
                storageBuffer16BitAccess = VkBool32.True,
                pNext = has8BitStorage ? &storage8Features : null,
            };
            VkPhysicalDeviceShaderFloat16Int8Features f16Features = new()
            {
                shaderFloat16 = VkBool32.True,
                shaderInt8    = VkBool32.True,
                pNext = has16BitStorage ? &storage16Features : (has8BitStorage ? &storage8Features : null),
            };

            void* baseChain =
                hasFloat16Int8  ? (void*)&f16Features :
                has16BitStorage ? (void*)&storage16Features :
                has8BitStorage  ? (void*)&storage8Features :
                null;

            // Prepend fp8 and bf16 feature structs to the chain
            VkPhysicalDeviceShaderFloat8FeaturesEXT fp8Features = new()
            {
                shaderFloat8 = VkBool32.True,
                pNext = baseChain,
            };
            VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16Features = new()
            {
                shaderBFloat16Type = VkBool32.True,
                pNext = hasFloat8 ? (void*)&fp8Features : baseChain,
            };

            void* featureChain =
                hasBfloat16 ? (void*)&bf16Features :
                hasFloat8   ? (void*)&fp8Features :
                baseChain;

            // Prepend the subgroup-size-control feature (issue #318). We only enable
            // subgroupSizeControl; computeFullSubgroups is unnecessary because every pinned
            // shader has local_size_x a multiple of 32 (so the workgroup already fills whole
            // subgroups). The actual requiredSubgroupSize=32 is set per pipeline stage.
            VkPhysicalDeviceSubgroupSizeControlFeatures sgSizeFeatures = new()
            {
                subgroupSizeControl = VkBool32.True,
                pNext = featureChain,
            };

            void* pNextChain =
                hasSubgroupSizeControl ? (void*)&sgSizeFeatures :
                featureChain;

            // Prepend the integer-dot-product feature (issue #308 int8-DP4A batched matvec). The
            // dotPacked4x8AccSatEXT intrinsic emits OpSDotAccSat, which the Vulkan spec requires
            // shaderIntegerDotProduct to be ENABLED for (VUID-RuntimeSpirv-shaderIntegerDotProduct-
            // 06279) — enabling the extension alone is insufficient. NVIDIA tolerates it, but strict
            // drivers reject the pipeline and validation layers flag every dispatch without this.
            VkPhysicalDeviceShaderIntegerDotProductFeatures intDotFeatures = new()
            {
                shaderIntegerDotProduct = VkBool32.True,
                pNext = pNextChain,
            };

            void* finalChain = hasIntDot ? (void*)&intDotFeatures : pNextChain;

            VkDeviceCreateInfo deviceCI = new()
            {
                pNext = finalChain,
                queueCreateInfoCount = 1,
                pQueueCreateInfos = &queueCI,
                enabledExtensionCount = (uint)enabledExtCount,
                ppEnabledExtensionNames = enabledExtCount > 0 ? extPtrs : null,
            };
            _vki.vkCreateDevice(_physicalDevice, in deviceCI, out _device).CheckResult();
        }
        _vkd = new VkDeviceApi(_vki, in _device);

        // 7. Get the compute queue handle
        VkQueue queue;
        _vkd.vkGetDeviceQueue(_computeQueueFamily, 0, &queue);
        _computeQueue = queue;

        // 8. Create command pool + one reusable command buffer for transfers
        VkCommandPoolCreateInfo poolCI = new()
        {
            flags = VkCommandPoolCreateFlags.ResetCommandBuffer,
            queueFamilyIndex = _computeQueueFamily,
        };
        VkCommandPool pool;
        _vkd.vkCreateCommandPool(&poolCI, null, &pool).CheckResult();
        _commandPool = pool;

        VkCommandBufferAllocateInfo cmdAllocInfo = new()
        {
            commandPool = _commandPool,
            level = VkCommandBufferLevel.Primary,
            commandBufferCount = 1,
        };
        VkCommandBuffer cmd;
        _vkd.vkAllocateCommandBuffers(&cmdAllocInfo, &cmd).CheckResult();
        _transferCmd = cmd;

        // 9. Create reusable fence for submission synchronization
        VkFenceCreateInfo fenceCI = new();
        VkFence fence;
        _vkd.vkCreateFence(&fenceCI, null, &fence).CheckResult();
        _fence = fence;

        // 9b. Diagnostic GPU timestamp pool (STINGRAY_VULKAN_GPU_TIMESTAMPS=1 only; see TimestampMark).
        if (GpuTimestampsEnabled)
        {
            VkQueryPoolCreateInfo qpCI = new() { queryType = VkQueryType.Timestamp, queryCount = TimestampCapacity };
            VkQueryPool tsPool;
            _vkd.vkCreateQueryPool(&qpCI, null, &tsPool).CheckResult();
            _tsPool = tsPool;
        }

        // 10. Create a separate command pool + buffer + fence for background (prefetcher) uploads.
        VkCommandPoolCreateInfo asyncPoolCI = new()
        {
            flags = VkCommandPoolCreateFlags.ResetCommandBuffer,
            queueFamilyIndex = _computeQueueFamily,
        };
        VkCommandPool asyncPool;
        _vkd.vkCreateCommandPool(&asyncPoolCI, null, &asyncPool).CheckResult();
        _asyncPool = asyncPool;

        VkCommandBufferAllocateInfo asyncCmdAllocInfo = new()
        {
            commandPool = _asyncPool,
            level = VkCommandBufferLevel.Primary,
            commandBufferCount = 1,
        };
        VkCommandBuffer asyncCmd;
        _vkd.vkAllocateCommandBuffers(&asyncCmdAllocInfo, &asyncCmd).CheckResult();
        _asyncCmd = asyncCmd;

        VkFenceCreateInfo asyncFenceCI = new();
        VkFence asyncFence;
        _vkd.vkCreateFence(&asyncFenceCI, null, &asyncFence).CheckResult();
        _asyncFence = asyncFence;

        // 11. Decide once, here, whether the Q4_K int8 matvec may use the dotPacked4x8AccSatEXT
        // intrinsic on this device (task #6). Done eagerly rather than on first use because the
        // probe runs real dispatches, and the first MatMulBatched may well arrive inside a
        // GpuForwardPass recording session — where issuing extra work would be unsafe.
        _dp4aIntrinsicUsable = DecideDp4aUsable();
    }

    // Capability flags detected at init (before device creation)
    public bool Has8BitStorage { get; private set; }
    public bool Has16BitStorage { get; private set; }
    public bool HasShaderFloat16Int8 { get; private set; }

    /// <summary>The device can round fp16 arithmetic to nearest and keep fp16 subnormals (see <see cref="SpirvFloat16Rounding"/>).</summary>
    internal bool RoundsFloat16ToNearest { get; private set; }
    internal bool KeepsFloat16Subnormals { get; private set; }
    public bool HasCooperativeMatrix { get; private set; }
    public bool HasSubgroupSizeControl { get; private set; }
    public bool HasShaderIntegerDotProduct { get; private set; }
    public bool HasShaderBfloat16 { get; private set; }
    public bool HasShaderFloat8 { get; private set; }

    // Subgroup-size range reported by VK_EXT_subgroup_size_control (issue #318).
    // 0 when the extension is absent (subgroup-size pinning then stays disabled).
    public uint MinSubgroupSize { get; private set; }
    public uint MaxSubgroupSize { get; private set; }

    /// <summary>
    /// Real <c>VkPhysicalDeviceLimits.maxStorageBufferRange</c> for this device — the true
    /// ceiling on a single VkBuffer/storage-buffer-descriptor binding. Callers deciding whether
    /// an oversized tensor (e.g. a large-vocab embedding/output-projection matrix) needs to be
    /// split across multiple VkBuffers must use this instead of a hard-coded constant, since it
    /// varies by driver (RADV/AMDVLK commonly report 0xFFFFFFFF; others report less).
    /// </summary>
    public uint MaxStorageBufferRange { get; private set; }

    /// <summary><c>VkPhysicalDeviceLimits.maxMemoryAllocationCount</c> — informational, logged
    /// at init so a shard count that would blow this budget is visible during triage.</summary>
    public uint MaxMemoryAllocationCount { get; private set; }

    /// <summary>Most work groups on the x axis of one dispatch (<c>maxComputeWorkGroupCount[0]</c>); longer element-wise dispatches wrap
    /// to the y axis. Settable so that a test can force the wrap on a device with a high limit.</summary>
    public uint MaxComputeGroupsX { get; set; }

    private bool? _dp4aIntrinsicUsable;

    /// <summary>
    /// Drop the cached Q4_K int8 matvec pipeline so the next call rebuilds it from whichever
    /// <c>dot4x8u</c> variant <see cref="Dp4aIntrinsicUsable"/> currently selects. Test-only:
    /// it exists so one process can measure both variants back to back on the same device, which
    /// is the only way to tell a driver fault apart from ordinary int8 quantization noise.
    /// Not safe mid-recording — call it between recording sessions.
    /// </summary>
    internal void ResetQ4KInt8PipelineForTesting()
    {
        _matVecBatchedQ4KInt8Pipeline?.Dispose();
        _matVecBatchedQ4KInt8Pipeline = null;
    }

    /// <summary>
    /// Whether the <c>dotPacked4x8AccSatEXT</c> intrinsic may be used for the Q4_K int8 matvec on
    /// THIS device, instead of the hand-written <c>dot4x8u</c> fallback (perf-loop task #6).
    ///
    /// <para>The workaround was previously unconditional, on the conclusion that the intrinsic is
    /// "unusable on this driver". Probing it (<see cref="Shaders.IntegerDotProbe"/>) showed that
    /// verdict was too broad: on the AMD Vega reference part the fault is deterministic, always
    /// returns <c>-1</c>, and <b>requires a sign-extended (high-bit-set) weight byte</b>. The Q4_K
    /// kernel's weight operands are 4-bit nibbles and the <c>0x01010101</c> ones vector, so they can
    /// never trigger it — 8192/8192 probe samples across both call sites were exact.</para>
    ///
    /// <para>So the gate is a real probe over the operand population this kernel actually produces,
    /// not a vendor/driver allow-list. Devices that fault get the manual dot; devices that don't get
    /// the intrinsic. Set <c>STINGRAY_VULKAN_DP4A=0</c> to force the manual path, or <c>1</c> to
    /// force the intrinsic (measurement / bisection escape hatch).</para>
    /// </summary>
    internal bool Dp4aIntrinsicUsable
    {
        get => _dp4aIntrinsicUsable ?? false;
        // Test-only override so the two shader variants can be compared on one device without
        // restarting the process. Clearing the cached pipeline is the caller's job — see
        // ResetQ4KInt8PipelineForTesting.
        set => _dp4aIntrinsicUsable = value;
    }

    /// <summary>
    /// Decide whether the intrinsic variant of the Q4_K int8 matvec may be used, by RUNNING BOTH
    /// VARIANTS on a tiny synthetic problem and requiring them to agree exactly.
    ///
    /// <para><b>Why it has to be the real kernel.</b> The obvious cheap gate — dispatch the
    /// intrinsic on representative operands and check the arithmetic — was built first and
    /// measured, and it does not work. On the AMD Vega reference part the isolated intrinsic is
    /// exact for 8192/8192 samples drawn from this kernel's own operand population (4-bit nibbles
    /// and the <c>0x01010101</c> ones vector; its fault needs a sign-extended weight byte, which
    /// this kernel can never produce) — yet the same intrinsic inside the full kernel yields
    /// 1.3-4.2% relative error against the FP path. The corruption is a property of the compiled
    /// kernel, not of the operands, so no amount of operand sampling can detect it.</para>
    ///
    /// <para><b>Why it can be tiny.</b> The fault was measured across shapes from 8×256 up to
    /// 8192×2048 and reproduces at every one of them, including a single workgroup over a single
    /// 256-element super-block. So a probe costing one dispatch pair on 1,152 bytes of weights is
    /// as sensitive as one at full trunk size.</para>
    ///
    /// <para><b>Why exact equality is the right threshold.</b> Both variants compute the same
    /// integer dot and then apply an identical float expression, so on hardware where the intrinsic
    /// is correct they are bit-identical. Demanding equality avoids inventing a tolerance that
    /// would have to separate int8 quantization noise from driver corruption — the ambiguity that
    /// let the original bug through an absolute-tolerance test in the first place.</para>
    ///
    /// <para>Fail-safe in every direction: no extension, a probe mismatch, or any exception all
    /// yield the hand-written path. <c>STINGRAY_VULKAN_DP4A=0</c> forces it off,
    /// <c>=1</c> forces it on (bisection escape hatch — skips the probe entirely).</para>
    /// </summary>
    private bool DecideDp4aUsable()
    {
        string? forced = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_DP4A");
        if (forced == "0") return false;
        if (forced == "1") return HasShaderIntegerDotProduct;
        if (!HasShaderIntegerDotProduct) return false;

        const int rows = 8, cols = 256, nTok = 4;   // one workgroup, one super-block per row
        Tensor? w = null, inp = null, outp = null;
        try
        {
            // Synthetic Q4_K: one 144-byte block per row. Fixed d/dmin so the probe is
            // deterministic, and full-range packed bytes so scales, mins and every nibble
            // position are exercised.
            var bytes = new byte[rows * 144];
            var rng = new Random(0x51A7);
            for (int off = 0; off < bytes.Length; off += 144)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan(off, 2), BitConverter.HalfToUInt16Bits((Half)0.0312f));
                BitConverter.TryWriteBytes(bytes.AsSpan(off + 2, 2), BitConverter.HalfToUInt16Bits((Half)0.0015f));
                for (int j = 4; j < 144; j++) bytes[off + j] = (byte)rng.Next(0, 256);
            }
            var asFloats = new float[bytes.Length / 4];
            bytes.CopyTo(MemoryMarshal.AsBytes(asFloats.AsSpan()));

            var input = new float[nTok * cols];
            for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);

            w = Upload(asFloats, new TensorShape([asFloats.Length]));
            inp = Upload(input, new TensorShape([nTok * cols]));
            outp = Allocate(new TensorShape([nTok * rows]));

            var manual = new float[nTok * rows];
            var intrinsic = new float[nTok * rows];

            _dp4aIntrinsicUsable = false;
            ResetQ4KInt8PipelineForTesting();
            MatMulBatched(outp, w, inp, nTok, DType.Q4_K);
            Download(outp, manual);

            _dp4aIntrinsicUsable = true;
            ResetQ4KInt8PipelineForTesting();
            MatMulBatched(outp, w, inp, nTok, DType.Q4_K);
            Download(outp, intrinsic);

            for (int i = 0; i < manual.Length; i++)
                if (manual[i] != intrinsic[i])
                    return false;

            // Guard against a degenerate probe silently passing: if the int8 path bailed to the FP
            // fallback (which would set HasShaderIntegerDotProduct false), or every output came out
            // zero, the comparison proved nothing.
            if (!HasShaderIntegerDotProduct) return false;
            bool allZero = true;
            for (int i = 0; i < manual.Length && allZero; i++) allZero = manual[i] == 0f;
            return !allZero;
        }
        catch (Exception)
        {
            return false;
        }
        finally
        {
            _dp4aIntrinsicUsable = null;   // the caller assigns the decision
            ResetQ4KInt8PipelineForTesting();
            if (outp is not null) Free(outp);
            if (inp is not null) Free(inp);
            if (w is not null) Free(w);
        }
    }

    /// <summary>
    /// Dispatch <see cref="Shaders.IntegerDotProbe"/> over <paramref name="operands"/> (packed
    /// weight/activation uint pairs) and return the raw <c>dotPacked4x8AccSatEXT</c> results
    /// (perf-loop task #6).
    ///
    /// <para>Diagnostic only — it deliberately reports what the device produced rather than a
    /// pass/fail verdict, because the question it was written to answer is whether an isolated
    /// probe can see the fault that corrupts the real int8 matvec kernels on this driver. Returns
    /// <c>null</c> when the device does not advertise integer dot product at all.</para>
    /// </summary>
    internal float[]? ProbeIntegerDotRaw(ReadOnlySpan<uint> operands)
    {
        if (!HasShaderIntegerDotProduct) return null;
        if (operands.Length == 0 || operands.Length % 2 != 0)
            throw new ArgumentException("operands must be a non-empty sequence of (weight, activation) pairs.",
                nameof(operands));

        int count = operands.Length / 2;
        var opBytes = MemoryMarshal.AsBytes(operands);

        using var pipe = new ComputePipeline(this, Shaders.IntegerDotProbe, 2, pushConstantSize: sizeof(uint));
        var opBuf = UploadRaw(opBytes, new TensorShape([operands.Length]), DType.Float32);
        var outBuf = Allocate(new TensorShape([count]));
        try
        {
            uint n = (uint)count;
            pipe.DispatchWith(_transferCmd, [GetBuffer(opBuf), GetBuffer(outBuf)], (n + 63u) / 64u,
                pushConstants: &n);
            var results = new float[count];
            Download(outBuf, results);
            return results;
        }
        finally
        {
            Free(outBuf);
            Free(opBuf);
        }
    }

    /// <summary>Sgemm consumes raw Q4_0, Q3_K, Q4_K, Q5_K, Q6_K and Q8_0 B operands (IsQuantGemmDType).</summary>
    public bool SupportsQuantizedSgemm => true;

    /// <summary>fp32 x raw-bf16 GEMM via Shaders.SgemmBf16W, or SgemmBf16WFull without shaderFloat16.</summary>
    public bool SupportsBf16WeightSgemm => true;

    /// <summary>fp32 x raw fp8-E4M3 GEMM via Shaders.SgemmFp8W, or SgemmFp8WFull without shaderFloat16.</summary>
    public bool SupportsFp8WeightSgemm => true;

    public SgemmPrecision BestSgemmPrecision =>
        HasShaderFloat16Int8 && Has16BitStorage ? SgemmPrecision.Fp16 :
        SgemmPrecision.Fp32;

    public bool SupportsGpuDequant => HasShaderFloat16Int8 && Has16BitStorage;

    public void PrintDeviceInfo()
    {
        Console.WriteLine($"Device: {Name}");
        Console.WriteLine($"  API: {_deviceProperties.apiVersion}");
        Console.WriteLine($"  Compute queue family: {_computeQueueFamily}");
        for (int i = 0; i < (int)_memoryProperties.memoryHeapCount; i++)
        {
            var heap = _memoryProperties.memoryHeaps[i];
            var flags = (heap.flags & VkMemoryHeapFlags.DeviceLocal) != 0 ? "VRAM" : "RAM";
            Console.WriteLine($"  Heap {i}: {heap.size / 1024 / 1024}MB ({flags})");
        }
        Console.WriteLine(IsIntegratedGpu
            ? $"  Placement budget: {VramBytes / 1024 / 1024}MB (integrated GPU — {UmaHeapFraction:P0} of the shared heap)"
            : $"  Placement budget: {VramBytes / 1024 / 1024}MB (device-local)");

        var found = new List<string>();
        if (Has8BitStorage) found.Add("8bit_storage");
        if (Has16BitStorage) found.Add("16bit_storage");
        if (HasShaderFloat16Int8) found.Add("float16_int8");
        if (HasCooperativeMatrix) found.Add("cooperative_matrix");
        if (HasSubgroupSizeControl) found.Add("subgroup_size_control");
        if (HasShaderIntegerDotProduct) found.Add("integer_dot_product");
        if (HasShaderBfloat16) found.Add("bfloat16");
        if (HasShaderFloat8) found.Add("float8_e4m3");
        if (found.Count > 0)
            Console.WriteLine($"  Compute extensions: {string.Join(", ", found)}");
        Console.WriteLine($"  Best SGEMM precision: {BestSgemmPrecision}");
    }

    /// <summary>
    /// True when the device reports <see cref="VkPhysicalDeviceType.IntegratedGpu"/>, i.e. it has
    /// no private VRAM and shares the system memory pool with the CPU. Changes how
    /// <see cref="VramBytes"/> is derived — see there.
    /// </summary>
    public bool IsIntegratedGpu => _deviceProperties.deviceType == VkPhysicalDeviceType.IntegratedGpu;

    /// <summary>
    /// Fraction of an integrated GPU's shared heap offered as a placement budget. The heap is
    /// physical system RAM the CPU is simultaneously using (weights are memory-mapped host-side,
    /// and the CPU fallback paths allocate from the same pool), so claiming all of it would
    /// double-count. Override with <c>STINGRAY_VULKAN_UMA_FRACTION</c> (0.05–2.0) to push
    /// harder on a box dedicated to inference.
    ///
    /// EXPERIMENTAL, &gt;1.0: this deliberately asks our OWN budgeting math for more bytes than
    /// the device's reported heap size (<c>Heap.size</c> from
    /// <c>vkGetPhysicalDeviceMemoryProperties</c>) — a number the AMD driver chose to advertise
    /// for this UMA heap, not necessarily "all RAM actually available for GPU-mappable
    /// allocations." Whether a value &gt;1.0 works depends on whether that reported size is a
    /// hard ceiling the ICD enforces at <c>vkAllocateMemory</c> time, or just advisory metadata
    /// the OS will honor allocations past (using real system RAM headroom the advertised number
    /// doesn't account for) — this override exists specifically so that question can be
    /// answered by trying it, not guessed at. See
    /// docs/4-performance/gpu/084-vulkan-large-tensor-sharding-plan.md's Follow-up 8/9 for the measured answer on
    /// one specific device. The 2.0 ceiling here is a sanity bound against a typo (e.g. an
    /// accidental extra digit), not a claim that 2.0 is safe on every machine — the dense-FFN
    /// layer loop catches allocation failures cleanly, but later MANDATORY uploads (e.g. the MTP
    /// head) are not wrapped, so a value pushed far enough past what the OS will actually back
    /// can still surface as an unhandled crash rather than a graceful message.
    /// </summary>
    private static double UmaHeapFraction
    {
        get
        {
            var raw = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_UMA_FRACTION");
            return double.TryParse(raw, System.Globalization.NumberStyles.Float,
                       System.Globalization.CultureInfo.InvariantCulture, out var f)
                   && f is >= 0.05 and <= 2.0
                ? f
                : 0.5;
        }
    }

    /// <summary>
    /// Memory budget in bytes usable for weight/KV placement.
    ///
    /// <para>On a discrete GPU this is the sum of the DEVICE_LOCAL heaps — the card's own VRAM.
    /// Host-visible system-RAM heaps are deliberately excluded: they sit across PCIe and are not
    /// VRAM in any useful sense.</para>
    ///
    /// <para>On an <b>integrated</b> GPU that rule reports near-zero and silently forces a CPU
    /// fallback. Such devices expose one or two small DEVICE_LOCAL carve-outs (a firmware-reserved
    /// aperture, typically 256 MB) alongside the large host-visible heap that is the real
    /// allocatable pool — e.g. this codebase's AMD Radeon reference iGPU reports heaps of
    /// 256 MB (DEVICE_LOCAL), 31.4 GiB (host-visible), 256 MB (DEVICE_LOCAL). Summing only the
    /// device-local heaps yields 512 MB, which <c>TierPlanner.ReservedVramBytes</c> then withholds
    /// in full (its floor is 512 MB), leaving a budget of exactly zero and dropping every model —
    /// however small — onto the CPU. So for integrated devices the largest host-visible heap is
    /// used instead, scaled by <see cref="UmaHeapFraction"/> because the CPU shares that same
    /// physical memory.</para>
    /// </summary>
    public ulong VramBytes
    {
        get
        {
            ulong deviceLocal = 0, largestHostVisible = 0;
            for (int i = 0; i < (int)_memoryProperties.memoryHeapCount; i++)
            {
                var heap = _memoryProperties.memoryHeaps[i];
                if ((heap.flags & VkMemoryHeapFlags.DeviceLocal) != 0)
                    deviceLocal += heap.size;
                else if (heap.size > largestHostVisible)
                    largestHostVisible = heap.size;
            }

            if (!IsIntegratedGpu) return deviceLocal;

            // Unified memory: prefer the shared heap when it is genuinely the larger pool, so a
            // device that really does expose all its memory as DEVICE_LOCAL keeps that value.
            ulong shared = (ulong)(largestHostVisible * UmaHeapFraction);
            return Math.Max(deviceLocal, shared);
        }
    }

    /// <summary>One memory type the device advertises: its index, property flags, heap index and that heap's size in bytes.</summary>
    public readonly record struct MemoryTypeInfo(int Index, VkMemoryPropertyFlags Flags, uint HeapIndex, ulong HeapSize);

    /// <summary>The device's memory types, read-only, for diagnostics (for example, whether a host-cached download staging type exists).</summary>
    public IReadOnlyList<MemoryTypeInfo> MemoryTypes
    {
        get
        {
            var list = new List<MemoryTypeInfo>((int)_memoryProperties.memoryTypeCount);
            for (int i = 0; i < (int)_memoryProperties.memoryTypeCount; i++)
            {
                uint heap = _memoryProperties.memoryTypes[i].heapIndex;
                list.Add(new MemoryTypeInfo(i, _memoryProperties.memoryTypes[i].propertyFlags, heap,
                    _memoryProperties.memoryHeaps[(int)heap].size));
            }
            return list;
        }
    }

    /// <summary>Find the memory type index matching the requested flags.</summary>
    public uint FindMemoryType(uint typeFilter, VkMemoryPropertyFlags properties)
    {
        for (int i = 0; i < (int)_memoryProperties.memoryTypeCount; i++)
        {
            if ((typeFilter & (1u << i)) != 0 &&
                (_memoryProperties.memoryTypes[i].propertyFlags & properties) == properties)
                return (uint)i;
        }
        throw new InvalidOperationException($"No memory type found for filter={typeFilter}, properties={properties}");
    }

    // ================================================================
    //  Physical device selection
    // ================================================================

    private VkPhysicalDevice SelectPhysicalDevice(int deviceIndex)
    {
        uint count = 0;
        _vki.vkEnumeratePhysicalDevices(&count, null);
        if (count == 0) throw new InvalidOperationException("No Vulkan-capable GPU found");

        var devices = new VkPhysicalDevice[count];
        fixed (VkPhysicalDevice* p = devices)
            _vki.vkEnumeratePhysicalDevices(&count, p);

        // Explicit device requested via --device: honor it exactly (no discrete-GPU fallback).
        if (deviceIndex >= 0)
        {
            if (deviceIndex >= (int)count)
                throw new InvalidOperationException(
                    $"--device {deviceIndex}: only {count} Vulkan device(s) present (valid indices 0..{count - 1}).");
            var chosen = devices[deviceIndex];
            if (!HasComputeQueue(chosen))
                throw new InvalidOperationException(
                    $"--device {deviceIndex}: the selected Vulkan device has no compute queue.");
            return chosen;
        }

        // Prefer a discrete GPU, fall back to any other. A software device (llvmpipe) is far slower than our own CPU code, so only an
        // explicit index selects it.
        VkPhysicalDevice fallback = default;
        foreach (var gpu in devices)
        {
            var props = _vki.vkGetPhysicalDeviceProperties(gpu);
            if (props.deviceType == VkPhysicalDeviceType.DiscreteGpu)
                return gpu;
            if (fallback.IsNull && props.deviceType != VkPhysicalDeviceType.Cpu && HasComputeQueue(gpu))
                fallback = gpu;
        }
        return fallback.IsNull
            ? throw new InvalidOperationException("No compute-capable GPU found")
            : fallback;
    }

    private bool HasComputeQueue(VkPhysicalDevice gpu)
    {
        uint count = 0;
        _vki.vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, null);
        var families = new VkQueueFamilyProperties[count];
        fixed (VkQueueFamilyProperties* p = families)
            _vki.vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, p);
        return families.Any(f => (f.queueFlags & VkQueueFlags.Compute) != 0);
    }

    private uint FindComputeQueueFamily()
    {
        uint count = 0;
        _vki.vkGetPhysicalDeviceQueueFamilyProperties(_physicalDevice, &count, null);
        var families = new VkQueueFamilyProperties[count];
        fixed (VkQueueFamilyProperties* p = families)
            _vki.vkGetPhysicalDeviceQueueFamilyProperties(_physicalDevice, &count, p);

        // Prefer dedicated compute queue (no graphics bit) for async compute
        uint dedicated = uint.MaxValue;
        uint shared = uint.MaxValue;
        for (uint i = 0; i < count; i++)
        {
            if ((families[i].queueFlags & VkQueueFlags.Compute) == 0) continue;
            if ((families[i].queueFlags & VkQueueFlags.Graphics) == 0)
                dedicated = i;  // Pure compute queue — best for async dispatch
            else if (shared == uint.MaxValue)
                shared = i;
        }
        return dedicated != uint.MaxValue ? dedicated : shared != uint.MaxValue ? shared
            : throw new InvalidOperationException("No compute queue family found");
    }

    // ================================================================
    //  Buffer tracking: Tensor.Handle → GpuBuffer
    // ================================================================

    private readonly ConcurrentDictionary<nint, GpuBuffer> _buffers = new();

    /// <summary>
    /// Number of GPU buffers currently allocated through this backend. A diagnostic for leak checks: a streamed-expert
    /// run that uploads and evicts for thousands of tokens must keep this bounded.
    /// </summary>
    public int LiveBufferCount => _buffers.Count;
    private long _nextHandle = 1;

    public GpuBuffer GetBuffer(Tensor tensor) =>
        _buffers.TryGetValue(tensor.Handle, out var buf)
            ? buf
            : throw new InvalidOperationException($"Tensor handle {tensor.Handle} not found");

    public GpuBuffer GetBuffer(nint handle) =>
        _buffers.TryGetValue(handle, out var buf)
            ? buf
            : throw new InvalidOperationException($"Handle {handle} not found");

    // ================================================================
    //  IComputeBackend — Memory management
    // ================================================================

    // Real GPU live/peak memory tracking (2026-09-12, docs/067 Stage 4's measurement gate) --
    // gated behind the same STINGRAY_PROFILE_GPU_SPLIT=1 flag. Tracks bytes for device-local
    // allocations (Allocate + the Upload/UploadHalf paths that call CreateDeviceLocal), not
    // staging/pinned buffers -- this is specifically to answer "how much simultaneously-live
    // device memory does cross-block residency need on this UMA iGPU," not total driver overhead.
    private static long s_profLiveBytes;
    private static long s_profPeakBytes;
    private static long s_profLiveTensorCount;

    private static void TrackAlloc(ulong byteSize)
    {
        if (!s_profGpuSplit) return;
        long live = Interlocked.Add(ref s_profLiveBytes, (long)byteSize);
        Interlocked.Increment(ref s_profLiveTensorCount);
        long peak, cur;
        do { peak = s_profPeakBytes; cur = live; if (cur <= peak) break; }
        while (Interlocked.CompareExchange(ref s_profPeakBytes, cur, peak) != peak);
    }

    private static void TrackFree(ulong byteSize)
    {
        if (!s_profGpuSplit) return;
        Interlocked.Add(ref s_profLiveBytes, -(long)byteSize);
        Interlocked.Decrement(ref s_profLiveTensorCount);
    }

    /// <summary>Prints the current live/peak GPU device-local memory since the last
    /// <see cref="ResetGpuProfile"/>, if profiling is enabled. Real, not estimated -- tracks every
    /// Allocate/Upload/Free call, not a static guess.</summary>
    public static void PrintGpuMemoryProfile(string label)
    {
        if (!s_profGpuSplit) return;
        Console.Error.WriteLine($"[GPU-mem:{label}] live={s_profLiveBytes / (1024.0 * 1024.0):F1}MB peak={s_profPeakBytes / (1024.0 * 1024.0):F1}MB liveTensors={s_profLiveTensorCount}");
    }

    public Tensor Allocate(TensorShape shape, DType dtype = DType.Float32, bool exact = false)
    {
        // Vulkan path doesn't pool/round; the exact hint is a no-op here.
        _ = exact;
        ulong byteSize = (ulong)(shape.ElementCount * DTypeInfo.BytesPerElement(dtype));
        GpuBuffer gpuBuf = TakeFromDevicePool(byteSize) ?? GpuBuffer.CreateDeviceLocal(this, byteSize,
            VkBufferUsageFlags.StorageBuffer | VkBufferUsageFlags.TransferSrc | VkBufferUsageFlags.TransferDst);

        var handle = (nint)Interlocked.Increment(ref _nextHandle);
        _buffers[handle] = gpuBuf;
        TrackAlloc(byteSize);
        return new Tensor(shape, dtype, handle, this);
    }

    private GpuBuffer? TakeFromDevicePool(ulong byteSize)
    {
        lock (_devicePool)
        {
            if (!_devicePool.TryGetValue(byteSize, out var kept) || kept.Buffers.Count == 0) return null;
            _devicePool[byteSize] = (kept.Buffers, ++_devicePoolClock);
            _devicePoolBytes -= byteSize;
            return kept.Buffers.Pop();
        }
    }

    private void ReturnToDevicePool(GpuBuffer buf)
    {
        lock (_devicePool)
        {
            var buffers = _devicePool.TryGetValue(buf.Size, out var kept) ? kept.Buffers : new Stack<GpuBuffer>();
            buffers.Push(buf);
            _devicePool[buf.Size] = (buffers, ++_devicePoolClock);
            _devicePoolBytes += buf.Size;
            while (_devicePoolBytes > DevicePoolCapBytes)
            {
                var idle = _devicePool.Values.Where(size => size.Buffers.Count > 0).MinBy(size => size.LastUse).Buffers.Pop();
                _devicePoolBytes -= idle.Size;
                _destroyAfterBatch.Add(idle);
            }
        }
    }

    public void Free(Tensor tensor)
    {
        if (!_buffers.TryRemove(tensor.Handle, out var buf)) return;
        TrackFree(buf.Size);
        // What a thread beside the device's work gives back is in no command, and is not wanted again.
        if (!_recordingImageBatch || t_uploadsBeside) buf.Dispose();
        else ReturnToDevicePool(buf);
    }

    /// <summary>
    /// Allocate a pinned host-visible buffer accessible from both CPU and GPU.
    /// The buffer can be mapped for CPU read/write and used as a GPU storage buffer.
    /// Ideal for small, frequently-transferred data like hidden states.
    /// </summary>
    public Tensor AllocatePinned(TensorShape shape, DType dtype = DType.Float32)
    {
        ulong byteSize = (ulong)(shape.ElementCount * DTypeInfo.BytesPerElement(dtype));
        var gpuBuf = GpuBuffer.CreatePinned(this, byteSize, VkBufferUsageFlags.StorageBuffer);
        return Register(gpuBuf, shape, dtype);
    }

    /// <summary>Unmap a previously mapped pinned tensor.</summary>
    public unsafe float* MapPinned(Tensor tensor)
    {
        var buf = GetBuffer(tensor);
        return (float*)buf.Map();
    }

    /// <summary>Unmap a previously mapped pinned tensor.</summary>
    public void UnmapPinned(Tensor tensor)
    {
        var buf = GetBuffer(tensor);
        buf.Unmap();
    }

    /// <summary>Write float data directly into a host-visible / pinned tensor without command buffer transfers.</summary>
    public unsafe void WritePinned(Tensor tensor, ReadOnlySpan<float> data)
    {
        var buf = GetBuffer(tensor);
        if (buf.IsHostVisible)
        {
            float* mapped = (float*)buf.Map();
            data.CopyTo(new Span<float>(mapped, data.Length));
            buf.Unmap();
        }
        else
        {
            var temp = Upload(data, tensor.Shape);
            CopyBuffer(GetBuffer(temp), buf, (ulong)(data.Length * sizeof(float)));
            Free(temp);
        }
    }

    // Cached staging buffer for uploads (avoids per-call alloc/free)
    private GpuBuffer? _uploadStaging;
    private ulong _uploadStagingSize;
    private readonly Lock _uploadStagingGate = new();

    // Real per-dispatch timing split (2026-09-12), gated behind STINGRAY_PROFILE_GPU_SPLIT=1 --
    // added to answer "is Vulkan slow because of GPU arithmetic, or because of the CPU<->GPU
    // synchronization tax around every operation" (see docs/00-current-work.md's iGPU
    // architecture-analysis entry) with a real measurement instead of continuing to guess.
    // SubmitAndWaitMs covers vkQueueSubmit + the actual GPU execution + the fence wait combined
    // (Vulkan gives no cheaper way to separate "GPU busy" from "waiting for GPU" without a
    // timestamp-query extension not wired up here); StagingCopyMs covers the CPU-side Map/memcpy
    // into the upload/download staging buffers. DispatchCount is the number of SubmitAndWait calls
    // -- each one is a full synchronous round-trip when not inside a BeginBatch()/EndBatch() or
    // BeginRecord()/EndRecordAndSubmit() session.
    private static bool s_profGpuSplit = Environment.GetEnvironmentVariable("STINGRAY_PROFILE_GPU_SPLIT") == "1";
    private static double s_profSubmitWaitMs;
    private static long s_profBuffers, s_profBufferBytes, s_profBufferTicks;

    /// <summary>For <see cref="CountMemory"/>: now, or 0 without the profile.</summary>
    internal static long MemoryClock() => s_profGpuSplit ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

    /// <summary>Counts a buffer created (or with no bytes, freed) since <paramref name="start"/>, for the profile.</summary>
    internal static void CountMemory(long bytes, long start)
    {
        if (start == 0) return;
        Interlocked.Add(ref s_profBufferTicks, System.Diagnostics.Stopwatch.GetTimestamp() - start);
        Interlocked.Add(ref s_profBufferBytes, bytes);
        if (bytes > 0) Interlocked.Increment(ref s_profBuffers);
    }

    private static double s_profStagingCopyMs;
    private static long s_profDispatchCount;

    /// <summary>True when <c>STINGRAY_PROFILE_GPU_SPLIT=1</c>: the GPU-split counters are being accumulated (and perturb what they measure).</summary>
    public static bool GpuProfileEnabled => s_profGpuSplit;

    /// <summary>Current GPU-split totals since the last <see cref="ResetGpuProfile"/>: submit+GPU+fence-wait ms, staging memcpy ms, submit count. All zero unless profiling is enabled.</summary>
    public static (double SubmitWaitMs, double StagingCopyMs, long Dispatches) GpuProfileSnapshot() =>
        (s_profSubmitWaitMs, s_profStagingCopyMs, s_profDispatchCount);

    /// <summary>Resets the real GPU-split profiling counters (see <see cref="s_profGpuSplit"/>'s
    /// doc comment) -- call before timing one denoising run to isolate its own numbers.</summary>
    public static void ResetGpuProfile()
    {
        s_profSubmitWaitMs = 0;
        s_profStagingCopyMs = 0;
        s_profDispatchCount = 0;
        s_profBuffers = s_profBufferBytes = s_profBufferTicks = 0;
    }

    /// <summary>Prints the accumulated real GPU-split profile since the last <see cref="ResetGpuProfile"/>, if <c>STINGRAY_PROFILE_GPU_SPLIT=1</c> is set; a no-op otherwise.</summary>
    public static void PrintGpuProfile(string label)
    {
        if (!s_profGpuSplit) return;
        Console.Error.WriteLine($"[GPU-split:{label}] dispatches={s_profDispatchCount} submitWait={s_profSubmitWaitMs:F1}ms stagingCopy={s_profStagingCopyMs:F1}ms (submit+GPU-exec+fence-wait vs CPU-side staging memcpy)");
        Console.Error.WriteLine($"[GPU-split:{label}] buffers created={s_profBuffers} ({s_profBufferBytes / 1e9:F1} GB), creating and freeing them took {s_profBufferTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F0}ms over all threads");
    }

    public Tensor Upload(ReadOnlySpan<float> data, TensorShape shape, bool exact = false)
        => UploadBytes(MemoryMarshal.AsBytes(data), shape, DType.Float32);

    /// <summary>A new buffer on the device with these bytes, whatever they stand for.</summary>
    private Tensor UploadBytes(ReadOnlySpan<byte> data, TensorShape shape, DType dtype)
    {
        var gpuBuf = CreateForUpload(data.Length);
        if (gpuBuf.IsHostVisible)
        {
            fixed (byte* source = data)
            {
                byte* from = source, to = (byte*)gpuBuf.Map();
                InParts(data.Length, UploadPart, (at, count) => new ReadOnlySpan<byte>(from + at, count).CopyTo(new Span<byte>(to + at, count)));
                gpuBuf.Unmap();
            }
        }
        else WriteThroughStaging(data, gpuBuf);
        return Register(gpuBuf, shape, dtype);
    }

    public Tensor UploadHalf(TensorShape shape, HalfFill fill)
    {
        long count = shape.ElementCount;
        var gpuBuf = CreateForUpload(count * sizeof(Half));
        if (gpuBuf.IsHostVisible)
        {
            Half* to = (Half*)gpuBuf.Map();
            InParts(count, UploadPart / sizeof(Half), (at, length) => fill(at, new Span<Half>(to + at, length)));
            gpuBuf.Unmap();
        }
        else
        {
            var values = GC.AllocateUninitializedArray<Half>(checked((int)count));
            InParts(count, UploadPart / sizeof(Half), (at, length) => fill(at, values.AsSpan((int)at, length)));
            WriteThroughStaging(MemoryMarshal.AsBytes<Half>(values), gpuBuf);
        }
        return Register(gpuBuf, shape, DType.Float16);
    }

    private const int UploadPart = 4 << 20;

    // Large uploads in parallel, small ones on this thread.
    private static void InParts(long total, int part, Action<long, int> body)
    {
        if (total <= part) body(0, (int)total);
        else Parallel.For(0L, (total + part - 1) / part, i => body(i * part, (int)Math.Min(part, total - i * part)));
    }

    private GpuBuffer CreateForUpload(long bytes)
    {
        // The staging copy would use the command buffer that is being recorded. Refused where no copy is needed too, so that such a fault shows on every device.
        if (_recording && !t_uploadsBeside) throw new InvalidOperationException("Upload before the batch is recorded, not during it.");
        return GpuBuffer.CreateForUpload(this, ((ulong)bytes + 3) & ~3UL, VkBufferUsageFlags.StorageBuffer | VkBufferUsageFlags.TransferDst);   // the shaders read whole 32-bit words
    }

    private Tensor Register(GpuBuffer buffer, TensorShape shape, DType dtype)
    {
        var handle = (nint)Interlocked.Increment(ref _nextHandle);
        _buffers[handle] = buffer;
        TrackAlloc(buffer.Size);
        return new Tensor(shape, dtype, handle, this);
    }

    /// <summary>Copies bytes to the start of a device buffer in pieces, so that the staging buffer stays small however large the weight is.</summary>
    [ThreadStatic] private static bool t_uploadsBeside;

    /// <summary>The command buffers of the device's work belong to the thread that computes.</summary>
    internal static void RefuseBesideUploads()
    {
        if (t_uploadsBeside) throw new InvalidOperationException("Only uploads and releases run beside the device's work.");
    }

    /// <summary>Integrated graphics only: there an upload is a write to shared memory, which needs nothing of the device's queue. The rare copy, when shared memory has
    /// run out, uses a command buffer of its own.</summary>
    public bool CanUploadBeside => IsIntegratedGpu;

    public void UploadBeside(Action uploads)
    {
        if (!CanUploadBeside) throw new NotSupportedException("Only integrated graphics take uploads while computing.");
        bool within = t_uploadsBeside;
        t_uploadsBeside = true;
        try { uploads(); }
        finally { t_uploadsBeside = within; }
    }

    private void WriteThroughStaging(ReadOnlySpan<byte> data, GpuBuffer target, ulong targetOffset = 0)
    {
        if (t_uploadsBeside)
        {
            WriteThroughAsyncStaging(data, target, targetOffset);
            return;
        }
        lock (_uploadStagingGate)
        {
            for (long at = 0; at < data.Length; at += MaxUploadStaging)
            {
                var piece = data.Slice((int)at, (int)Math.Min(MaxUploadStaging, data.Length - at));
                var staging = EnsureUploadStaging((ulong)piece.Length);
                var stagingSw = s_profGpuSplit ? System.Diagnostics.Stopwatch.StartNew() : null;
                piece.CopyTo(new Span<byte>(staging.Map(), piece.Length));
                staging.Unmap();
                if (stagingSw is not null) s_profStagingCopyMs += stagingSw.Elapsed.TotalMilliseconds;
                CopyBuffer(staging, target, (ulong)piece.Length, targetOffset + (ulong)at);
            }
        }
    }

    private const long MaxUploadStaging = 64 << 20;

    private GpuBuffer EnsureUploadStaging(ulong byteSize)
    {
        if (_uploadStaging == null || _uploadStagingSize < byteSize)
        {
            _uploadStaging?.Dispose();
            _uploadStaging = GpuBuffer.CreateStaging(this, byteSize, VkBufferUsageFlags.TransferSrc);
            _uploadStagingSize = byteSize;
        }
        return _uploadStaging;
    }

    /// <summary>
    /// Upload data to a new device-local GPU buffer using the background (async) command buffer.
    /// Safe to call from a background thread concurrently with the main thread's recording session.
    /// Uses a dedicated command pool isolated from the main-thread <c>_transferCmd</c>.
    /// </summary>
    public unsafe Tensor UploadBackground(ReadOnlySpan<float> data, TensorShape shape)
    {
        ulong byteSize = (ulong)(data.Length * sizeof(float));

        var gpuBuf = GpuBuffer.CreateDeviceLocal(this, byteSize,
            VkBufferUsageFlags.StorageBuffer | VkBufferUsageFlags.TransferDst);

        WriteThroughAsyncStaging(MemoryMarshal.AsBytes(data), gpuBuf);
        var handle = (nint)Interlocked.Increment(ref _nextHandle);
        _buffers[handle] = gpuBuf;
        return new Tensor(shape, DType.Float32, handle, this);
    }

    private void WriteThroughAsyncStaging(ReadOnlySpan<byte> data, GpuBuffer target, ulong targetOffset = 0)
    {
        lock (_asyncCmdLock)
        {
            ulong size = (ulong)Math.Min(MaxUploadStaging, data.Length);
            if (_asyncStaging == null || _asyncStagingSize < size)
            {
                _asyncStaging?.Dispose();
                _asyncStaging = GpuBuffer.CreateStaging(this, size, VkBufferUsageFlags.TransferSrc);
                _asyncStagingSize = size;
            }

            for (long at = 0; at < data.Length; at += MaxUploadStaging)
            {
                var piece = data.Slice((int)at, (int)Math.Min(MaxUploadStaging, data.Length - at));
                piece.CopyTo(new Span<byte>(_asyncStaging.Map(), piece.Length));
                _asyncStaging.Unmap();

                VkCommandBufferBeginInfo beginInfo = new() { flags = VkCommandBufferUsageFlags.OneTimeSubmit };
                _vkd.vkBeginCommandBuffer(_asyncCmd, &beginInfo).CheckResult();
                VkBufferCopy region = new() { dstOffset = targetOffset + (ulong)at, size = (ulong)piece.Length };
                _vkd.vkCmdCopyBuffer(_asyncCmd, _asyncStaging.Buffer, target.Buffer, 1, &region);
                _vkd.vkEndCommandBuffer(_asyncCmd).CheckResult();
                SubmitAndWaitAsync();
            }
        }
    }

    /// <summary>
    /// Releases the cached upload staging buffers when they have grown past <paramref name="keepBytes"/>. They grow to the largest single upload
    /// (the dequantised F32 output head is hundreds of MiB) and otherwise stay host-visible until the backend is disposed. A later upload simply allocates
    /// a buffer of the size it needs. Call once the big weights are up (plan 6 F2).
    /// </summary>
    public void TrimUploadStaging(ulong keepBytes = 16UL << 20)
    {
        lock (_uploadStagingGate)
        {
            if (_uploadStaging != null && _uploadStagingSize > keepBytes)
            {
                _uploadStaging.Dispose();
                _uploadStaging = null;
                _uploadStagingSize = 0;
            }
        }
        lock (_asyncCmdLock)
        {
            if (_asyncStaging != null && _asyncStagingSize > keepBytes)
            {
                _asyncStaging.Dispose();
                _asyncStaging = null;
                _asyncStagingSize = 0;
            }
        }
    }

    // Cached staging buffer for downloads (avoids per-call alloc/free)
    private GpuBuffer? _downloadStaging;
    private ulong _downloadStagingSize;
    private bool _downloadStagingCached;

    /// <summary>
    /// Device-to-host download staging uses a host-cached memory type when the device advertises one (A31; on by default
    /// since 2026-11-24, measured on the iGPU: a 9.6 MiB download went from 51.8 ms to 1.2 ms). Set to false to fall back to the
    /// ordinary write-combined staging type. Changing it takes effect at the next download.
    /// </summary>
    public bool DownloadStagingHostCached { get; set; } = true;

    /// <summary>Reuses the download staging buffer, or replaces it when it is too small or the cache setting has changed.</summary>
    private void EnsureDownloadStaging(ulong byteSize)
    {
        if (_downloadStaging == null || _downloadStagingSize < byteSize || _downloadStagingCached != DownloadStagingHostCached)
        {
            _downloadStaging?.Dispose();
            _downloadStaging = DownloadStagingHostCached
                ? GpuBuffer.CreateStagingHostCached(this, byteSize, VkBufferUsageFlags.TransferDst)
                : GpuBuffer.CreateStaging(this, byteSize, VkBufferUsageFlags.TransferDst);
            _downloadStagingSize = byteSize;
            _downloadStagingCached = DownloadStagingHostCached;
        }
    }

    // Q8_1 activation scratch for the DP4A batched Q4_K matvec (issue #308). Holds the
    // int8-quantized inputs for all nTok tokens: nTok · (cols/32) blocks × 36 bytes. Grown on
    // demand (current capacity tracked in bytes), reused across MatMulBatched calls, freed in
    // Dispose. Bound as an Int8 tensor; the shaders alias it as a uint[] SSBO.
    private Tensor? _q81BatchBuf;
    private long _q81BatchBufBytes;
    // When the scratch must grow MID-RECORDING (the BatchVerify trunk records many matmuls of
    // different cols into one submission), the old buffer is still referenced by already-recorded
    // dispatches — freeing it immediately is a use-after-free that faults the device. Stash it here
    // and free it after the next submit (when the GPU is idle), via FlushPendingScratchFrees().
    private readonly List<Tensor> _pendingScratchFrees = new();
    // int8 pipelines stranded by a mid-recording fallback (their Dispose must wait until the
    // recorded dispatches that reference them have been submitted + the GPU is idle).
    private readonly List<ComputePipeline> _pendingPipelineFrees = new();

    // Scratch buffers for MultiHeadAttentionTiled64_FP16 when Q, K, V are Float32.
    // Avoids per-attention-call vkAllocateMemory/vkFreeMemory churn in diffusion UNet/DiT loops.
    private Tensor? _mhaScratchQ;
    private long _mhaScratchQBytes;
    private Tensor? _mhaScratchK;
    private long _mhaScratchKBytes;
    private Tensor? _mhaScratchV;
    private long _mhaScratchVBytes;

    private Tensor EnsureMhaScratch(ref Tensor? tensor, ref long currentBytes, long elementCount)
    {
        long needed = elementCount * sizeof(Half);
        if (tensor is not null && currentBytes >= needed)
            return tensor;
        if (tensor is not null)
        {
            if (_recording) _pendingScratchFrees.Add(tensor);
            else Free(tensor);
        }
        tensor = Allocate(TensorShape.D1(elementCount), DType.Float16);
        currentBytes = needed;
        return tensor;
    }

    /// <summary>
    /// Ensure <see cref="_q81BatchBuf"/> is at least nTok·(cols/32)·36 bytes. Grows (re-allocates)
    /// on demand; the buffer is reused across calls and freed in Dispose. Growing during a recording
    /// session defers the old buffer's free until after the next submit (it may still be referenced
    /// by recorded-but-unsubmitted dispatches).
    /// </summary>
    private void EnsureQ81BatchBuf(int nTok, int cols)
    {
        long needed = (long)nTok * (cols / 32) * 36L;
        if (_q81BatchBuf is not null && _q81BatchBufBytes >= needed)
            return;
        if (_q81BatchBuf is not null)
        {
            if (_recording) _pendingScratchFrees.Add(_q81BatchBuf); // free after submit (GPU idle)
            else Free(_q81BatchBuf);
        }
        // Allocate as Int8 (1 byte/element) so ElementCount == byte count; the shaders alias it as
        // a uint[] SSBO. needed is a multiple of 36, hence a multiple of 4 → safe as uint words.
        _q81BatchBuf = Allocate(TensorShape.D1(needed), DType.Int8);
        _q81BatchBufBytes = needed;
    }

    /// <summary>Free Q8_1 scratch buffers stranded by a mid-recording grow. Called after a submit
    /// completes (the GPU is idle, so no recorded dispatch still references them).</summary>
    private void FlushPendingScratchFrees()
    {
        if (_pendingScratchFrees.Count > 0)
        {
            foreach (var t in _pendingScratchFrees) Free(t);
            _pendingScratchFrees.Clear();
        }
        if (_pendingPipelineFrees.Count > 0)
        {
            foreach (var p in _pendingPipelineFrees) p.Dispose();
            _pendingPipelineFrees.Clear();
        }
    }

    /// <summary>Dispose an int8 pipeline stranded by a mid-recording fallback. Defers the actual
    /// Dispose until after the next submit (GPU idle) if a recorded dispatch could still reference
    /// it (the quantize/matvec pipelines are shared across a recording session's matmuls).</summary>
    private void DisposeInt8PipelineDeferred(ComputePipeline? p)
    {
        if (p is null) return;
        if (_recording) _pendingPipelineFrees.Add(p);
        else p.Dispose();
    }

    /// <summary>
    /// Copy host floats into an existing device tensor (staging buffer + transfer, waits for
    /// completion). Must not be called while a command buffer is being recorded.
    /// </summary>
    public void UploadInto(Tensor dst, ReadOnlySpan<float> data)
        => UploadInto(dst, data, 0);

    /// <summary>Copies host floats into a device tensor at a float offset.</summary>
    public void UploadInto(Tensor dst, ReadOnlySpan<float> data, int offset)
    {
        if (offset < 0 || (long)offset + data.Length > dst.ElementCount)
            throw new ArgumentOutOfRangeException(nameof(offset));
        if (data.IsEmpty) return;
        RefuseBesideUploads();
        WriteThroughStaging(MemoryMarshal.AsBytes(data), GetBuffer(dst), (ulong)offset * sizeof(float));
    }

    public void Download(Tensor src, Span<float> dst) => DownloadBytes(src, MemoryMarshal.AsBytes(dst));

    private void DownloadBytes(Tensor src, Span<byte> dst)
    {
        var gpuBuf = GetBuffer(src);
        EnsureDownloadStaging((ulong)dst.Length);
        CopyBuffer(gpuBuf, _downloadStaging!, (ulong)dst.Length);

        var stagingSw = s_profGpuSplit ? System.Diagnostics.Stopwatch.StartNew() : null;
        new Span<byte>(_downloadStaging!.Map(), dst.Length).CopyTo(dst);
        _downloadStaging!.Unmap();
        if (stagingSw is not null) s_profStagingCopyMs += stagingSw.Elapsed.TotalMilliseconds;
    }

    public Tensor UploadHalf(ReadOnlySpan<Half> data, TensorShape shape) => UploadBytes(MemoryMarshal.AsBytes(data), shape, DType.Float16);

    public void DownloadHalf(Tensor src, Span<Half> dst) => DownloadBytes(src, MemoryMarshal.AsBytes(dst));

    public Tensor UploadBf16(ReadOnlySpan<ushort> data, TensorShape shape) => UploadBytes(MemoryMarshal.AsBytes(data), shape, DType.BFloat16);

    public void DownloadBf16(Tensor src, Span<ushort> dst) => DownloadBytes(src, MemoryMarshal.AsBytes(dst));

    public Tensor UploadFp8(ReadOnlySpan<byte> data, TensorShape shape) => UploadBytes(data, shape, DType.Float8E4M3);

    public void DownloadFp8(Tensor src, Span<byte> dst) => DownloadBytes(src, dst);

    /// <summary>
    /// Upload raw quantized bytes to a device-local GPU buffer.
    /// The returned tensor's shape is D1(byteLen) and its DType reflects the quantized format.
    /// </summary>
    public Tensor UploadRaw(ReadOnlySpan<byte> data, TensorShape shape, DType dtype, bool exact = false) => UploadBytes(data, shape, dtype);

    public Tensor UploadRaw(TensorShape shape, DType dtype, long bytes, RawFill fill)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(bytes, 1);
        var buffer = CreateForUpload(bytes);
        try
        {
            if (buffer.IsHostVisible)
            {
                byte* dest = (byte*)buffer.Map();
                try
                {
                    for (long at = 0; at < bytes; at += UploadPart)
                        fill(at, new Span<byte>(dest + at, (int)Math.Min(UploadPart, bytes - at)));
                }
                finally { buffer.Unmap(); }
            }
            else
            {
                // Bound host staging even for stacked multi-hundred-MB matrices.
                var part = GC.AllocateUninitializedArray<byte>((int)Math.Min(MaxUploadStaging, bytes));
                for (long at = 0; at < bytes; at += part.Length)
                {
                    int count = (int)Math.Min(part.Length, bytes - at);
                    fill(at, part.AsSpan(0, count));
                    WriteThroughStaging(part.AsSpan(0, count), buffer, (ulong)at);
                }
            }
            return Register(buffer, shape, dtype);
        }
        catch { buffer.Dispose(); throw; }
    }

    /// <summary>Replaces a complete raw upload buffer after its previous GPU use has finished.</summary>
    public void UploadRawInto(Tensor destination, ReadOnlySpan<byte> data)
    {
        if (_recording || _recordingImageBatch || t_uploadsBeside)
            throw new InvalidOperationException("Raw buffer replacement requires an idle command stream.");
        var buffer = GetBuffer(destination);
        if ((((ulong)data.Length + 3) & ~3UL) != buffer.Size || data.IsEmpty)
            throw new ArgumentException("Raw upload must match the buffer size.", nameof(data));
        if (buffer.IsHostVisible)
        {
            byte* mapped = (byte*)buffer.Map();
            try
            {
                data.CopyTo(new Span<byte>(mapped, data.Length));
                new Span<byte>(mapped + data.Length, checked((int)(buffer.Size - (ulong)data.Length))).Clear();
            }
            finally { buffer.Unmap(); }
        }
        else WriteThroughStaging(data, buffer);
    }

    public VkFence Fence => _fence;

    public void Synchronize()
    {
        _vkd.vkDeviceWaitIdle();
    }

    // ================================================================
    //  Buffer copy via command buffer
    // ================================================================

    private void CopyBuffer(GpuBuffer src, GpuBuffer dst, ulong size, ulong dstOffset = 0)
    {
        VkCommandBufferBeginInfo beginInfo = new()
        {
            flags = VkCommandBufferUsageFlags.OneTimeSubmit,
        };
        RefuseBesideUploads();
        _vkd.vkBeginCommandBuffer(_transferCmd, &beginInfo).CheckResult();

        VkBufferCopy copyRegion = new() { dstOffset = dstOffset, size = size };
        _vkd.vkCmdCopyBuffer(_transferCmd, src.Buffer, dst.Buffer, 1, &copyRegion);

        _vkd.vkEndCommandBuffer(_transferCmd).CheckResult();
        SubmitAndWait();
    }

    // ================================================================
    //  Compute shader pipelines (created lazily on first use)
    // ================================================================

    private ComputePipeline? _rmsNormPipeline;
    private ComputePipeline? _rmsNormBatchedPipeline;
    private ComputePipeline? _headNormPipeline;
    private ComputePipeline? _headNormBatchedPipeline;
    private ComputePipeline? _headNormPurePipeline;
    private ComputePipeline? _siluMulPipeline;
    private ComputePipeline? _geluTanhMulPipeline;
    private ComputePipeline? _softcapPipeline;
    private ComputePipeline? _siluPipeline;
    private ComputePipeline? _addInPlacePipeline;
    private ComputePipeline? _addScaledInPlacePipeline;
    private ComputePipeline? _scaleInPlacePipeline;
    private ComputePipeline? _xieluPipeline;
    private ComputePipeline? _ropeFactorsBatchedPipeline;
    private ComputePipeline? _matVecMxfp4Pipeline, _swigluOaiPipeline, _attentionSinksPipeline;
    private ComputePipeline? _matVecQ2KPipeline, _matVecIQ4NLPipeline;
    private ComputePipeline? _clearPipeline;
    private ComputePipeline? _elementwiseMulPipeline;
    private ComputePipeline? _ropePipeline;
    private ComputePipeline? _ropeBatchedPipeline;
    private ComputePipeline? _ropeNeoxPipeline;
    private ComputePipeline? _ropeNeoxBatchedPipeline;
    private ComputePipeline? _ropeNeoxWithFactorsPipeline;
    private ComputePipeline? _ropeNeoxPairPosPipeline;
    private ComputePipeline? _softmaxPipeline;
    private ComputePipeline? _sigmoidPipeline;
    private ComputePipeline? _matVecQ4KPipeline;
    private ComputePipeline? _matVecBatchedQ4KPipeline;
    private ComputePipeline? _matVecBatchedQ4KInt8Pipeline;
    private ComputePipeline? _quantizeQ8_1Pipeline;
    private ComputePipeline? _matVecBatchedQ6KPipeline;
    private ComputePipeline? _matVecBatchedQ6KInt8Pipeline;
    private ComputePipeline? _matVecQ6KPipeline;
    private ComputePipeline? _matVecQ5KPipeline;
    private ComputePipeline? _matVecQ8_0Pipeline;
    private ComputePipeline? _matVecQ4_0Pipeline;
    private ComputePipeline? _matVecF32Pipeline;
    private ComputePipeline? _matVecF16Pipeline;
    private ComputePipeline? _matVecIQ4XSPipeline;
    private ComputePipeline? _matVecIQ3SPipeline;
    private ComputePipeline? _matVecIQ3XXSPipeline;
    private ComputePipeline? _matVecQ3KPipeline;
    private ComputePipeline? _matVecIQ2SPipeline;
    private ComputePipeline? _kvAppendPipeline;
    private ComputePipeline? _attentionPipeline;
    private ComputePipeline? _kvAppendBatchedPipeline;
    private ComputePipeline? _attentionBatchedPipeline;
    private ComputePipeline? _attentionBatchedFlashPipeline;
    private ComputePipeline? _attentionBatchedFlashBf16Pipeline;
    private ComputePipeline? _kvAppendBatchedBf16Pipeline;
    private ComputePipeline? _attentionBatchedBf16Pipeline;
    private ComputePipeline? _kvAppendBatchedQ8Pipeline;
    private ComputePipeline? _attentionBatchedQ8Pipeline;
    private ComputePipeline? _kvAppendBf16Pipeline;
    private ComputePipeline? _attentionBf16Pipeline;
    private ComputePipeline? _kvAppendQ8Pipeline;
    private ComputePipeline? _attentionQ8Pipeline;
    private ComputePipeline? _splitKvPartialPipeline;
    private ComputePipeline? _splitKvPartialGqaPipeline;
    private ComputePipeline? _splitKvPartialGqaBf16Pipeline;
    private ComputePipeline? _splitKvPartialGqaQ8Pipeline;
    private ComputePipeline? _splitKvPartialBf16Pipeline;
    private ComputePipeline? _splitKvPartialQ8Pipeline;
    private ComputePipeline? _splitKvCombinePipeline;
    private ComputePipeline? _splitKvCombineSinksPipeline;
    private ComputePipeline? _snapKvScorePipeline;
    private ComputePipeline? _kvCompactPipeline;
    private ComputePipeline? _embedLookupPipeline;
    private ComputePipeline? _embedLookupQ4KPipeline;
    private ComputePipeline? _embedLookupQ6KPipeline;
    private ComputePipeline? _embedLookupQ3KPipeline;
    private ComputePipeline? _tqRotateQueryPipeline;
    private ComputePipeline? _tqKvAppendPipeline;
    private ComputePipeline? _tqAttentionPipeline;
    private ComputePipeline? _bufCopyPipeline;
    private ComputePipeline? _sgemmF32Pipeline;
    private ComputePipeline? _sgemmF16Pipeline;
    private ComputePipeline? _sgemmAheadF16Pipeline;        // Shaders.SgemmAheadF16 (DispatchAhead)
    private ComputePipeline? _sgemmAheadQ4KPipeline;        // Shaders.SgemmAheadQ4K (DispatchAhead)
    private ComputePipeline? _sgemmAheadQ40Pipeline;        // Shaders.SgemmAheadQ40 (DispatchAhead)
    private ComputePipeline? _sgemmAheadQ4KRadeonPipeline;  // Wider row strips for Krea-2 projections on AMD Cezanne
    private ComputePipeline? _halfInputsPipeline;           // Shaders.HalfInputs (DispatchAhead)
    private ComputePipeline? _halfInputsSiluGatePipeline;   // Shaders.HalfInputsSiluGate (DispatchAhead)
    private ComputePipeline? _halfInputsSigmoidGatePipeline;   // Shaders.HalfInputsSigmoidGate (SgemmSigmoidGate)
    private ComputePipeline? _addNormHalfPipeline;   // Shaders.AddNormHalf (AddNormSgemm)
    private ComputePipeline? _sgemmBf16WPipeline;
    private ComputePipeline? _sgemmBf16WFullPipeline;   // SgemmFull
    private ComputePipeline? _sgemmFp8WPipeline;
    private ComputePipeline? _sgemmSiluGateF16Pipeline;
    private ComputePipeline? _sgemmSiluGateBf16WPipeline;
    private ComputePipeline? _sgemmBf16Pipeline;
    private ComputePipeline? _sgemmFp8Pipeline;
    private ComputePipeline? _matMulTiledQ4KPipeline;   // Path 2 tiled GEMM
    // Dequant-in-shader GEMM family for GGUF K-quant weights (Shaders.SgemmQ*K, MatVecDqQ*K,
    // SgemmSiluGateQ*K), keyed by (kind, weight dtype).
    private readonly Dictionary<(QuantGemmKind, DType), ComputePipeline> _quantGemmPipelines = new();
    private enum QuantGemmKind { Sgemm, MatVec, SiluGate, SgemmSmall, SgemmHalf, SiluGateHalf, Unpack }

    /// <summary>STINGRAY_VK_MATVEC_V2=0 restores the original one-byte-per-lane Q8_0/Q4_0 mat-vec kernels (rollback switch).</summary>
    private static readonly bool MatVecV2Disabled = Environment.GetEnvironmentVariable("STINGRAY_VK_MATVEC_V2") == "0";

    /// <summary>Largest M routed to the small-M quantized GEMM (16-row x 64-weight-row tiles). 0 disables it. STINGRAY_VK_QGEMM_SMALLM overrides.</summary>
    private static readonly int QuantGemmSmallMMax = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_VK_QGEMM_SMALLM"), out int smallM) ? smallM : 32;

    private static bool IsQuantGemmDType(DType dt) => dt is DType.Q4_0 or DType.Q3_K or DType.Q4_K or DType.Q5_K or DType.Q6_K or DType.Q8_0;

    private unsafe ComputePipeline QuantGemmPipeline(QuantGemmKind kind, DType dt)
    {
        if (_quantGemmPipelines.TryGetValue((kind, dt), out var p)) return p;
        string src = (kind, dt) switch
        {
            (QuantGemmKind.Sgemm, DType.Q4_0) => Shaders.SgemmQ40,
            (QuantGemmKind.SgemmSmall, DType.Q4_0) => Shaders.SgemmQ40Small,
            (QuantGemmKind.MatVec, DType.Q4_0) => Shaders.MatVecDqQ40,
            (QuantGemmKind.SiluGate, DType.Q4_0) => Shaders.SgemmSiluGateQ40,
            (QuantGemmKind.Sgemm, DType.Q3_K) => Shaders.SgemmQ3K,
            (QuantGemmKind.Sgemm, DType.Q4_K) => Shaders.SgemmQ4K,
            (QuantGemmKind.Sgemm, DType.Q5_K) => Shaders.SgemmQ5K,
            (QuantGemmKind.SgemmSmall, DType.Q3_K) => Shaders.SgemmQ3KSmall,
            (QuantGemmKind.SgemmSmall, DType.Q4_K) => Shaders.SgemmQ4KSmall,
            (QuantGemmKind.SgemmSmall, DType.Q5_K) => Shaders.SgemmQ5KSmall,
            (QuantGemmKind.Sgemm, DType.Q6_K) => Shaders.SgemmQ6K,
            (QuantGemmKind.SgemmSmall, DType.Q6_K) => Shaders.SgemmQ6KSmall,
            (QuantGemmKind.Sgemm, DType.Q8_0) => Shaders.SgemmQ80,
            (QuantGemmKind.SgemmSmall, DType.Q8_0) => Shaders.SgemmQ80Small,
            (QuantGemmKind.MatVec, DType.Q3_K) => Shaders.MatVecDqQ3K,
            (QuantGemmKind.MatVec, DType.Q4_K) => Shaders.MatVecDqQ4K,
            (QuantGemmKind.MatVec, DType.Q5_K) => Shaders.MatVecDqQ5K,
            (QuantGemmKind.MatVec, DType.Q6_K) => Shaders.MatVecDqQ6K,
            (QuantGemmKind.MatVec, DType.Q8_0) => Shaders.MatVecDqQ80,
            (QuantGemmKind.SiluGate, DType.Q3_K) => Shaders.SgemmSiluGateQ3K,
            (QuantGemmKind.SiluGate, DType.Q4_K) => Shaders.SgemmSiluGateQ4K,
            (QuantGemmKind.SiluGate, DType.Q5_K) => Shaders.SgemmSiluGateQ5K,
            (QuantGemmKind.SiluGate, DType.Q6_K) => Shaders.SgemmSiluGateQ6K,
            (QuantGemmKind.SiluGate, DType.Q8_0) => Shaders.SgemmSiluGateQ80,
            (QuantGemmKind.SgemmHalf, DType.Q4_0) => Shaders.SgemmQ40Half,
            (QuantGemmKind.SgemmHalf, DType.Q3_K) => Shaders.SgemmQ3KHalf,
            (QuantGemmKind.SgemmHalf, DType.Q4_K) => Shaders.SgemmQ4KHalf,
            (QuantGemmKind.SgemmHalf, DType.Q5_K) => Shaders.SgemmQ5KHalf,
            (QuantGemmKind.SgemmHalf, DType.Q6_K) => Shaders.SgemmQ6KHalf,
            (QuantGemmKind.SgemmHalf, DType.Q8_0) => Shaders.SgemmQ80Half,
            (QuantGemmKind.SiluGateHalf, DType.Q4_0) => Shaders.SgemmSiluGateQ40Half,
            (QuantGemmKind.SiluGateHalf, DType.Q3_K) => Shaders.SgemmSiluGateQ3KHalf,
            (QuantGemmKind.SiluGateHalf, DType.Q4_K) => Shaders.SgemmSiluGateQ4KHalf,
            (QuantGemmKind.SiluGateHalf, DType.Q5_K) => Shaders.SgemmSiluGateQ5KHalf,
            (QuantGemmKind.SiluGateHalf, DType.Q6_K) => Shaders.SgemmSiluGateQ6KHalf,
            (QuantGemmKind.SiluGateHalf, DType.Q8_0) => Shaders.SgemmSiluGateQ80Half,
            (QuantGemmKind.Unpack, DType.Q3_K) => Shaders.UnpackHalfQ3K,
            (QuantGemmKind.Unpack, DType.Q5_K) => Shaders.UnpackHalfQ5K,
            (QuantGemmKind.Unpack, DType.Q6_K) => Shaders.UnpackHalfQ6K,
            (QuantGemmKind.Unpack, DType.Q8_0) => Shaders.UnpackHalfQ80,
            _ => throw new NotSupportedException($"No dequant GEMM for {kind}/{dt}"),
        };
        p = new ComputePipeline(this, src, kind == QuantGemmKind.Unpack ? 2 : 3, pushConstantSize: sizeof(SgemmParams));
        _quantGemmPipelines[(kind, dt)] = p;
        return p;
    }
    private ComputePipeline? _matMulTiledQ6KPipeline;   // Path 2 tiled GEMM (ffn_down)
    private ComputePipeline? _dequantQ5KMPipeline;
    private ComputePipeline? _dequantQ4KMPipeline;

    // Gated-DeltaNet (GDN) pipelines (issue #356; qwen35moe/qwen36 hybrid)
    private ComputePipeline? _gdnConv1dDecodePipeline;
    private ComputePipeline? _gdnL2NormPerHeadPipeline;
    private ComputePipeline? _gdnTileHeadsPipeline;
    private ComputePipeline? _qwen4GdnPreparePipeline;
    private ComputePipeline? _qwen4SelectedGqaPipeline;
    private ComputePipeline? _qwen4SelectedGqaBatchPipeline;
    private ComputePipeline? _qwen4IndexerScoresPipeline;
    private ComputePipeline? _qwen4RouteCombinePipeline;
    private ComputePipeline? _qwen4MoeRoutePipeline;
    private ComputePipeline? _qwen4PleStepPipeline, _qwen4PlePrepareBatchPipeline, _qwen4PleConvolveBatchPipeline;
    private ComputePipeline? _qwen4HcTransformPipeline;
    private ComputePipeline? _qwen4HcCombinePipeline;
    private ComputePipeline? _gdnRecurrenceDecodePipeline;
    // #356 PR5a: batched + fused-scan GDN pipelines (for the batched prefill trunk).
    private ComputePipeline? _gdnConv1dDecodeBatchedPipeline;
    private ComputePipeline? _gdnConv1dStateUpdateBatchedPipeline;
    private ComputePipeline? _gdnL2NormPerHeadBatchedPipeline;
    private ComputePipeline? _gdnTileHeadsBatchedPipeline;
    private ComputePipeline? _gdnRecurrenceScanPipeline;
    // #357 PR1: GDN conv-state ring-capture pipeline (MTP batched-verify rollback snapshot).
    private ComputePipeline? _gdnConv1dStateCaptureRingPipeline;
    // #356 PR5c: chunk-parallel GDN prefill pipeline.
    private ComputePipeline? _gdnChunkedPrefillPipeline;

    // qwen35moe/qwen36 Gated-Attention support pipelines (issue #356)
    private ComputePipeline? _ropeNeoxPartialPipeline;
    private ComputePipeline? _splitQgPipeline;
    // #356 PR5b: batched Gated-Attention support (batched prefill trunk).
    private ComputePipeline? _ropeNeoxPartialBatchedPipeline;
    private ComputePipeline? _splitQgBatchedPipeline;
    private ComputePipeline? _sigmoidMulInPlacePipeline;

    // Image ops pipelines (IImageOpsBackend)
    private ComputePipeline? _conv2dPipeline;
    private ComputePipeline? _conv2dImplicitGemmPipeline;
    private ComputePipeline? _conv2dImplicitGemmF16Pipeline;
    private ComputePipeline? _conv2dImplicitGemmF16B64Pipeline;
    private ComputePipeline? _packPixelsPipeline, _turnWeights3x3Pipeline, _conv3x3AheadPipeline, _conv3x3AheadHalfPipeline;   // Conv3x3Ahead
    // 64x64-tile F16 implicit-GEMM convolution, used for outputs of at least 1024 pixels (bit-identical to the 32-tile kernel;
    // 1.1x at 320@64x64 and 640@32x32, but slower at 1280@16x16 where it under-fills the GPU). STINGRAY_CONV_TILE64=0 disables it.
    private static readonly bool s_convTile64 = Environment.GetEnvironmentVariable("STINGRAY_CONV_TILE64") != "0";
    private ComputePipeline? _groupNormSiluPipeline;
    private ComputePipeline? _groupNormGpuPipeline;
    private ComputePipeline? _addChannelBroadcastPipeline;
    private ComputePipeline? _addRowBroadcastPipeline;
    private ComputePipeline? _layerNormGpuPipeline;
    private ComputePipeline? _geGluPipeline;
    private ComputePipeline? _permuteChwToHwcPipeline;
    private ComputePipeline? _permuteHwcToChwPipeline;
    private ComputePipeline? _multiHeadAttentionPipeline;
    private ComputePipeline? _multiHeadAttentionTiledPipeline;
    private ComputePipeline? _multiHeadAttentionTiled64FP16Pipeline;
    // A/B experiment (STINGRAY_MHA64_VARIANT=bc32): the 32-key-tile head-64 FP16 kernel. Off by default.
    private static readonly bool s_mha64Bc32 = Environment.GetEnvironmentVariable("STINGRAY_MHA64_VARIANT") == "bc32";
    private ComputePipeline? _multiHeadAttentionTiled64Bc32Pipeline;
    private ComputePipeline? _castF32ToF16Pipeline;
    private ComputePipeline? _multiHeadAttentionTiled40Pipeline;
    private ComputePipeline? _multiHeadAttentionTiled40Br32Pipeline;
    private ComputePipeline? _multiHeadAttentionTiled40Br32SmPipeline;
    // head-dim-40 attention (SD 1.5 64x64 self-attention). Default 2 = 32 rows + parallel softmax: 89 ms vs 131 ms per call at 64x64 on the iGPU,
    // max abs diff vs the original kernel 1.1e-8 (2026-11-29). STINGRAY_MHA40_VARIANT=0 selects the original 16-row kernel; 1 = 32 rows only.
    private static readonly string s_mhaHead40Variant = Environment.GetEnvironmentVariable("STINGRAY_MHA40_VARIANT") ?? "2";
    private ComputePipeline? _multiHeadAttentionTiled80Pipeline;
    private ComputePipeline? _multiHeadAttentionTiled128Pipeline;
    // For each head size: Shaders.PackHeads*, AttentionAhead* and FlashAttention*, made when first used.
    private readonly Dictionary<int, ComputePipeline> _packHeadsPipelines = [], _attentionAheadPipelines = [], _flashAttentionPipelines = [];

    /// <summary><c>STINGRAY_ATTN64_LEGACY=1</c>: heads of 40, 64, 80 and 160 values on the MultiHeadAttentionTiled kernels again, as before AttentionAhead64 (for comparisons).</summary>
    private static bool UseLegacyAttention64 => Environment.GetEnvironmentVariable("STINGRAY_ATTN64_LEGACY") == "1";

    /// <summary><c>STINGRAY_ATTN128_LEGACY=1</c> routes headDim=128 back to the old
    /// MultiHeadAttentionTiled128 kernel (A/B comparison and fallback).</summary>
    private static bool UseLegacyAttention128 => Environment.GetEnvironmentVariable("STINGRAY_ATTN128_LEGACY") == "1";
    private ComputePipeline? _multiHeadAttentionTiled128FP16Pipeline;

    /// <summary>Kept <c>false</c> permanently -- real, measured regression, see the call site's
    /// own doc comment in <see cref="MultiHeadAttentionTiled(Tensor,Tensor,Tensor,Tensor,int,int,int,int)"/>.</summary>
    private static readonly bool Fp16Attention128RegressedRealMeasurement = false;
    private ComputePipeline? _adalnModulateDualPipeline;
    private ComputePipeline? _scaleGateAddDualPipeline;
    private ComputePipeline? _multiHeadAttentionTiled160Pipeline;
    private ComputePipeline? _leakyReluPipeline;
    private ComputePipeline? _clampPipeline;
    private ComputePipeline? _catChannelsPipeline;
    private ComputePipeline? _pixelShufflePipeline;
    private ComputePipeline? _pixelUnshufflePipeline;
    private ComputePipeline? _upsample2xPipeline;
    private ComputePipeline? _channelRmsNormPipeline, _addUpsampledShortcutPipeline, _snakePipeline, _widenPipeline;

    // Vision & DiT ops pipelines (IVisionOpsBackend)
    private ComputePipeline? _visionPixelShufflePipeline;
    private ComputePipeline? _visionMropePipeline;
    private ComputePipeline? _visionContinuousRopePipeline;
    private ComputePipeline? _visionLayerNormPipeline;
    private ComputePipeline? _visionGeluPipeline;
    private ComputePipeline? _visionSiluPipeline;
    private ComputePipeline? _visionQuickGeluPipeline;
    private ComputePipeline? _visionSquaredReluPipeline;
    private ComputePipeline? _adalnModulatePipeline;
    private ComputePipeline? _scaleGateAddPipeline;
    private ComputePipeline? _siluGateMulPipeline;
    private ComputePipeline? _situGateMulPipeline;
    private ComputePipeline? _moveRowsPipeline;
    private ComputePipeline? _qkNormPipeline;
    private ComputePipeline? _rope3dPipeline;
    private ComputePipeline? _flux2DRoPEPipeline;
    private ComputePipeline? _flux2QkvNormRopePipeline;
    private ComputePipeline? _flux2SingleUnpackNormRopePipeline;
    private ComputePipeline? _flux2SingleConcatAttnMlpPipeline;
    private ComputePipeline? _fluxQkvBiasNormRopePipeline;
    private ComputePipeline? _fluxSingleConcatBiasGeluPipeline;
    private ComputePipeline? _biasGeluInPlacePipeline;
    private ComputePipeline? _fluxUnpackQkvPipeline;
    private ComputePipeline? _diffUnpack5Pipeline;
    private ComputePipeline? _diffUnpack2Pipeline;
    private ComputePipeline? _fluxUnpackSingleLin1Pipeline;
    private ComputePipeline? _fluxConcatAttnMlpPipeline;
    private ComputePipeline? _fluxConcatTxtImgPipeline;
    private ComputePipeline? _fluxSliceImgPipeline;
    private ComputePipeline? _fluxEulerStepPipeline;
    private ComputePipeline? _t5MultiHeadAttentionRelBiasPipeline;
    private ComputePipeline? _wanQkvSplitNormRoPEPipeline;
    private ComputePipeline? _partialHeadRoPEPipeline;
    private ComputePipeline? _repeatInterleaveHeadsPipeline;
    private ComputePipeline? _packProjInWindowPipeline;
    private ComputePipeline? _unpackQkvGqaPipeline;
    private ComputePipeline? _swiGluSplitPipeline;

    private struct RmsNormParams{ public uint n; public float eps; }
    private struct RmsNormBatchedParams { public uint n; public float eps; public uint numTokens; }
    private struct HeadNormParams { public uint headDim; public uint numHeads; public float eps; }
    private struct WeightedHeadNormParams { public uint headDim; public uint numHeads; public float eps; public uint weightStride; }
    private struct WeightedHeadNormBatchedParams { public uint headDim; public uint numHeads; public float eps; public uint weightStride; public uint numTokens; }
    private struct CountParams { public uint n; }
    private struct ScaleParams { public uint n; public float scale; }
    private struct XieluParams { public uint n; public float alphaN; public float alphaP; public float beta; public float eps; }
    private struct RoPEParams { public uint numHeads; public uint headDim; public int position; public float theta; }
    private struct MatVecOffsetParams { public uint rows; public uint cols; public uint rowOffset; }
    private struct SwigluOaiParams { public uint n; public float alpha; public float limit; }
    private struct RoPEFactorsParams { public uint numHeads; public uint headDim; public int basePos; public float theta; public uint neox; public float mscale; public uint rotDim; }
    private struct MatVecParams { public uint rows; public uint cols; }
    private struct MatVecBatchedParams { public uint rows; public uint cols; public uint nTok; }
    private struct EmbedParams { public uint tokenId; public uint embDim; }
    private struct KvAppendParams { public uint kvDim; public uint position; public uint maxSeqLen; }
    private struct AttentionParams { public uint numHeads; public uint numKvHeads; public uint headDim; public uint seqLen; public uint maxSeqLen; public uint window; }
    /// <summary>
    /// KV positions per split-KV slice. <b>Duplicated by necessity in the GLSL of the three
    /// AttentionSplitKvPartial* shaders</b> (<c>const uint CHUNK</c> and the <c>sk_scores[CHUNK]</c>
    /// shared array cannot read a C# constant), so
    /// <c>VulkanSplitKvChunkConsistencyTests</c> asserts the shader text still agrees with this
    /// value. Everything else — the nSplits formulas here, the partial-buffer sizing in
    /// GpuForwardPass, and the tests — derives from this constant.
    ///
    /// <para>256 rather than the original 512: halving the slice doubles the split count, which
    /// both raises occupancy and shrinks the per-workgroup shared score array. Measured on the
    /// reference iGPU as a large decode win at long context (perf-loop iteration 36).</para>
    /// </summary>
    public const uint SplitKvChunk = 256;

    /// <summary>Largest seqLen the combine shader's 256-split shared array can serve.</summary>
    public const uint SplitKvMaxSeqLen = SplitKvChunk * 256;

    private struct AttentionBatchedParams { public uint numHeads; public uint numKvHeads; public uint headDim; public uint basePos; public uint maxSeqLen; public uint numQueries; }
    private struct SplitKvPartialParams { public uint numHeads; public uint numKvHeads; public uint headDim; public uint seqLen; public uint nSplits; public uint window; }
    private struct SplitKvCombineParams { public uint numHeads; public uint headDim; public uint nSplits; }
    private struct SnapKvScoreParams { public uint numHeads; public uint numKvHeads; public uint headDim; public uint promptLen; public uint qAbsPos; public uint maxSeqLen; }
    private struct KvCompactParams { public uint K; public uint kvDim; }
    private struct TqRotateQueryParams { public uint numHeads; public uint numKvHeads; public uint headDim; }
    private struct TqKvAppendParams { public uint kvDim; public uint headDim; public uint position; public uint maxSeqLen; public uint numKvHeads; public uint blockBytes; }
    private struct TqAttentionParams { public uint numHeads; public uint numKvHeads; public uint headDim; public uint tqSeqLen; public uint fp16SeqLen; public uint maxSeqLen; public uint blockBytes; }
    private struct BufCopyParams { public uint count; public uint srcOffset; public uint dstOffset; }
    private struct SgemmParams { public uint M; public uint N; public uint K; public uint aOffset; }
    private struct DequantParams { public uint numBlocks; }
    private struct GdnConv1dParams { public uint channels; public uint kernelSize; }
    private struct GdnL2NormParams { public uint headDim; public uint numHeads; public float eps; public uint offset; }
    private struct GdnTileHeadsParams { public uint srcHeads; public uint repeat; public uint headDim; public uint srcOffset; public uint dstOffset; }
    private struct GdnRecurrenceDecodeParams { public uint hv; public uint d; public float normEps; }
    // #356 PR5a: batched + fused-scan GDN push constants.
    private struct GdnConv1dBatchedParams { public uint channels; public uint kernelSize; public uint nTok; }
    private struct GdnL2NormBatchedParams { public uint headDim; public uint numHeads; public float eps; public uint offset; public uint rowStride; public uint nTok; }
    private struct GdnTileHeadsBatchedParams { public uint srcHeads; public uint repeat; public uint headDim; public uint srcOffset; public uint dstOffset; public uint srcStride; public uint dstStride; public uint nTok; }
    private struct GdnRecurrenceScanParams
    {
        public uint hv; public uint d; public float normEps;
        public uint qStride; public uint kStride; public uint vStride; public uint vHeadOff;
        public uint zStride; public uint oStride; public uint nTok;
        public uint ringSlotStride; public uint nCapture; public uint ringScanOff; public uint sigmoidGate;
    }
    // #357 PR1: GDN conv-state ring-capture push constants.
    private struct GdnConvCaptureRingParams { public uint channels; public uint kernelSize; public uint ringSlotStride; public uint ringFloatOffset; public uint nCapture; }
    // #356 PR5c: chunk-parallel GDN prefill push constants (no ring — clean-prefill only).
    private struct GdnChunkedPrefillParams
    {
        public uint hv; public uint d; public float normEps;
        public uint qStride; public uint kStride; public uint vStride; public uint vHeadOff;
        public uint zStride; public uint oStride; public uint nTok;
    }
    private struct RoPEPartialParams { public uint numHeads; public uint headDim; public uint ropeDim; public int position; public float theta; }
    private struct SplitQgParams { public uint numHeads; public uint headDim; }

    // Image ops push constant structs
    private struct Conv2dParams   { public uint inCh; public uint outCh; public uint height; public uint width; public uint ksize; public uint padding; }
    private struct Conv2dImplicitGemmParams { public uint inCh; public uint outCh; public uint inHeight; public uint inWidth; public uint ksize; public uint padding; public uint stride; public uint outHeight; public uint outWidth; }
    private struct GroupNormSiluParams { public uint c; public uint hw; public uint groups; public float eps; }
    private struct GroupNormGpuParams { public uint c; public uint hw; public uint groups; public float eps; }
    private struct AddChannelBroadcastParams { public uint c; public uint hw; }
    private struct AddRowBroadcastParams { public uint n; public uint d; }
    private struct LayerNormGpuParams { public uint n; public uint c; public float eps; }
    private struct GeGluParams { public uint n; public uint d; }
    private struct PermuteParams { public uint c; public uint hw; }
    private struct MultiHeadAttentionParams { public uint qSeq; public uint kvSeq; public uint numHeads; public uint headDim; }
    private struct MultiHeadAttentionTiledParams { public uint qSeq; public uint kvSeq; public uint numHeads; public float scale; }
    private struct MultiHeadAttentionTiled64Params { public uint qSeq; public uint kvSeq; public uint numHeads; public float scale; public float values; }
    private struct LeakyReluParams { public uint n; public float negSlope; }
    private struct ClampParams    { public uint n; public float minVal; public float maxVal; }
    private struct CatChannelsParams { public uint aCh; public uint bCh; public uint hw; }
    private struct PixelShuffleParams { public uint inCh; public uint h; public uint w; public uint factor; }
    private struct SpatialParams  { public uint ch; public uint h; public uint w; }
    private struct CastParams     { public uint count; public float factor; }

    // Vision & DiT ops push constant structs (IVisionOpsBackend)
    private struct VisionPixelShuffleParams { public uint gridY; public uint gridX; public uint inDim; }
    private struct VisionMRoPEParams { public uint patchesX; public uint patchesY; public uint qHeads; public uint kvHeads; public uint headDim; public float theta; }
    private struct VisionContinuous2DRoPEParams { public uint patchesX; public uint patchesY; public uint heads; public uint headDim; public float theta; }
    private struct VisionLayerNormParams { public uint nTokens; public uint embd; public float eps; public uint hasBias; }
    private struct VisionActParams { public uint n; }
    private struct AdaLNModulateParams { public uint nTokens; public uint dim; public uint isRmsNorm; public float eps; public uint shiftOffset; public uint scaleOffset; public uint startToken; }
    private struct AdaLNModulateDualParams { public uint nTokens; public uint dim; public uint isRmsNorm; public float eps; public uint streamSplit; public uint shiftOffsetA; public uint scaleOffsetA; public uint shiftOffsetB; public uint scaleOffsetB; }
    private struct ScaleGateAddParams { public uint nTokens; public uint dim; public uint gateOffset; public uint startToken; }
    private struct ScaleGateAddDualParams { public uint nTokens; public uint dim; public uint streamSplit; public uint gateOffsetA; public uint gateOffsetB; }
    private struct MoveRowsParams { public uint count; public uint dim; public uint start; public uint mode; public float factor; }
    private struct SiluGateMulParams { public uint nTokens; public uint mlpHidden; }
    private struct QKNormParams { public uint nTokens; public uint numHeads; public uint headDim; public float eps; public uint startToken; }
    private struct RoPE3DParams { public uint numTokens; public uint numHeads; public uint headDim; public uint tDim; public uint hDim; public uint wDim; public float theta; }
    private struct Flux2DRoPEParams { public uint startToken; public uint tokenCount; public uint numHeads; public uint headDim; }
    private struct Flux2QkvNormRopeParams { public uint nTokens; public uint numHeads; public uint headDim; public uint dim; public uint dstTokenOffset; public float eps; }
    private struct Flux2SingleUnpackNormRopeParams { public uint nTokens; public uint numHeads; public uint headDim; public uint dim; public uint rowStride; public float eps; }
    private struct FluxQkvBiasNormRopeParams { public uint nTokens; public uint numHeads; public uint headDim; public uint dim; public uint rowStride; public uint dstTokenOffset; public float eps; }
    private struct FluxSingleConcatBiasGeluParams { public uint nSeq; public uint dim; public uint mlpHidden; }
    private struct BiasGeluParams { public uint rows; public uint dim; }
    private struct Flux2SingleConcatAttnMlpParams { public uint nSeq; public uint dim; public uint mlpHidden; public uint rowStride; }
    private struct FluxUnpackQkvParams { public uint nTokens; public uint dim; public uint dstTokenOffset; }
    private struct FluxUnpackSingleLin1Params { public uint nSeq; public uint dim; }
    private struct FluxConcatAttnMlpParams { public uint nSeq; public uint dim; }
    private struct FluxConcatTxtImgParams { public uint nTxt; public uint nImg; public uint dim; }
    private struct FluxSliceImgParams { public uint nTxt; public uint nImg; public uint dim; }
    private struct FluxEulerStepParams { public uint count; public float signDt; }
    private struct RepeatInterleaveHeadsParams { public uint numKvHeads; public uint groups; public uint headDim; public uint nTok; }
    private struct PackProjInWindowParams { public uint t; public uint outLen; public uint inCh; public uint ctxCh; public uint noisyCh; public uint patchSize; }
    private struct T5MultiHeadAttentionRelBiasParams { public uint qSeq; public uint kvSeq; public uint numHeads; public float scale; }
    private struct WanQkvSplitNormRoPEParams { public uint numTokens; public uint numHeads; public uint headDim; public uint dim; public uint hasNormQ; public uint hasNormK; public float eps; }
    private struct PartialHeadRoPEParams { public uint numTokens; public uint dim; public uint headDim; public uint numRopeHeads; }
    private struct UnpackQkvGqaParams { public uint nTokens; public uint qDim; public uint kvDim; }
    private struct SwiGluSplitParams { public uint nTokens; public uint ffnDim; }

    /// <summary>Dispatches issued or recorded so far (diagnostic; <c>STINGRAY_VULKAN_DECODE_PROFILE</c> reads it).</summary>
    public long DispatchCounter;
    private long _barrierCounter;
    public long BarrierCounter => _barrierCounter;

    private void DispatchOrRecord(ComputePipeline pipe, ReadOnlySpan<GpuBuffer> buffers,
        uint groupX, void* push, uint groupY = 1, uint groupZ = 1)
    {
        DispatchCounter++;
        if (_recording)
        {
            pipe.RecordWith(_transferCmd, buffers, groupX, groupY, groupZ, push);
            // In an image-ops batch a barrier follows every dispatch, so dependent ops see the writes without the caller's help.
            if (_recordingImageBatch) RecordBarrier();
        }
        else
            pipe.DispatchWith(_transferCmd, buffers, groupX, groupY, groupZ, push);
    }

    // One invocation per number, 256 per group. Beyond the 65535 groups that Vulkan guarantees per axis they go over two; the shader must count along both.
    private void DispatchPerNumber(ComputePipeline pipe, ReadOnlySpan<GpuBuffer> buffers, void* push, long numbers)
    {
        long groups = (numbers + 255) / 256, rows = (groups + 65534) / 65535;
        DispatchOrRecord(pipe, buffers, (uint)((groups + rows - 1) / rows), push, (uint)rows);
    }

    // Vulkan guarantees 65535 groups per axis, so row-indexed dispatches wrap to the next axis every 32768 rows (the shaders do too).
    private const uint RowsPerGroupAxis = 32768;

    // One invocation per element of a [rows, dim] buffer. One invocation per ROW, walking dim elements, left most of the device idle
    // and read memory in strides: 7 to 19 times slower on a Radeon 5700G (2026-12-23).
    private void DispatchPerElement(ComputePipeline pipe, ReadOnlySpan<GpuBuffer> buffers, void* push, int rows, int dim)
        => DispatchOrRecord(pipe, buffers, ((uint)dim + 255u) / 256u, push, Math.Min((uint)rows, RowsPerGroupAxis),
            ((uint)rows + RowsPerGroupAxis - 1u) / RowsPerGroupAxis);

    public void RmsNorm(Tensor output, Tensor x, Tensor weight, float eps = 1e-5f)
    {
        _rmsNormPipeline ??= new ComputePipeline(this, Shaders.RmsNorm, 3, pushConstantSize: sizeof(RmsNormParams));
        var p = new RmsNormParams { n = (uint)x.ElementCount, eps = eps };
        DispatchOrRecord(_rmsNormPipeline, [GetBuffer(x), GetBuffer(weight), GetBuffer(output)], 1, &p);
    }

    /// <summary>
    /// Batched RMS norm: normalizes each of <paramref name="numTokens"/> independent rows (length
    /// <paramref name="rowDim"/>) of the <c>[numTokens][rowDim]</c> buffers <paramref name="x"/> →
    /// <paramref name="output"/> in ONE dispatch. <paramref name="weight"/> is the shared
    /// <c>[rowDim]</c> vector applied to every row. Bit-identical to <paramref name="numTokens"/>
    /// separate <see cref="RmsNorm"/> calls — used by the spec-decode batched verify (issue #308)
    /// to replace the per-token gather/op/scatter K-loop.
    /// </summary>
    public void RmsNormBatched(Tensor output, Tensor x, Tensor weight, int rowDim, int numTokens, float eps = 1e-5f)
    {
        _rmsNormBatchedPipeline ??= new ComputePipeline(this, Shaders.RmsNormBatched, 3, pushConstantSize: sizeof(RmsNormBatchedParams));
        var p = new RmsNormBatchedParams { n = (uint)rowDim, eps = eps, numTokens = (uint)numTokens };
        DispatchOrRecord(_rmsNormBatchedPipeline, [GetBuffer(x), GetBuffer(weight), GetBuffer(output)], (uint)numTokens, &p);
    }

    /// <summary>Per-head RMS norm with learned weights. <paramref name="perChannelWeight"/>
    /// false → weight is shared <c>[headDim]</c> vector applied identically per head (Qwen3);
    /// true → weight is <c>[numHeads * headDim]</c> with one slice per head (OLMoE).</summary>
    public void HeadNorm(Tensor data, Tensor weight, uint numHeads, uint headDim,
        float eps = 1e-6f, bool perChannelWeight = false)
    {
        _headNormPipeline ??= new ComputePipeline(this, Shaders.HeadNorm, 2, pushConstantSize: sizeof(WeightedHeadNormParams));
        var p = new WeightedHeadNormParams
        {
            headDim = headDim,
            numHeads = numHeads,
            eps = eps,
            weightStride = perChannelWeight ? headDim : 0u,
        };
        DispatchOrRecord(_headNormPipeline, [GetBuffer(data), GetBuffer(weight)], numHeads, &p);
    }

    /// <summary>
    /// Batched per-head RMS norm: applies <see cref="HeadNorm"/> to each of
    /// <paramref name="numTokens"/> rows of the <c>[numTokens][numHeads*headDim]</c> buffer
    /// <paramref name="data"/> in ONE dispatch (numHeads × numTokens head-groups). The weight is
    /// shared across rows (per <paramref name="perChannelWeight"/>, as in <see cref="HeadNorm"/>).
    /// Bit-identical to <paramref name="numTokens"/> separate <see cref="HeadNorm"/> calls — used
    /// by the spec-decode batched verify (issue #308).
    /// </summary>
    public void HeadNormBatched(Tensor data, Tensor weight, uint numHeads, uint headDim, int numTokens,
        float eps = 1e-6f, bool perChannelWeight = false)
    {
        _headNormBatchedPipeline ??= new ComputePipeline(this, Shaders.HeadNormBatched, 2, pushConstantSize: sizeof(WeightedHeadNormBatchedParams));
        var p = new WeightedHeadNormBatchedParams
        {
            headDim = headDim,
            numHeads = numHeads,
            eps = eps,
            weightStride = perChannelWeight ? headDim : 0u,
            numTokens = (uint)numTokens,
        };
        DispatchOrRecord(_headNormBatchedPipeline, [GetBuffer(data), GetBuffer(weight)], numHeads, &p, groupY: (uint)numTokens);
    }

    /// <summary>
    /// Per-head RMS normalization without learned weights (L2 normalize).
    /// Used for Llama4TextL2Norm in QK-norm.
    /// </summary>
    public void HeadNormPure(Tensor data, uint numHeads, uint headDim, float eps = 1e-6f)
    {
        _headNormPurePipeline ??= new ComputePipeline(this, Shaders.HeadNormPure, 1, pushConstantSize: sizeof(HeadNormParams));
        var p = new HeadNormParams { headDim = headDim, numHeads = numHeads, eps = eps };
        DispatchOrRecord(_headNormPurePipeline, [GetBuffer(data)], numHeads, &p);
    }

    /// <summary>
    /// GDN depthwise causal conv1d for a single decode token. State layout
    /// <c>[(kernel-1), channels]</c> row-major, oldest first; updated in place. Weight
    /// layout <c>[kernel, channels]</c>. Mirrors CUDA <c>CudaBackend.GdnConv1dDecode</c>
    /// / CPU <c>GdnKernels.CausalDepthwiseConv1dDecode</c>.
    /// </summary>
    public void GdnConv1dDecode(Tensor x, Tensor state, Tensor weight, Tensor output,
                                int channels, int kernelSize)
    {
        // The shader keeps the prior taps in a fixed-size `float s_old[4]` register array and
        // computes `retained = kernel_size - 1u` in uint, so kernelSize must be in [1, 5]:
        // 0 would underflow to a ~4-billion loop bound; >5 would index s_old out of bounds.
        // (qwen35moe/qwen36 use kernelSize 4. CUDA's reference is unguarded; we fail loud.)
        if (kernelSize is < 1 or > 5)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "kernelSize must be in [1, 5].");
        _gdnConv1dDecodePipeline ??= new ComputePipeline(this, Shaders.GdnConv1dDecode, 4, pushConstantSize: sizeof(GdnConv1dParams));
        var p = new GdnConv1dParams { channels = (uint)channels, kernelSize = (uint)kernelSize };
        DispatchOrRecord(_gdnConv1dDecodePipeline,
            [GetBuffer(x), GetBuffer(state), GetBuffer(weight), GetBuffer(output)],
            (uint)(((long)channels + 255) / 256), &p);
    }

    /// <summary>
    /// L2 normalize each <paramref name="headDim"/>-sized slice independently (no learned
    /// weights). Matches <c>GdnKernels.L2NormPerHead</c>: <c>scale = 1 / max(sqrt(Σ x²), eps)</c>.
    /// Operates on the sub-region of <paramref name="data"/> starting at
    /// <paramref name="elementOffset"/> for <paramref name="numHeads"/> × <paramref name="headDim"/>
    /// floats. Mirrors CUDA <c>CudaBackend.GdnL2NormPerHead</c> (which uses pointer arithmetic;
    /// here the whole buffer is bound and the offset is a push constant).
    /// </summary>
    public void GdnL2NormPerHead(Tensor data, long elementOffset, int numHeads, int headDim, float eps = 1e-6f)
    {
        _gdnL2NormPerHeadPipeline ??= new ComputePipeline(this, Shaders.GdnL2NormPerHead, 1, pushConstantSize: sizeof(GdnL2NormParams));
        var p = new GdnL2NormParams
        {
            headDim = (uint)headDim,
            numHeads = (uint)numHeads,
            eps = eps,
            offset = (uint)elementOffset,
        };
        DispatchOrRecord(_gdnL2NormPerHeadPipeline, [GetBuffer(data)], (uint)numHeads, &p);
    }

    /// <summary>
    /// Tile pattern: <c>dst[h_dst, j] = src[h_dst % srcHeads, j]</c> for
    /// <c>h_dst ∈ [0, srcHeads·repeat)</c>. Matches <c>GdnKernels.TileHeads</c> (GQA-style
    /// broadcast, NOT torch repeat_interleave). <paramref name="srcOffset"/> and
    /// <paramref name="dstOffset"/> are FP32 element offsets passed as push constants.
    /// Mirrors CUDA <c>CudaBackend.GdnTileHeads</c>.
    /// </summary>
    public void GdnTileHeads(Tensor src, long srcOffset, Tensor dst, long dstOffset,
                             int srcHeads, int repeat, int headDim)
    {
        _gdnTileHeadsPipeline ??= new ComputePipeline(this, Shaders.GdnTileHeads, 2, pushConstantSize: sizeof(GdnTileHeadsParams));
        var p = new GdnTileHeadsParams
        {
            srcHeads = (uint)srcHeads,
            repeat = (uint)repeat,
            headDim = (uint)headDim,
            srcOffset = (uint)srcOffset,
            dstOffset = (uint)dstOffset,
        };
        long total = (long)srcHeads * repeat * headDim;
        DispatchOrRecord(_gdnTileHeadsPipeline, [GetBuffer(src), GetBuffer(dst)],
            (uint)((total + 255) / 256), &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4SelectedGqaParams { public uint heads; public uint kvHeads; public uint dim; public uint count; }

    /// <summary>Attends to selected compact K/V rows for one query using grouped-query heads.</summary>
    public void Qwen4SelectedGqa(Tensor output, Tensor q, Tensor k, Tensor v, int heads, int kvHeads, int dim, int count)
    {
        if (heads < 1 || kvHeads < 1 || heads % kvHeads != 0 || dim is < 1 or > 256 || count < 1
            || q.ElementCount < (long)heads * dim || output.ElementCount < (long)heads * dim
            || k.ElementCount < (long)count * kvHeads * dim || v.ElementCount < (long)count * kvHeads * dim)
            throw new ArgumentException("Invalid selected GQA shape.");
        _qwen4SelectedGqaPipeline ??= new ComputePipeline(this, Shaders.Qwen4SelectedGqa, 4, pushConstantSize: sizeof(Qwen4SelectedGqaParams));
        var p = new Qwen4SelectedGqaParams { heads = (uint)heads, kvHeads = (uint)kvHeads, dim = (uint)dim, count = (uint)count };
        DispatchOrRecord(_qwen4SelectedGqaPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], (uint)((heads + 255) / 256), &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4SelectedGqaBatchParams { public uint heads, kvHeads, dim, tokens, gated; }

    /// <summary>Runs several QSA queries against shared K/V rows and packed selection indices.</summary>
    public void Qwen4SelectedGqaBatch(Tensor output, Tensor q, Tensor k, Tensor v, Tensor selection,
        int heads, int kvHeads, int dim, int tokens, Tensor? gate = null)
    {
        if (heads < 1 || kvHeads < 1 || heads % kvHeads != 0 || dim is < 1 or > 256 || tokens < 1
            || q.ElementCount < (long)tokens * heads * dim || output.ElementCount < (long)tokens * heads * dim
            || (gate != null && gate.ElementCount < (long)tokens * heads * dim)
            || selection.ElementCount < 2L * tokens || k.ElementCount < (long)kvHeads * dim
            || v.ElementCount < (long)kvHeads * dim)
            throw new ArgumentException("Invalid batched selected GQA shape.");
        _qwen4SelectedGqaBatchPipeline ??= new ComputePipeline(this, Shaders.Qwen4SelectedGqaBatch, 6,
            pushConstantSize: sizeof(Qwen4SelectedGqaBatchParams));
        var p = new Qwen4SelectedGqaBatchParams { heads = (uint)heads, kvHeads = (uint)kvHeads, dim = (uint)dim, tokens = (uint)tokens, gated = gate is null ? 0u : 1u };
        DispatchOrRecord(_qwen4SelectedGqaBatchPipeline,
            [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output), GetBuffer(selection), GetBuffer(gate ?? q)],
            (uint)(((long)heads * tokens + 255) / 256), &p);
    }

    /// <summary>Scores QSA indexer queries against pooled keys.</summary>
    public void Qwen4IndexerScores(Tensor output, Tensor q, Tensor k, int heads, int dim, int pools, int tokens)
    {
        if (heads < 1 || dim < 1 || pools < 1 || tokens < 1
            || q.ElementCount < (long)tokens * heads * dim || k.ElementCount < (long)pools * dim
            || output.ElementCount < (long)tokens * pools)
            throw new ArgumentException("Invalid Qwen4 indexer shape.");
        _qwen4IndexerScoresPipeline ??= new ComputePipeline(this, Shaders.Qwen4IndexerScores, 3,
            pushConstantSize: sizeof(Qwen4SelectedGqaParams));
        var p = new Qwen4SelectedGqaParams { heads = (uint)heads, kvHeads = (uint)dim, dim = (uint)pools, count = (uint)tokens };
        DispatchOrRecord(_qwen4IndexerScoresPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(output)],
            (uint)(((long)tokens * pools + 255) / 256), &p);
    }

    /// <summary>Scatters expert rows or reduces them in token top-k order.</summary>
    public void Qwen4RouteCombine(Tensor input, Tensor pairs, Tensor indices, Tensor weights, Tensor output,
        int width, int tokens, int topK, bool reduce)
    {
        if (width < 1 || tokens < 1 || topK < 1
            || (reduce
                ? pairs.ElementCount < (long)tokens * topK * width || weights.ElementCount < (long)tokens * topK
                    || output.ElementCount < (long)tokens * width
                : input.ElementCount < (long)tokens * width || indices.ElementCount < tokens
                    || pairs.ElementCount < (long)tokens * width))
            throw new ArgumentException("Invalid Qwen4 route-combine shape.");
        _qwen4RouteCombinePipeline ??= new ComputePipeline(this, Shaders.Qwen4RouteCombine, 5,
            pushConstantSize: sizeof(Qwen4SelectedGqaParams));
        var p = new Qwen4SelectedGqaParams { heads = (uint)width, kvHeads = (uint)tokens,
            dim = (uint)topK, count = reduce ? 1u : 0u };
        DispatchOrRecord(_qwen4RouteCombinePipeline,
            [GetBuffer(input), GetBuffer(pairs), GetBuffer(indices), GetBuffer(weights), GetBuffer(output)],
            (uint)(((long)width * tokens + 255) / 256), &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4GdnPrepareParams { public uint groups; public uint heads; public uint kernel; public uint tokens; public float eps; }

    /// <summary>Prepares normalized and tiled Qwen4 GDN inputs on the device.</summary>
    public unsafe void Qwen4GdnPrepare(Tensor raw, Tensor history, Tensor weights, Tensor q, Tensor k, Tensor v,
        int groups, int heads, int kernel, int tokens, float eps)
    {
        if (groups < 1 || heads < 1 || heads % groups != 0 || kernel < 1 || tokens < 1)
            throw new ArgumentException("Invalid Qwen4 GDN preparation shape.");
        long channels = checked((2L * groups + heads) * 128), size = checked((long)tokens * heads * 128);
        if (raw.ElementCount < channels * tokens || history.ElementCount < channels * (kernel - 1)
            || weights.ElementCount < channels * kernel || q.ElementCount < size || k.ElementCount < size || v.ElementCount < size)
            throw new ArgumentException("Qwen4 GDN preparation buffer size mismatch.");
        _qwen4GdnPreparePipeline ??= new ComputePipeline(this, Shaders.Qwen4GdnPrepare, 6, pushConstantSize: sizeof(Qwen4GdnPrepareParams));
        var p = new Qwen4GdnPrepareParams { groups = (uint)groups, heads = (uint)heads, kernel = (uint)kernel, tokens = (uint)tokens, eps = eps };
        DispatchOrRecord(_qwen4GdnPreparePipeline, [GetBuffer(raw), GetBuffer(history), GetBuffer(weights), GetBuffer(q), GetBuffer(k), GetBuffer(v)],
            checked((uint)(tokens * heads)), &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4MoeRouteParams { public uint experts; public uint topk; public float scale; }

    /// <summary>Routes Qwen4 tokens with stable expert-index tie breaking.</summary>
    public unsafe void Qwen4MoeRoute(Tensor logits, Tensor indices, Tensor weights, int experts, int topK, int tokens, float scale)
    {
        if (experts is < 1 or > 1024 || topK < 1 || topK > experts || tokens < 1)
            throw new ArgumentException("Invalid Qwen4 router shape.");
        if (logits.ElementCount < (long)experts * tokens || indices.ElementCount < (long)topK * tokens || weights.ElementCount < (long)topK * tokens)
            throw new ArgumentException("Qwen4 router buffer size mismatch.");
        _qwen4MoeRoutePipeline ??= new ComputePipeline(this, Shaders.Qwen4MoeRoute, 3, pushConstantSize: sizeof(Qwen4MoeRouteParams));
        var p = new Qwen4MoeRouteParams { experts = (uint)experts, topk = (uint)topK, scale = scale };
        DispatchOrRecord(_qwen4MoeRoutePipeline, [GetBuffer(logits), GetBuffer(indices), GetBuffer(weights)], (uint)tokens, &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4PleStepParams { public uint width; public uint hc; public uint kernel; public uint dilation; public uint slots; public float eps; }

    /// <summary>Applies one Qwen4 PLE gate, convolution and residual update.</summary>
    public unsafe void Qwen4PleStep(Tensor key, Tensor residual, Tensor value, Tensor norms, Tensor history,
        Tensor conv, Tensor next, int width, int hc, int kernel, int dilation, int slots, float eps)
    {
        if (width < 1 || hc < 1 || kernel < 1 || dilation < 1 || slots < checked((kernel - 1) * dilation + 1))
            throw new ArgumentException("Invalid Qwen4 PLE shape.");
        long full = checked((long)width * hc);
        if (key.ElementCount < full || residual.ElementCount < full || value.ElementCount < width
            || norms.ElementCount < 3 * full || history.ElementCount < full * slots || conv.ElementCount < full * kernel || next.ElementCount < full)
            throw new ArgumentException("Qwen4 PLE buffer size mismatch.");
        _qwen4PleStepPipeline ??= new ComputePipeline(this, Shaders.Qwen4PleStep, 7, pushConstantSize: sizeof(Qwen4PleStepParams));
        var p = new Qwen4PleStepParams { width = (uint)width, hc = (uint)hc, kernel = (uint)kernel,
            dilation = (uint)dilation, slots = (uint)slots, eps = eps };
        DispatchOrRecord(_qwen4PleStepPipeline, [GetBuffer(key), GetBuffer(residual), GetBuffer(value), GetBuffer(norms),
            GetBuffer(history), GetBuffer(conv), GetBuffer(next)], (uint)hc, &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4PleBatchParams { public uint width, hc, kernel, dilation, slots; public float eps; public uint tokens; }

    /// <summary>Prepares and applies a bounded causal PLE token tile.</summary>
    public void Qwen4PleBatch(Tensor key, Tensor residual, Tensor value, Tensor norms, Tensor history,
        Tensor conv, Tensor gated, Tensor next, int width, int hc, int kernel, int dilation, int slots, float eps, int tokens)
    {
        if (width < 1 || hc < 1 || kernel < 1 || dilation < 1 || tokens is < 1 or > 16
            || slots < checked((kernel - 1) * dilation + 1))
            throw new ArgumentException("Invalid Qwen4 PLE batch shape.");
        long full = checked((long)width * hc), batch = checked(full * tokens);
        if (key.ElementCount < batch || residual.ElementCount < batch || value.ElementCount < (long)width * tokens
            || norms.ElementCount < 3 * full || history.ElementCount < full * slots || conv.ElementCount < full * kernel
            || gated.ElementCount < batch || next.ElementCount < batch)
            throw new ArgumentException("Qwen4 PLE batch buffer size mismatch.");
        _qwen4PlePrepareBatchPipeline ??= new ComputePipeline(this, Shaders.Qwen4PlePrepareBatch, 6, pushConstantSize: sizeof(Qwen4PleBatchParams));
        _qwen4PleConvolveBatchPipeline ??= new ComputePipeline(this, Shaders.Qwen4PleConvolveBatch, 5, pushConstantSize: sizeof(Qwen4PleBatchParams));
        var p = new Qwen4PleBatchParams { width = (uint)width, hc = (uint)hc, kernel = (uint)kernel,
            dilation = (uint)dilation, slots = (uint)slots, eps = eps, tokens = (uint)tokens };
        DispatchOrRecord(_qwen4PlePrepareBatchPipeline, [GetBuffer(key), GetBuffer(residual), GetBuffer(value),
            GetBuffer(norms), GetBuffer(gated), GetBuffer(next)], checked((uint)(hc * tokens)), &p);
        DispatchOrRecord(_qwen4PleConvolveBatchPipeline, [GetBuffer(residual), GetBuffer(gated), GetBuffer(next),
            GetBuffer(history), GetBuffer(conv)], checked((uint)((batch + 255) / 256)), &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4HcTransformParams { public uint width; public uint hc; public uint tokens; public uint mode; public float eps; }

    /// <summary>Runs a grouped norm, scaled SiLU or gated stream collapse for Qwen4.</summary>
    public unsafe void Qwen4HcTransform(Tensor x, Tensor weight, Tensor output, int width, int hc, int tokens, int mode, float eps)
    {
        if (width < 1 || hc < 1 || tokens < 1 || mode is < 0 or > 2) throw new ArgumentOutOfRangeException(nameof(mode));
        long full = checked((long)width * tokens * (mode == 1 ? 1 : hc));
        long result = mode == 2 ? (long)width * tokens : full;
        long weights = mode == 0 ? (long)width * hc : mode == 2 ? full : 1;
        if (x.ElementCount < full || weight.ElementCount < weights || output.ElementCount < result)
            throw new ArgumentException("Qwen4 HC transform buffer size mismatch.");
        _qwen4HcTransformPipeline ??= new ComputePipeline(this, Shaders.Qwen4HcTransform, 3, pushConstantSize: sizeof(Qwen4HcTransformParams));
        var p = new Qwen4HcTransformParams { width = (uint)width, hc = (uint)hc, tokens = (uint)tokens, mode = (uint)mode, eps = eps };
        uint groups = mode == 0 ? checked((uint)(tokens * hc)) : checked((uint)(((long)tokens * width + 255) / 256));
        DispatchOrRecord(_qwen4HcTransformPipeline, [GetBuffer(x), GetBuffer(weight), GetBuffer(output)], groups, &p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Qwen4HcCombineParams { public uint width; public uint hc; public uint tokens; }

    /// <summary>Injects a block output into each Qwen4 residual stream.</summary>
    public unsafe void Qwen4HcCombine(Tensor residual, Tensor block, Tensor inject, int width, int hc, int tokens)
    {
        if (width < 1 || hc < 1 || tokens < 1) throw new ArgumentOutOfRangeException(nameof(width));
        long elements = checked((long)width * hc * tokens);
        if (residual.ElementCount < elements || block.ElementCount < (long)width * tokens || inject.ElementCount < (long)hc * tokens)
            throw new ArgumentException("Qwen4 HC combine buffer size mismatch.");
        _qwen4HcCombinePipeline ??= new ComputePipeline(this, Shaders.Qwen4HcCombine, 3, pushConstantSize: sizeof(Qwen4HcCombineParams));
        var p = new Qwen4HcCombineParams { width = (uint)width, hc = (uint)hc, tokens = (uint)tokens };
        DispatchOrRecord(_qwen4HcCombinePipeline, [GetBuffer(residual), GetBuffer(block), GetBuffer(inject)],
            (uint)((elements + 255) / 256), &p);
    }

    /// <summary>
    /// Single-token Gated-DeltaNet recurrence delta-rule scan. Updates per-head <c>D×D</c>
    /// state matrices in place and writes per-head post-norm, post-gate output. State layout
    /// <c>[numVHeads, headDim, headDim]</c> row-major (i = key axis, j = value/output axis).
    /// Mirrors CUDA <c>CudaBackend.GdnRecurrenceDecode</c> / CPU
    /// <c>GdnKernels.GdnRecurrenceDecode</c> op-for-op.
    /// </summary>
    /// <remarks>
    /// The shader is specialized for <c>headDim == 128</c> (<c>local_size_x = 128</c>), which both
    /// target models (qwen36-35b-a3b / qwen36-27b-mtp) use. This guarantees one active invocation
    /// per output column with no per-thread early return before a <c>barrier()</c>, so every
    /// invocation reaches every barrier.
    /// </remarks>
    public void GdnRecurrenceDecode(
        Tensor state, Tensor q, Tensor k, Tensor v,
        Tensor alphaIn, Tensor beta, Tensor ssmA, Tensor dtBias,
        Tensor normWeight, Tensor z, Tensor output,
        int numVHeads, int headDim, float normEps = 1e-6f)
    {
        if (headDim != 128)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim,
                "The Vulkan GDN recurrence shader is specialized for headDim=128.");
        if (numVHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numVHeads), numVHeads,
                "numVHeads must be >= 1.");

        // Validate tensor sizes on the CPU: a too-small buffer would index out of bounds on the
        // GPU (silent corruption / device-lost), which the shader cannot guard against.
        long qkvLen = (long)numVHeads * headDim;
        long stateLen = qkvLen * headDim;
        static void Require(Tensor t, long min, string name)
        {
            if (t.ElementCount < min)
                throw new ArgumentException($"{name} must have at least {min} elements (has {t.ElementCount}).", name);
        }
        Require(state, stateLen, nameof(state));
        Require(q, qkvLen, nameof(q));
        Require(k, qkvLen, nameof(k));
        Require(v, qkvLen, nameof(v));
        Require(z, qkvLen, nameof(z));
        Require(output, qkvLen, nameof(output));
        Require(alphaIn, numVHeads, nameof(alphaIn));
        Require(beta, numVHeads, nameof(beta));
        Require(ssmA, numVHeads, nameof(ssmA));
        Require(dtBias, numVHeads, nameof(dtBias));
        Require(normWeight, headDim, nameof(normWeight));

        _gdnRecurrenceDecodePipeline ??= new ComputePipeline(this, Shaders.GdnRecurrenceDecode, 11,
            pushConstantSize: sizeof(GdnRecurrenceDecodeParams));
        var p = new GdnRecurrenceDecodeParams
        {
            hv = (uint)numVHeads,
            d = (uint)headDim,
            normEps = normEps,
        };
        DispatchOrRecord(_gdnRecurrenceDecodePipeline,
            [GetBuffer(state), GetBuffer(q), GetBuffer(k), GetBuffer(v),
             GetBuffer(alphaIn), GetBuffer(beta), GetBuffer(ssmA), GetBuffer(dtBias),
             GetBuffer(normWeight), GetBuffer(z), GetBuffer(output)],
            (uint)numVHeads, &p);
    }

    // ── Issue #356 PR5a: batched GDN trunk over a chunk of N prompt tokens ──────

    /// <summary>
    /// Batched GDN depthwise conv1d over <paramref name="nTok"/> tokens (read-only state).
    /// <paramref name="x"/>/<paramref name="output"/> are <c>[nTok × channels]</c>;
    /// <paramref name="state"/> is the carried <c>[(K-1) × channels]</c>. Bit-identical to
    /// <paramref name="nTok"/> sequential <see cref="GdnConv1dDecode"/> calls. State is advanced
    /// separately by <see cref="GdnConv1dStateUpdateBatched"/> (so concurrent token groups read one
    /// snapshot). Mirrors CUDA <c>CudaBackend.GdnConv1dDecodeBatched</c>.
    /// </summary>
    public void GdnConv1dDecodeBatched(Tensor x, Tensor state, Tensor weight, Tensor output,
                                       int channels, int kernelSize, int nTok)
    {
        // Same fixed-size `float tmp/s_old[4]` constraint as the single-token shader.
        if (kernelSize is < 1 or > 5)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "kernelSize must be in [1, 5].");
        // Positivity guards: a negative value would cast to a huge uint dispatch / OOB on the GPU.
        if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "channels must be >= 1.");
        if (nTok < 1) throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        _gdnConv1dDecodeBatchedPipeline ??= new ComputePipeline(this, Shaders.GdnConv1dDecodeBatched, 4,
            pushConstantSize: sizeof(GdnConv1dBatchedParams));
        var p = new GdnConv1dBatchedParams { channels = (uint)channels, kernelSize = (uint)kernelSize, nTok = (uint)nTok };
        DispatchOrRecord(_gdnConv1dDecodeBatchedPipeline,
            [GetBuffer(x), GetBuffer(state), GetBuffer(weight), GetBuffer(output)],
            (uint)(((long)channels + 255) / 256), &p, groupY: (uint)nTok);
    }

    /// <summary>Advance the GDN conv1d state past a chunk of <paramref name="nTok"/> tokens (matches
    /// the sequential state evolution). See <see cref="GdnConv1dDecodeBatched"/>. Mirrors CUDA
    /// <c>CudaBackend.GdnConv1dStateUpdateBatched</c>.</summary>
    public void GdnConv1dStateUpdateBatched(Tensor x, Tensor state, int channels, int kernelSize, int nTok)
    {
        if (kernelSize is < 1 or > 5)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "kernelSize must be in [1, 5].");
        if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "channels must be >= 1.");
        if (nTok < 1) throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        _gdnConv1dStateUpdateBatchedPipeline ??= new ComputePipeline(this, Shaders.GdnConv1dStateUpdateBatched, 2,
            pushConstantSize: sizeof(GdnConv1dBatchedParams));
        var p = new GdnConv1dBatchedParams { channels = (uint)channels, kernelSize = (uint)kernelSize, nTok = (uint)nTok };
        DispatchOrRecord(_gdnConv1dStateUpdateBatchedPipeline,
            [GetBuffer(x), GetBuffer(state)],
            (uint)(((long)channels + 255) / 256), &p);
    }

    /// <summary>
    /// #357 PR1: capture the per-token conv1d states of a batched-verify chunk into the device
    /// snapshot ring in a SINGLE launch. Slot <c>i</c> (i ∈ [0, <paramref name="nCapture"/>))
    /// receives the conv state the sequential decode loop would hold after token <c>i</c> —
    /// byte-identical to <see cref="GdnConv1dStateUpdateBatched"/> with <c>nTok = i+1</c>. Reads the
    /// PRE-update <paramref name="state"/>, so call it BEFORE advancing the live conv state.
    /// <paramref name="ring"/> points to this layer's region in slot 0;
    /// <paramref name="ringFloatOffset"/> offsets to it; <paramref name="ringSlotStride"/> is the
    /// float stride between consecutive slots. Mirrors CUDA
    /// <c>CudaBackend.GdnConv1dStateCaptureRing</c>.
    /// </summary>
    public void GdnConv1dStateCaptureRing(Tensor x, Tensor state, Tensor ring, long ringFloatOffset,
                                          int channels, int kernelSize, int ringSlotStride, int nCapture)
    {
        if (nCapture <= 0) return;
        if (kernelSize is < 1 or > 5)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "kernelSize must be in [1, 5].");
        if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "channels must be >= 1.");
        if (ringSlotStride < 0) throw new ArgumentOutOfRangeException(nameof(ringSlotStride), ringSlotStride, "ringSlotStride must be >= 0.");
        // ringFloatOffset is narrowed to a uint push constant; guard the (unreachable-in-practice)
        // overflow so a too-large ring offset fails loud rather than silently wrapping.
        if (ringFloatOffset is < 0 or > uint.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(ringFloatOffset), ringFloatOffset, "ringFloatOffset must be in [0, uint.MaxValue].");
        _gdnConv1dStateCaptureRingPipeline ??= new ComputePipeline(this, Shaders.GdnConv1dStateCaptureRing, 3,
            pushConstantSize: sizeof(GdnConvCaptureRingParams));
        var p = new GdnConvCaptureRingParams
        {
            channels = (uint)channels,
            kernelSize = (uint)kernelSize,
            ringSlotStride = (uint)ringSlotStride,
            ringFloatOffset = (uint)ringFloatOffset,
            nCapture = (uint)nCapture,
        };
        DispatchOrRecord(_gdnConv1dStateCaptureRingPipeline,
            [GetBuffer(x), GetBuffer(state), GetBuffer(ring)],
            (uint)(((long)channels + 255) / 256), &p, groupY: (uint)nCapture);
    }

    /// <summary>
    /// Batched per-head GDN L2-norm over <paramref name="nTok"/> tokens. The bound buffer is the
    /// data region; <paramref name="elementOffset"/> is the float base (host-offset to the Q or K
    /// region), <paramref name="rowStride"/> the per-token element stride. Dispatch grid is
    /// (numHeads, nTok). Bit-identical to <paramref name="nTok"/> sequential
    /// <see cref="GdnL2NormPerHead"/> calls. Mirrors CUDA <c>CudaBackend.GdnL2NormPerHeadBatched</c>.
    /// </summary>
    public void GdnL2NormPerHeadBatched(Tensor data, long elementOffset, int numHeads, int headDim,
                                        int rowStride, int nTok, float eps = 1e-6f)
    {
        if (numHeads < 1) throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be >= 1.");
        if (headDim < 1) throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be >= 1.");
        if (nTok < 1) throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        _gdnL2NormPerHeadBatchedPipeline ??= new ComputePipeline(this, Shaders.GdnL2NormPerHeadBatched, 1,
            pushConstantSize: sizeof(GdnL2NormBatchedParams));
        var p = new GdnL2NormBatchedParams
        {
            headDim = (uint)headDim,
            numHeads = (uint)numHeads,
            eps = eps,
            offset = (uint)elementOffset,
            rowStride = (uint)rowStride,
            nTok = (uint)nTok,
        };
        DispatchOrRecord(_gdnL2NormPerHeadBatchedPipeline, [GetBuffer(data)], (uint)numHeads, &p, groupY: (uint)nTok);
    }

    /// <summary>
    /// Batched GDN GQA-broadcast tile over <paramref name="nTok"/> tokens.
    /// <paramref name="srcOffset"/>/<paramref name="dstOffset"/> are float base offsets;
    /// <paramref name="srcStride"/>/<paramref name="dstStride"/> are per-token strides. Bit-identical
    /// to <paramref name="nTok"/> sequential <see cref="GdnTileHeads"/> calls. Mirrors CUDA
    /// <c>CudaBackend.GdnTileHeadsBatched</c>.
    /// </summary>
    public void GdnTileHeadsBatched(Tensor src, long srcOffset, Tensor dst, long dstOffset,
                                    int srcHeads, int repeat, int headDim,
                                    int srcStride, int dstStride, int nTok)
    {
        if (srcHeads < 1) throw new ArgumentOutOfRangeException(nameof(srcHeads), srcHeads, "srcHeads must be >= 1.");
        if (repeat < 1) throw new ArgumentOutOfRangeException(nameof(repeat), repeat, "repeat must be >= 1.");
        if (headDim < 1) throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be >= 1.");
        if (nTok < 1) throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        _gdnTileHeadsBatchedPipeline ??= new ComputePipeline(this, Shaders.GdnTileHeadsBatched, 2,
            pushConstantSize: sizeof(GdnTileHeadsBatchedParams));
        var p = new GdnTileHeadsBatchedParams
        {
            srcHeads = (uint)srcHeads,
            repeat = (uint)repeat,
            headDim = (uint)headDim,
            srcOffset = (uint)srcOffset,
            dstOffset = (uint)dstOffset,
            srcStride = (uint)srcStride,
            dstStride = (uint)dstStride,
            nTok = (uint)nTok,
        };
        long total = (long)srcHeads * repeat * headDim;
        DispatchOrRecord(_gdnTileHeadsBatchedPipeline, [GetBuffer(src), GetBuffer(dst)],
            (uint)((total + 255) / 256), &p, groupY: (uint)nTok);
    }

    /// <summary>
    /// Fused sequential GDN recurrence scan over <paramref name="nTok"/> tokens: ONE dispatch
    /// (one workgroup per v-head) loops the positions internally, carrying the per-head state in
    /// place. Bit-identical to <paramref name="nTok"/> sequential <see cref="GdnRecurrenceDecode"/>
    /// calls — the fused form of the per-token decode, NOT the parallel chunked-scan. Per-head input
    /// strides let q/k come from the tiled <c>[nTok × valueDim]</c> buffers, v from the silu'd conv
    /// output (<paramref name="vHeadOff"/> into a <c>[nTok × convChannels]</c> buffer), z from a
    /// <c>[nTok × valueDim]</c> gate, alpha/beta from <c>[nTok × numVHeads]</c>. Mirrors CUDA
    /// <c>CudaBackend.GdnRecurrenceScan</c>.
    /// </summary>
    /// <remarks>
    /// #290/#357 ring capture: when <paramref name="ringScan"/> is non-null and
    /// <paramref name="nCapture"/> &gt; 0, the post-Pass-B state of each token i &lt; nCapture is
    /// also mirrored into <paramref name="ringScan"/> (disjoint from <paramref name="state"/>, so
    /// the scan math is byte-unchanged). The ring binding is ALWAYS present; when
    /// <paramref name="ringScan"/> is null it binds <paramref name="state"/> as a placeholder and
    /// forces nCapture=0 so the shader (which guards every ring write behind <c>nCapture &gt; 0</c>)
    /// never writes it. PR5a's prefill use and the unit test pass ringScan=null.
    /// </remarks>
    public void GdnRecurrenceScan(
        Tensor state, Tensor qAll, Tensor kAll, Tensor vAll,
        Tensor alphaAll, Tensor betaAll, Tensor ssmA, Tensor dtBias,
        Tensor normWeight, Tensor zAll, Tensor outputAll,
        int numVHeads, int headDim, float normEps,
        int qStride, int kStride, int vStride, int vHeadOff, int zStride, int oStride, int nTok,
        Tensor? ringScan = null, long ringScanFloatOffset = 0, int ringSlotStride = 0, int nCapture = 0, bool sigmoidGate = false)
    {
        if (headDim != 128)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim,
                "The Vulkan GDN recurrence scan shader is specialized for headDim=128.");
        if (numVHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numVHeads), numVHeads, "numVHeads must be >= 1.");
        if (nTok < 1)
            throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        if (ringScan is not null && (nCapture < 0 || ringSlotStride < 0 || ringScanFloatOffset < 0))
            throw new ArgumentOutOfRangeException(nameof(nCapture),
                "ring-capture params (nCapture, ringSlotStride, ringScanFloatOffset) must be non-negative when ringScan is provided.");

        _gdnRecurrenceScanPipeline ??= new ComputePipeline(this, Shaders.GdnRecurrenceScan, 12,
            pushConstantSize: sizeof(GdnRecurrenceScanParams));
        // #290 ring capture: null tensor → bind `state` as placeholder + force 0 captures (no-op).
        bool capture = ringScan is not null;
        var p = new GdnRecurrenceScanParams
        {
            hv = (uint)numVHeads,
            d = (uint)headDim,
            normEps = normEps,
            qStride = (uint)qStride,
            kStride = (uint)kStride,
            vStride = (uint)vStride,
            vHeadOff = (uint)vHeadOff,
            zStride = (uint)zStride,
            oStride = (uint)oStride,
            nTok = (uint)nTok,
            ringSlotStride = (uint)ringSlotStride,
            nCapture = capture ? (uint)nCapture : 0u,
            ringScanOff = capture ? (uint)ringScanFloatOffset : 0u,
            sigmoidGate = sigmoidGate ? 1u : 0u,
        };
        DispatchOrRecord(_gdnRecurrenceScanPipeline,
            [GetBuffer(state), GetBuffer(qAll), GetBuffer(kAll), GetBuffer(vAll),
             GetBuffer(alphaAll), GetBuffer(betaAll), GetBuffer(ssmA), GetBuffer(dtBias),
             GetBuffer(normWeight), GetBuffer(zAll), GetBuffer(outputAll),
             GetBuffer(capture ? ringScan! : state)],
            (uint)numVHeads, &p);
    }

    /// <summary>GDN chunk size of the chunk-parallel prefill shader (matches CUDA GDN_CHUNK).</summary>
    public const int GdnChunkSize = 64;

    /// <summary>
    /// Max bytes of compute shared memory the selected physical device guarantees
    /// (<c>VkPhysicalDeviceProperties.limits.maxComputeSharedMemorySize</c>). The Vulkan minimum is
    /// 16 KB; many GPUs guarantee only 32 KB.
    /// </summary>
    public uint MaxComputeSharedMemoryBytes => _deviceProperties.limits.maxComputeSharedMemorySize;

    /// <summary>Shared-memory bytes the chunk-parallel prefill shader needs:
    /// <c>(2·d + 3·C + 2·C·C) · 4</c> floats with d=128, C=<see cref="GdnChunkSize"/> (≈ 34,560 B).</summary>
    private const uint GdnChunkedPrefillSharedBytes =
        (uint)((2 * 128 + 3 * GdnChunkSize + 2 * GdnChunkSize * GdnChunkSize) * sizeof(float));

    /// <summary>
    /// True when the device's <see cref="MaxComputeSharedMemoryBytes"/> can fit the chunk-parallel GDN
    /// prefill shader (≈ 34,560 B). On a device that can't (only the 32 KB minimum), the caller must
    /// fall back to <see cref="GdnRecurrenceScan"/>; <see cref="GdnChunkedPrefill"/> throws
    /// <see cref="NotSupportedException"/> rather than launch a shader that exceeds the limit.
    /// </summary>
    public bool SupportsGdnChunkedPrefill => MaxComputeSharedMemoryBytes >= GdnChunkedPrefillSharedBytes;

    /// <summary>
    /// Chunk-parallel ("FlashQLA-style chunk_gated_delta_rule") GDN prefill scan over
    /// <paramref name="nTok"/> tokens: ONE dispatch (one workgroup per v-head) walks the chunk grid
    /// (<see cref="GdnChunkSize"/> tokens per block), resolving each block's intra-chunk delta-rule
    /// coupling by forward substitution and carrying the per-head state in place. Same inputs/strides
    /// and in-place state update as <see cref="GdnRecurrenceScan"/> (minus the ring args — chunked is
    /// clean-prefill only). Mirrors CUDA <c>CudaBackend.GdnChunkedPrefill</c>.
    /// </summary>
    /// <remarks>
    /// Numerically EQUAL to the sequential scan up to floating-point reduction order: the chunked form
    /// reorders the FP reductions, so it is argmax-stable but NOT byte-exact against
    /// <see cref="GdnRecurrenceScan"/>. The shader needs ≈ 34,560 B of shared memory; this throws
    /// <see cref="NotSupportedException"/> when <see cref="SupportsGdnChunkedPrefill"/> is false so the
    /// caller can fall back to the scan.
    /// </remarks>
    public void GdnChunkedPrefill(
        Tensor state, Tensor qAll, Tensor kAll, Tensor vAll,
        Tensor alphaAll, Tensor betaAll, Tensor ssmA, Tensor dtBias,
        Tensor normWeight, Tensor zAll, Tensor outputAll,
        int numVHeads, int headDim, float normEps,
        int qStride, int kStride, int vStride, int vHeadOff, int zStride, int oStride, int nTok)
    {
        if (headDim != 128)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim,
                "The Vulkan GDN chunked-prefill shader is specialized for headDim=128.");
        if (numVHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numVHeads), numVHeads, "numVHeads must be >= 1.");
        if (nTok < 1)
            throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        if (!SupportsGdnChunkedPrefill)
            throw new NotSupportedException(
                $"The chunk-parallel GDN prefill shader needs {GdnChunkedPrefillSharedBytes} bytes of " +
                $"compute shared memory but the device guarantees only {MaxComputeSharedMemoryBytes}. " +
                "Fall back to GdnRecurrenceScan (check SupportsGdnChunkedPrefill before calling).");

        _gdnChunkedPrefillPipeline ??= new ComputePipeline(this, Shaders.GdnChunkedPrefill, 11,
            pushConstantSize: sizeof(GdnChunkedPrefillParams));
        var p = new GdnChunkedPrefillParams
        {
            hv = (uint)numVHeads,
            d = (uint)headDim,
            normEps = normEps,
            qStride = (uint)qStride,
            kStride = (uint)kStride,
            vStride = (uint)vStride,
            vHeadOff = (uint)vHeadOff,
            zStride = (uint)zStride,
            oStride = (uint)oStride,
            nTok = (uint)nTok,
        };
        DispatchOrRecord(_gdnChunkedPrefillPipeline,
            [GetBuffer(state), GetBuffer(qAll), GetBuffer(kAll), GetBuffer(vAll),
             GetBuffer(alphaAll), GetBuffer(betaAll), GetBuffer(ssmA), GetBuffer(dtBias),
             GetBuffer(normWeight), GetBuffer(zAll), GetBuffer(outputAll)],
            (uint)numVHeads, &p);
    }

    /// <summary>
    /// Partial NEOX RoPE: rotates only the first <paramref name="ropeDim"/> of each
    /// <paramref name="headDim"/>-wide head, passing dims <c>[ropeDim, headDim)</c> through
    /// untouched. The Vulkan mirror of CUDA's <c>RoPEPartial</c> for qwen35moe/qwen36
    /// Gated-Attention (rotates the first 64 of each 256-dim head). The frequency exponent uses
    /// <paramref name="ropeDim"/> (not headDim). Only NEOX is supported (matches CUDA).
    /// </summary>
    public void RoPEPartial(Tensor x, int position, int headDim, int ropeDim, float ropeTheta, bool neox)
    {
        if (!neox)
            throw new ArgumentException("RoPEPartial currently supports only neox=true.", nameof(neox));
        if (headDim < 1)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be >= 1.");
        if (ropeDim <= 0 || (ropeDim & 1) != 0)
            throw new ArgumentException("ropeDim must be a positive even number.", nameof(ropeDim));
        if (ropeDim > headDim)
            throw new ArgumentException("ropeDim must be <= headDim.", nameof(ropeDim));

        _ropeNeoxPartialPipeline ??= new ComputePipeline(this, Shaders.RoPENeoxPartial, 1, pushConstantSize: sizeof(RoPEPartialParams));
        int numHeads = (int)(x.ElementCount / headDim);
        long totalPairs = (long)numHeads * (ropeDim / 2);
        var p = new RoPEPartialParams
        {
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            ropeDim = (uint)ropeDim,
            position = position,
            theta = ropeTheta,
        };
        DispatchOrRecord(_ropeNeoxPartialPipeline, [GetBuffer(x)], (uint)((totalPairs + 255) / 256), &p);
    }

    /// <summary>
    /// Batched partial NEOX RoPE over <paramref name="nTok"/> rows of the
    /// <c>[nTok][numHeads*headDim]</c> buffer <paramref name="x"/>: token t (row
    /// <c>gl_WorkGroupID.y</c>) rotates only the first <paramref name="ropeDim"/> of each head at
    /// absolute position <paramref name="basePosition"/> + t (prefill assigns contiguous positions).
    /// Bit-identical to <paramref name="nTok"/> sequential <see cref="RoPEPartial"/> calls at the
    /// matching positions. The Vulkan mirror of CUDA's <c>RoPEPartialBatched</c>. Only NEOX
    /// (matches CUDA + <see cref="RoPEPartial"/>).
    /// </summary>
    public void RoPEPartialBatched(Tensor x, int basePosition, int headDim, int ropeDim,
        float ropeTheta, int numHeads, int nTok, bool neox)
    {
        if (!neox)
            throw new ArgumentException("RoPEPartialBatched currently supports only neox=true.", nameof(neox));
        if (headDim < 1)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be >= 1.");
        if (numHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be >= 1.");
        if (nTok < 1)
            throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        if (ropeDim <= 0 || (ropeDim & 1) != 0)
            throw new ArgumentException("ropeDim must be a positive even number.", nameof(ropeDim));
        if (ropeDim > headDim)
            throw new ArgumentException("ropeDim must be <= headDim.", nameof(ropeDim));

        _ropeNeoxPartialBatchedPipeline ??= new ComputePipeline(this, Shaders.RoPENeoxPartialBatched, 1, pushConstantSize: sizeof(RoPEPartialParams));
        long totalPairs = (long)numHeads * (ropeDim / 2);
        var p = new RoPEPartialParams
        {
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            ropeDim = (uint)ropeDim,
            position = basePosition,   // shader adds the row (gl_WorkGroupID.y) token index
            theta = ropeTheta,
        };
        DispatchOrRecord(_ropeNeoxPartialBatchedPipeline, [GetBuffer(x)],
            (uint)((totalPairs + 255) / 256), &p, groupY: (uint)nTok);
    }

    /// <summary>
    /// Strided de-interleave of qwen35moe's Gated-Attention output. <paramref name="qg"/> is laid
    /// out per head as <c>[Q[headDim] ‖ G[headDim]]</c> (stride <c>2*headDim</c>); this splits it
    /// into contiguous <paramref name="q"/> <c>[numHeads*headDim]</c> and <paramref name="g"/>
    /// <c>[numHeads*headDim]</c>. The Vulkan mirror of CUDA's <c>SplitQG</c> (note arg order is
    /// q, g, qg).
    /// </summary>
    public void SplitQG(Tensor q, Tensor g, Tensor qg, int numHeads, int headDim)
    {
        // Guard positivity first: a negative numHeads/headDim could make the products below
        // positive (e.g. -1 * -256 * 2 = 512) and slip past the element-count checks, then cast
        // to a huge uint dispatch / OOB access.
        if (numHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be >= 1.");
        if (headDim < 1)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be >= 1.");
        long expected = (long)numHeads * headDim * 2;
        if (qg.ElementCount != expected)
            throw new ArgumentException(
                $"SplitQG: qg.ElementCount {qg.ElementCount} != numHeads*headDim*2 ({expected}).");
        long perOut = (long)numHeads * headDim;
        if (q.ElementCount != perOut || g.ElementCount != perOut)
            throw new ArgumentException(
                $"SplitQG: q/g element counts must each equal numHeads*headDim ({perOut}); got q={q.ElementCount}, g={g.ElementCount}.");

        _splitQgPipeline ??= new ComputePipeline(this, Shaders.SplitQG, 3, pushConstantSize: sizeof(SplitQgParams));
        var p = new SplitQgParams { numHeads = (uint)numHeads, headDim = (uint)headDim };
        long total = (long)numHeads * headDim;
        DispatchOrRecord(_splitQgPipeline, [GetBuffer(qg), GetBuffer(q), GetBuffer(g)],
            (uint)((total + 255) / 256), &p);
    }

    /// <summary>
    /// Batched strided de-interleave over <paramref name="nTok"/> rows: applies <see cref="SplitQG"/>
    /// to each row of the <c>[nTok][numHeads*headDim*2]</c> input <paramref name="qg"/> in ONE
    /// dispatch, writing the contiguous <c>[nTok][numHeads*headDim]</c> outputs <paramref name="q"/>
    /// and <paramref name="g"/>. Token index t = <c>gl_WorkGroupID.y</c>. Bit-identical to
    /// <paramref name="nTok"/> sequential <see cref="SplitQG"/> calls. The Vulkan mirror of CUDA's
    /// <c>SplitQGBatched</c> (note arg order is q, g, qg; bind qg, q, g).
    /// </summary>
    public void SplitQGBatched(Tensor q, Tensor g, Tensor qg, int numHeads, int headDim, int nTok)
    {
        // Guard positivity first (same rationale as SplitQG): a negative dim could slip past the
        // element-count checks and cast to a huge uint dispatch / OOB access.
        if (numHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be >= 1.");
        if (headDim < 1)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be >= 1.");
        if (nTok < 1)
            throw new ArgumentOutOfRangeException(nameof(nTok), nTok, "nTok must be >= 1.");
        long expected = (long)nTok * numHeads * headDim * 2;
        if (qg.ElementCount != expected)
            throw new ArgumentException(
                $"SplitQGBatched: qg.ElementCount {qg.ElementCount} != nTok*numHeads*headDim*2 ({expected}).");
        long perOut = (long)nTok * numHeads * headDim;
        if (q.ElementCount != perOut || g.ElementCount != perOut)
            throw new ArgumentException(
                $"SplitQGBatched: q/g element counts must each equal nTok*numHeads*headDim ({perOut}); got q={q.ElementCount}, g={g.ElementCount}.");

        _splitQgBatchedPipeline ??= new ComputePipeline(this, Shaders.SplitQGBatched, 3, pushConstantSize: sizeof(SplitQgParams));
        var p = new SplitQgParams { numHeads = (uint)numHeads, headDim = (uint)headDim };
        long total = (long)numHeads * headDim;
        DispatchOrRecord(_splitQgBatchedPipeline, [GetBuffer(qg), GetBuffer(q), GetBuffer(g)],
            (uint)((total + 255) / 256), &p, groupY: (uint)nTok);
    }

    /// <summary>
    /// Fused in-place sigmoid-gate: <c>x[i] *= sigmoid(gate[i])</c>. The Vulkan mirror of CUDA's
    /// <c>SigmoidMulInPlace</c>; replaces a Sigmoid + ElementwiseMul pair for the qwen35moe
    /// Gated-Attention output gate.
    /// </summary>
    public void SigmoidMulInPlace(Tensor x, Tensor gate)
    {
        if (x.ElementCount != gate.ElementCount)
            throw new ArgumentException(
                $"SigmoidMulInPlace element-count mismatch: x={x.ElementCount} gate={gate.ElementCount}.");

        _sigmoidMulInPlacePipeline ??= new ComputePipeline(this, Shaders.SigmoidMulInPlace, 2, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)x.ElementCount };
        DispatchOrRecord(_sigmoidMulInPlacePipeline, [GetBuffer(x), GetBuffer(gate)],
            (uint)((x.ElementCount + 255) / 256), &p);
    }

    public void SiLU(Tensor x)
    {
        _siluPipeline ??= new ComputePipeline(this, Shaders.SiLU, 1, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)x.ElementCount };
        // 64-bit arithmetic before the cast (activation buffers are small, but avoids
        // any theoretical uint wrap that would dispatch 0 workgroups).
        DispatchOrRecord(_siluPipeline, [GetBuffer(x)], (uint)((x.ElementCount + 255) / 256), &p);
    }

    public void SiLuMul(Tensor gate, Tensor up) => SiLuMul(gate, up, checked((int)gate.ElementCount));

    /// <summary>Applies SiLU multiplication to the active prefix of a reusable workspace.</summary>
    public void SiLuMul(Tensor gate, Tensor up, int elements)
    {
        if (elements < 0 || elements > gate.ElementCount || elements > up.ElementCount)
            throw new ArgumentOutOfRangeException(nameof(elements));
        if (elements == 0) return;
        _siluMulPipeline ??= new ComputePipeline(this, Shaders.SiLuMul, 2, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)elements };
        DispatchOrRecord(_siluMulPipeline, [GetBuffer(gate), GetBuffer(up)], ((uint)elements + 255) / 256, &p);
    }

    public void GeluTanhMul(Tensor gate, Tensor up)
    {
        _geluTanhMulPipeline ??= new ComputePipeline(this, Shaders.GeluTanhMul, 2, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)gate.ElementCount };
        DispatchOrRecord(_geluTanhMulPipeline, [GetBuffer(gate), GetBuffer(up)], ((uint)gate.ElementCount + 255) / 256, &p);
    }

    public void SoftcapInPlace(Tensor x, float cap)
    {
        // Reuse the { uint n, float scale } push-constant layout (scale carries the cap).
        _softcapPipeline ??= new ComputePipeline(this, Shaders.Softcap, 1, pushConstantSize: sizeof(ScaleParams));
        var p = new ScaleParams { n = (uint)x.ElementCount, scale = cap };
        DispatchOrRecord(_softcapPipeline, [GetBuffer(x)], ((uint)x.ElementCount + 255) / 256, &p);
    }

    public void AddInPlace(Tensor dst, Tensor src)
    {
        _addInPlacePipeline ??= new ComputePipeline(this, Shaders.AddInPlace, 2, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)dst.ElementCount };
        DispatchPerNumber(_addInPlacePipeline, [GetBuffer(dst), GetBuffer(src)], &p, dst.ElementCount);
    }

    public void AddScaledInPlace(Tensor dst, Tensor src, float scale)
    {
        _addScaledInPlacePipeline ??= new ComputePipeline(this, Shaders.AddScaledInPlace, 2, pushConstantSize: sizeof(ScaleParams));
        var p = new ScaleParams { n = (uint)dst.ElementCount, scale = scale };
        DispatchOrRecord(_addScaledInPlacePipeline, [GetBuffer(dst), GetBuffer(src)], ((uint)dst.ElementCount + 255) / 256, &p);
    }

    public void ScaleInPlace(Tensor x, float scale)
    {
        _scaleInPlacePipeline ??= new ComputePipeline(this, Shaders.ScaleInPlace, 1, pushConstantSize: sizeof(ScaleParams));
        var p = new ScaleParams { n = (uint)x.ElementCount, scale = scale };
        DispatchOrRecord(_scaleInPlacePipeline, [GetBuffer(x)], ((uint)x.ElementCount + 255) / 256, &p);
    }

    /// <summary>In-place xIELU over the first <paramref name="n"/> elements (Apertus non-gated FFN).</summary>
    public void XieluInPlace(Tensor x, int n, float alphaN, float alphaP, float beta, float eps)
    {
        _xieluPipeline ??= new ComputePipeline(this, Shaders.Xielu, 1, pushConstantSize: sizeof(XieluParams));
        var p = new XieluParams { n = (uint)n, alphaN = alphaN, alphaP = alphaP, beta = beta, eps = eps };
        DispatchOrRecord(_xieluPipeline, [GetBuffer(x)], ((uint)n + 255) / 256, &p);
    }

    /// <summary>Copy an entire device-local tensor using a compute shader (stays in compute pipeline stage).</summary>
    public void RecordComputeCopy(Tensor dst, Tensor src)
    {
        var srcBuf = GetBuffer(src);
        RecordComputeCopyWords(GetBuffer(dst), 0, srcBuf, 0, (uint)(srcBuf.Size / 4));
    }

    /// <summary>Copy a sub-region between device-local tensors using a compute shader.</summary>
    public void RecordComputeCopyRegion(Tensor dst, long dstOffsetBytes, Tensor src, long srcOffsetBytes, long sizeBytes)
    {
        RecordComputeCopyWords(GetBuffer(dst), (uint)(dstOffsetBytes / 4),
                               GetBuffer(src), (uint)(srcOffsetBytes / 4),
                               (uint)(sizeBytes / 4));
    }

    private void RecordComputeCopyWords(GpuBuffer dst, uint dstOffset, GpuBuffer src, uint srcOffset, uint wordCount)
    {
        _bufCopyPipeline ??= new ComputePipeline(this, Shaders.BufferCopy, 2, pushConstantSize: sizeof(BufCopyParams));
        var p = new BufCopyParams { count = wordCount, srcOffset = srcOffset, dstOffset = dstOffset };
        DispatchOrRecord(_bufCopyPipeline, [src, dst], (wordCount + 255) / 256, &p);
    }

    public void Clear(Tensor dst)
    {
        _clearPipeline ??= new ComputePipeline(this, Shaders.Clear, 1, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)dst.ElementCount };
        DispatchOrRecord(_clearPipeline, [GetBuffer(dst)], ((uint)dst.ElementCount + 255) / 256, &p);
    }

    public void ElementwiseMul(Tensor output, Tensor a, Tensor b)
    {
        _elementwiseMulPipeline ??= new ComputePipeline(this, Shaders.ElementwiseMul, 3, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)a.ElementCount };
        DispatchOrRecord(_elementwiseMulPipeline, [GetBuffer(a), GetBuffer(b), GetBuffer(output)], ((uint)a.ElementCount + 255) / 256, &p);
    }

    public void RoPE(Tensor x, int position, int headDim, float ropeTheta = 10000f, bool neox = false)
    {
        ComputePipeline pipeline;
        if (neox)
        {
            _ropeNeoxPipeline ??= new ComputePipeline(this, Shaders.RoPENeox, 1, pushConstantSize: sizeof(RoPEParams));
            pipeline = _ropeNeoxPipeline;
        }
        else
        {
            _ropePipeline ??= new ComputePipeline(this, Shaders.RoPE, 1, pushConstantSize: sizeof(RoPEParams));
            pipeline = _ropePipeline;
        }
        uint numHeads = (uint)(x.ElementCount / headDim);
        uint totalPairs = numHeads * (uint)(headDim / 2);
        var p = new RoPEParams { numHeads = numHeads, headDim = (uint)headDim, position = position, theta = ropeTheta };
        DispatchOrRecord(pipeline, [GetBuffer(x)], (totalPairs + 255) / 256, &p);
    }

    /// <summary>
    /// Batched RoPE: rotates each of <paramref name="numTokens"/> rows (each <paramref name="numHeads"/>
    /// heads of <paramref name="headDim"/>) of the <c>[numTokens][numHeads*headDim]</c> buffer
    /// <paramref name="x"/> in ONE dispatch, where row r uses position = <paramref name="basePos"/> + r
    /// (per-token absolute position). Selects the NEOX or interleaved-pair variant via
    /// <paramref name="neox"/>. Bit-identical to <paramref name="numTokens"/> separate
    /// <see cref="RoPE"/> calls at positions basePos, basePos+1, … — used by the spec-decode
    /// batched verify (issue #308). RoPE with freq_factors is Gemma-4-only and excluded from the
    /// batched path, so no batched freq-factors variant is provided.
    /// </summary>
    public void RoPEBatched(Tensor x, int basePos, int headDim, int numHeads, int numTokens,
        float ropeTheta = 10000f, bool neox = false)
    {
        ComputePipeline pipeline;
        if (neox)
        {
            _ropeNeoxBatchedPipeline ??= new ComputePipeline(this, Shaders.RoPENeoxBatched, 1, pushConstantSize: sizeof(RoPEParams));
            pipeline = _ropeNeoxBatchedPipeline;
        }
        else
        {
            _ropeBatchedPipeline ??= new ComputePipeline(this, Shaders.RoPEBatched, 1, pushConstantSize: sizeof(RoPEParams));
            pipeline = _ropeBatchedPipeline;
        }
        uint totalPairs = (uint)numHeads * (uint)(headDim / 2);
        // RoPEParams.position carries base_pos; the shader adds the row (gl_WorkGroupID.y) index.
        var p = new RoPEParams { numHeads = (uint)numHeads, headDim = (uint)headDim, position = basePos, theta = ropeTheta };
        DispatchOrRecord(pipeline, [GetBuffer(x)], (totalPairs + 255) / 256, &p, groupY: (uint)numTokens);
    }

    /// <summary>
    /// RoPE over <paramref name="numTokens"/> rows (row r at position basePos + r) with per-pair
    /// <paramref name="freqFactors"/> (head_dim/2 floats dividing each frequency) and cos/sin scaled
    /// by <paramref name="mscale"/>; NORM or NEOX pairing. See <see cref="Shaders.RoPEFactorsBatched"/>.
    /// </summary>
    public void RoPEFactorsBatched(Tensor x, int basePos, int headDim, int numHeads, int numTokens,
        float ropeTheta, bool neox, Tensor freqFactors, float mscale = 1f, int rotDim = 0)
    {
        _ropeFactorsBatchedPipeline ??= new ComputePipeline(this, Shaders.RoPEFactorsBatched, 2, pushConstantSize: sizeof(RoPEFactorsParams));
        if (rotDim <= 0) rotDim = headDim;
        uint totalPairs = (uint)numHeads * (uint)(rotDim / 2);
        var p = new RoPEFactorsParams
        {
            numHeads = (uint)numHeads, headDim = (uint)headDim, basePos = basePos, theta = ropeTheta,
            neox = neox ? 1u : 0u, mscale = mscale, rotDim = (uint)rotDim,
        };
        DispatchOrRecord(_ropeFactorsBatchedPipeline, [GetBuffer(x), GetBuffer(freqFactors)], (totalPairs + 255) / 256, &p, groupY: (uint)numTokens);
    }

    /// <summary>
    /// NEOX RoPE with a per-half-dim <paramref name="freqFactors"/> table (size head_dim/2) that
    /// divides each pair's frequency. The Vulkan mirror of CUDA's <c>RoPEWithFactors</c>: Gemma 4
    /// global (non-SWA) layers apply <c>rope_freqs.weight</c> here to mask the high-frequency tail,
    /// while SWA layers use the plain <see cref="RoPE"/>. Computes cos/sin in-shader (no tables).
    /// </summary>
    /// <summary>
    /// NEOX RoPE where pair i rotates by <paramref name="pairPositions"/>[i] (head_dim/2 floats): M-RoPE for
    /// Qwen-VL image tokens and the text after them. See <see cref="Shaders.RoPENeoxPairPos"/>.
    /// </summary>
    public void RoPEPairPositions(Tensor x, int headDim, float ropeTheta, Tensor pairPositions)
    {
        _ropeNeoxPairPosPipeline ??= new ComputePipeline(this, Shaders.RoPENeoxPairPos, 2, pushConstantSize: sizeof(RoPEParams));
        uint numHeads = (uint)(x.ElementCount / headDim);
        uint totalPairs = numHeads * (uint)(headDim / 2);
        var p = new RoPEParams { numHeads = numHeads, headDim = (uint)headDim, position = 0, theta = ropeTheta };
        DispatchOrRecord(_ropeNeoxPairPosPipeline, [GetBuffer(x), GetBuffer(pairPositions)], (totalPairs + 255) / 256, &p);
    }

    public void RoPEWithFactors(Tensor x, int position, int headDim, float ropeTheta, Tensor freqFactors)
    {
        _ropeNeoxWithFactorsPipeline ??= new ComputePipeline(this, Shaders.RoPENeoxWithFactors, 2, pushConstantSize: sizeof(RoPEParams));
        uint numHeads = (uint)(x.ElementCount / headDim);
        uint totalPairs = numHeads * (uint)(headDim / 2);
        var p = new RoPEParams { numHeads = numHeads, headDim = (uint)headDim, position = position, theta = ropeTheta };
        DispatchOrRecord(_ropeNeoxWithFactorsPipeline, [GetBuffer(x), GetBuffer(freqFactors)], (totalPairs + 255) / 256, &p);
    }

    public void Softmax(Tensor x)
    {
        _softmaxPipeline ??= new ComputePipeline(this, Shaders.Softmax, 1, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)x.ElementCount };
        DispatchOrRecord(_softmaxPipeline, [GetBuffer(x)], 1, &p);
    }

    public void Sigmoid(Tensor x)
    {
        _sigmoidPipeline ??= new ComputePipeline(this, Shaders.Sigmoid, 1, pushConstantSize: sizeof(CountParams));
        var p = new CountParams { n = (uint)x.ElementCount };
        DispatchOrRecord(_sigmoidPipeline, [GetBuffer(x)], ((uint)x.ElementCount + 255) / 256, &p);
    }

    public void MatMul(Tensor output, Tensor matrix, Tensor vector)
    {
        // Default: assume Q4_K weights
        MatMul(output, matrix, vector, DType.Q4_K);
    }

    public void MatMul(Tensor output, Tensor matrix, Tensor vector, DType weightDType)
    {
        var p = new MatVecParams { rows = (uint)output.ElementCount, cols = (uint)vector.ElementCount };
        var bufs = (ReadOnlySpan<GpuBuffer>)[GetBuffer(matrix), GetBuffer(vector), GetBuffer(output)];
        uint totalRows = (uint)output.ElementCount;

        switch (weightDType)
        {
            case DType.Float32:
                _matVecF32Pipeline ??= new ComputePipeline(this, Shaders.MatVecF32, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecF32Pipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.BFloat16:
                SgemmBf16Full(output, vector, matrix, 1, (int)vector.ElementCount, (int)output.ElementCount);
                break;
            case DType.Float16:
                _matVecF16Pipeline ??= new ComputePipeline(this, Shaders.MatVecF16, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecF16Pipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.IQ4_XS:
                _matVecIQ4XSPipeline ??= new ComputePipeline(this, Shaders.MatVecIQ4XS, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecIQ4XSPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.IQ3_S:
                _matVecIQ3SPipeline ??= new ComputePipeline(this, Shaders.MatVecIQ3S, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecIQ3SPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.IQ3_XXS:
                _matVecIQ3XXSPipeline ??= new ComputePipeline(this, Shaders.MatVecIQ3XXS, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecIQ3XXSPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.Q3_K:
                _matVecQ3KPipeline ??= new ComputePipeline(this, Shaders.MatVecQ3K, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecQ3KPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.IQ2_S:
                _matVecIQ2SPipeline ??= new ComputePipeline(this, Shaders.MatVecIQ2S, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecIQ2SPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.Q6_K:
                _matVecQ6KPipeline ??= new ComputePipeline(this, Shaders.MatVecQ6K, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecQ6KPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.Q5_K:
                _matVecQ5KPipeline ??= new ComputePipeline(this, Shaders.MatVecQ5K, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecQ5KPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.Q8_0:
                _matVecQ8_0Pipeline ??= new ComputePipeline(this, MatVecV2Disabled ? Shaders.MatVecQ8_0 : Shaders.MatVecQ8_0V2, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecQ8_0Pipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.Q4_0:
                _matVecQ4_0Pipeline ??= new ComputePipeline(this, MatVecV2Disabled ? Shaders.MatVecQ4_0 : Shaders.MatVecQ4_0V2, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecQ4_0Pipeline, bufs, (totalRows + 7) / 8, &p);
                break;
            case DType.Q2_K:
            case DType.IQ4_NL:
            case DType.MXFP4:
                MatVecRowOffset(output, matrix, vector, (int)vector.ElementCount, 0, weightDType);
                break;
            default: // Q4_K — 256 threads, 8 rows per workgroup, subgroupAdd reduction
                _matVecQ4KPipeline ??= new ComputePipeline(this, Shaders.MatVecQ4K, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecQ4KPipeline, bufs, (totalRows + 7) / 8, &p);
                break;
        }
    }

    /// <summary>
    /// Batched (weight-stationary) matrix-vector multiply: computes <paramref name="nTok"/>
    /// independent matvecs against the SAME weight matrix. For Q4_K/Q6_K the weight is read from
    /// VRAM once and multiplied into <paramref name="nTok"/> accumulators — the weight-amortization
    /// behind Vulkan speculative decoding (issue #308).
    ///
    /// Layouts: <paramref name="inputAll"/> is row-major [nTok][cols], <paramref name="outputAll"/>
    /// is row-major [nTok][rows]. <c>rows = outputAll.ElementCount / nTok</c>,
    /// <c>cols = inputAll.ElementCount / nTok</c>.
    ///
    /// For Q4_K and Q6_K this dispatches the batched shader (the win). For every other dtype it
    /// falls back to a correctness-only loop of the single-row <see cref="MatMul"/> over the K
    /// input/output slices (no amortization), so the method is total across all weight dtypes.
    /// The Q4_K/Q6_K batched results are bit-identical to nTok separate single-row MatMul calls.
    /// </summary>
    /// <param name="allowInt8">
    /// Whether this call may quantize activations to Q8_1 and use the int8 matvec. The weight
    /// amortization — reading each weight row once for all <paramref name="nTok"/> tokens — happens
    /// on BOTH paths; this only chooses the activation precision, and the weight traffic (the
    /// bandwidth that dominates) is identical either way.
    ///
    /// <para>True is right for speculative-decode verify, whose accept rule is argmax-based: a
    /// perturbed logit at worst rejects a draft token, costing throughput, never correctness.
    /// False is right for PREFILL, whose returned logits directly select the first generated token —
    /// there a flipped argmax changes the whole completion. Measured on the reference model, int8
    /// prefill agreed on argmax for 13/13 prompts of ≥8 tokens but flipped 2 of 6 short prompts,
    /// where out-of-distribution inputs leave the top logits near-tied and ~0.5% activation noise
    /// is enough to reorder them.</para>
    /// </param>
    public void MatMulBatched(Tensor outputAll, Tensor matrix, Tensor inputAll, int nTok, DType weightDType,
        bool allowInt8 = true)
    {
        // Bound by the ACTIVE path's tile width, not a literal 16. Path 1's 16 is its shaders'
        // acc[MAX_NTOK] register limit; Path 2's tile lives in LDS and is wider. Hard-coding 16
        // here rejected a legal Path 2 chunk before the seam below ever saw it.
        int maxNTok = VulkanMatMulPathConfig.MaxTokensPerDispatch;
        if (nTok < 1 || nTok > maxNTok)
            throw new ArgumentOutOfRangeException(nameof(nTok), nTok,
                $"nTok must be in [1, {maxNTok}] for {VulkanMatMulPathConfig.Current}.");
        if (outputAll.ElementCount % nTok != 0)
            throw new ArgumentException($"outputAll.ElementCount ({outputAll.ElementCount}) must be divisible by nTok ({nTok}).", nameof(outputAll));
        if (inputAll.ElementCount % nTok != 0)
            throw new ArgumentException($"inputAll.ElementCount ({inputAll.ElementCount}) must be divisible by nTok ({nTok}).", nameof(inputAll));

        int rows = (int)(outputAll.ElementCount / nTok);
        int cols = (int)(inputAll.ElementCount / nTok);

        if (weightDType == DType.Q4_K && cols % 256 != 0)
            throw new ArgumentException(
                $"Q4_K batched matvec requires cols ({cols}) to be a multiple of 256 (the Q4_K block size); " +
                "the shader derives num_blocks = cols >> 8.", nameof(inputAll));

        // ── Path 3: prefill-sized tiled quantized GEMM (opt-in, STINGRAY_VULKAN_MM_PATH=3) ──
        // Activations [nTok][cols] and outputs [nTok][rows] already have SgemmQuant's [M,K] / [M,N] layout; the weight tensor is its [N,K] raw B.
        if (VulkanMatMulPathConfig.UsePath3)
        {
            if (weightDType is DType.Q3_K or DType.Q4_K or DType.Q5_K or DType.Q6_K && cols % 256 == 0)
            {
                SgemmQuant(outputAll, inputAll, matrix, nTok, cols, rows, weightDType);
                VulkanMatMulStats.RecordPath2(nTok, rows, cols, weightDType);   // counted with the tiled path
                return;
            }
            if (nTok > VulkanMatMulPathConfig.Path1MaxTokensPerDispatch && weightDType is DType.Q4_K or DType.Q6_K)
                throw new NotSupportedException(
                    $"Path 3 serves Q3_K/Q4_K/Q5_K/Q6_K with cols % 256 == 0; {weightDType} with cols={cols} cannot take a {nTok}-token chunk (Path 1 is capped at 16).");
        }

        // ── Path 2 seam ──────────────────────────────────────────────────────────────────────
        // Reserved for a shared-memory tiled quantized GEMM (see VulkanMatMulPath). Nothing
        // implements it yet, so this declines every shape and Path 1 runs exactly as before. A
        // declining Path 2 can only ever be slower, never wrong — the same contract the CPU's
        // GemmPath uses, which is what let an incomplete port be enabled in the field safely.
        // Path 2 is responsible for validating its own shapes; the Q6_K checks below are Path 1's.
        if (VulkanMatMulPathConfig.UsePath2)
        {
            if (TryMatMulBatchedPath2(outputAll, matrix, inputAll, nTok, weightDType, rows, cols, allowInt8))
            {
                VulkanMatMulStats.RecordPath2(nTok, rows, cols, weightDType);
                return;
            }
            VulkanMatMulStats.RecordPath2Decline(nTok, rows, cols, weightDType);
        }

        if (weightDType == DType.Q6_K)
        {
            if (cols % 256 != 0)
                throw new ArgumentException(
                    $"Q6_K batched matvec requires cols ({cols}) to be a multiple of 256 (the Q6_K block size); " +
                    "the shader derives num_blocks = cols >> 8.", nameof(inputAll));

            var pq6 = new MatVecBatchedParams { rows = (uint)rows, cols = (uint)cols, nTok = (uint)nTok };

            // DP4A int8-activation path (issue #308 P2): the Q6_K sibling of the Q4_K int8 path.
            // Q4_K_M models keep ffn_down + token_embd/output as Q6_K, so without this the spec-decode
            // trunk left ~⅓ of its matmuls on the slow FP MatVecBatchedQ6K (no weight amortization).
            // Quantize the FP32 inputs to the SAME Q8_1 buffer as Q4_K (Q6_K reuses the identical int8
            // activations — no new quant), then one dotPacked4x8AccSatEXT per weight word. LOSSY but
            // argmax-stable; capability-gated with a try/catch fallback to the FP shader (mirrors Q4_K).
            if (allowInt8 && HasShaderIntegerDotProduct)
            {
                try
                {
                    _quantizeQ8_1Pipeline ??= new ComputePipeline(this, Shaders.QuantizeQ8_1, 2, pushConstantSize: sizeof(MatVecBatchedParams));
                    _matVecBatchedQ6KInt8Pipeline ??= new ComputePipeline(this, Shaders.MatVecBatchedQ6KInt8, 3, pushConstantSize: sizeof(MatVecBatchedParams));

                    EnsureQ81BatchBuf(nTok, cols);
                    var q81q6 = GetBuffer(_q81BatchBuf!);

                    // Same WAR/RAW bracketing as the Q4_K int8 path: the Q8_1 scratch is shared across
                    // all MatMulBatched calls in a recording session, so the quantize must wait for any
                    // prior matvec read (recording mode) and the matvec must see this quantize's writes.
                    if (_recording) RecordBarrier();
                    uint subBlocksQ6 = (uint)nTok * ((uint)cols >> 5);
                    uint qGroupsQ6 = (subBlocksQ6 + 7u) / 8u;
                    DispatchOrRecord(_quantizeQ8_1Pipeline, [GetBuffer(inputAll), q81q6], qGroupsQ6, &pq6);

                    if (_recording) RecordBarrier();
                    DispatchOrRecord(_matVecBatchedQ6KInt8Pipeline,
                        [GetBuffer(matrix), q81q6, GetBuffer(outputAll)], ((uint)rows + 7) / 8, &pq6);
                    VulkanMatMulStats.RecordPath1(nTok, rows, cols, weightDType);
                    return;
                }
                catch (Exception)
                {
                    HasShaderIntegerDotProduct = false;
                    // Defer pipeline disposal (see the Q4_K catch): the shared _quantizeQ8_1Pipeline
                    // may be referenced by a prior recorded dispatch — disposing now would UAF.
                    DisposeInt8PipelineDeferred(_quantizeQ8_1Pipeline);
                    _quantizeQ8_1Pipeline = null;
                    DisposeInt8PipelineDeferred(_matVecBatchedQ6KInt8Pipeline);
                    _matVecBatchedQ6KInt8Pipeline = null;
                    // The int8 path is now permanently disabled — release its scratch (same UAF guard
                    // as the grow path: defer the free if a recorded dispatch could still reference it).
                    if (_q81BatchBuf is not null)
                    {
                        if (_recording) _pendingScratchFrees.Add(_q81BatchBuf);
                        else Free(_q81BatchBuf);
                        _q81BatchBuf = null;
                        _q81BatchBufBytes = 0;
                    }
                    // Fall through to the FP fallback below.
                }
            }

            _matVecBatchedQ6KPipeline ??= new ComputePipeline(this, Shaders.MatVecBatchedQ6K, 3, pushConstantSize: sizeof(MatVecBatchedParams));
            var bufsQ6 = (ReadOnlySpan<GpuBuffer>)[GetBuffer(matrix), GetBuffer(inputAll), GetBuffer(outputAll)];
            DispatchOrRecord(_matVecBatchedQ6KPipeline, bufsQ6, ((uint)rows + 7) / 8, &pq6);
            VulkanMatMulStats.RecordPath1(nTok, rows, cols, weightDType);
            return;
        }

        if (weightDType != DType.Q4_K)
        {
            // Fallback: K independent single-row matvecs over the [nTok][·] slices. Correct for
            // all dtypes but with NO weight amortization (later PRs add batched shaders). Tensor
            // has no offset sub-view, so each slice is staged through a per-token temp F32 tensor.
            // The shared tmpIn/tmpOut are reused across k. On the immediate (fence-serialized)
            // dispatch path each DispatchWith submits+waits, so the reuse is already hazard-free.
            // In a RECORDING session (e.g. the #356 PR5b GDN batched-prefill trunk's F32 ssm_alpha /
            // ssm_beta matvecs) the copy→matvec→copy chain and the cross-k reuse race unless we
            // insert explicit compute→compute barriers: tmpIn write before the matvec read, tmpOut
            // write before the output-copy read, and the output copy before the next k overwrites
            // tmpIn. Guard them behind `_recording` so the immediate path is byte-unchanged.
            const int f32Bytes = 4;
            // Counted BEFORE the loop and charged nTok times: this branch really does re-read the
            // whole weight matrix once per token. It is the cliff — see VulkanMatMulStats.
            VulkanMatMulStats.RecordFallback(nTok, rows, cols, weightDType);
            var tmpIn = Allocate(TensorShape.D1(cols));
            var tmpOut = Allocate(TensorShape.D1(rows));
            bool recording = _recording;
            try
            {
                for (int k = 0; k < nTok; k++)
                {
                    RecordComputeCopyRegion(tmpIn, 0, inputAll, (long)k * cols * f32Bytes, (long)cols * f32Bytes);
                    if (recording) RecordBarrier();
                    MatMul(tmpOut, matrix, tmpIn, weightDType);
                    if (recording) RecordBarrier();
                    RecordComputeCopyRegion(outputAll, (long)k * rows * f32Bytes, tmpOut, 0, (long)rows * f32Bytes);
                    if (recording) RecordBarrier();
                }
            }
            finally
            {
                // Immediate path: each DispatchWith already submitted+waited, so the temps are
                // dead now — free directly. Recording path: the recorded copies/matvecs reference
                // these temps and execute later at EndRecordAndSubmit; defer the free until after
                // that submit drains _pendingScratchFrees (GPU idle), or it would be a UAF.
                if (recording)
                {
                    _pendingScratchFrees.Add(tmpIn);
                    _pendingScratchFrees.Add(tmpOut);
                }
                else
                {
                    Free(tmpIn);
                    Free(tmpOut);
                }
            }
            return;
        }

        var p = new MatVecBatchedParams { rows = (uint)rows, cols = (uint)cols, nTok = (uint)nTok };

        // DP4A int8-activation path (issue #308 P1): quantize the FP32 inputs to Q8_1 once, then the
        // matvec reads packed int8 + two dotPacked4x8AccSatEXT per weight word — the per-token cost
        // collapses from 8 FP loads+FMAs/word to ~2 int loads + 2 dp4a. LOSSY but argmax-stable vs
        // the FP path (spec-decode verify accepts on argmax → lossless greedy). Capability-gated;
        // try/catch falls back to the FP shader (mirrors Sgemm) if pipeline creation fails.
        if (allowInt8 && HasShaderIntegerDotProduct)
        {
            try
            {
                _quantizeQ8_1Pipeline ??= new ComputePipeline(this, Shaders.QuantizeQ8_1, 2, pushConstantSize: sizeof(MatVecBatchedParams));
                // Pick the dot4x8u implementation the probe cleared for this device (task #6).
                _matVecBatchedQ4KInt8Pipeline ??= new ComputePipeline(this,
                    Dp4aIntrinsicUsable ? Shaders.MatVecBatchedQ4KInt8Dp4a : Shaders.MatVecBatchedQ4KInt8,
                    3, pushConstantSize: sizeof(MatVecBatchedParams));

                EnsureQ81BatchBuf(nTok, cols);
                var q81 = GetBuffer(_q81BatchBuf!);

                // The Q8_1 scratch is SHARED across all MatMulBatched calls in a recording session
                // (e.g. the BatchVerify trunk's many matmuls). A prior call's matvec READ of the
                // scratch must complete before THIS quantize OVERWRITES it (WAR hazard) — and the
                // matvec must see this quantize's writes (RAW). In recording mode bracket both with
                // compute→compute barriers; in immediate mode each DispatchWith submits+waits, so the
                // prior read is already retired and the quant pass completes before the matvec begins.
                if (_recording) RecordBarrier();

                // Quantize: nTok·(cols/32) sub-blocks, 8 per workgroup.
                uint subBlocks = (uint)nTok * ((uint)cols >> 5);
                uint qGroups = (subBlocks + 7u) / 8u;
                DispatchOrRecord(_quantizeQ8_1Pipeline, [GetBuffer(inputAll), q81], qGroups, &p);

                if (_recording) RecordBarrier();

                DispatchOrRecord(_matVecBatchedQ4KInt8Pipeline,
                    [GetBuffer(matrix), q81, GetBuffer(outputAll)], ((uint)rows + 7) / 8, &p);
                VulkanMatMulStats.RecordPath1(nTok, rows, cols, weightDType);
                return;
            }
            catch (Exception)
            {
                HasShaderIntegerDotProduct = false;
                // Defer pipeline disposal: a prior int8 matmul in this recording session may have
                // recorded a dispatch referencing the SHARED _quantizeQ8_1Pipeline (or this dtype's
                // matvec pipeline) — disposing mid-recording would UAF on submit.
                DisposeInt8PipelineDeferred(_quantizeQ8_1Pipeline);
                _quantizeQ8_1Pipeline = null;
                DisposeInt8PipelineDeferred(_matVecBatchedQ4KInt8Pipeline);
                _matVecBatchedQ4KInt8Pipeline = null;
                // The int8 path is now permanently disabled — release its scratch (a prior
                // successful call may have allocated it). Defer the free if a recorded-but-
                // unsubmitted dispatch could still reference it (same UAF guard as the grow path).
                if (_q81BatchBuf is not null)
                {
                    if (_recording) _pendingScratchFrees.Add(_q81BatchBuf);
                    else Free(_q81BatchBuf);
                    _q81BatchBuf = null;
                    _q81BatchBufBytes = 0;
                }
                // Fall through to the FP fallback below.
            }
        }

        _matVecBatchedQ4KPipeline ??= new ComputePipeline(this, Shaders.MatVecBatchedQ4K, 3, pushConstantSize: sizeof(MatVecBatchedParams));
        var bufs = (ReadOnlySpan<GpuBuffer>)[GetBuffer(matrix), GetBuffer(inputAll), GetBuffer(outputAll)];
        DispatchOrRecord(_matVecBatchedQ4KPipeline, bufs, ((uint)rows + 7) / 8, &p);
        VulkanMatMulStats.RecordPath1(nTok, rows, cols, weightDType);
    }

    /// <summary>
    /// Path 2: a shared-memory tiled quantized GEMM. <b>Not implemented — always declines.</b>
    /// </summary>
    /// <returns>
    /// <c>true</c> if Path 2 fully served the dispatch (output written, nothing left to do);
    /// <c>false</c> to fall through to Path 1.
    /// </returns>
    /// <remarks>
    /// <para><b>What would go here.</b> Every quantized matmul shader in <c>Shaders.cs</c> today is a
    /// <c>MatVec*</c> — the <c>Sgemm*</c> shaders are dense float, for the diffusion path. Path 1
    /// therefore amortizes weights over at most <c>MaxBatchVerifyK</c> = 16 tokens, bounded by
    /// per-lane register pressure (<c>acc[MAX_NTOK]</c> is one VGPR per token). The way past that
    /// bound is not a wider register tile but another level of the hierarchy: a weight tile resident
    /// in shared memory while many activation columns stream past it. That is exactly the move the
    /// CPU side made — Path 1 there was register-blocked over 16 YMM registers, and Path 2 won by
    /// repacking so a tile stayed resident, not by widening the tile.</para>
    ///
    /// <para><b>What would have to change with it.</b> A tiled GEMM only pays if the caller stops
    /// chunking at 16. <c>GpuForwardPass.Prefill</c> clamps its chunk to <c>MaxBatchVerifyK</c>
    /// because that constant is shared with the speculative-decode verify path, and the batched
    /// scratch buffers size from it. Those two uses need separating before Path 2 can be given a
    /// prompt-sized chunk; until then a Path 2 kernel would be measured at the same 16 tokens Path 1
    /// already handles well, and would look like no win.</para>
    ///
    /// <para><b>Deciding whether to write it at all.</b> Run a prefill with
    /// <c>STINGRAY_VULKAN_MM_STATS=1</c> and read <c>VulkanMatMulStats.WeightBytesPerToken</c>.
    /// Path 1 should report roughly <c>model_bytes / 16</c>; a GEMM's floor is
    /// <c>model_bytes / prompt_tokens</c>. The gap between those two is the entire prize, it is
    /// bandwidth-independent, and it is measurable before a line of GLSL is written.</para>
    /// </remarks>
    private unsafe bool TryMatMulBatchedPath2(Tensor outputAll, Tensor matrix, Tensor inputAll, int nTok,
        DType weightDType, int rows, int cols, bool allowInt8)
    {
        // Q4_K and Q6_K. Everything else declines and falls through to Path 1, which is safe
        // because both caps are 16 (VulkanMatMulPathConfig.Path2MaxTokensPerDispatch).
        if (weightDType is not (DType.Q4_K or DType.Q6_K)) return false;
        if (nTok > TiledQ4KBn || cols % 256 != 0) return false;

        // allowInt8 is about ACTIVATION precision, not weights. Path 2 is an FP kernel, so it is
        // valid either way — but when int8 is permitted the caller is spec-decode verify at k<=16,
        // where Path 1's dp4a kernel is the faster shape. Declining keeps this measurement about
        // prefill, which is the only place a tiled GEMM can pay.
        if (allowInt8 && !VulkanPath2Config.IsEnabled) return false;

        bool isQ6 = weightDType == DType.Q6_K;
        try
        {
            if (isQ6)
                _matMulTiledQ6KPipeline ??= new ComputePipeline(this, Shaders.MatMulTiledQ6K, 3,
                    pushConstantSize: sizeof(MatVecBatchedParams));
            else
                _matMulTiledQ4KPipeline ??= new ComputePipeline(this, Shaders.MatMulTiledQ4K, 3,
                    pushConstantSize: sizeof(MatVecBatchedParams));
        }
        catch (Exception)
        {
            // Decline permanently for THIS dtype only — a driver that rejects one tiled shader can
            // still serve the other, and collapsing both would silently halve the measured win.
            if (isQ6) { _matMulTiledQ6KPipeline?.Dispose(); _matMulTiledQ6KPipeline = null; }
            else      { _matMulTiledQ4KPipeline?.Dispose(); _matMulTiledQ4KPipeline = null; }
            return false;
        }

        var p = new MatVecBatchedParams { rows = (uint)rows, cols = (uint)cols, nTok = (uint)nTok };
        var bufs = (ReadOnlySpan<GpuBuffer>)[GetBuffer(matrix), GetBuffer(inputAll), GetBuffer(outputAll)];
        DispatchOrRecord(isQ6 ? _matMulTiledQ6KPipeline! : _matMulTiledQ4KPipeline!, bufs,
            ((uint)rows + TiledQ4KBm - 1) / TiledQ4KBm, &p);
        return true;
    }

    /// <summary>BM in <c>Shaders.MatMulTiledQ4K</c> — output rows per workgroup.</summary>
    private const uint TiledQ4KBm = 64;

    /// <summary>BN in <c>Shaders.MatMulTiledQ4K</c> — the tile's token width.</summary>
    private const int TiledQ4KBn = 16;

    // ================================================================
    //  KV Cache + Attention (GPU-resident)
    // ================================================================

    public void EmbedLookup(Tensor embTable, Tensor output, uint tokenId, uint embDim)
    {
        _embedLookupPipeline ??= new ComputePipeline(this, Shaders.EmbedLookup, 2, pushConstantSize: sizeof(EmbedParams));
        var p = new EmbedParams { tokenId = tokenId, embDim = embDim };
        DispatchOrRecord(_embedLookupPipeline, [GetBuffer(embTable), GetBuffer(output)], (embDim + 255) / 256, &p);
    }

    public void EmbedLookupQ4K(Tensor embTable, Tensor output, uint tokenId, uint embDim)
    {
        _embedLookupQ4KPipeline ??= new ComputePipeline(this, Shaders.EmbedLookupQ4K, 2, pushConstantSize: sizeof(EmbedParams));
        var p = new EmbedParams { tokenId = tokenId, embDim = embDim };
        DispatchOrRecord(_embedLookupQ4KPipeline, [GetBuffer(embTable), GetBuffer(output)], 1, &p);
    }

    /// <summary>
    /// Dequantize one row from a Q6_K-packed embedding table directly into
    /// <paramref name="output"/> (issue #124, Gemma 4 12B tied token_embd). Keeps the large
    /// Q6_K table packed (~787 MiB for [3840, 262144]) off the F32 dequant path that would
    /// burn ~4 GB of VRAM. <paramref name="embDim"/> must be a multiple of 256 (Q6_K block size).
    /// </summary>
    public void EmbedLookupQ6K(Tensor embTable, Tensor output, uint tokenId, uint embDim)
    {
        _embedLookupQ6KPipeline ??= new ComputePipeline(this, Shaders.EmbedLookupQ6K, 2, pushConstantSize: sizeof(EmbedParams));
        var p = new EmbedParams { tokenId = tokenId, embDim = embDim };
        DispatchOrRecord(_embedLookupQ6KPipeline, [GetBuffer(embTable), GetBuffer(output)], 1, &p);
    }

    /// <summary>
    /// Dequantize one row from a Q3_K-packed embedding table directly into
    /// <paramref name="output"/>. Keeps a large Q3_K table (e.g. qwen35 hybrid-GDN's
    /// [5120, 248320] token_embd.weight, 521 MiB raw) off the generic F32 dequant path, which
    /// would balloon it to ~4.7 GiB and exceed a single VkBuffer's storage-buffer range on most
    /// devices. <paramref name="embDim"/> must be a multiple of 256 (Q3_K block size).
    /// </summary>
    public void EmbedLookupQ3K(Tensor embTable, Tensor output, uint tokenId, uint embDim)
    {
        _embedLookupQ3KPipeline ??= new ComputePipeline(this, Shaders.EmbedLookupQ3K, 2, pushConstantSize: sizeof(EmbedParams));
        var p = new EmbedParams { tokenId = tokenId, embDim = embDim };
        DispatchOrRecord(_embedLookupQ3KPipeline, [GetBuffer(embTable), GetBuffer(output)], 1, &p);
    }

    public void KvAppend(Tensor kInput, Tensor vInput, Tensor kCache, Tensor vCache,
        uint kvDim, uint position, uint maxSeqLen)
    {
        _kvAppendPipeline ??= new ComputePipeline(this, Shaders.KvAppend, 4, pushConstantSize: sizeof(KvAppendParams));
        var p = new KvAppendParams { kvDim = kvDim, position = position, maxSeqLen = maxSeqLen };
        DispatchOrRecord(_kvAppendPipeline,
            [GetBuffer(kInput), GetBuffer(vInput), GetBuffer(kCache), GetBuffer(vCache)],
            (kvDim + 255) / 256, &p);
    }

    /// <summary>
    /// Scaled dot-product attention with GQA support. <paramref name="scoresScratch"/> is a
    /// VRAM buffer the kernel spills per-position softmax scores into when <c>seqLen &gt; 4096</c>;
    /// the fast path uses shared memory instead. Vulkan descriptors require a bound buffer
    /// regardless, so callers pass a 1-float placeholder when the whole context is guaranteed
    /// to fit in shared memory.
    /// </summary>
    public void Attention(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor scoresScratch,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u)
    {
        _attentionPipeline ??= new ComputePipeline(this, Shaders.Attention, 5, pushConstantSize: sizeof(AttentionParams));
        var p = new AttentionParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, maxSeqLen = maxSeqLen, window = window
        };
        DispatchOrRecord(_attentionPipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(output),
             GetBuffer(scoresScratch)],
            numHeads, &p);
    }

    /// <summary>
    /// <see cref="Attention"/> with gpt-oss attention sinks (<paramref name="sinks"/>: one logit per
    /// query head). See <see cref="Shaders.AttentionSinks"/>.
    /// </summary>
    public void AttentionSinks(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor scoresScratch, Tensor sinks,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen, uint window = 0u)
    {
        _attentionSinksPipeline ??= new ComputePipeline(this, Shaders.AttentionSinks, 6, pushConstantSize: sizeof(AttentionParams));
        var p = new AttentionParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, maxSeqLen = maxSeqLen, window = window
        };
        DispatchOrRecord(_attentionSinksPipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(output),
             GetBuffer(scoresScratch), GetBuffer(sinks)],
            numHeads, &p);
    }

    /// <summary>
    /// output[r] = W[rowOffset + r] · input for r in [0, output.ElementCount), W raw MXFP4 bytes
    /// ([totalRows][cols], 17 bytes per 32 values). <paramref name="rowOffset"/> selects one expert
    /// inside a stacked expert tensor.
    /// </summary>
    public void MatVecMxfp4(Tensor output, Tensor weights, Tensor input, int cols, int rowOffset)
        => MatVecRowOffset(output, weights, input, cols, rowOffset, DType.MXFP4);

    /// <summary>
    /// output[r] = W[rowOffset + r] · input over raw Q2_K / IQ4_NL / MXFP4 weights; rowOffset picks
    /// one expert inside a stacked [experts*rows][cols] tensor (0 for a plain matrix).
    /// </summary>
    public void MatVecRowOffset(Tensor output, Tensor weights, Tensor input, int cols, int rowOffset, DType dtype)
    {
        ComputePipeline pipe = dtype switch
        {
            DType.Q2_K => _matVecQ2KPipeline ??= new ComputePipeline(this, Shaders.MatVecQ2K, 3, pushConstantSize: sizeof(MatVecOffsetParams)),
            DType.IQ4_NL => _matVecIQ4NLPipeline ??= new ComputePipeline(this, Shaders.MatVecIQ4NL, 3, pushConstantSize: sizeof(MatVecOffsetParams)),
            DType.MXFP4 => _matVecMxfp4Pipeline ??= new ComputePipeline(this, Environment.GetEnvironmentVariable("STINGRAY_VK_MXFP4_V2") == "0" ? Shaders.MatVecMxfp4 : Shaders.MatVecMxfp4V2, 3, pushConstantSize: sizeof(MatVecOffsetParams)),
            _ => throw new NotSupportedException($"No row-offset matvec for {dtype}."),
        };
        uint rows = (uint)output.ElementCount;
        var p = new MatVecOffsetParams { rows = rows, cols = (uint)cols, rowOffset = (uint)rowOffset };
        DispatchOrRecord(pipe, [GetBuffer(weights), GetBuffer(input), GetBuffer(output)], (rows + 7) / 8, &p);
    }

    /// <summary>gpt-oss OAI SwiGLU in place into <paramref name="gate"/> (first n elements).</summary>
    public void SwigluOai(Tensor gate, Tensor up, int n, float alpha = 1.702f, float limit = 7.0f)
    {
        _swigluOaiPipeline ??= new ComputePipeline(this, Shaders.SwigluOai, 2, pushConstantSize: sizeof(SwigluOaiParams));
        var p = new SwigluOaiParams { n = (uint)n, alpha = alpha, limit = limit };
        DispatchOrRecord(_swigluOaiPipeline, [GetBuffer(gate), GetBuffer(up)], ((uint)n + 255) / 256, &p);
    }

    /// <summary>
    /// Batched fp32 KV append (issue #308): appends <paramref name="numTokens"/> rows of K/V from the
    /// packed <c>[numTokens][kvDim]</c> inputs <paramref name="kK"/>/<paramref name="vK"/> into the
    /// cache in ONE dispatch, row r at cache slot <paramref name="basePos"/> + r. Bit-identical to
    /// <paramref name="numTokens"/> separate <see cref="KvAppend"/> calls. 2D grid
    /// <c>(ceil(kvDim/256), numTokens)</c>. Used by the spec-decode batched verify; fp32 KV only.
    /// </summary>
    public void KvAppendBatched(Tensor kK, Tensor vK, Tensor kCache, Tensor vCache,
        uint kvDim, uint basePos, int numTokens, uint maxSeqLen)
    {
        _kvAppendBatchedPipeline ??= new ComputePipeline(this, Shaders.KvAppendBatched, 4, pushConstantSize: sizeof(KvAppendParams));
        var p = new KvAppendParams { kvDim = kvDim, position = basePos, maxSeqLen = maxSeqLen };
        DispatchOrRecord(_kvAppendBatchedPipeline,
            [GetBuffer(kK), GetBuffer(vK), GetBuffer(kCache), GetBuffer(vCache)],
            (kvDim + 255) / 256, &p, groupY: (uint)numTokens);
    }

    /// <summary>
    /// Batched fp32 attention (issue #308): runs <paramref name="numQueries"/> queries from the packed
    /// <c>[numQueries][numHeads*headDim]</c> buffer <paramref name="qK"/> in ONE dispatch over a 2D grid
    /// of <c>numHeads × numQueries</c> workgroups, writing the packed <c>[numQueries][numHeads*headDim]</c>
    /// output <paramref name="attnOutK"/>. Query qi (absolute position <paramref name="basePos"/> + qi)
    /// attends causally over <c>[0, basePos+qi]</c> — bit-identical to <paramref name="numQueries"/>
    /// separate single-query <see cref="Attention"/> calls at seqLens basePos+1 … basePos+numQueries.
    /// fp32 KV only; the caller must guarantee <c>basePos + numQueries ≤ 4096</c> (the shared-memory
    /// score fast path has no scratch-spill fallback). No SWA window (spec verify is full-causal).
    /// </summary>
    public void AttentionBatched(Tensor qK, Tensor kCache, Tensor vCache, Tensor attnOutK,
        uint numHeads, uint numKvHeads, uint headDim, uint basePos, int numQueries, uint maxSeqLen)
    {
        _attentionBatchedPipeline ??= new ComputePipeline(this, Shaders.AttentionBatched, 4, pushConstantSize: sizeof(AttentionBatchedParams));
        var p = new AttentionBatchedParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim,
            basePos = basePos, maxSeqLen = maxSeqLen, numQueries = (uint)numQueries
        };
        DispatchOrRecord(_attentionBatchedPipeline,
            [GetBuffer(qK), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(attnOutK)],
            numHeads, &p, groupY: (uint)numQueries);
    }

    /// <summary>
    /// Largest head dimension and query count the flash attention kernel is compiled for
    /// (<c>MAX_HD</c> / <c>MAX_Q</c> in <see cref="Shaders.AttentionBatchedFlash"/>). Callers must
    /// check <see cref="SupportsFlashAttention"/> before dispatching.
    /// </summary>
    public const uint FlashAttentionMaxHeadDim = 128;
    public const int FlashAttentionMaxQueries = 16;

    /// <summary>
    /// Whether <see cref="AttentionBatchedFlash"/> can serve this shape. The kernel's shared
    /// buffers are sized at compile time, so head dim and query count are hard limits rather than
    /// a slow path.
    /// </summary>
    public static bool SupportsFlashAttention(uint headDim, int numQueries) =>
        headDim <= FlashAttentionMaxHeadDim && numQueries <= FlashAttentionMaxQueries && numQueries >= 1;

    private ComputePipeline? _flashPrefillGqa128Pipeline, _flashPrefillGqa64Pipeline, _flashPrefillGqa256Pipeline;

    /// <inheritdoc />
    public bool SupportsJointGqa(int heads, int kvHeads, int headDim) =>
        !UseLegacyAttention128 && headDim == 128 && kvHeads > 0 && heads % kvHeads == 0 && MinSubgroupSize >= 16;

    /// <inheritdoc />
    public void JointGqa(Tensor output, Tensor q, Tensor k, Tensor v, int rows, int heads, int kvHeads, int headDim)
    {
        if (!SupportsJointGqa(heads, kvHeads, headDim)) throw new NotSupportedException($"No attention in which {heads} heads of {headDim} values share {kvHeads}.");
        TryFlashAttention(output, q, k, v, rows, rows, heads, headDim, share: heads / kvHeads);
    }

    private struct FlashPrefillGqaParams { public uint qSeq; public uint kvSeq; public uint numHeads; public float scale; public uint numKvHeads; public uint basePos; }

    /// <summary>Env switch <c>STINGRAY_VULKAN_FLASH_PREFILL</c>=0 disables <see cref="AttentionFlashPrefillGqa"/>.</summary>
    public static readonly bool FlashPrefillGqaDisabled = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_FLASH_PREFILL") == "0";

    /// <summary>True when <see cref="AttentionFlashPrefillGqa"/> serves this shape: head_dim 64, 128 or 256, whole GQA groups, a subgroup of at least 16 lanes.</summary>
    public bool SupportsFlashPrefillGqa(uint numHeads, uint numKvHeads, uint headDim) =>
        !FlashPrefillGqaDisabled && headDim is 64 or 128 or 256 && numKvHeads > 0 && numHeads % numKvHeads == 0 && MinSubgroupSize >= 16;

    /// <summary>
    /// Causal prefill attention for a whole chunk of <paramref name="numQueries"/> queries at absolute positions
    /// <c>basePos..basePos+numQueries-1</c> against the fp32 K/V caches, one dispatch ((numQueries + 63) / 64 workgroups per head) with a
    /// register-tiled 64x64 score tile (<see cref="Shaders.FlashPrefillGqa128"/>). Check <see cref="SupportsFlashPrefillGqa"/> first.
    /// </summary>
    public void AttentionFlashPrefillGqa(Tensor qK, Tensor kCache, Tensor vCache, Tensor attnOutK,
        uint numHeads, uint numKvHeads, uint headDim, uint basePos, int numQueries)
    {
        if (!SupportsFlashPrefillGqa(numHeads, numKvHeads, headDim))
            throw new NotSupportedException($"AttentionFlashPrefillGqa serves head_dim 64, 128 or 256; got heads={numHeads}, kvHeads={numKvHeads}, headDim={headDim}.");
        var pipe = headDim == 64
            ? _flashPrefillGqa64Pipeline ??= new ComputePipeline(this, Shaders.FlashPrefillGqa64, 4, pushConstantSize: sizeof(FlashPrefillGqaParams))
            : headDim == 256
                ? _flashPrefillGqa256Pipeline ??= new ComputePipeline(this, Shaders.FlashPrefillGqa256, 4, pushConstantSize: sizeof(FlashPrefillGqaParams))
                : _flashPrefillGqa128Pipeline ??= new ComputePipeline(this, Shaders.FlashPrefillGqa128, 4, pushConstantSize: sizeof(FlashPrefillGqaParams));
        var p = new FlashPrefillGqaParams
        {
            qSeq = (uint)numQueries, kvSeq = basePos + (uint)numQueries, numHeads = numHeads,
            scale = 1f / MathF.Sqrt(headDim), numKvHeads = numKvHeads, basePos = basePos
        };
        DispatchOrRecord(pipe, [GetBuffer(qK), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(attnOutK)],
            (uint)((numQueries + 63) / 64), &p, 1u, numHeads);
    }

    /// <summary>
    /// Flash-attention variant of <see cref="AttentionBatched"/>: mathematically the same result
    /// (query qi attends causally over <c>[0, basePos+qi]</c>) but one workgroup per HEAD instead of
    /// per (head, query), so each K/V element is read once and reused across all queries rather than
    /// re-streamed per query. Uses online softmax, so it needs no <c>scores[4096]</c> shared array
    /// and therefore has neither the 16 KB occupancy tax nor the <c>basePos + numQueries ≤ 4096</c>
    /// ceiling that <see cref="AttentionBatched"/> carries.
    ///
    /// <para>NOT bit-identical to <see cref="AttentionBatched"/>: online softmax accumulates in a
    /// different order and rescales as it goes, so results agree to floating-point tolerance, not
    /// exactly. No SWA window. Pass <paramref name="kvBf16"/> to read a 16-bit-narrowed cache.</para>
    /// </summary>
    public void AttentionBatchedFlash(Tensor qK, Tensor kCache, Tensor vCache, Tensor attnOutK,
        uint numHeads, uint numKvHeads, uint headDim, uint basePos, int numQueries, uint maxSeqLen,
        bool kvBf16 = false)
    {
        if (!SupportsFlashAttention(headDim, numQueries))
            throw new ArgumentOutOfRangeException(nameof(headDim),
                $"flash attention supports headDim <= {FlashAttentionMaxHeadDim} and numQueries in " +
                $"[1, {FlashAttentionMaxQueries}]; got headDim={headDim}, numQueries={numQueries}. " +
                "Check SupportsFlashAttention before calling.");

        // Two pipelines, one shader body — the variants differ only in the readK/readV accessor
        // (see Shaders.AttentionBatchedFlashBf16 for why the narrowed path needs its own).
        ComputePipeline pipe;
        if (kvBf16)
            pipe = _attentionBatchedFlashBf16Pipeline ??= new ComputePipeline(this, Shaders.AttentionBatchedFlashBf16, 4, pushConstantSize: sizeof(AttentionBatchedParams));
        else
            pipe = _attentionBatchedFlashPipeline ??= new ComputePipeline(this, Shaders.AttentionBatchedFlash, 4, pushConstantSize: sizeof(AttentionBatchedParams));

        var p = new AttentionBatchedParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim,
            basePos = basePos, maxSeqLen = maxSeqLen, numQueries = (uint)numQueries
        };
        DispatchOrRecord(pipe,
            [GetBuffer(qK), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(attnOutK)],
            numHeads, &p);
    }

    /// <summary>
    /// bf16 (issue #308 follow-up) variant of <see cref="KvAppendBatched"/>: appends
    /// <paramref name="numTokens"/> rows of K/V (packed <c>[numTokens][kvDim]</c>) into the cache as
    /// IEEE fp16 packed two-per-uint in ONE dispatch (row r at slot <paramref name="basePos"/> + r).
    /// Bit-identical to <paramref name="numTokens"/> separate <see cref="KvAppendBf16"/> calls. 2D grid
    /// <c>(ceil((kvDim/2)/256), numTokens)</c>. The cache buffers are bound as <c>uint[]</c>.
    /// </summary>
    public void KvAppendBatchedBf16(Tensor kK, Tensor vK, Tensor kCache, Tensor vCache,
        uint kvDim, uint basePos, int numTokens, uint maxSeqLen)
    {
        _kvAppendBatchedBf16Pipeline ??= new ComputePipeline(this, Shaders.KvAppendBatchedBf16, 4, pushConstantSize: sizeof(KvAppendParams));
        var p = new KvAppendParams { kvDim = kvDim, position = basePos, maxSeqLen = maxSeqLen };
        DispatchOrRecord(_kvAppendBatchedBf16Pipeline,
            [GetBuffer(kK), GetBuffer(vK), GetBuffer(kCache), GetBuffer(vCache)],
            ((kvDim >> 1) + 255) / 256, &p, groupY: (uint)numTokens);
    }

    /// <summary>
    /// bf16 (issue #308 follow-up) variant of <see cref="AttentionBatched"/>: runs
    /// <paramref name="numQueries"/> queries in ONE dispatch over a 2D grid of
    /// <c>numHeads × numQueries</c> workgroups, reading the K/V cache as IEEE fp16 packed
    /// two-per-uint. Query qi (abs pos <paramref name="basePos"/> + qi) attends causally over
    /// <c>[0, basePos+qi]</c> — bit-identical to <paramref name="numQueries"/> separate single-query
    /// <see cref="AttentionBf16"/> calls. Caller must guarantee <c>basePos + numQueries ≤ 4096</c>
    /// (shared-memory score fast path, no scratch fallback). No SWA window.
    /// </summary>
    public void AttentionBatchedBf16(Tensor qK, Tensor kCache, Tensor vCache, Tensor attnOutK,
        uint numHeads, uint numKvHeads, uint headDim, uint basePos, int numQueries, uint maxSeqLen)
    {
        _attentionBatchedBf16Pipeline ??= new ComputePipeline(this, Shaders.AttentionBatchedBf16, 4, pushConstantSize: sizeof(AttentionBatchedParams));
        var p = new AttentionBatchedParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim,
            basePos = basePos, maxSeqLen = maxSeqLen, numQueries = (uint)numQueries
        };
        DispatchOrRecord(_attentionBatchedBf16Pipeline,
            [GetBuffer(qK), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(attnOutK)],
            numHeads, &p, groupY: (uint)numQueries);
    }

    /// <summary>
    /// q8_0 (issue #308 follow-up) variant of <see cref="KvAppendBatched"/>: appends
    /// <paramref name="numTokens"/> rows of K/V (packed <c>[numTokens][kvDim]</c>) into the cache as
    /// ggml <c>block_q8_0</c> (34 bytes/block) in ONE dispatch (row r at slot
    /// <paramref name="basePos"/> + r). Bit-identical to <paramref name="numTokens"/> separate
    /// <see cref="KvAppendQ8_0"/> calls (every thread owns disjoint destination bytes; seam uint words
    /// use masked atomics). 2D grid <c>(ceil((kvDim/32)/256), numTokens)</c>; kv_dim must be a multiple
    /// of 32 (enforced in GpuForwardPass). The cache buffers are bound as <c>uint[]</c>.
    /// </summary>
    public void KvAppendBatchedQ8_0(Tensor kK, Tensor vK, Tensor kCache, Tensor vCache,
        uint kvDim, uint basePos, int numTokens, uint maxSeqLen)
    {
        _kvAppendBatchedQ8Pipeline ??= new ComputePipeline(this, Shaders.KvAppendBatchedQ8_0, 4, pushConstantSize: sizeof(KvAppendParams));
        var p = new KvAppendParams { kvDim = kvDim, position = basePos, maxSeqLen = maxSeqLen };
        DispatchOrRecord(_kvAppendBatchedQ8Pipeline,
            [GetBuffer(kK), GetBuffer(vK), GetBuffer(kCache), GetBuffer(vCache)],
            ((kvDim >> 5) + 255) / 256, &p, groupY: (uint)numTokens);
    }

    /// <summary>
    /// q8_0 (issue #308 follow-up) variant of <see cref="AttentionBatched"/>: runs
    /// <paramref name="numQueries"/> queries in ONE dispatch over a 2D grid of
    /// <c>numHeads × numQueries</c> workgroups, reading the K/V cache as ggml <c>block_q8_0</c>
    /// (34 bytes/block, dequant <c>fp16(d) * int8</c>). Query qi (abs pos <paramref name="basePos"/> +
    /// qi) attends causally over <c>[0, basePos+qi]</c> — bit-identical to <paramref name="numQueries"/>
    /// separate single-query <see cref="AttentionQ8_0"/> calls. Caller must guarantee
    /// <c>basePos + numQueries ≤ 4096</c> (shared-memory score fast path, no scratch fallback). No SWA.
    /// </summary>
    public void AttentionBatchedQ8_0(Tensor qK, Tensor kCache, Tensor vCache, Tensor attnOutK,
        uint numHeads, uint numKvHeads, uint headDim, uint basePos, int numQueries, uint maxSeqLen)
    {
        _attentionBatchedQ8Pipeline ??= new ComputePipeline(this, Shaders.AttentionBatchedQ8_0, 4, pushConstantSize: sizeof(AttentionBatchedParams));
        var p = new AttentionBatchedParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim,
            basePos = basePos, maxSeqLen = maxSeqLen, numQueries = (uint)numQueries
        };
        DispatchOrRecord(_attentionBatchedQ8Pipeline,
            [GetBuffer(qK), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(attnOutK)],
            numHeads, &p, groupY: (uint)numQueries);
    }

    /// <summary>True when <see cref="AttentionSplitKvGqa"/> can serve this shape: head_dim 64, 128 or 256 and a GQA group of 1 to 8 query heads per KV head (groups above 4 use two workgroups per KV head).</summary>
    public static bool SupportsSplitKvGqa(uint numHeads, uint numKvHeads, uint headDim) =>
        numKvHeads > 0 && numHeads % numKvHeads == 0 && numHeads / numKvHeads is >= 1 and <= 8 && headDim is 64 or 128 or 256 or 512;

    /// <summary>
    /// <see cref="AttentionSplitKv"/> with the GQA-group partial pass (<see cref="Shaders.AttentionSplitKvPartialGqa"/>): one workgroup per
    /// (KV head, split) serving all query heads that share the KV head, with coalesced vec4 K/V reads. Same combine pass, same partial
    /// buffers, same split count. Check <see cref="SupportsSplitKvGqa"/> first. <paramref name="kvFormat"/>: 0 = fp32 KV, 1 = fp16-packed ("bf16" dtype), 2 = block_q8_0 (head_dim and kv_dim multiples of 32).
    /// </summary>
    public void AttentionSplitKvGqa(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor partialO, Tensor partialMeta,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u, Tensor? sinks = null, int kvFormat = 0)
    {
        if (!SupportsSplitKvGqa(numHeads, numKvHeads, headDim))
            throw new NotSupportedException($"AttentionSplitKvGqa serves head_dim 64/128/256 with 1-8 query heads per KV head; got heads={numHeads}, kvHeads={numKvHeads}, headDim={headDim}.");
        if (seqLen > SplitKvMaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen),
                $"split-KV supports up to 256 splits (chunk={SplitKvChunk} => seqLen <= {SplitKvMaxSeqLen}); got seqLen={seqLen}.");
        uint nSplits = (seqLen + SplitKvChunk - 1) / SplitKvChunk;
        var gqaPipeline = kvFormat switch
        {
            1 => _splitKvPartialGqaBf16Pipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvPartialGqaBf16, 5, pushConstantSize: sizeof(SplitKvPartialParams)),
            2 => _splitKvPartialGqaQ8Pipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvPartialGqaQ8, 5, pushConstantSize: sizeof(SplitKvPartialParams)),
            _ => _splitKvPartialGqaPipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvPartialGqa, 5, pushConstantSize: sizeof(SplitKvPartialParams)),
        };
        _splitKvCombinePipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvCombine, 3, pushConstantSize: sizeof(SplitKvCombineParams));
        if (sinks is not null) _splitKvCombineSinksPipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvCombineSinks, 4, pushConstantSize: sizeof(SplitKvCombineParams));

        var pp = new SplitKvPartialParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, nSplits = nSplits, window = window
        };
        DispatchOrRecord(gqaPipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(partialO), GetBuffer(partialMeta)],
            numKvHeads * ((numHeads / numKvHeads + 3u) / 4u), &pp, groupY: nSplits);   // groups above 4 heads: ceil(G/4) workgroups per KV head

        if (_recording) RecordBarrier();

        var cp = new SplitKvCombineParams { numHeads = numHeads, headDim = headDim, nSplits = nSplits };
        if (sinks is not null)
            DispatchOrRecord(_splitKvCombineSinksPipeline!, [GetBuffer(partialO), GetBuffer(partialMeta), GetBuffer(output), GetBuffer(sinks)], numHeads, &cp);
        else
        DispatchOrRecord(_splitKvCombinePipeline,
            [GetBuffer(partialO), GetBuffer(partialMeta), GetBuffer(output)],
            numHeads, &cp);
    }

    /// <summary>
    /// Flash-decoding split-KV attention (issue #312) — the Vulkan mirror of CUDA's
    /// <c>STINGRAY_SPLIT_DECODE</c> path. Splits each head's causal KV range into fixed 512-position
    /// slices dispatched across a 2D grid of <c>numHeads × nSplits</c> workgroups (parallelizing
    /// the long-context KV read instead of serially scanning it in one workgroup like
    /// <see cref="Attention"/>), then LSE-merges the per-slice partials in a second combine pass.
    /// fp32 K/V only. Opt-in (DEFAULT-OFF) via the caller's <c>STINGRAY_VULKAN_SPLIT_DECODE</c> gate;
    /// when the gate is off this method is never reached, so the spill path is byte-identical.
    ///
    /// <paramref name="partialO"/> is <c>[numHeads * maxSplits * headDim]</c> (un-normalized
    /// weighted-V numerators) and <paramref name="partialMeta"/> is <c>[numHeads * maxSplits * 2]</c>
    /// ((m_i, l_i) per (head, split)); the caller allocates both sized to maxSplits =
    /// ceil(maxSeqLen/CHUNK). nSplits = ceil(seqLen/CHUNK) ≤ maxSplits selects the live grid. CHUNK=256 is duplicated in the AttentionSplitKvPartial* shaders and in GpuForwardPass's buffer sizing — all must move together.
    /// </summary>
    public void AttentionSplitKv(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor partialO, Tensor partialMeta,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u)
    {
        // The combine shader bounds its per-head rescale array at 256 splits (MAX_SPLITS) ⇔
        // seqLen <= 256*512 = 131072. Check seqLen directly so the +511 can't overflow.
        if (seqLen > SplitKvMaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen),
                $"split-KV supports up to 256 splits (chunk={SplitKvChunk} ⇒ seqLen <= {SplitKvMaxSeqLen}); got seqLen={seqLen}.");
        uint nSplits = (seqLen + SplitKvChunk - 1) / SplitKvChunk;
        _splitKvPartialPipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvPartial, 5, pushConstantSize: sizeof(SplitKvPartialParams));
        _splitKvCombinePipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvCombine, 3, pushConstantSize: sizeof(SplitKvCombineParams));

        // Partial pass: numHeads × nSplits workgroups (2D dispatch; workgroup (x=head, y=split)).
        var pp = new SplitKvPartialParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, nSplits = nSplits, window = window
        };
        DispatchOrRecord(_splitKvPartialPipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(partialO),
             GetBuffer(partialMeta)],
            numHeads, &pp, groupY: nSplits);

        // Combine reads the partials the partial pass just wrote, so the two dispatches must be
        // ordered. When recording (the engine path) insert a compute→compute barrier; in the
        // immediate path (DispatchWith) each dispatch is its own submit + fence-wait, so the
        // partial pass has fully completed before the combine is submitted — no barrier needed,
        // and RecordBarrier on a non-recording command buffer would be invalid.
        if (_recording) RecordBarrier();

        var cp = new SplitKvCombineParams { numHeads = numHeads, headDim = headDim, nSplits = nSplits };
        DispatchOrRecord(_splitKvCombinePipeline,
            [GetBuffer(partialO), GetBuffer(partialMeta), GetBuffer(output)],
            numHeads, &cp);
    }

    /// <summary>
    /// bf16 (issue #332) variant of <see cref="AttentionSplitKv"/>: identical 2-pass split-KV
    /// flow, but the partial pass reads the K/V cache as IEEE fp16 packed two-per-uint (via
    /// <c>AttentionSplitKvPartialBf16</c>). The combine pass is the SAME dtype-agnostic
    /// <c>AttentionSplitKvCombine</c> as fp32 (it reads only the fp32 partial buffers). Same
    /// nSplits guard, dispatch, and barrier as <see cref="AttentionSplitKv"/>.
    /// </summary>
    public void AttentionSplitKvBf16(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor partialO, Tensor partialMeta,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u)
    {
        // Mirrors AttentionSplitKv's guard (combine bounds the per-head rescale at 256 splits).
        if (seqLen > SplitKvMaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen),
                $"split-KV supports up to 256 splits (chunk={SplitKvChunk} ⇒ seqLen <= {SplitKvMaxSeqLen}); got seqLen={seqLen}.");
        uint nSplits = (seqLen + SplitKvChunk - 1) / SplitKvChunk;
        _splitKvPartialBf16Pipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvPartialBf16, 5, pushConstantSize: sizeof(SplitKvPartialParams));
        _splitKvCombinePipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvCombine, 3, pushConstantSize: sizeof(SplitKvCombineParams));

        var pp = new SplitKvPartialParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, nSplits = nSplits, window = window
        };
        DispatchOrRecord(_splitKvPartialBf16Pipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(partialO),
             GetBuffer(partialMeta)],
            numHeads, &pp, groupY: nSplits);

        if (_recording) RecordBarrier();

        var cp = new SplitKvCombineParams { numHeads = numHeads, headDim = headDim, nSplits = nSplits };
        DispatchOrRecord(_splitKvCombinePipeline,
            [GetBuffer(partialO), GetBuffer(partialMeta), GetBuffer(output)],
            numHeads, &cp);
    }

    /// <summary>
    /// q8_0 (issue #332) variant of <see cref="AttentionSplitKv"/>: identical 2-pass split-KV
    /// flow, but the partial pass reads the K/V cache as ggml <c>block_q8_0</c> (34 bytes/block,
    /// dequant <c>fp16(d) * int8</c> per element) via <c>AttentionSplitKvPartialQ8</c>. The
    /// combine pass is the SAME dtype-agnostic <c>AttentionSplitKvCombine</c> as fp32 (it reads
    /// only the fp32 partial buffers). Same nSplits guard, dispatch, and barrier as
    /// <see cref="AttentionSplitKv"/>.
    /// </summary>
    public void AttentionSplitKvQ8(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor partialO, Tensor partialMeta,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u)
    {
        if (seqLen > SplitKvMaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen),
                $"split-KV supports up to 256 splits (chunk={SplitKvChunk} ⇒ seqLen <= {SplitKvMaxSeqLen}); got seqLen={seqLen}.");
        uint nSplits = (seqLen + SplitKvChunk - 1) / SplitKvChunk;
        _splitKvPartialQ8Pipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvPartialQ8, 5, pushConstantSize: sizeof(SplitKvPartialParams));
        _splitKvCombinePipeline ??= new ComputePipeline(this, Shaders.AttentionSplitKvCombine, 3, pushConstantSize: sizeof(SplitKvCombineParams));

        var pp = new SplitKvPartialParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, nSplits = nSplits, window = window
        };
        DispatchOrRecord(_splitKvPartialQ8Pipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(partialO),
             GetBuffer(partialMeta)],
            numHeads, &pp, groupY: nSplits);

        if (_recording) RecordBarrier();

        var cp = new SplitKvCombineParams { numHeads = numHeads, headDim = headDim, nSplits = nSplits };
        DispatchOrRecord(_splitKvCombinePipeline,
            [GetBuffer(partialO), GetBuffer(partialMeta), GetBuffer(output)],
            numHeads, &cp);
    }

    /// <summary>
    /// bf16 (issue #311) variant of <see cref="KvAppend"/>: writes the K/V vectors into the
    /// cache as IEEE fp16 packed two-per-uint (core-GLSL <c>packHalf2x16</c>, no extension).
    /// The cache buffers (<paramref name="kCache"/>/<paramref name="vCache"/>) are bound as
    /// <c>uint[]</c> in the shader regardless of the tensor's declared dtype. Indexes the
    /// cache identically to the fp32 path (<c>position * kv_dim + i</c>, just word-granular).
    /// kv_dim is even, so one thread covers 2 elements.
    /// </summary>
    public void KvAppendBf16(Tensor kInput, Tensor vInput, Tensor kCache, Tensor vCache,
        uint kvDim, uint position, uint maxSeqLen)
    {
        _kvAppendBf16Pipeline ??= new ComputePipeline(this, Shaders.KvAppendBf16, 4, pushConstantSize: sizeof(KvAppendParams));
        var p = new KvAppendParams { kvDim = kvDim, position = position, maxSeqLen = maxSeqLen };
        DispatchOrRecord(_kvAppendBf16Pipeline,
            [GetBuffer(kInput), GetBuffer(vInput), GetBuffer(kCache), GetBuffer(vCache)],
            ((kvDim >> 1) + 255) / 256, &p);
    }

    /// <summary>
    /// bf16 (issue #311) variant of <see cref="Attention"/>: identical control flow to the
    /// fp32 path, but the K/V cache buffers (<paramref name="kCache"/>/<paramref name="vCache"/>)
    /// hold IEEE fp16 packed two-per-uint and are read via <c>unpackHalf2x16</c>. All
    /// arithmetic (scores / softmax / value accumulation) stays fp32 — only the stored K/V
    /// mantissa is narrowed. <paramref name="scoresScratch"/> stays fp32 (see
    /// <see cref="Attention"/> for the spill-buffer convention).
    /// </summary>
    public void AttentionBf16(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor scoresScratch,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u)
    {
        _attentionBf16Pipeline ??= new ComputePipeline(this, Shaders.AttentionBf16, 5, pushConstantSize: sizeof(AttentionParams));
        var p = new AttentionParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, maxSeqLen = maxSeqLen, window = window
        };
        DispatchOrRecord(_attentionBf16Pipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(output),
             GetBuffer(scoresScratch)],
            numHeads, &p);
    }

    /// <summary>
    /// q8_0 (issue #325) variant of <see cref="KvAppend"/>: block-quantizes the K/V vectors
    /// into the cache as ggml <c>block_q8_0</c> (34 bytes/block = fp16 scale + 32 int8, per 32
    /// elements; ~4× smaller than fp32). The cache buffers are bound as <c>uint[]</c> and
    /// indexed identically to the fp32 path (<c>position * kv_dim + i</c>, expressed in blocks).
    /// Dispatched ONE THREAD PER 32-ELEMENT BLOCK; kv_dim must be a multiple of 32 (enforced in
    /// GpuForwardPass). The shader owns a whole 34-byte block per thread and uses masked atomics
    /// for the (non-4-aligned) seam words shared between adjacent blocks.
    /// </summary>
    public void KvAppendQ8_0(Tensor kInput, Tensor vInput, Tensor kCache, Tensor vCache,
        uint kvDim, uint position, uint maxSeqLen)
    {
        _kvAppendQ8Pipeline ??= new ComputePipeline(this, Shaders.KvAppendQ8_0, 4, pushConstantSize: sizeof(KvAppendParams));
        var p = new KvAppendParams { kvDim = kvDim, position = position, maxSeqLen = maxSeqLen };
        DispatchOrRecord(_kvAppendQ8Pipeline,
            [GetBuffer(kInput), GetBuffer(vInput), GetBuffer(kCache), GetBuffer(vCache)],
            ((kvDim >> 5) + 255) / 256, &p);
    }

    /// <summary>
    /// q8_0 (issue #325) variant of <see cref="Attention"/>: identical control flow to the fp32
    /// path, but the K/V cache buffers hold ggml <c>block_q8_0</c> (34 bytes/block) and are read
    /// via a per-element byte-gather + dequant (<c>fp16(d) * int8</c>). All arithmetic (scores /
    /// softmax / value accumulation) stays fp32 — only the stored K/V is narrowed.
    /// <paramref name="scoresScratch"/> stays fp32 (see <see cref="Attention"/> for the spill
    /// convention).
    /// </summary>
    public void AttentionQ8_0(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
        Tensor scoresScratch,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen,
        uint window = 0u)
    {
        _attentionQ8Pipeline ??= new ComputePipeline(this, Shaders.AttentionQ8_0, 5, pushConstantSize: sizeof(AttentionParams));
        var p = new AttentionParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads,
            headDim = headDim, seqLen = seqLen, maxSeqLen = maxSeqLen, window = window
        };
        DispatchOrRecord(_attentionQ8Pipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(vCache), GetBuffer(output),
             GetBuffer(scoresScratch)],
            numHeads, &p);
    }

    /// <summary>
    /// SnapKV (issue #59) — score one (layer, query) pair against the layer's K
    /// cache and atomicAdd-pool the post-softmax weights into
    /// <paramref name="scoreAccum"/>. Mirrors <c>CudaBackend.SnapKvScore</c>.
    ///
    /// <paramref name="scoresScratch"/> is only read/written when
    /// <c>promptLen &gt; 4096</c> (the shared-memory fast-path cap). Callers always
    /// have to bind a buffer regardless — pass a 1-float placeholder for shorter
    /// prompts, mirroring the <see cref="Attention"/> convention.
    /// </summary>
    public void SnapKvScore(Tensor q, Tensor kCache, Tensor scoreAccum, Tensor scoresScratch,
                            uint numHeads, uint numKvHeads, uint headDim,
                            uint promptLen, uint qAbsPos, uint maxSeqLen)
    {
        _snapKvScorePipeline ??= new ComputePipeline(this, Shaders.SnapKvScore, 4, pushConstantSize: sizeof(SnapKvScoreParams));
        var p = new SnapKvScoreParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim,
            promptLen = promptLen, qAbsPos = qAbsPos, maxSeqLen = maxSeqLen,
        };
        DispatchOrRecord(_snapKvScorePipeline,
            [GetBuffer(q), GetBuffer(kCache), GetBuffer(scoreAccum), GetBuffer(scoresScratch)],
            numHeads, &p);
    }

    /// <summary>
    /// SnapKV (issue #59) — gather the kept positions of one KV ring (K or V)
    /// into a dense <c>[K × kvDim]</c> prefix of <paramref name="dst"/>.
    /// <paramref name="src"/> and <paramref name="dst"/> MUST be different
    /// tensors; the destination is later copied back over the original ring's
    /// <c>[0, K × kvDim)</c> region by the caller. <paramref name="keepPositions"/>
    /// must hold int32 indices in <c>[0, originalLength)</c>.
    ///
    /// Dispatched as <c>(ceil(kvDim/256), K, 1)</c> workgroups of 256 threads —
    /// matches the CUDA reference grid.
    /// </summary>
    public void KvCompact(Tensor src, Tensor dst, Tensor keepPositions,
                          uint K, uint kvDim)
    {
        _kvCompactPipeline ??= new ComputePipeline(this, Shaders.KvCompact, 3, pushConstantSize: sizeof(KvCompactParams));
        var p = new KvCompactParams { K = K, kvDim = kvDim };
        uint groupsX = (kvDim + 255) / 256;
        DispatchOrRecord(_kvCompactPipeline,
            [GetBuffer(src), GetBuffer(dst), GetBuffer(keepPositions)],
            groupsX, &p, groupY: K);
    }

    /// <summary>
    /// SnapKV (issue #59) — zero a sub-region of an f32 tensor starting at
    /// <paramref name="elementOffset"/> for <paramref name="elementCount"/>
    /// elements. Mirrors <c>CudaBackend.ClearRegion</c>. SnapKV calls this once
    /// per prefill over <c>promptLen</c> floats (≤ a few KB), so we go via a
    /// CPU-side zero buffer staged through the upload pipeline rather than
    /// adding an offset-aware compute shader. Must NOT be called while a
    /// command-buffer recording session is active.
    /// </summary>
    public unsafe void ClearRegion(Tensor dst, long elementOffset, int elementCount)
    {
        if (elementCount <= 0) return;
        ulong byteSize = (ulong)((long)elementCount * sizeof(float));
        ulong dstByteOffset = (ulong)(elementOffset * sizeof(float));

        RefuseBesideUploads();
        lock (_uploadStagingGate)
        {
            var staging = EnsureUploadStaging(byteSize);
            // Zero the staging window then issue a one-region copy.
            new Span<byte>(staging.Map(), (int)byteSize).Clear();
            staging.Unmap();
            var gpuBuf = GetBuffer(dst);
            VkCommandBufferBeginInfo beginInfo = new() { flags = VkCommandBufferUsageFlags.OneTimeSubmit };
            _vkd.vkBeginCommandBuffer(_transferCmd, &beginInfo).CheckResult();
            VkBufferCopy copyRegion = new() { srcOffset = 0, dstOffset = dstByteOffset, size = byteSize };
            _vkd.vkCmdCopyBuffer(_transferCmd, staging.Buffer, gpuBuf.Buffer, 1, &copyRegion);
            _vkd.vkEndCommandBuffer(_transferCmd).CheckResult();
            SubmitAndWait();
        }
    }

    // ================================================================
    //  TurboQuant KV Cache Operations
    // ================================================================

    public void TqRotateQuery(Tensor qInput, Tensor rotatedQ, Tensor signPatterns,
        uint numHeads, uint numKvHeads, uint headDim)
    {
        _tqRotateQueryPipeline ??= new ComputePipeline(this, Shaders.TqRotateQuery, 3, pushConstantSize: sizeof(TqRotateQueryParams));
        var p = new TqRotateQueryParams { numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim };
        DispatchOrRecord(_tqRotateQueryPipeline,
            [GetBuffer(qInput), GetBuffer(rotatedQ), GetBuffer(signPatterns)],
            numHeads, &p);
    }

    public void TqKvAppend(Tensor kInput, Tensor vInput, Tensor kCacheTq, Tensor vCacheTq,
        Tensor signPatterns, Tensor codebook, Tensor boundaries,
        uint kvDim, uint headDim, uint position, uint maxSeqLen, uint numKvHeads, uint blockBytes)
    {
        _tqKvAppendPipeline ??= new ComputePipeline(this, Shaders.TqKvAppend, 7, pushConstantSize: sizeof(TqKvAppendParams));
        var p = new TqKvAppendParams
        {
            kvDim = kvDim, headDim = headDim, position = position,
            maxSeqLen = maxSeqLen, numKvHeads = numKvHeads, blockBytes = blockBytes
        };
        DispatchOrRecord(_tqKvAppendPipeline,
            [GetBuffer(kInput), GetBuffer(vInput), GetBuffer(kCacheTq), GetBuffer(vCacheTq),
             GetBuffer(signPatterns), GetBuffer(codebook), GetBuffer(boundaries)],
            numKvHeads, &p);
    }

    /// <summary>
    /// Hybrid TQ + FP16 attention. <paramref name="scoresScratch"/> is a VRAM
    /// buffer the kernel spills per-position softmax scores into when
    /// <c>tqSeqLen + fp16SeqLen &gt; 4096</c>; the fast path uses shared memory
    /// instead. Vulkan descriptors require a bound buffer regardless of which
    /// path runs, so callers pass a 1-float placeholder when the whole context
    /// is guaranteed to fit in shared memory.
    /// </summary>
    public void TqAttention(Tensor q, Tensor rotatedQ, Tensor kCacheTq, Tensor vCacheTq,
        Tensor kCacheFp16, Tensor vCacheFp16, Tensor output, Tensor codebook,
        Tensor signPatterns, Tensor scoresScratch,
        uint numHeads, uint numKvHeads, uint headDim,
        uint tqSeqLen, uint fp16SeqLen, uint maxSeqLen, uint blockBytes)
    {
        _tqAttentionPipeline ??= new ComputePipeline(this, Shaders.TqAttention, 10, pushConstantSize: sizeof(TqAttentionParams));
        var p = new TqAttentionParams
        {
            numHeads = numHeads, numKvHeads = numKvHeads, headDim = headDim,
            tqSeqLen = tqSeqLen, fp16SeqLen = fp16SeqLen, maxSeqLen = maxSeqLen, blockBytes = blockBytes
        };
        DispatchOrRecord(_tqAttentionPipeline,
            [GetBuffer(q), GetBuffer(rotatedQ), GetBuffer(kCacheTq), GetBuffer(vCacheTq),
             GetBuffer(kCacheFp16), GetBuffer(vCacheFp16), GetBuffer(output), GetBuffer(codebook),
             GetBuffer(scoresScratch), GetBuffer(signPatterns)],
            numHeads, &p);
    }

    // ================================================================
    //  DiT / Diffusion — batched GEMM and full-sequence attention
    // ================================================================

    /// <summary>
    /// Tiled GEMM: C[M,N] = A[M,K] × B[N,K]^T.
    /// Dispatches the best available precision shader (fp8 > bf16 > fp16 > fp32).
    /// A, B, C must already be GPU-resident tensors.
    /// </summary>
    /// <summary>
    /// C[M,N] = A[M,K] x B[N,K]^T with B raw block-quantized (Q4_0, Q3_K, Q4_K, Q5_K, Q6_K or Q8_0; K must be a multiple of 256), A and C float32.
    /// Dequantizes inside the tile loader (no FP16/FP32 copy of the weights ever exists): the 128-row-tile kernel for M above
    /// <c>STINGRAY_VK_QGEMM_SMALLM</c> (default 32), the 16-row-tile kernel at or below it. This is the prefill-sized quantized GEMM
    /// (about 1 TFLOP/s at M >= 128 on the Vega 8 iGPU, against about 0.3 TFLOP/s for the multi-token mat-vec).
    /// </summary>
    public unsafe void SgemmQuant(Tensor C, Tensor A, Tensor B, int M, int K, int N, DType? weightDType = null)
    {
        if (K % 256 != 0) throw new ArgumentException($"K ({K}) must be a multiple of 256 for a K-quant weight.", nameof(K));
        DType wdt = weightDType ?? B.DType;   // LLM weights are generic raw tensors whose quantization type is passed alongside
        if (!IsQuantGemmDType(wdt))
            throw new NotSupportedException($"SgemmQuant does not support {wdt} weights.");
        var p = new SgemmParams { M = (uint)M, N = (uint)N, K = (uint)K, aOffset = 0 };
        if (M <= QuantGemmSmallMMax)
        {
            ComputePipeline small = QuantGemmPipeline(QuantGemmKind.SgemmSmall, wdt);
            DispatchOrRecord(small, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], ((uint)M + 15u) / 16u, &p, ((uint)N + 63u) / 64u);
            return;
        }
        ComputePipeline pipe = QuantGemmPipeline(QuantGemmKind.Sgemm, wdt);
        DispatchOrRecord(pipe, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], ((uint)M + 127u) / 128u, &p, ((uint)N + 255u) / 256u);
    }

    // Shaders.SgemmTileBody: 64x128 output tiles.
    private unsafe void DispatchTiled(ComputePipeline pipe, Tensor C, Tensor A, Tensor B, SgemmParams p)
        => DispatchOrRecord(pipe, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], (p.M + 63u) / 64u, &p, (p.N + 127u) / 128u);

    /// <summary>
    /// The number of 64-row tiles from which it is faster to unpack packed weights once into a half-precision buffer (DispatchAhead) than to leave them packed.
    /// Q4_K and Q4_0 are not listed: their kernels read the packed weights as they are (Shaders.SgemmAheadQ4K, SgemmAheadQ40), so they are never unpacked.
    /// Measured on Vega 8 with rows of 4096 and 12288 weights and 64 to 1056 rows of inputs (2026-12-24): the first tile count that was clearly faster, never 1, as a single
    /// row counts as a whole tile. At 1056 rows unpacking halves the time of Q8_0 (44 to 22 ms) and Q6_K.
    /// </summary>
    private static uint UnpackOnceFrom(DType weights, uint rowLength) => (weights, rowLength > 8192) switch
    {
        (DType.Q8_0, true) => 3,
        (_, true) or (DType.Q6_K or DType.Q8_0, _) => 2,
        _ => 4,
    };

    // Free keeps a buffer alive until the device is done with it, except in a plain recording.
    private bool CanFreeScratch => !_recording || _recordingImageBatch;

    /// <summary>
    /// Whether a product runs on the kernels that load ahead (Shaders.SgemmAhead*): half precision, a scratch buffer for the inputs, and fp16, Q4_K or Q4_0
    /// weights, or other packed weights with enough rows to unpack them first.
    /// </summary>
    private bool LoadsAhead(DType weights, SgemmParams p)
        => HasShaderFloat16Int8 && Has16BitStorage && CanFreeScratch && p.aOffset % 4 == 0 && weights switch
        {
            DType.Float16 => p.K % 32 == 0,
            DType.Q4_K or DType.Q4_0 => p.K % 256 == 0,
            _ => IsQuantGemmDType(weights) && p.K % 256 == 0 && (p.M + 63u) / 64u >= UnpackOnceFrom(weights, p.K),
        };

    // The tuned schedule was measured on Cezanne with Krea-2's 512 and 1024 image shapes.
    internal static bool UsesCezanneQ4KSchedule(uint vendorId, uint deviceId, uint m, uint k, uint n)
        => vendorId == 0x1002 && deviceId == 0x1638 && m is >= 1024 and <= 4352
            && ((k == 6144 && n is 1536 or 6144 or 32768) || (k == 16384 && n == 6144));

    // Inputs to half precision (through the gate, if there is one), weights unpacked unless the kernel reads them as they are, then the product.
    // Dispatch of the product: (ceil(N / 128), ceil(M / 64)).
    private void DispatchAhead(Tensor C, Tensor A, Tensor B, SgemmParams p, bool siluGate)
    {
        var inputs = HalvedInputs(A, p, siluGate);
        ProductAhead(C, inputs, B, p);
        Free(inputs);
    }

    /// <inheritdoc />
    public void SgemmEach(Tensor A, int M, int K, ReadOnlySpan<(Tensor C, Tensor B, int N)> products)
    {
        Tensor? inputs = null;   // the same for all products of the kernels that load ahead
        foreach (var (output, weights, n) in products)
        {
            var p = new SgemmParams { M = (uint)M, N = (uint)n, K = (uint)K };
            if (A.DType == DType.Float32 && TakesHalvedInputs(weights.DType, p)) ProductAhead(output, inputs ??= HalvedInputs(A, p, siluGate: false), weights, p);
            else Sgemm(output, A, weights, M, K, n);
        }
        if (inputs is not null) Free(inputs);
    }

    // As Sgemm chooses: a few rows have kernels of their own.
    private bool TakesHalvedInputs(DType weights, SgemmParams p) => p.M > 16 && LoadsAhead(weights, p);

    /// <inheritdoc />
    public void SgemmSigmoidGate(Tensor C, Tensor A, Tensor gate, Tensor B, int M, int K, int N)
    {
        var p = new SgemmParams { M = (uint)M, N = (uint)N, K = (uint)K };
        if (!TakesHalvedInputs(B.DType, p))
        {
            SigmoidMulInPlace(A, gate);
            Sgemm(C, A, B, M, K, N);
            return;
        }
        var inputs = Allocate(TensorShape.D2(M, K), DType.Float16);
        _halfInputsSigmoidGatePipeline ??= new ComputePipeline(this, Shaders.HalfInputsSigmoidGate, 3, pushConstantSize: sizeof(SgemmParams));
        DispatchPerElement(_halfInputsSigmoidGatePipeline, [GetBuffer(A), GetBuffer(inputs), GetBuffer(gate)], &p, M, K / 4);
        ProductAhead(C, inputs, B, p);
        Free(inputs);
    }

    /// <inheritdoc />
    public bool ComputesInFull(DType weights) => MinSubgroupSize >= 16 && (weights == DType.BFloat16 || IsQuantGemmDType(weights));

    /// <summary>Multiply F32 inputs by raw BF16 weights with F32 arithmetic throughout.</summary>
    public void SgemmBf16Full(Tensor C, Tensor A, Tensor B, int M, int K, int N)
    {
        if (A.DType != DType.Float32 || B.DType != DType.BFloat16)
            throw new ArgumentException("Expected F32 inputs and BF16 weights.");
        var p = new SgemmParams { M = (uint)M, N = (uint)N, K = (uint)K };
        DispatchTiled(_sgemmBf16WFullPipeline ??= new ComputePipeline(this, Shaders.SgemmBf16WFull, 3,
            pushConstantSize: sizeof(SgemmParams)), C, A, B, p);
    }

    /// <inheritdoc />
    public void SgemmFull(Tensor C, Tensor A, Tensor B, int M, int K, int N)
    {
        if (A.DType != DType.Float32 || !ComputesInFull(B.DType)) throw new NotSupportedException($"No product in full precision for {B.DType} weights and {A.DType} inputs.");
        var p = new SgemmParams { M = (uint)M, N = (uint)N, K = (uint)K };
        if (B.DType == DType.BFloat16) DispatchTiled(_sgemmBf16WFullPipeline ??= new ComputePipeline(this, Shaders.SgemmBf16WFull, 3, pushConstantSize: sizeof(SgemmParams)), C, A, B, p);
        else DispatchOrRecord(QuantGemmPipeline(QuantGemmKind.Sgemm, B.DType), [GetBuffer(A), GetBuffer(B), GetBuffer(C)], (p.M + 127u) / 128u, &p, (p.N + 255u) / 256u);
    }

    /// <inheritdoc />
    public void AttentionFull(Tensor output, Tensor q, Tensor k, Tensor v, int qRows, int kRows, int heads)
    {
        if (MinSubgroupSize < 16) throw new NotSupportedException("The attention's sums need subgroups of 16.");
        FlashAttention(output, q, k, v, qRows, kRows, heads, 128, flags: null);
    }

    private struct AddNormHalfParams { public uint rows; public uint dim; public float eps; public uint gateOffset; public uint shiftOffset; public uint scaleOffset; }

    /// <inheritdoc />
    public void AddNormSgemm(Tensor x, Tensor change, Tensor normed, Tensor mod, int rows, int dim, int gateOffset, int shiftOffset, int scaleOffset, float eps,
        ReadOnlySpan<(Tensor C, Tensor B, int N)> products)
    {
        bool halved = (gateOffset | shiftOffset | scaleOffset) % 4 == 0;
        foreach (var (_, weights, n) in products) halved &= TakesHalvedInputs(weights.DType, new SgemmParams { M = (uint)rows, N = (uint)n, K = (uint)dim });
        if (!halved)
        {
            ScaleGateAdd(x, change, mod, rows, dim, gateOffset);
            AdaLNModulate(normed, x, mod, rows, dim, shiftOffset, scaleOffset, isRmsNorm: true, eps);
            SgemmEach(normed, rows, dim, products);
            return;
        }
        var inputs = Allocate(TensorShape.D2(rows, dim), DType.Float16);
        _addNormHalfPipeline ??= new ComputePipeline(this, Shaders.AddNormHalf, 4, pushConstantSize: sizeof(AddNormHalfParams));
        var a = new AddNormHalfParams { rows = (uint)rows, dim = (uint)dim, eps = eps, gateOffset = (uint)gateOffset, shiftOffset = (uint)shiftOffset, scaleOffset = (uint)scaleOffset };
        DispatchOrRecord(_addNormHalfPipeline, [GetBuffer(x), GetBuffer(change), GetBuffer(mod), GetBuffer(inputs)], Math.Min((uint)rows, RowsPerGroupAxis), &a,
            ((uint)rows + RowsPerGroupAxis - 1u) / RowsPerGroupAxis);
        foreach (var (output, weights, n) in products) ProductAhead(output, inputs, weights, new SgemmParams { M = (uint)rows, N = (uint)n, K = (uint)dim });
        Free(inputs);
    }

    private unsafe Tensor HalvedInputs(Tensor A, SgemmParams p, bool siluGate)
    {
        var inputs = Allocate(TensorShape.D2((int)p.M, (int)p.K), DType.Float16);
        ComputePipeline halve = siluGate
            ? (_halfInputsSiluGatePipeline ??= new ComputePipeline(this, Shaders.HalfInputsSiluGate, 2, pushConstantSize: sizeof(SgemmParams)))
            : (_halfInputsPipeline ??= new ComputePipeline(this, Shaders.HalfInputs, 2, pushConstantSize: sizeof(SgemmParams)));
        DispatchPerElement(halve, [GetBuffer(A), GetBuffer(inputs)], &p, (int)p.M, (int)p.K / 4);
        return inputs;
    }

    private unsafe void ProductAhead(Tensor C, Tensor inputs, Tensor B, SgemmParams p)
    {
        Tensor? unpacked = null;
        if (B.DType is not (DType.Float16 or DType.Q4_K or DType.Q4_0))
        {
            unpacked = Allocate(TensorShape.D2((int)p.N, (int)p.K), DType.Float16);
            DispatchOrRecord(QuantGemmPipeline(QuantGemmKind.Unpack, B.DType), [GetBuffer(unpacked), GetBuffer(B)], (p.K + 2047u) / 2048u, &p, p.N);
        }
        ComputePipeline product = B.DType switch
        {
            DType.Q4_K when UsesCezanneQ4KSchedule(_deviceProperties.vendorID, _deviceProperties.deviceID, p.M, p.K, p.N) =>
                _sgemmAheadQ4KRadeonPipeline ??= new ComputePipeline(this, Shaders.SgemmAheadQ4KRadeon, 3, pushConstantSize: sizeof(SgemmParams)),
            DType.Q4_K => _sgemmAheadQ4KPipeline ??= new ComputePipeline(this, Shaders.SgemmAheadQ4K, 3, pushConstantSize: sizeof(SgemmParams)),
            DType.Q4_0 => _sgemmAheadQ40Pipeline ??= new ComputePipeline(this, Shaders.SgemmAheadQ40, 3, pushConstantSize: sizeof(SgemmParams)),
            _ => _sgemmAheadF16Pipeline ??= new ComputePipeline(this, Shaders.SgemmAheadF16, 3, pushConstantSize: sizeof(SgemmParams)),
        };
        DispatchOrRecord(product, [GetBuffer(inputs), GetBuffer(unpacked ?? B), GetBuffer(C)], (p.N + 127u) / 128u, &p, (p.M + 63u) / 64u);
        if (unpacked is not null) Free(unpacked);
    }

    // Block-quantized weights: the kernels that load ahead where they apply (LoadsAhead), else half precision where the device has shaderFloat16,
    // else the fp32 kernel with its 128x256 tiles.
    private unsafe void DispatchQuantGemm(QuantGemmKind full, QuantGemmKind half, Tensor C, Tensor A, Tensor B, SgemmParams p)
    {
        if (LoadsAhead(B.DType, p)) DispatchAhead(C, A, B, p, siluGate: half == QuantGemmKind.SiluGateHalf);
        else if (HasShaderFloat16Int8) DispatchTiled(QuantGemmPipeline(half, B.DType), C, A, B, p);
        else DispatchOrRecord(QuantGemmPipeline(full, B.DType), [GetBuffer(A), GetBuffer(B), GetBuffer(C)], (p.M + 127u) / 128u, &p, (p.N + 255u) / 256u);
    }

    private unsafe ComputePipeline SgemmF16Pipeline => _sgemmF16Pipeline ??= new ComputePipeline(this, Shaders.SgemmF16, 3, pushConstantSize: sizeof(SgemmParams));
    private unsafe ComputePipeline SgemmSiluGateF16Pipeline => _sgemmSiluGateF16Pipeline ??= new ComputePipeline(this, Shaders.SgemmSiluGateF16, 3, pushConstantSize: sizeof(SgemmParams));

    public unsafe void Sgemm(Tensor C, Tensor A, Tensor B, int M, int K, int N)
        => Sgemm(C, A, B, M, K, N, 0);

    public unsafe void Sgemm(Tensor C, Tensor A, Tensor B, int M, int K, int N, int inputRowOffsetElements)
    {
        var p = new SgemmParams { M = (uint)M, N = (uint)N, K = (uint)K, aOffset = (uint)inputRowOffsetElements };
        uint gx = ((uint)M + 15u) / 16u;
        uint gy = ((uint)N + 15u) / 16u;

        if (A.DType == DType.Float8E4M3 && B.DType == DType.Float8E4M3 && HasShaderFloat8)
        {
            try
            {
                _sgemmFp8Pipeline ??= new ComputePipeline(this, Shaders.SgemmFp8, 3,
                    pushConstantSize: sizeof(SgemmParams));
                DispatchOrRecord(_sgemmFp8Pipeline, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], gx, &p, gy);
                return;
            }
            catch (Exception)
            {
                HasShaderFloat8 = false;
                _sgemmFp8Pipeline?.Dispose();
                _sgemmFp8Pipeline = null;
            }
        }

        if (A.DType == DType.BFloat16 && HasShaderBfloat16)
        {
            try
            {
                _sgemmBf16Pipeline ??= new ComputePipeline(this, Shaders.SgemmBf16, 3,
                    pushConstantSize: sizeof(SgemmParams));
                DispatchOrRecord(_sgemmBf16Pipeline, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], gx, &p, gy);
                return;
            }
            catch (Exception)
            {
                HasShaderBfloat16 = false;
                _sgemmBf16Pipeline?.Dispose();
                _sgemmBf16Pipeline = null;
            }
        }

        // Weights kept in GGUF block-quantized form (uploaded via UploadRaw): dequantize-in-shader
        // GEMM (see Shaders.SgemmTileBody).
        if (A.DType == DType.Float32 && IsQuantGemmDType(B.DType) && K % 256 == 0)
        {
            if (M == 1 && inputRowOffsetElements % 4 == 0)
            {
                ComputePipeline mv = QuantGemmPipeline(QuantGemmKind.MatVec, B.DType);
                DispatchOrRecord(mv, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], ((uint)N + 7u) / 8u, &p);
                return;
            }
            // The half-precision kernel beats the small-M one from 17 rows up.
            if (M <= (HasShaderFloat16Int8 ? Math.Min(QuantGemmSmallMMax, 16) : QuantGemmSmallMMax))
            {
                // Small-M (e.g. a 5-12 token text stream): 16-row x 64-weight-row tiles instead of a 128-row tile.
                ComputePipeline small = QuantGemmPipeline(QuantGemmKind.SgemmSmall, B.DType);
                DispatchOrRecord(small, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], ((uint)M + 15u) / 16u, &p, ((uint)N + 63u) / 64u);
                return;
            }
            DispatchQuantGemm(QuantGemmKind.Sgemm, QuantGemmKind.SgemmHalf, C, A, B, p);
            return;
        }

        // fp32 activations x raw fp8 E4M3 weights (see Shaders.SgemmFp8W).
        if (A.DType == DType.Float32 && B.DType == DType.Float8E4M3)
        {
            _sgemmFp8WPipeline ??= new ComputePipeline(this, HasShaderFloat16Int8 ? Shaders.SgemmFp8W : Shaders.SgemmFp8WFull, 3,
                pushConstantSize: sizeof(SgemmParams));
            DispatchTiled(_sgemmFp8WPipeline, C, A, B, p);
            return;
        }

        // fp32 activations x raw-bf16 weights (see Shaders.SgemmBf16W).
        if (A.DType == DType.Float32 && B.DType == DType.BFloat16)
        {
            _sgemmBf16WPipeline ??= new ComputePipeline(this, HasShaderFloat16Int8 ? Shaders.SgemmBf16W : Shaders.SgemmBf16WFull, 3,
                pushConstantSize: sizeof(SgemmParams));
            DispatchTiled(_sgemmBf16WPipeline, C, A, B, p);
            return;
        }

        if (A.DType == DType.Float32 && B.DType == DType.Float16 && HasShaderFloat16Int8 && Has16BitStorage)
        {
            if (M == 1 && (K % 2 == 0) && inputRowOffsetElements == 0)
            {
                var mvp = new MatVecParams { rows = (uint)N, cols = (uint)K };
                _matVecF16Pipeline ??= new ComputePipeline(this, Shaders.MatVecF16, 3, pushConstantSize: sizeof(MatVecParams));
                DispatchOrRecord(_matVecF16Pipeline, [GetBuffer(B), GetBuffer(A), GetBuffer(C)], ((uint)N + 7u) / 8u, &mvp);
                return;
            }
            if (LoadsAhead(DType.Float16, p))
            {
                DispatchAhead(C, A, B, p, siluGate: false);
                return;
            }
            DispatchTiled(SgemmF16Pipeline, C, A, B, p);
            return;
        }

        if (M == 1 && A.DType == DType.Float32 && B.DType == DType.Float32 && inputRowOffsetElements == 0)
        {
            var mvp = new MatVecParams { rows = (uint)N, cols = (uint)K };
            _matVecF32Pipeline ??= new ComputePipeline(this, Shaders.MatVecF32, 3, pushConstantSize: sizeof(MatVecParams));
            DispatchOrRecord(_matVecF32Pipeline, [GetBuffer(B), GetBuffer(A), GetBuffer(C)], ((uint)N + 7u) / 8u, &mvp);
            return;
        }

        uint gxF32 = ((uint)M + 31u) / 32u;
        uint gyF32 = ((uint)N + 31u) / 32u;
        _sgemmF32Pipeline ??= new ComputePipeline(this, Shaders.SgemmF32, 3,
            pushConstantSize: sizeof(SgemmParams));
        DispatchOrRecord(_sgemmF32Pipeline, [GetBuffer(A), GetBuffer(B), GetBuffer(C)], gxF32, &p, gyF32);
    }

    /// <summary>GPU-side dequantize Q5_K raw bytes → fp16 output.</summary>
    public unsafe void DequantQ5KM(Tensor src, Tensor dst, int numBlocks)
    {
        try
        {
            _dequantQ5KMPipeline ??= new ComputePipeline(this, Shaders.DequantQ5KM, 2,
                pushConstantSize: sizeof(DequantParams));
            var p = new DequantParams { numBlocks = (uint)numBlocks };
            DispatchOrRecord(_dequantQ5KMPipeline, [GetBuffer(src), GetBuffer(dst)], (uint)numBlocks, &p);
        }
        catch (Exception)
        {
            _matMulTiledQ4KPipeline?.Dispose();
            _matMulTiledQ6KPipeline?.Dispose();
        _dequantQ5KMPipeline?.Dispose();
            _dequantQ5KMPipeline = null;
            throw;
        }
    }

    /// <summary>GPU-side dequantize Q4_K raw bytes → fp16 output.</summary>
    public unsafe void DequantQ4KM(Tensor src, Tensor dst, int numBlocks)
    {
        try
        {
            _dequantQ4KMPipeline ??= new ComputePipeline(this, Shaders.DequantQ4KM, 2,
                pushConstantSize: sizeof(DequantParams));
            var p = new DequantParams { numBlocks = (uint)numBlocks };
            DispatchOrRecord(_dequantQ4KMPipeline, [GetBuffer(src), GetBuffer(dst)], (uint)numBlocks, &p);
        }
        catch (Exception)
        {
            _dequantQ4KMPipeline?.Dispose();
            _dequantQ4KMPipeline = null;
            throw;
        }
    }

    /// <summary>
    /// Full-sequence self-attention computed on CPU (attention is ~1% of DiT FLOPs).
    /// Downloads Q/K/V from GPU, runs the attention, uploads the result.
    /// Layout: element (tok, head, d) at index tok*nHeads*headDim + head*headDim + d.
    /// </summary>
    public unsafe void FullSeqAttention(Tensor output, Tensor q, Tensor k, Tensor v,
                                        int nTok, int nHeads, int headDim, float scale)
    {
        int dim = nHeads * headDim;
        int count = nTok * dim;
        float[] qHost = new float[count];
        float[] kHost = new float[count];
        float[] vHost = new float[count];
        float[] oHost = new float[count];
        Download(q, qHost);
        Download(k, kHost);
        Download(v, vHost);

        float[] scoresBuf = new float[nHeads * nTok * nTok];
        float[] vhBuf     = new float[nTok * headDim];

        fixed (float* qPtr = qHost, kPtr = kHost, vPtr = vHost, oPtr = oHost,
                      sBuf = scoresBuf, vhPtr = vhBuf)
        {
            for (int h = 0; h < nHeads; h++)
            {
                int sBase = h * nTok * nTok;
                for (int i = 0; i < nTok; i++)
                {
                    float* qi = qPtr + ((long)i * nHeads + h) * headDim;
                    int sRow = sBase + i * nTok;
                    for (int j = 0; j < nTok; j++)
                    {
                        float* kj = kPtr + ((long)j * nHeads + h) * headDim;
                        float dot = 0f;
                        for (int d = 0; d < headDim; d++)
                            dot += qi[d] * kj[d];
                        sBuf[sRow + j] = dot * scale;
                    }
                    float max = float.NegativeInfinity;
                    for (int j = 0; j < nTok; j++)
                        if (sBuf[sRow + j] > max) max = sBuf[sRow + j];
                    float sum = 0f;
                    for (int j = 0; j < nTok; j++)
                    {
                        sBuf[sRow + j] = MathF.Exp(sBuf[sRow + j] - max);
                        sum += sBuf[sRow + j];
                    }
                    float invSum = 1f / sum;
                    for (int j = 0; j < nTok; j++)
                        sBuf[sRow + j] *= invSum;
                }

                // Gather V for this head
                for (int j = 0; j < nTok; j++)
                {
                    float* src = vPtr + ((long)j * nHeads + h) * headDim;
                    float* dst = vhPtr + j * headDim;
                    for (int d = 0; d < headDim; d++)
                        dst[d] = src[d];
                }
                // Weighted sum into output
                for (int i = 0; i < nTok; i++)
                {
                    int sRow = sBase + i * nTok;
                    float* outRow = oPtr + ((long)i * nHeads + h) * headDim;
                    for (int d = 0; d < headDim; d++)
                        outRow[d] = 0f;
                    for (int j = 0; j < nTok; j++)
                    {
                        float w = sBuf[sRow + j];
                        float* vj = vhPtr + j * headDim;
                        for (int d = 0; d < headDim; d++)
                            outRow[d] += w * vj[d];
                    }
                }
            }
        }

        WriteThroughStaging(MemoryMarshal.AsBytes(oHost.AsSpan(0, count)), GetBuffer(output));
    }

    // ================================================================
    //  IImageOpsBackend — GPU-native image operations for RRDBNet
    // ================================================================

    public Tensor Conv2d(Tensor input, Tensor weight, Tensor bias,
                         int inCh, int outCh, int h, int w, int ksize, int padding = -1)
    {
        if (padding < 0) padding = ksize / 2;
        var output = Allocate(TensorShape.D1(outCh * h * w));
        _conv2dPipeline ??= new ComputePipeline(this, Shaders.Conv2d, 4, pushConstantSize: sizeof(Conv2dParams));
        var p = new Conv2dParams { inCh = (uint)inCh, outCh = (uint)outCh, height = (uint)h, width = (uint)w, ksize = (uint)ksize, padding = (uint)padding };
        // 2D dispatch: X=outCh (one workgroup per channel), Y=ceil(H*W/256) (spatial tiles).
        // All 256 threads per workgroup share the same output channel → cooperative weight
        // loading into shared memory eliminates 256× redundant global weight reads.
        uint groupY = ((uint)(h * w) + 255u) / 256u;
        DispatchOrRecord(_conv2dPipeline, [GetBuffer(input), GetBuffer(weight), GetBuffer(bias), GetBuffer(output)], (uint)outCh, &p, groupY);
        return output;
    }

    public Tensor Conv2dImplicitGemm(Tensor input, Tensor weight, Tensor bias,
                                     int inCh, int outCh, int h, int w, int ksize, int padding = -1, int stride = 1)
    {
        if (padding < 0) padding = ksize / 2;
        return Conv2dImplicitGemm(input, weight, bias, inCh, outCh, h, w, ksize, padding, stride,
            (h + 2 * padding - ksize) / stride + 1, (w + 2 * padding - ksize) / stride + 1);
    }

    public bool HasGroupNorm => true;

    // The kernels take a place outside the input as zero, so the padding at the end follows from the output's size.
    public Tensor Conv2dHalve(Tensor input, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w) =>
        Conv2dImplicitGemm(input, weight, bias, inCh, outCh, h, w, ksize: 3, padding: 0, stride: 2, h / 2, w / 2);

    private Tensor Conv2dImplicitGemm(Tensor input, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w, int ksize, int padding, int stride, int outH, int outW)
    {
        var output = Allocate(TensorShape.D1(outCh * outH * outW));
        if (ksize == 3 && padding == 1 && stride == 1 && RunsConv3x3Ahead(input, weight, inCh, h * w))
        {
            Conv3x3Ahead(output, [input], weight, bias, inCh, outCh, h, w);
            return output;
        }
        ComputePipeline pipeline;
        int tile = 32;
        if (weight.DType == DType.Float16)
        {
            if (s_convTile64 && outH * outW >= 1024 && (inCh * ksize * ksize) % 4 == 0)
            {
                _conv2dImplicitGemmF16B64Pipeline ??= new ComputePipeline(this, Shaders.Conv2dImplicitGemmF16B64, 4, pushConstantSize: sizeof(Conv2dImplicitGemmParams));
                pipeline = _conv2dImplicitGemmF16B64Pipeline;
                tile = 64;
            }
            else
            {
                _conv2dImplicitGemmF16Pipeline ??= new ComputePipeline(this, Shaders.Conv2dImplicitGemmF16, 4, pushConstantSize: sizeof(Conv2dImplicitGemmParams));
                pipeline = _conv2dImplicitGemmF16Pipeline;
            }
        }
        else
        {
            _conv2dImplicitGemmPipeline ??= new ComputePipeline(this, Shaders.Conv2dImplicitGemm, 4, pushConstantSize: sizeof(Conv2dImplicitGemmParams));
            pipeline = _conv2dImplicitGemmPipeline;
        }
        var p = new Conv2dImplicitGemmParams
        {
            inCh = (uint)inCh,
            outCh = (uint)outCh,
            inHeight = (uint)h,
            inWidth = (uint)w,
            ksize = (uint)ksize,
            padding = (uint)padding,
            stride = (uint)stride,
            outHeight = (uint)outH,
            outWidth = (uint)outW
        };
        // 32x32-tiled GEMM dispatch: X=ceil(outPixels/32), Y=ceil(outCh/32)
        uint groupX = ((uint)(outH * outW) + (uint)tile - 1u) / (uint)tile;
        uint groupY = ((uint)outCh + (uint)tile - 1u) / (uint)tile;
        DispatchOrRecord(pipeline, [GetBuffer(input), GetBuffer(weight), GetBuffer(bias), GetBuffer(output)], groupX, &p, groupY);
        return output;
    }

    private struct Conv3x3Params { public uint inCh; public uint outCh; public uint height; public uint width; }

    private struct PackPixelsParams { public uint inCh; public uint allCh; public uint firstCh; public uint pixels; }

    private bool RunsConv3x3Ahead(Tensor input, Tensor weight, int inCh, int pixels) => s_convTile64 && inCh % 4 == 0 && weight.DType == DType.Float16
        && input.DType == DType.Float32 && HasShaderFloat16Int8 && Has16BitStorage && CanFreeScratch && (pixels + 63) / 64 <= 65535;

    public Tensor Conv3x3Quick(Tensor input, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w)
    {
        if (!RunsConv3x3Ahead(input, weight, inCh, h * w)) return Conv2dImplicitGemm(input, weight, bias, inCh, outCh, h, w, 3);
        var output = Allocate(TensorShape.D1(outCh * h * w));
        Conv3x3Ahead(output, [input], weight, bias, inCh, outCh, h, w, halfSteps: true);
        return output;
    }

    // The three pictures go straight into the order in which the kernel reads them, so they are never copied side by side.
    public Tensor Conv3x3OverTime(Tensor older, Tensor newer, Tensor x, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w)
    {
        if (RunsConv3x3Ahead(x, weight, inCh, h * w))
        {
            var output = Allocate(TensorShape.D1(outCh * h * w));
            Conv3x3Ahead(output, [older, newer, x], weight, bias, inCh, outCh, h, w, halfSteps: true);
            return output;
        }
        var joined = ((IImageOpsBackend)this).JoinThree(older, newer, x, inCh, h * w);
        var y = Conv2dImplicitGemm(joined, weight, bias, 3 * inCh, outCh, h, w, 3);
        Free(joined);
        return y;
    }

    /// <summary>A 3x3 convolution with half-precision weights (Shaders.Conv3x3Ahead) over the channels of one or more pictures of <paramref name="each"/> channels: pixels and weights
    /// are first put in the order in which the kernel reads them, in scratch buffers.</summary>
    private void Conv3x3Ahead(Tensor output, ReadOnlySpan<Tensor> pictures, Tensor weight, Tensor bias, int each, int outCh, int h, int w, bool halfSteps = false)
    {
        int inCh = each * pictures.Length;
        _packPixelsPipeline ??= new ComputePipeline(this, Shaders.PackPixels, 2, pushConstantSize: sizeof(PackPixelsParams));
        _turnWeights3x3Pipeline ??= new ComputePipeline(this, Shaders.TurnWeights3x3, 2, pushConstantSize: sizeof(Conv3x3Params));
        var sums = halfSteps ? _conv3x3AheadHalfPipeline ??= new ComputePipeline(this, Shaders.Conv3x3AheadHalf, 4, pushConstantSize: sizeof(Conv3x3Params))
            : _conv3x3AheadPipeline ??= new ComputePipeline(this, Shaders.Conv3x3Ahead, 4, pushConstantSize: sizeof(Conv3x3Params));
        int pixelTiles = (h * w + 63) / 64, outBlocks = (outCh + 127) / 128;
        Tensor pixels = Allocate(TensorShape.D2(pixelTiles * 64, inCh)), weights = Allocate(TensorShape.D2(outBlocks * 128, inCh * 9), DType.Float16);
        var p = new Conv3x3Params { inCh = (uint)inCh, outCh = (uint)outCh, height = (uint)h, width = (uint)w };
        for (int i = 0; i < pictures.Length; i++)
        {
            var part = new PackPixelsParams { inCh = (uint)each, allCh = (uint)inCh, firstCh = (uint)(i * each), pixels = (uint)(h * w) };
            DispatchOrRecord(_packPixelsPipeline, [GetBuffer(pictures[i]), GetBuffer(pixels)], (uint)(each + 15) / 16, &part, (uint)pixelTiles);
        }
        DispatchOrRecord(_turnWeights3x3Pipeline, [GetBuffer(weight), GetBuffer(weights)], (uint)(inCh * 9 + 7) / 8, &p, (uint)outBlocks);
        DispatchOrRecord(sums, [GetBuffer(pixels), GetBuffer(weights), GetBuffer(bias), GetBuffer(output)], (uint)outBlocks, &p, (uint)pixelTiles);
        Free(pixels);
        Free(weights);
    }

    public Tensor GroupNormSilu(Tensor x, Tensor weight, Tensor bias, int c, int hw, int groups = 32, float eps = 1e-5f)
    {
        var output = Allocate(TensorShape.D1(c * hw));
        _groupNormSiluPipeline ??= new ComputePipeline(this, Shaders.GroupNormSilu, 4, pushConstantSize: sizeof(GroupNormSiluParams));
        var p = new GroupNormSiluParams { c = (uint)c, hw = (uint)hw, groups = (uint)groups, eps = eps };
        DispatchOrRecord(_groupNormSiluPipeline, [GetBuffer(x), GetBuffer(weight), GetBuffer(bias), GetBuffer(output)], (uint)groups, &p);
        return output;
    }

    public Tensor GroupNormGpu(Tensor x, Tensor weight, Tensor bias, int c, int hw, int groups = 32, float eps = 1e-5f)
    {
        var output = Allocate(TensorShape.D1(c * hw));
        _groupNormGpuPipeline ??= new ComputePipeline(this, Shaders.GroupNormGpu, 4, pushConstantSize: sizeof(GroupNormGpuParams));
        var p = new GroupNormGpuParams { c = (uint)c, hw = (uint)hw, groups = (uint)groups, eps = eps };
        DispatchOrRecord(_groupNormGpuPipeline, [GetBuffer(x), GetBuffer(weight), GetBuffer(bias), GetBuffer(output)], (uint)groups, &p);
        return output;
    }

    public void AddChannelBroadcastInPlace(Tensor x, Tensor perChannelBias, int c, int hw)
    {
        _addChannelBroadcastPipeline ??= new ComputePipeline(this, Shaders.AddChannelBroadcast, 2, pushConstantSize: sizeof(AddChannelBroadcastParams));
        var p = new AddChannelBroadcastParams { c = (uint)c, hw = (uint)hw };
        uint total = (uint)(c * hw);
        uint groupsX = (total + 255u) / 256u;
        DispatchOrRecord(_addChannelBroadcastPipeline, [GetBuffer(x), GetBuffer(perChannelBias)], groupsX, &p);
    }

    public void AddRowBroadcastInPlace(Tensor x, Tensor rowBias, int n, int d)
    {
        _addRowBroadcastPipeline ??= new ComputePipeline(this, Shaders.AddRowBroadcast, 2, pushConstantSize: sizeof(AddRowBroadcastParams));
        var p = new AddRowBroadcastParams { n = (uint)n, d = (uint)d };
        uint total = (uint)(n * d);
        uint groupsX = (total + 255u) / 256u;
        DispatchOrRecord(_addRowBroadcastPipeline, [GetBuffer(x), GetBuffer(rowBias)], groupsX, &p);
    }

    public Tensor LayerNormGpu(Tensor x, Tensor weight, Tensor bias, int n, int c, float eps = 1e-5f)
    {
        var output = Allocate(TensorShape.D1(n * c));
        LayerNormGpu(output, x, weight, bias, n, c, eps);
        return output;
    }

    public void LayerNormGpu(Tensor output, Tensor x, Tensor weight, Tensor bias, int n, int c, float eps = 1e-5f)
    {
        _layerNormGpuPipeline ??= new ComputePipeline(this, Shaders.LayerNormGpu, 4, pushConstantSize: sizeof(LayerNormGpuParams));
        var p = new LayerNormGpuParams { n = (uint)n, c = (uint)c, eps = eps };
        DispatchOrRecord(_layerNormGpuPipeline, [GetBuffer(x), GetBuffer(weight), GetBuffer(bias), GetBuffer(output)], (uint)n, &p);
    }

    public Tensor GeGlu(Tensor x, int n, int d)
    {
        var output = Allocate(TensorShape.D1(n * d));
        _geGluPipeline ??= new ComputePipeline(this, Shaders.GeGlu, 2, pushConstantSize: sizeof(GeGluParams));
        var p = new GeGluParams { n = (uint)n, d = (uint)d };
        uint groupsX = ((uint)(n * d) + 255u) / 256u;
        DispatchOrRecord(_geGluPipeline, [GetBuffer(x), GetBuffer(output)], groupsX, &p);
        return output;
    }

    public Tensor PermuteChwToHwc(Tensor x, int c, int hw)
    {
        var output = Allocate(TensorShape.D1(c * hw));
        _permuteChwToHwcPipeline ??= new ComputePipeline(this, Shaders.PermuteChwToHwc, 2, pushConstantSize: sizeof(PermuteParams));
        var p = new PermuteParams { c = (uint)c, hw = (uint)hw };
        uint groupsX = ((uint)(c * hw) + 255u) / 256u;
        DispatchOrRecord(_permuteChwToHwcPipeline, [GetBuffer(x), GetBuffer(output)], groupsX, &p);
        return output;
    }

    public Tensor PermuteHwcToChw(Tensor x, int c, int hw)
    {
        var output = Allocate(TensorShape.D1(c * hw));
        _permuteHwcToChwPipeline ??= new ComputePipeline(this, Shaders.PermuteHwcToChw, 2, pushConstantSize: sizeof(PermuteParams));
        var p = new PermuteParams { c = (uint)c, hw = (uint)hw };
        uint groupsX = ((uint)(c * hw) + 255u) / 256u;
        DispatchOrRecord(_permuteHwcToChwPipeline, [GetBuffer(x), GetBuffer(output)], groupsX, &p);
        return output;
    }

    public Tensor MultiHeadAttention(Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
    {
        var output = Allocate(TensorShape.D1(qSeq * numHeads * headDim));
        MultiHeadAttention(output, q, k, v, qSeq, kvSeq, numHeads, headDim);
        return output;
    }

    public void MultiHeadAttention(Tensor output, Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
    {
        if (headDim > 256)
            throw new ArgumentOutOfRangeException(nameof(headDim), "MultiHeadAttention shader's fixed-size accumulator supports headDim<=256.");
        _multiHeadAttentionPipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttention, 4, pushConstantSize: sizeof(MultiHeadAttentionParams));
        var p = new MultiHeadAttentionParams { qSeq = (uint)qSeq, kvSeq = (uint)kvSeq, numHeads = (uint)numHeads, headDim = (uint)headDim };
        uint totalWork = (uint)(qSeq * numHeads);
        uint groups = (totalWork + 255u) / 256u;
        DispatchOrRecord(_multiHeadAttentionPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groups, &p);
    }

    private struct PackHeadsParams { public uint rows; public uint heads; public float factor; }
    private struct AttentionAheadParams { public uint qRows; public uint kRows; public uint heads; public uint share; }
    private struct FlashAttention128Params { public uint qSeq; public uint kvSeq; public uint numHeads; public float scale; public uint onlyFlagged; public uint share; }

    /// <summary>
    /// Attention for heads of 128 or 256 values with an online softmax over tiles of 64 keys (Shaders.FlashAttention*, AttentionAhead*), in half precision where the device
    /// has it. Its sums use subgroup shuffles, so it needs a known subgroup size: false where that is too small.
    /// </summary>
    private bool TryFlashAttention(Tensor output, Tensor q, Tensor k, Tensor v, int qRows, int kRows, int heads, int headDim, int share = 1)
    {
        if (MinSubgroupSize < 16) return false;
        if (!TryAttentionAhead(output, q, k, v, qRows, kRows, heads, headDim, share))
            FlashAttention(output, q, k, v, qRows, kRows, heads, headDim, flags: null, share);
        return true;
    }

    /// <summary>The half-precision kernel, for heads of 64, 128 or 256 values: false, with nothing done, where the device or the inputs do not allow it.</summary>
    private bool TryAttentionAhead(Tensor output, Tensor q, Tensor k, Tensor v, int qRows, int kRows, int heads, int headDim, int share = 1)
    {
        // Half a head per 16 threads: those of 256 values need 32 threads that see each other.
        if (MinSubgroupSize < Math.Max(16, headDim / 8) || !HasShaderFloat16Int8 || !Has16BitStorage || !CanFreeScratch
            || q.DType != DType.Float32 || k.DType != DType.Float32 || v.DType != DType.Float32) return false;
        AttentionAhead(output, q, k, v, qRows, kRows, heads, headDim, share);
        return true;
    }

    /// <summary>In half precision: queries, keys and values are packed by head into scratch buffers first. Tiles whose scores or values are too large for half precision
    /// are left to the fp32 kernel, in a second dispatch that is over at once where there are none.</summary>
    /// <param name="share">The query heads for each head of keys and values: more than 1 where a model has fewer of those.</param>
    private void AttentionAhead(Tensor output, Tensor q, Tensor k, Tensor v, int qRows, int kRows, int heads, int headDim, int share)
    {
        if (!_packHeadsPipelines.TryGetValue(headDim, out var pack))
            _packHeadsPipelines[headDim] = pack = new ComputePipeline(this, headDim switch
            {
                64 => Shaders.PackHeads64, 128 => Shaders.PackHeads128, _ => Shaders.PackHeads256,
            }, 3, pushConstantSize: sizeof(PackHeadsParams));
        if (!_attentionAheadPipelines.TryGetValue(headDim, out var attend))
            _attentionAheadPipelines[headDim] = attend = new ComputePipeline(this, headDim switch
            {
                64 => Shaders.AttentionAhead64, 128 => Shaders.AttentionAhead128, _ => Shaders.AttentionAhead256,
            }, 8, pushConstantSize: sizeof(AttentionAheadParams));
        int packed = 1024 / headDim, tile = headDim == 256 ? 32 : 64;   // rows per group of threads
        (Tensor Packed, Tensor Lengths) Pack(Tensor from, int rows, int heads, float factor)
        {
            int groups = (rows + packed - 1) / packed;
            Tensor result = Allocate(TensorShape.D2(rows, heads * headDim), DType.Float16), lengths = Allocate(TensorShape.D1(groups * heads));
            var pp = new PackHeadsParams { rows = (uint)rows, heads = (uint)heads, factor = factor };
            DispatchOrRecord(pack, [GetBuffer(from), GetBuffer(result), GetBuffer(lengths)], (uint)groups, &pp, (uint)heads);
            return (result, lengths);
        }

        int tiles = (qRows + tile - 1) / tile;
        var (queries, queryLengths) = Pack(q, qRows, heads, 1f / MathF.Sqrt(headDim));
        var (keys, keyLengths) = Pack(k, kRows, heads / share, 1f);
        var (values, valueLengths) = Pack(v, kRows, heads / share, 1f / 16);   // VALUES in the shader
        var flags = Allocate(TensorShape.D1(tiles * heads));
        var p = new AttentionAheadParams { qRows = (uint)qRows, kRows = (uint)kRows, heads = (uint)heads, share = (uint)share };
        DispatchOrRecord(attend, [GetBuffer(queries), GetBuffer(keys), GetBuffer(values), GetBuffer(output), GetBuffer(queryLengths), GetBuffer(keyLengths),
            GetBuffer(flags), GetBuffer(valueLengths)], (uint)tiles, &p, (uint)heads);
        FlashAttention(output, q, k, v, qRows, kRows, heads, headDim, flags, share);
        foreach (var scratch in (ReadOnlySpan<Tensor>)[queries, queryLengths, keys, keyLengths, values, valueLengths, flags]) Free(scratch);
    }

    /// <param name="flags">The tiles to do, as AttentionAhead* marks them; null for all.</param>
    private void FlashAttention(Tensor output, Tensor q, Tensor k, Tensor v, int qRows, int kRows, int heads, int headDim, Tensor? flags, int share = 1)
    {
        if (!_flashAttentionPipelines.TryGetValue(headDim, out var pipeline))
            _flashAttentionPipelines[headDim] = pipeline = new ComputePipeline(this, headDim switch
            {
                40 => Shaders.FlashAttention40, 64 => Shaders.FlashAttention64, 80 => Shaders.FlashAttention80, 128 => Shaders.FlashAttention128, 160 => Shaders.FlashAttention160,
                _ => Shaders.FlashAttention256,
            }, 5, pushConstantSize: sizeof(FlashAttention128Params));
        var p = new FlashAttention128Params { qSeq = (uint)qRows, kvSeq = (uint)kRows, numHeads = (uint)heads, scale = 1f / MathF.Sqrt(headDim), onlyFlagged = flags is null ? 0u : 1u, share = (uint)share };
        // Without flags they are not read; any buffer fills their place.
        DispatchOrRecord(pipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output), GetBuffer(flags ?? q)], (p.qSeq + 63) / 64, &p, 1u, p.numHeads);
    }

    public Tensor MultiHeadAttentionTiled(Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
    {
        var output = Allocate(TensorShape.D1(qSeq * numHeads * headDim));
        MultiHeadAttentionTiled(output, q, k, v, qSeq, kvSeq, numHeads, headDim);
        return output;
    }

    public void MultiHeadAttentionTiled(Tensor output, Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
    {
        if (!UseLegacyAttention64)
        {
            if (headDim == 64 && TryAttentionAhead(output, q, k, v, qSeq, kvSeq, numHeads, headDim)) return;
            // SD 1.5. Its kernels were exact, so the fp32 one takes their place (Shaders.FlashAttention40). Its sums need subgroups of 16.
            if (headDim is 40 or 80 or 160 && MinSubgroupSize >= 16 && q.DType == DType.Float32 && k.DType == DType.Float32 && v.DType == DType.Float32)
            {
                FlashAttention(output, q, k, v, qSeq, kvSeq, numHeads, headDim, flags: null);
                return;
            }
        }
        if (headDim == 40)
        {
            var p = new MultiHeadAttentionTiledParams { qSeq = (uint)qSeq, kvSeq = (uint)kvSeq, numHeads = (uint)numHeads, scale = 1f / MathF.Sqrt(headDim) };
            if (s_mhaHead40Variant != "0")
            {
                bool sm = s_mhaHead40Variant == "2";
                var br32Pipe = sm
                    ? (_multiHeadAttentionTiled40Br32SmPipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled40Br32Sm, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams)))
                    : (_multiHeadAttentionTiled40Br32Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled40Br32, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams)));
                uint groupsX32 = (uint)((qSeq + 31) / 32);
                DispatchOrRecord(br32Pipe, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groupsX32, &p, 1u, (uint)numHeads);
            }
            else
            {
                _multiHeadAttentionTiled40Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled40, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams));
                uint groupsX = (uint)((qSeq + 15) / 16);
                DispatchOrRecord(_multiHeadAttentionTiled40Pipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
            }
        }
        else if (headDim == 64)
        {
            var p = new MultiHeadAttentionTiledParams { qSeq = (uint)qSeq, kvSeq = (uint)kvSeq, numHeads = (uint)numHeads, scale = 1f / MathF.Sqrt(headDim) };
            uint groupsX = (uint)((qSeq + 31) / 32);

            if (HasShaderFloat16Int8 && Has16BitStorage && Environment.GetEnvironmentVariable("STINGRAY_FORCE_MHA64_F32") != "1")
            {
                var fp16Pipe = s_mha64Bc32
                    ? (_multiHeadAttentionTiled64Bc32Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled64_FP16_BC32, 4, pushConstantSize: sizeof(MultiHeadAttentionTiled64Params)))
                    : (_multiHeadAttentionTiled64FP16Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled64_FP16, 4, pushConstantSize: sizeof(MultiHeadAttentionTiled64Params)));

                Tensor qF16 = (q.DType == DType.Float16) ? q : EnsureMhaScratch(ref _mhaScratchQ, ref _mhaScratchQBytes, q.ElementCount);
                if (q.DType != DType.Float16) CastF32ToF16(q, qF16);

                Tensor kF16 = (k.DType == DType.Float16) ? k : EnsureMhaScratch(ref _mhaScratchK, ref _mhaScratchKBytes, k.ElementCount);
                if (k.DType != DType.Float16) CastF32ToF16(k, kF16);

                Tensor vF16 = (v.DType == DType.Float16) ? v : EnsureMhaScratch(ref _mhaScratchV, ref _mhaScratchVBytes, v.ElementCount);
                if (v.DType != DType.Float16) CastF32ToF16(v, vF16, 1f / 16);   // values up to 1e6 fit

                var half = new MultiHeadAttentionTiled64Params { qSeq = p.qSeq, kvSeq = p.kvSeq, numHeads = p.numHeads, scale = p.scale, values = v.DType == DType.Float16 ? 1f : 16f };
                DispatchOrRecord(fp16Pipe, [GetBuffer(qF16), GetBuffer(kF16), GetBuffer(vF16), GetBuffer(output)], groupsX, &half, 1u, (uint)numHeads);
            }
            else
            {
                _multiHeadAttentionTiledPipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams));
                DispatchOrRecord(_multiHeadAttentionTiledPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
            }
        }
        else if (headDim == 80)
        {
            _multiHeadAttentionTiled80Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled80, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams));
            var p = new MultiHeadAttentionTiledParams { qSeq = (uint)qSeq, kvSeq = (uint)kvSeq, numHeads = (uint)numHeads, scale = 1f / MathF.Sqrt(headDim) };
            uint groupsX = (uint)((qSeq + 15) / 16);
            DispatchOrRecord(_multiHeadAttentionTiled80Pipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
        }
        else if (headDim == 128)
        {
            var p = new MultiHeadAttentionTiledParams { qSeq = (uint)qSeq, kvSeq = (uint)kvSeq, numHeads = (uint)numHeads, scale = 1f / MathF.Sqrt(headDim) };
            uint groupsX = (uint)((qSeq + 31) / 32);

            if (!UseLegacyAttention128 && TryFlashAttention(output, q, k, v, qSeq, kvSeq, numHeads, headDim)) return;

            // FP16 attention for headDim=128 (FLUX.2's shape) was tried and REAL-MEASURED AS A
            // REGRESSION, not a win (docs/094 FLUX.2 GPU optimization wave, 2026-09-20): isolated
            // vs. combined A/B on Flux2DoubleBlockGpuBenchmarkTests gave Improvement-1-alone
            // 21,131.5ms vs Improvement-1+this-FP16-path 22,049.8ms (+918ms/+4.3%, confirmed
            // reproducible across two separate clean runs, not measurement noise). The bandwidth
            // savings this was expected to yield (same reasoning as the proven headDim=64 win)
            // did not materialize at FLUX.2's specific token count/head count -- the 3 extra
            // CastF32ToF16 dispatches per attention call (24 total across 8 blocks) apparently
            // cost more than the halved Q/K/V read volume saves here. Left permanently disabled;
            // the shader (Shaders.MultiHeadAttentionTiled128_FP16) and pipeline field are kept for
            // a future attempt (e.g. fusing the cast into Flux2QkvNormRope directly, avoiding the
            // separate CastF32ToF16 dispatches) but the always-FP32 path below is what's live.
            if (Fp16Attention128RegressedRealMeasurement)
            {
                _multiHeadAttentionTiled128FP16Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled128_FP16, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams));

                Tensor qF16 = (q.DType == DType.Float16) ? q : EnsureMhaScratch(ref _mhaScratchQ, ref _mhaScratchQBytes, q.ElementCount);
                if (q.DType != DType.Float16) CastF32ToF16(q, qF16);

                Tensor kF16 = (k.DType == DType.Float16) ? k : EnsureMhaScratch(ref _mhaScratchK, ref _mhaScratchKBytes, k.ElementCount);
                if (k.DType != DType.Float16) CastF32ToF16(k, kF16);

                Tensor vF16 = (v.DType == DType.Float16) ? v : EnsureMhaScratch(ref _mhaScratchV, ref _mhaScratchVBytes, v.ElementCount);
                if (v.DType != DType.Float16) CastF32ToF16(v, vF16);

                DispatchOrRecord(_multiHeadAttentionTiled128FP16Pipeline, [GetBuffer(qF16), GetBuffer(kF16), GetBuffer(vF16), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
            }
            else
            {
                _multiHeadAttentionTiled128Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled128, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams));
                DispatchOrRecord(_multiHeadAttentionTiled128Pipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
            }
        }
        else if (headDim == 160)
        {
            _multiHeadAttentionTiled160Pipeline ??= new ComputePipeline(this, Shaders.MultiHeadAttentionTiled160, 4, pushConstantSize: sizeof(MultiHeadAttentionTiledParams));
            var p = new MultiHeadAttentionTiledParams { qSeq = (uint)qSeq, kvSeq = (uint)kvSeq, numHeads = (uint)numHeads, scale = 1f / MathF.Sqrt(headDim) };
            uint groupsX = (uint)((qSeq + 7) / 8);
            DispatchOrRecord(_multiHeadAttentionTiled160Pipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
        }
        else if (headDim != 256 || !TryFlashAttention(output, q, k, v, qSeq, kvSeq, numHeads, headDim))
        {
            MultiHeadAttention(output, q, k, v, qSeq, kvSeq, numHeads, headDim);
        }
    }

    public unsafe void CastF32ToF16(Tensor src, Tensor dst, float factor = 1f)
    {
        _castF32ToF16Pipeline ??= new ComputePipeline(this, Shaders.CastF32ToF16, 2, pushConstantSize: sizeof(CastParams));
        uint totalFloats = (uint)src.ElementCount;
        uint vec4Count = (totalFloats + 3u) / 4u;
        var p = new CastParams { count = vec4Count, factor = factor };
        uint groups = (vec4Count + 255u) / 256u;
        DispatchOrRecord(_castF32ToF16Pipeline, [GetBuffer(src), GetBuffer(dst)], groups, &p);
    }

    public void LeakyReluInPlace(Tensor x, float negSlope)
    {
        _leakyReluPipeline ??= new ComputePipeline(this, Shaders.LeakyRelu, 1, pushConstantSize: sizeof(LeakyReluParams));
        var p = new LeakyReluParams { n = (uint)x.ElementCount, negSlope = negSlope };
        uint groups = ((uint)x.ElementCount + 255u) / 256u;
        DispatchOrRecord(_leakyReluPipeline, [GetBuffer(x)], groups, &p);
    }

    public void ClampInPlace(Tensor x, float min, float max)
    {
        _clampPipeline ??= new ComputePipeline(this, Shaders.ClampInPlace, 1, pushConstantSize: sizeof(ClampParams));
        var p = new ClampParams { n = (uint)x.ElementCount, minVal = min, maxVal = max };
        uint groups = ((uint)x.ElementCount + 255u) / 256u;
        DispatchOrRecord(_clampPipeline, [GetBuffer(x)], groups, &p);
    }

    public Tensor CatChannels(Tensor a, int aCh, Tensor b, int bCh, int hw)
    {
        var output = Allocate(TensorShape.D1((aCh + bCh) * hw));
        _catChannelsPipeline ??= new ComputePipeline(this, Shaders.CatChannels, 3, pushConstantSize: sizeof(CatChannelsParams));
        var p = new CatChannelsParams { aCh = (uint)aCh, bCh = (uint)bCh, hw = (uint)hw };
        DispatchPerNumber(_catChannelsPipeline, [GetBuffer(a), GetBuffer(b), GetBuffer(output)], &p, output.ElementCount);
        return output;
    }

    public Tensor PixelShuffleGpu(Tensor input, int inCh, int h, int w, int upscaleFactor)
    {
        int outCh = inCh / (upscaleFactor * upscaleFactor);
        var output = Allocate(TensorShape.D1(outCh * h * upscaleFactor * w * upscaleFactor));
        _pixelShufflePipeline ??= new ComputePipeline(this, Shaders.PixelShuffle, 2, pushConstantSize: sizeof(PixelShuffleParams));
        var p = new PixelShuffleParams { inCh = (uint)inCh, h = (uint)h, w = (uint)w, factor = (uint)upscaleFactor };
        uint total = (uint)(outCh * h * upscaleFactor * w * upscaleFactor);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_pixelShufflePipeline, [GetBuffer(input), GetBuffer(output)], groups, &p);
        return output;
    }

    public Tensor PixelUnshuffleGpu(Tensor input, int inCh, int h, int w, int downscaleFactor)
    {
        int outCh = inCh * downscaleFactor * downscaleFactor;
        int oh = h / downscaleFactor;
        int ow = w / downscaleFactor;
        var output = Allocate(TensorShape.D1(outCh * oh * ow));
        _pixelUnshufflePipeline ??= new ComputePipeline(this, Shaders.PixelUnshuffle, 2, pushConstantSize: sizeof(PixelShuffleParams));
        var p = new PixelShuffleParams { inCh = (uint)inCh, h = (uint)oh, w = (uint)ow, factor = (uint)downscaleFactor };
        uint total = (uint)(outCh * oh * ow);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_pixelUnshufflePipeline, [GetBuffer(input), GetBuffer(output)], groups, &p);
        return output;
    }

    public Tensor Upsample2xGpu(Tensor input, int ch, int h, int w)
    {
        var output = Allocate(TensorShape.D1(ch * h * 2 * w * 2));
        _upsample2xPipeline ??= new ComputePipeline(this, Shaders.Upsample2xNearest, 2, pushConstantSize: sizeof(SpatialParams));
        var p = new SpatialParams { ch = (uint)ch, h = (uint)h, w = (uint)w };
        DispatchPerNumber(_upsample2xPipeline, [GetBuffer(input), GetBuffer(output)], &p, output.ElementCount);
        return output;
    }

    private struct ChannelRmsNormParams { public uint c; public uint hw; public float eps; public uint silu; }
    private struct AddUpsampledShortcutParams { public uint inCh; public uint outCh; public uint frames; public uint h; public uint w; }

    public bool HasChannelNorm => true;

    public void ChannelRmsNorm(Tensor output, Tensor x, Tensor gamma, int c, int hw, float eps, bool silu)
    {
        _channelRmsNormPipeline ??= new ComputePipeline(this, Shaders.ChannelRmsNorm, 3, pushConstantSize: sizeof(ChannelRmsNormParams));
        var p = new ChannelRmsNormParams { c = (uint)c, hw = (uint)hw, eps = eps, silu = silu ? 1u : 0u };
        DispatchOrRecord(_channelRmsNormPipeline, [GetBuffer(x), GetBuffer(gamma), GetBuffer(output)], ((uint)hw + 255u) / 256u, &p);
    }

    public void AddUpsampledShortcut(Tensor picture, Tensor x, int inCh, int outCh, int frames, int h, int w)
    {
        _addUpsampledShortcutPipeline ??= new ComputePipeline(this, Shaders.AddUpsampledShortcut, 2, pushConstantSize: sizeof(AddUpsampledShortcutParams));
        var p = new AddUpsampledShortcutParams { inCh = (uint)inCh, outCh = (uint)outCh, frames = (uint)frames, h = (uint)h, w = (uint)w };
        DispatchOrRecord(_addUpsampledShortcutPipeline, [GetBuffer(x), GetBuffer(picture)], ((uint)(4 * h * w) + 255u) / 256u, &p, (uint)outCh);
    }

    private struct SnakeParams { public uint hw; public uint w; }

    private struct WidenParams { public uint h; public uint w; public uint down; public uint across; }

    public bool HasSnake => true;

    public void SnakeInPlace(Tensor x, Tensor alpha, Tensor inverseBeta, int c, int h, int w)
    {
        _snakePipeline ??= new ComputePipeline(this, Shaders.Snake, 3, pushConstantSize: sizeof(SnakeParams));
        var p = new SnakeParams { hw = (uint)(h * w), w = (uint)w };
        DispatchOrRecord(_snakePipeline, [GetBuffer(x), GetBuffer(alpha), GetBuffer(inverseBeta)], ((uint)(h * w) + 255u) / 256u, &p, (uint)c);
    }

    public void Widen(Tensor output, Tensor x, Tensor shortcut, int c, int h, int w, int down, int across)
    {
        _widenPipeline ??= new ComputePipeline(this, Shaders.Widen, 3, pushConstantSize: sizeof(WidenParams));
        var p = new WidenParams { h = (uint)h, w = (uint)w, down = (uint)down, across = (uint)across };
        DispatchOrRecord(_widenPipeline, [GetBuffer(x), GetBuffer(shortcut), GetBuffer(output)], ((uint)(h * down * w * across) + 255u) / 256u, &p, (uint)c);
    }

    // ── IVisionOpsBackend ──────────────────────────────────────────────────

    public Tensor VisionPixelShuffle2x2(Tensor input, int gridY, int gridX, int inDim)
    {
        int outY = gridY / 2;
        int outX = gridX / 2;
        int outDim = inDim * 4;
        var output = Allocate(TensorShape.D1(outY * outX * outDim));

        _visionPixelShufflePipeline ??= new ComputePipeline(this, Shaders.VisionPixelShuffle2x2, 2, pushConstantSize: sizeof(VisionPixelShuffleParams));
        var p = new VisionPixelShuffleParams { gridY = (uint)gridY, gridX = (uint)gridX, inDim = (uint)inDim };

        uint total = (uint)(outY * outX);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_visionPixelShufflePipeline, [GetBuffer(input), GetBuffer(output)], groups, &p);
        return output;
    }

    public void VisionMRoPE(Tensor q, Tensor k, int patchesX, int patchesY, int qHeads, int kvHeads, int headDim, float theta = 10000.0f)
    {
        _visionMropePipeline ??= new ComputePipeline(this, Shaders.VisionMRoPE, 2, pushConstantSize: sizeof(VisionMRoPEParams));
        var p = new VisionMRoPEParams
        {
            patchesX = (uint)patchesX, patchesY = (uint)patchesY,
            qHeads = (uint)qHeads, kvHeads = (uint)kvHeads,
            headDim = (uint)headDim, theta = theta
        };

        uint total = (uint)(patchesX * patchesY);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_visionMropePipeline, [GetBuffer(q), GetBuffer(k)], groups, &p);
    }

    public void VisionContinuous2DRoPE(Tensor q, Tensor k, int patchesX, int patchesY, int heads, int headDim, float theta = 10000.0f)
    {
        _visionContinuousRopePipeline ??= new ComputePipeline(this, Shaders.VisionContinuous2DRoPE, 2, pushConstantSize: sizeof(VisionContinuous2DRoPEParams));
        var p = new VisionContinuous2DRoPEParams
        {
            patchesX = (uint)patchesX, patchesY = (uint)patchesY,
            heads = (uint)heads, headDim = (uint)headDim, theta = theta
        };

        uint total = (uint)(patchesX * patchesY);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_visionContinuousRopePipeline, [GetBuffer(q), GetBuffer(k)], groups, &p);
    }

    public void VisionLayerNorm(Tensor output, Tensor input, Tensor weight, Tensor? bias, float eps = 1e-5f)
    {
        int total = (int)input.ElementCount;
        int embd = (int)weight.ElementCount;
        int nTokens = total / embd;

        _visionLayerNormPipeline ??= new ComputePipeline(this, Shaders.VisionLayerNorm, 4, pushConstantSize: sizeof(VisionLayerNormParams));
        var p = new VisionLayerNormParams
        {
            nTokens = (uint)nTokens,
            embd = (uint)embd,
            eps = eps,
            hasBias = bias is not null ? 1u : 0u
        };

        var biasBuffer = bias is not null ? GetBuffer(bias) : GetBuffer(weight);
        uint groups = ((uint)nTokens + 255u) / 256u;
        DispatchOrRecord(_visionLayerNormPipeline, [GetBuffer(input), GetBuffer(weight), biasBuffer, GetBuffer(output)], groups, &p);
    }

    public void VisionGeluInPlace(Tensor x)
    {
        int n = (int)x.ElementCount;
        _visionGeluPipeline ??= new ComputePipeline(this, Shaders.VisionGelu, 1, pushConstantSize: sizeof(VisionActParams));
        var p = new VisionActParams { n = (uint)n };
        uint groups = ((uint)n + 255u) / 256u;
        DispatchOrRecord(_visionGeluPipeline, [GetBuffer(x)], groups, &p);
    }

    /// <summary>Plain (non-gated) in-place SiLU: x = x * sigmoid(x). See <see cref="Shaders.VisionSilu"/>'s
    /// own doc comment for why this is separate from the SwiGLU-gated <see cref="SiluGateMul"/>.</summary>
    public void VisionSiluInPlace(Tensor x)
    {
        int n = (int)x.ElementCount;
        _visionSiluPipeline ??= new ComputePipeline(this, Shaders.VisionSilu, 1, pushConstantSize: sizeof(VisionActParams));
        var p = new VisionActParams { n = (uint)n };
        uint groups = ((uint)n + 255u) / 256u;
        DispatchOrRecord(_visionSiluPipeline, [GetBuffer(x)], groups, &p);
    }

    public void VisionQuickGeluInPlace(Tensor x)
    {
        int n = (int)x.ElementCount;
        _visionQuickGeluPipeline ??= new ComputePipeline(this, Shaders.VisionQuickGelu, 1, pushConstantSize: sizeof(VisionActParams));
        var p = new VisionActParams { n = (uint)n };
        uint groups = ((uint)n + 255u) / 256u;
        DispatchOrRecord(_visionQuickGeluPipeline, [GetBuffer(x)], groups, &p);
    }

    public void VisionSquaredReluInPlace(Tensor x)
    {
        int n = (int)x.ElementCount;
        _visionSquaredReluPipeline ??= new ComputePipeline(this, Shaders.VisionSquaredRelu, 1, pushConstantSize: sizeof(VisionActParams));
        var p = new VisionActParams { n = (uint)n };
        uint groups = ((uint)n + 255u) / 256u;
        DispatchOrRecord(_visionSquaredReluPipeline, [GetBuffer(x)], groups, &p);
    }

    public void AdaLNModulate(Tensor output, Tensor input, Tensor shift, Tensor scale, int nTokens, int dim, bool isRmsNorm = true, float eps = 1e-5f)
        => AdaLNModulate(output, input, shift, scale, nTokens, dim, shiftOffset: 0, scaleOffset: 0, isRmsNorm, eps, startToken: 0);

    public void AdaLNModulate(Tensor output, Tensor input, Tensor mod, int nTokens, int dim, int shiftOffset = 0, int scaleOffset = -1, bool isRmsNorm = true, float eps = 1e-5f)
        => AdaLNModulate(output, input, mod, mod, nTokens, dim, (uint)shiftOffset, (uint)(scaleOffset < 0 ? shiftOffset + dim : scaleOffset), isRmsNorm, eps, startToken: 0);

    public void AdaLNModulate(Tensor output, Tensor input, Tensor mod, int nTokens, int dim, int shiftOffset, int scaleOffset, bool isRmsNorm, float eps, int startToken)
        => AdaLNModulate(output, input, mod, mod, nTokens, dim, (uint)shiftOffset, (uint)scaleOffset, isRmsNorm, eps, (uint)startToken);

    private void AdaLNModulate(Tensor output, Tensor input, Tensor shift, Tensor scale, int nTokens, int dim, uint shiftOffset, uint scaleOffset, bool isRmsNorm, float eps, uint startToken)
    {
        _adalnModulatePipeline ??= new ComputePipeline(this, Shaders.AdaLNModulate, 4, pushConstantSize: sizeof(AdaLNModulateParams));
        var p = new AdaLNModulateParams
        {
            nTokens = (uint)nTokens,
            dim = (uint)dim,
            isRmsNorm = isRmsNorm ? 1u : 0u,
            eps = eps,
            shiftOffset = shiftOffset,
            scaleOffset = scaleOffset,
            startToken = startToken
        };
        DispatchOrRecord(_adalnModulatePipeline, [GetBuffer(input), GetBuffer(shift), GetBuffer(scale), GetBuffer(output)], Math.Min((uint)nTokens, RowsPerGroupAxis), &p, ((uint)nTokens + RowsPerGroupAxis - 1u) / RowsPerGroupAxis);
    }

    /// <summary>
    /// Dual-stream fused AdaLN modulate for FLUX.2's img+txt stream pairs: one dispatch instead of
    /// two. Rows <c>[0, streamSplit)</c> read/write stream A (typically txt), rows
    /// <c>[streamSplit, nTokens)</c> read/write stream B (typically img), where
    /// <paramref name="nTokens"/> = streamSplit + (B's own token count).
    /// </summary>
    public void AdaLNModulateDual(
        Tensor outputA, Tensor inputA, Tensor modA, int shiftOffsetA, int scaleOffsetA,
        Tensor outputB, Tensor inputB, Tensor modB, int shiftOffsetB, int scaleOffsetB,
        int nTokens, int streamSplit, int dim, bool isRmsNorm = false, float eps = 1e-6f)
    {
        _adalnModulateDualPipeline ??= new ComputePipeline(this, Shaders.AdaLNModulateDual, 6, pushConstantSize: sizeof(AdaLNModulateDualParams));
        var p = new AdaLNModulateDualParams
        {
            nTokens = (uint)nTokens,
            dim = (uint)dim,
            isRmsNorm = isRmsNorm ? 1u : 0u,
            eps = eps,
            streamSplit = (uint)streamSplit,
            shiftOffsetA = (uint)shiftOffsetA,
            scaleOffsetA = (uint)scaleOffsetA,
            shiftOffsetB = (uint)shiftOffsetB,
            scaleOffsetB = (uint)scaleOffsetB
        };
        // One workgroup per token -- matches the shader's own gl_WorkGroupID.x-as-token-index
        // design (a per-token parallel-reduction LayerNorm, not a 256-tokens-per-dispatch grid).
        uint groups = (uint)nTokens;
        DispatchOrRecord(_adalnModulateDualPipeline, [GetBuffer(inputA), GetBuffer(inputB), GetBuffer(modA), GetBuffer(modB), GetBuffer(outputA), GetBuffer(outputB)], groups, &p);
    }

    public void ScaleGateAdd(Tensor x, Tensor proj, Tensor gate, int nTokens, int dim)
        => ScaleGateAdd(x, proj, gate, nTokens, dim, 0);

    /// <summary>
    /// Dual-stream fused gated residual add for FLUX.2's img+txt stream pairs: one dispatch
    /// instead of two. Rows <c>[0, streamSplit)</c> apply to stream A, rows
    /// <c>[streamSplit, nTokens)</c> apply to stream B.
    /// </summary>
    public void ScaleGateAddDual(
        Tensor xA, Tensor projA, Tensor gateA, int gateOffsetA,
        Tensor xB, Tensor projB, Tensor gateB, int gateOffsetB,
        int nTokens, int streamSplit, int dim)
    {
        _scaleGateAddDualPipeline ??= new ComputePipeline(this, Shaders.ScaleGateAddDual, 6, pushConstantSize: sizeof(ScaleGateAddDualParams));
        var p = new ScaleGateAddDualParams { nTokens = (uint)nTokens, dim = (uint)dim, streamSplit = (uint)streamSplit, gateOffsetA = (uint)gateOffsetA, gateOffsetB = (uint)gateOffsetB };
        DispatchPerElement(_scaleGateAddDualPipeline, [GetBuffer(xA), GetBuffer(projA), GetBuffer(gateA), GetBuffer(xB), GetBuffer(projB), GetBuffer(gateB)], &p, nTokens, dim);
    }

    public void ScaleGateAdd(Tensor x, Tensor proj, Tensor gate, int nTokens, int dim, int gateOffset)
        => ScaleGateAdd(x, proj, gate, nTokens, dim, gateOffset, startToken: 0);

    public void ScaleGateAdd(Tensor x, Tensor proj, Tensor mod, int nTokens, int dim, int gateOffset, int startToken)
    {
        _scaleGateAddPipeline ??= new ComputePipeline(this, Shaders.ScaleGateAdd, 3, pushConstantSize: sizeof(ScaleGateAddParams));
        var p = new ScaleGateAddParams { nTokens = (uint)nTokens, dim = (uint)dim, gateOffset = (uint)gateOffset, startToken = (uint)startToken };
        DispatchPerElement(_scaleGateAddPipeline, [GetBuffer(x), GetBuffer(proj), GetBuffer(mod)], &p, nTokens, dim);
    }

    /// <summary>FLUX.2's SiLU-gated FFN activation (docs/091): <c>input</c> is
    /// <c>[nTokens, 2*mlpHidden]</c> (the up-projection output), <c>output</c> is
    /// <c>[nTokens, mlpHidden]</c> = <c>silu(input[:, :mlpHidden]) * input[:, mlpHidden:]</c> --
    /// the first half is the gate, the second is the value (confirmed against
    /// <c>Flux2DiT.cs</c>'s own CPU <c>GatedFfn</c> reference).</summary>
    public void SiluGateMul(Tensor output, Tensor input, int nTokens, int mlpHidden) =>
        GateMul(_siluGateMulPipeline ??= new ComputePipeline(this, Shaders.SiluGateMul, 2, pushConstantSize: sizeof(SiluGateMulParams)), output, input, nTokens, mlpHidden);

    /// <inheritdoc />
    public void SituGateMul(Tensor output, Tensor input, int nTokens, int mlpHidden) =>
        GateMul(_situGateMulPipeline ??= new ComputePipeline(this, Shaders.SituGateMul, 2, pushConstantSize: sizeof(SiluGateMulParams)), output, input, nTokens, mlpHidden);

    /// <inheritdoc />
    public void GatherRows(Tensor output, int start, Tensor input, Tensor rows, int count, int dim) => MoveRows(output, input, start, rows, count, dim, mode: 0, factor: 1f);

    /// <inheritdoc />
    public void ScatterRows(Tensor output, Tensor input, int start, Tensor rows, int count, int dim, float factor = 1f, bool add = false) =>
        MoveRows(output, input, start, rows, count, dim, mode: add ? 2u : 1u, factor);

    private void MoveRows(Tensor output, Tensor input, int start, Tensor rows, int count, int dim, uint mode, float factor)
    {
        _moveRowsPipeline ??= new ComputePipeline(this, Shaders.MoveRows, 3, pushConstantSize: sizeof(MoveRowsParams));
        var p = new MoveRowsParams { count = (uint)count, dim = (uint)dim, start = (uint)start, mode = mode, factor = factor };
        DispatchPerElement(_moveRowsPipeline, [GetBuffer(input), GetBuffer(rows), GetBuffer(output)], &p, count, dim);
    }

    private void GateMul(ComputePipeline gate, Tensor output, Tensor input, int nTokens, int mlpHidden)
    {
        var p = new SiluGateMulParams { nTokens = (uint)nTokens, mlpHidden = (uint)mlpHidden };
        DispatchPerElement(gate, [GetBuffer(input), GetBuffer(output)], &p, nTokens, mlpHidden);
    }

    /// <summary>
    /// Fused SiLU-gated down-GEMM for FLUX.2:
    /// C[M, N] = (silu(A[:, :K]) * A[:, K:2K]) × B[N, K]^T
    /// Computes silu(gate)*val on the fly as activation tile loads into shared memory,
    /// avoiding materialization of the gated [M, K] intermediate buffer.
    /// </summary>
    public unsafe void SgemmSiluGate(Tensor C, Tensor A, Tensor B, int M, int K, int N, int inputRowOffsetElements = 0)
    {
        var p = new SgemmParams { M = (uint)M, N = (uint)N, K = (uint)K, aOffset = (uint)inputRowOffsetElements };
        // The gate goes straight into half precision, and the kernels that load ahead read the weights (DispatchAhead); no fp32 [M, K] buffer.
        if (A.DType == DType.Float32 && LoadsAhead(B.DType, p))
        {
            DispatchAhead(C, A, B, p, siluGate: true);
            return;
        }

        // The combined product works the gate out again for every tile of outputs. Once beforehand is a single pass: 1052 rows of [6144x16384] take
        // 228 ms instead of 307 on a Radeon 5700G (2026-12-23).
        if (A.DType == DType.Float32 && M >= 64 && N >= 512 && inputRowOffsetElements == 0 && CanFreeScratch)
        {
            var once = Allocate(TensorShape.D2(M, K));
            SiluGateMul(once, A, M, K);
            Sgemm(C, once, B, M, K, N);
            Free(once);
            return;
        }

        if (A.DType == DType.Float32 && IsQuantGemmDType(B.DType) && K % 256 == 0)
        {
            DispatchQuantGemm(QuantGemmKind.SiluGate, QuantGemmKind.SiluGateHalf, C, A, B, p);
            return;
        }

        if (A.DType == DType.Float32 && B.DType == DType.Float16 && HasShaderFloat16Int8 && Has16BitStorage)
        {
            DispatchTiled(SgemmSiluGateF16Pipeline, C, A, B, p);
            return;
        }

        if (A.DType == DType.Float32 && B.DType == DType.BFloat16 && HasShaderFloat16Int8)
        {
            _sgemmSiluGateBf16WPipeline ??= new ComputePipeline(this, Shaders.SgemmSiluGateBf16W, 3, pushConstantSize: sizeof(SgemmParams));
            DispatchTiled(_sgemmSiluGateBf16WPipeline, C, A, B, p);
            return;
        }

        // Without half precision: the gate and the product one after the other.
        using var gated = Allocate(TensorShape.D2(M, K));
        SiluGateMul(gated, A, M, K);
        Sgemm(C, gated, B, M, K, N, inputRowOffsetElements);
    }

    private ComputePipeline? _headNormRopePipeline;
    private struct HeadNormRopeParams { public uint tokens, heads, dim; public float eps; }

    public void HeadNormRope(Tensor x, Tensor scale, Tensor cos, Tensor sin, int tokens, int heads, int dim, float eps)
    {
        if (tokens < 1 || heads < 1 || dim < 2 || dim % 2 != 0) throw new ArgumentOutOfRangeException(nameof(dim));
        _headNormRopePipeline ??= new ComputePipeline(this, Shaders.HeadNormRope, 4, pushConstantSize: sizeof(HeadNormRopeParams));
        var p = new HeadNormRopeParams { tokens = (uint)tokens, heads = (uint)heads, dim = (uint)dim, eps = eps };
        uint groups = checked((uint)(tokens * heads));
        DispatchOrRecord(_headNormRopePipeline, [GetBuffer(x), GetBuffer(scale), GetBuffer(cos), GetBuffer(sin)],
            Math.Min(groups, RowsPerGroupAxis), &p, (groups + RowsPerGroupAxis - 1) / RowsPerGroupAxis);
    }

    public void QKNorm(Tensor q, Tensor k, Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim, float eps = 1e-5f)
        => QKNorm(q, k, qScale, kScale, nTokens, numHeads, headDim, eps, 0);

    public void QKNorm(Tensor q, Tensor k, Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim, float eps, int startToken)
    {
        _qkNormPipeline ??= new ComputePipeline(this, Shaders.QKNorm, 4, pushConstantSize: sizeof(QKNormParams));
        var p = new QKNormParams
        {
            nTokens = (uint)nTokens,
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            eps = eps,
            startToken = (uint)startToken
        };
        uint groups = (uint)(nTokens * numHeads);
        DispatchOrRecord(_qkNormPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(qScale), GetBuffer(kScale)], groups, &p);
    }

    public void RoPE3D(Tensor q, Tensor k, int numTokens, int numHeads, int headDim, int tDim, int hDim, int wDim, float theta = 10000.0f)
    {
        _rope3dPipeline ??= new ComputePipeline(this, Shaders.RoPE3D, 2, pushConstantSize: sizeof(RoPE3DParams));
        var p = new RoPE3DParams
        {
            numTokens = (uint)numTokens,
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            tDim = (uint)tDim,
            hDim = (uint)hDim,
            wDim = (uint)wDim,
            theta = theta
        };
        uint groups = ((uint)numTokens + 255u) / 256u;
        DispatchOrRecord(_rope3dPipeline, [GetBuffer(q), GetBuffer(k)], groups, &p);
    }

    public void Flux2DRoPE(Tensor q, Tensor k, Tensor cos, Tensor sin, int startToken, int tokenCount, int numHeads, int headDim)
    {
        _flux2DRoPEPipeline ??= new ComputePipeline(this, Shaders.Flux2DRoPE, 4, pushConstantSize: sizeof(Flux2DRoPEParams));
        var p = new Flux2DRoPEParams
        {
            startToken = (uint)startToken,
            tokenCount = (uint)tokenCount,
            numHeads = (uint)numHeads,
            headDim = (uint)headDim
        };
        uint groups = ((uint)(tokenCount * numHeads * (headDim / 2)) + 255u) / 256u;
        DispatchOrRecord(_flux2DRoPEPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(cos), GetBuffer(sin)], groups, &p);
    }

    public void WanQkvSplitNormRoPE(Tensor qkv, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin,
                                     Tensor? normQ, Tensor? normK, int numTokens, int numHeads, int headDim, float eps = 1e-6f)
    {
        _wanQkvSplitNormRoPEPipeline ??= new ComputePipeline(this, Shaders.WanQkvSplitNormRoPE, 8, pushConstantSize: sizeof(WanQkvSplitNormRoPEParams));
        var p = new WanQkvSplitNormRoPEParams
        {
            numTokens = (uint)numTokens,
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            dim = (uint)(numHeads * headDim),
            hasNormQ = normQ is not null ? 1u : 0u,
            hasNormK = normK is not null ? 1u : 0u,
            eps = eps
        };
        var normQBuf = normQ is not null ? GetBuffer(normQ) : GetBuffer(q);
        var normKBuf = normK is not null ? GetBuffer(normK) : GetBuffer(k);
        // One workgroup per TOKEN (not per token*head) -- the shader loops each of its `headDim`
        // threads across all `numHeads` heads so the RMSNorm reduction covers the full dim-length
        // row, matching the CPU's RmsNormHeads scope. See the shader's own 2026-09-14 note.
        uint totalWorkgroups = (uint)numTokens;
        DispatchOrRecord(_wanQkvSplitNormRoPEPipeline,
            [GetBuffer(qkv), GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(cos), GetBuffer(sin), normQBuf, normKBuf],
            totalWorkgroups, &p);
    }

    /// <summary>F5-TTS's/CosyVoice3's real `pe_attn_head` RoPE quirk: rotate only the first
    /// `numRopeHeads` attention heads of Q and K in place, leaving the rest unrotated. See the
    /// shader's own 2026-09-14 doc comment for why this exists (eliminates a 22-round-trip-per-
    /// forward-pass CPU fallback in F5DiTBlock.ForwardGpu).</summary>
    public void PartialHeadRoPE(Tensor q, Tensor k, Tensor cos, Tensor sin, int numTokens, int dim, int headDim, int numRopeHeads)
    {
        _partialHeadRoPEPipeline ??= new ComputePipeline(this, Shaders.PartialHeadRoPE, 4, pushConstantSize: sizeof(PartialHeadRoPEParams));
        var p = new PartialHeadRoPEParams
        {
            numTokens = (uint)numTokens,
            dim = (uint)dim,
            headDim = (uint)headDim,
            numRopeHeads = (uint)numRopeHeads
        };
        uint total = (uint)(numTokens * numRopeHeads * (headDim / 2));
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_partialHeadRoPEPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(cos), GetBuffer(sin)], groups, &p);
    }

    public void RepeatInterleaveHeads(Tensor dst, Tensor src, int nTok, int numKvHeads, int groups, int headDim)
    {
        _repeatInterleaveHeadsPipeline ??= new ComputePipeline(this, Shaders.RepeatInterleaveHeads, 2, pushConstantSize: sizeof(RepeatInterleaveHeadsParams));
        var p = new RepeatInterleaveHeadsParams
        {
            numKvHeads = (uint)numKvHeads,
            groups = (uint)groups,
            headDim = (uint)headDim,
            nTok = (uint)nTok
        };
        uint totalElements = (uint)(nTok * numKvHeads * groups * headDim);
        uint groupsX = (totalElements + 255u) / 256u;
        DispatchOrRecord(_repeatInterleaveHeadsPipeline, [GetBuffer(src), GetBuffer(dst)], groupsX, &p);
    }

    public void PackProjInWindow(Tensor window, Tensor context, Tensor noisy, int t, int outLen, int inCh, int ctxCh, int noisyCh, int patch = 2)
    {
        _packProjInWindowPipeline ??= new ComputePipeline(this, Shaders.PackProjInWindow, 3, pushConstantSize: sizeof(PackProjInWindowParams));
        var p = new PackProjInWindowParams
        {
            t = (uint)t,
            outLen = (uint)outLen,
            inCh = (uint)inCh,
            ctxCh = (uint)ctxCh,
            noisyCh = (uint)noisyCh,
            patchSize = (uint)patch
        };
        uint totalElements = (uint)(outLen * patch * inCh);
        uint groupsX = (totalElements + 255u) / 256u;
        DispatchOrRecord(_packProjInWindowPipeline, [GetBuffer(context), GetBuffer(noisy), GetBuffer(window)], groupsX, &p);
    }

    public void UnpackQkvGqa(Tensor qkv, Tensor q, Tensor k, Tensor v, int nTokens, int qDim, int kvDim)
    {
        _unpackQkvGqaPipeline ??= new ComputePipeline(this, Shaders.UnpackQkvGqa, 4, pushConstantSize: sizeof(UnpackQkvGqaParams));
        var p = new UnpackQkvGqaParams
        {
            nTokens = (uint)nTokens,
            qDim = (uint)qDim,
            kvDim = (uint)kvDim
        };
        uint total = (uint)(nTokens * (qDim + 2 * kvDim));
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_unpackQkvGqaPipeline, [GetBuffer(qkv), GetBuffer(q), GetBuffer(k), GetBuffer(v)], groups, &p);
    }

    public void SwiGluSplit(Tensor output, Tensor gateUp, int nTokens, int ffnDim)
    {
        _swiGluSplitPipeline ??= new ComputePipeline(this, Shaders.SwiGluSplit, 2, pushConstantSize: sizeof(SwiGluSplitParams));
        var p = new SwiGluSplitParams
        {
            nTokens = (uint)nTokens,
            ffnDim = (uint)ffnDim
        };
        uint total = (uint)(nTokens * ffnDim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_swiGluSplitPipeline, [GetBuffer(gateUp), GetBuffer(output)], groups, &p);
    }

    public void Flux2QkvNormRope(Tensor qkv, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin,
                                 Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim,
                                 int dstTokenOffset, float eps = 1e-6f)
    {
        _flux2QkvNormRopePipeline ??= new ComputePipeline(this, Shaders.Flux2QkvNormRope, 8,
            pushConstantSize: sizeof(Flux2QkvNormRopeParams));
        var p = new Flux2QkvNormRopeParams
        {
            nTokens = (uint)nTokens,
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            dim = (uint)(numHeads * headDim),
            dstTokenOffset = (uint)dstTokenOffset,
            eps = eps,
        };
        uint groups = (uint)(nTokens * numHeads);
        DispatchOrRecord(_flux2QkvNormRopePipeline,
            [GetBuffer(qkv), GetBuffer(q), GetBuffer(k), GetBuffer(v),
             GetBuffer(cos), GetBuffer(sin), GetBuffer(qScale), GetBuffer(kScale)],
            groups, &p);
    }

    public void Flux2SingleUnpackNormRope(Tensor lin1, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin,
                                          Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim,
                                          int rowStride, float eps = 1e-6f)
    {
        _flux2SingleUnpackNormRopePipeline ??= new ComputePipeline(this, Shaders.Flux2SingleUnpackNormRope, 8,
            pushConstantSize: sizeof(Flux2SingleUnpackNormRopeParams));
        var p = new Flux2SingleUnpackNormRopeParams
        {
            nTokens = (uint)nTokens,
            numHeads = (uint)numHeads,
            headDim = (uint)headDim,
            dim = (uint)(numHeads * headDim),
            rowStride = (uint)rowStride,
            eps = eps,
        };
        uint groups = (uint)(nTokens * numHeads);
        DispatchOrRecord(_flux2SingleUnpackNormRopePipeline,
            [GetBuffer(lin1), GetBuffer(q), GetBuffer(k), GetBuffer(v),
             GetBuffer(cos), GetBuffer(sin), GetBuffer(qScale), GetBuffer(kScale)],
            groups, &p);
    }

    public void Flux2SingleConcatAttnMlp(Tensor attnOut, Tensor lin1Out, Tensor lin2In,
                                         int nSeq, int dim, int mlpHidden, int rowStride)
    {
        _flux2SingleConcatAttnMlpPipeline ??= new ComputePipeline(this, Shaders.Flux2SingleConcatAttnMlp, 3,
            pushConstantSize: sizeof(Flux2SingleConcatAttnMlpParams));
        var p = new Flux2SingleConcatAttnMlpParams
        {
            nSeq = (uint)nSeq,
            dim = (uint)dim,
            mlpHidden = (uint)mlpHidden,
            rowStride = (uint)rowStride,
        };
        uint outRowWidth = (uint)(dim + mlpHidden);
        uint totalVec4 = (uint)(nSeq * outRowWidth) / 4u;
        uint groups = (totalVec4 + 255u) / 256u;
        DispatchOrRecord(_flux2SingleConcatAttnMlpPipeline,
            [GetBuffer(attnOut), GetBuffer(lin1Out), GetBuffer(lin2In)],
            groups, &p);
    }

    /// <inheritdoc />
    public void FluxQkvBiasNormRope(Tensor product, Tensor bias, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin, Tensor qScale, Tensor kScale,
                                    int nTokens, int numHeads, int headDim, int rowStride, int dstTokenOffset, float eps)
    {
        if (headDim != 128) throw new NotSupportedException($"FluxQkvBiasNormRope is written for heads of 128 values, not {headDim}.");
        _fluxQkvBiasNormRopePipeline ??= new ComputePipeline(this, Shaders.FluxQkvBiasNormRope, 9, pushConstantSize: sizeof(FluxQkvBiasNormRopeParams));
        var p = new FluxQkvBiasNormRopeParams
        {
            nTokens = (uint)nTokens, numHeads = (uint)numHeads, headDim = (uint)headDim, dim = (uint)(numHeads * headDim), rowStride = (uint)rowStride, dstTokenOffset = (uint)dstTokenOffset, eps = eps,
        };
        DispatchOrRecord(_fluxQkvBiasNormRopePipeline,
            [GetBuffer(product), GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(cos), GetBuffer(sin), GetBuffer(qScale), GetBuffer(kScale), GetBuffer(bias)],
            (uint)(nTokens * numHeads), &p);
    }

    /// <inheritdoc />
    public void FluxSingleConcatBiasGelu(Tensor attnOut, Tensor product, Tensor bias, Tensor combined, int nSeq, int dim, int mlpHidden)
    {
        _fluxSingleConcatBiasGeluPipeline ??= new ComputePipeline(this, Shaders.FluxSingleConcatBiasGelu, 4, pushConstantSize: sizeof(FluxSingleConcatBiasGeluParams));
        var p = new FluxSingleConcatBiasGeluParams { nSeq = (uint)nSeq, dim = (uint)dim, mlpHidden = (uint)mlpHidden };
        DispatchOrRecord(_fluxSingleConcatBiasGeluPipeline, [GetBuffer(attnOut), GetBuffer(product), GetBuffer(bias), GetBuffer(combined)],
            ((uint)(nSeq * (dim + mlpHidden)) / 4 + 255u) / 256u, &p);
    }

    /// <inheritdoc />
    public void BiasGeluInPlace(Tensor x, Tensor bias, int rows, int dim)
    {
        _biasGeluInPlacePipeline ??= new ComputePipeline(this, Shaders.BiasGeluInPlace, 2, pushConstantSize: sizeof(BiasGeluParams));
        var p = new BiasGeluParams { rows = (uint)rows, dim = (uint)dim };
        DispatchOrRecord(_biasGeluInPlacePipeline, [GetBuffer(x), GetBuffer(bias)], ((uint)(rows * dim) / 4 + 255u) / 256u, &p);
    }

    public void FluxUnpackQkv(Tensor qkv, Tensor q, Tensor k, Tensor v, int nTokens, int dim, int dstTokenOffset)
    {
        _fluxUnpackQkvPipeline ??= new ComputePipeline(this, Shaders.FluxUnpackQkv, 4, pushConstantSize: sizeof(FluxUnpackQkvParams));
        var p = new FluxUnpackQkvParams
        {
            nTokens = (uint)nTokens,
            dim = (uint)dim,
            dstTokenOffset = (uint)dstTokenOffset
        };
        uint total = (uint)(nTokens * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_fluxUnpackQkvPipeline, [GetBuffer(qkv), GetBuffer(q), GetBuffer(k), GetBuffer(v)], groups, &p);
    }

    public void DiffUnpack5(Tensor src, Tensor q, Tensor k, Tensor v, Tensor qDiff, Tensor kDiff, int nTokens, int dim, int dstTokenOffset = 0)
    {
        _diffUnpack5Pipeline ??= new ComputePipeline(this, Shaders.DiffUnpack5, 6, pushConstantSize: sizeof(FluxUnpackQkvParams));
        var p = new FluxUnpackQkvParams
        {
            nTokens = (uint)nTokens,
            dim = (uint)dim,
            dstTokenOffset = (uint)dstTokenOffset
        };
        uint total = (uint)(nTokens * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_diffUnpack5Pipeline, [GetBuffer(src), GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(qDiff), GetBuffer(kDiff)], groups, &p);
    }

    public void DiffUnpack2(Tensor src, Tensor q, Tensor qDiff, int nTokens, int dim, int dstTokenOffset = 0)
    {
        _diffUnpack2Pipeline ??= new ComputePipeline(this, Shaders.DiffUnpack2, 3, pushConstantSize: sizeof(FluxUnpackQkvParams));
        var p = new FluxUnpackQkvParams
        {
            nTokens = (uint)nTokens,
            dim = (uint)dim,
            dstTokenOffset = (uint)dstTokenOffset
        };
        uint total = (uint)(nTokens * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_diffUnpack2Pipeline, [GetBuffer(src), GetBuffer(q), GetBuffer(qDiff)], groups, &p);
    }

    public void FluxUnpackSingleLin1(Tensor lin1, Tensor q, Tensor k, Tensor v, Tensor mlp, int nSeq, int dim)
    {
        _fluxUnpackSingleLin1Pipeline ??= new ComputePipeline(this, Shaders.FluxUnpackSingleLin1, 5, pushConstantSize: sizeof(FluxUnpackSingleLin1Params));
        var p = new FluxUnpackSingleLin1Params
        {
            nSeq = (uint)nSeq,
            dim = (uint)dim
        };
        uint total = (uint)(nSeq * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_fluxUnpackSingleLin1Pipeline, [GetBuffer(lin1), GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(mlp)], groups, &p);
    }

    public void FluxConcatAttnMlp(Tensor attnOut, Tensor mlp, Tensor combined, int nSeq, int dim)
    {
        _fluxConcatAttnMlpPipeline ??= new ComputePipeline(this, Shaders.FluxConcatAttnMlp, 3, pushConstantSize: sizeof(FluxConcatAttnMlpParams));
        var p = new FluxConcatAttnMlpParams
        {
            nSeq = (uint)nSeq,
            dim = (uint)dim
        };
        uint total = (uint)(nSeq * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_fluxConcatAttnMlpPipeline, [GetBuffer(attnOut), GetBuffer(mlp), GetBuffer(combined)], groups, &p);
    }

    public void FluxConcatTxtImg(Tensor txt, Tensor img, Tensor x, int nTxt, int nImg, int dim)
    {
        _fluxConcatTxtImgPipeline ??= new ComputePipeline(this, Shaders.FluxConcatTxtImg, 3, pushConstantSize: sizeof(FluxConcatTxtImgParams));
        var p = new FluxConcatTxtImgParams
        {
            nTxt = (uint)nTxt,
            nImg = (uint)nImg,
            dim = (uint)dim
        };
        uint total = (uint)((nTxt + nImg) * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_fluxConcatTxtImgPipeline, [GetBuffer(txt), GetBuffer(img), GetBuffer(x)], groups, &p);
    }

    public void FluxSliceImg(Tensor x, Tensor img, int nTxt, int nImg, int dim)
    {
        _fluxSliceImgPipeline ??= new ComputePipeline(this, Shaders.FluxSliceImg, 2, pushConstantSize: sizeof(FluxSliceImgParams));
        var p = new FluxSliceImgParams
        {
            nTxt = (uint)nTxt,
            nImg = (uint)nImg,
            dim = (uint)dim
        };
        uint total = (uint)(nImg * dim);
        uint groups = (total + 255u) / 256u;
        DispatchOrRecord(_fluxSliceImgPipeline, [GetBuffer(x), GetBuffer(img)], groups, &p);
    }

    public void FluxEulerStep(Tensor x, Tensor v, float signDt, int count)
    {
        _fluxEulerStepPipeline ??= new ComputePipeline(this, Shaders.FluxEulerStep, 2, pushConstantSize: sizeof(FluxEulerStepParams));
        var p = new FluxEulerStepParams
        {
            count = (uint)count,
            signDt = signDt
        };
        uint groups = ((uint)count + 255u) / 256u;
        DispatchOrRecord(_fluxEulerStepPipeline, [GetBuffer(x), GetBuffer(v)], groups, &p);
    }

    public void T5MultiHeadAttentionRelBias(Tensor output, Tensor q, Tensor k, Tensor v, Tensor relBias, int qSeq, int kvSeq, int numHeads, int headDim)
    {
        if (headDim != 64)
            throw new ArgumentOutOfRangeException(nameof(headDim), "T5MultiHeadAttentionRelBias shader supports headDim=64.");

        _t5MultiHeadAttentionRelBiasPipeline ??= new ComputePipeline(this, Shaders.T5MultiHeadAttentionRelBias, 5, pushConstantSize: sizeof(T5MultiHeadAttentionRelBiasParams));
        var p = new T5MultiHeadAttentionRelBiasParams
        {
            qSeq = (uint)qSeq,
            kvSeq = (uint)kvSeq,
            numHeads = (uint)numHeads,
            // Real T5 attention is UNSCALED -- T5 omits the standard 1/sqrt(headDim) factor
            // entirely (confirmed directly in the real `transformers` T5Attention source: no
            // division anywhere in `scores = torch.matmul(query_states, key_states.transpose(3,
            // 2))`; see both `Parler/T5Encoder.cs`'s and `Diffusion/TextEncoders/T5Encoder.cs`'s
            // own doc comments, and `Diffusion/TextEncoders/UMT5Encoder.cs` -- Wan's own text
            // encoder). Found 2026-09-14 via a real single-layer GPU-vs-CPU parity test on
            // Parler's T5 encoder (a fresh GPU-residency port, not a pre-existing "proven" path):
            // this dispatch was applying `1/sqrt(headDim)` regardless, silently corrupting every
            // model that calls this shared kernel on the GPU path -- including Wan's own UMT5
            // encoder (`UMT5Encoder.EncodeGpu`, used throughout this session's entire Wan
            // Priority-0 accuracy investigation, docs/081) and FLUX's own T5-XXL GPU residency
            // (docs/071). This bug predates this session's own Wan work and was never caught
            // because no prior GPU-vs-CPU parity test for either T5-XXL or UMT5 checked attention
            // in isolation against the CPU reference at the value level, only end-to-end.
            scale = 1f
        };
        uint groupsX = (uint)((qSeq + 15) / 16);
        DispatchOrRecord(_t5MultiHeadAttentionRelBiasPipeline, [GetBuffer(q), GetBuffer(k), GetBuffer(v), GetBuffer(relBias), GetBuffer(output)], groupsX, &p, 1u, (uint)numHeads);
    }

    // ================================================================
    //  Disposal
    // ================================================================

    // ── Vulkan validation layer support (issue #153, opt-in) ──────────────

    /// <summary>
    /// Build the debug-messenger create-info used both for the pNext chain on
    /// instance creation and for the standalone messenger. Severity is limited to
    /// WARNING + ERROR; all message types are reported.
    /// </summary>
    private static VkDebugUtilsMessengerCreateInfoEXT MakeDebugMessengerCreateInfo() => new()
    {
        messageSeverity = VkDebugUtilsMessageSeverityFlagsEXT.Warning
                        | VkDebugUtilsMessageSeverityFlagsEXT.Error,
        messageType = VkDebugUtilsMessageTypeFlagsEXT.General
                    | VkDebugUtilsMessageTypeFlagsEXT.Validation
                    | VkDebugUtilsMessageTypeFlagsEXT.Performance,
        pfnUserCallback = &DebugCallback,
    };

    /// <summary>
    /// Validation-layer callback. AOT-safe: a <c>[UnmanagedCallersOnly]</c> static method
    /// (no managed delegate to keep alive / GC). Writes WARNING/ERROR lines — including any
    /// named objects involved — to <see cref="Console.Error"/> with a <c>[VK-VALIDATION]</c> prefix.
    /// </summary>
    [System.Runtime.InteropServices.UnmanagedCallersOnly]
    private static uint DebugCallback(
        VkDebugUtilsMessageSeverityFlagsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT messageTypes,
        VkDebugUtilsMessengerCallbackDataEXT* data,
        void* userData)
    {
        // An exception escaping an [UnmanagedCallersOnly] callback fail-fasts the process,
        // so swallow everything. PtrToStringUTF8 decodes the native strings as UTF-8
        // (new string((sbyte*)..) would use the ANSI code page on Windows).
        try
        {
            // Return VK_FALSE (0): the callback does not abort the triggering API call.
            if (data == null) return 0u;

            string sev = severity.HasFlag(VkDebugUtilsMessageSeverityFlagsEXT.Error) ? "ERROR" : "WARNING";
            string msg = data->pMessage != null
                ? System.Runtime.InteropServices.Marshal.PtrToStringUTF8((nint)data->pMessage) ?? "(no message)"
                : "(no message)";
            string idName = data->pMessageIdName != null
                ? System.Runtime.InteropServices.Marshal.PtrToStringUTF8((nint)data->pMessageIdName) ?? ""
                : "";

            Console.Error.WriteLine($"[VK-VALIDATION] {sev} ({messageTypes}) [{idName}] {msg}");

            // Dump any named objects involved (buffer / descriptor set / pipeline / etc.)
            for (uint i = 0; i < data->objectCount; i++)
            {
                VkDebugUtilsObjectNameInfoEXT obj = data->pObjects[i];
                string objName = obj.pObjectName != null
                    ? System.Runtime.InteropServices.Marshal.PtrToStringUTF8((nint)obj.pObjectName) ?? "(unnamed)"
                    : "(unnamed)";
                Console.Error.WriteLine(
                    $"[VK-VALIDATION]   object[{i}] type={obj.objectType} handle=0x{obj.objectHandle:X} name={objName}");
            }
            Console.Error.Flush();
        }
        catch
        {
            // Never let a managed exception cross back into the Vulkan driver.
        }

        return 0u; // VK_FALSE
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _vkd.vkDeviceWaitIdle();
        if (_tsPool.Handle != 0) { _vkd.vkDestroyQueryPool(_tsPool, null); _tsPool = default; }

        // Dispose int8 pipelines deferred by a mid-recording fallback (their fields were nulled,
        // so the per-field disposals below won't cover them). GPU is now idle.
        foreach (var p in _pendingPipelineFrees) p.Dispose();
        _pendingPipelineFrees.Clear();

        lock (_devicePool)
        {
            foreach (var (buffers, _) in _devicePool.Values) while (buffers.Count > 0) buffers.Pop().Dispose();
            _devicePool.Clear();
            _devicePoolBytes = 0;
        }

        // Dispose compute pipelines
        _rmsNormPipeline?.Dispose();
        _rmsNormBatchedPipeline?.Dispose();
        _headNormPipeline?.Dispose();
        _headNormBatchedPipeline?.Dispose();
        _headNormPurePipeline?.Dispose();
        _siluMulPipeline?.Dispose();
        _geluTanhMulPipeline?.Dispose();
        _softcapPipeline?.Dispose();
        _siluPipeline?.Dispose();
        _addInPlacePipeline?.Dispose();
        _addScaledInPlacePipeline?.Dispose();
        _scaleInPlacePipeline?.Dispose();
        _xieluPipeline?.Dispose();
        _ropeFactorsBatchedPipeline?.Dispose();
        _matVecMxfp4Pipeline?.Dispose();
        _matVecQ2KPipeline?.Dispose();
        _matVecIQ4NLPipeline?.Dispose();
        _swigluOaiPipeline?.Dispose();
        _attentionSinksPipeline?.Dispose();
        _clearPipeline?.Dispose();
        _elementwiseMulPipeline?.Dispose();
        _ropePipeline?.Dispose();
        _ropeBatchedPipeline?.Dispose();
        _ropeNeoxPipeline?.Dispose();
        _ropeNeoxBatchedPipeline?.Dispose();
        _ropeNeoxWithFactorsPipeline?.Dispose();
        _ropeNeoxPairPosPipeline?.Dispose();
        _softmaxPipeline?.Dispose();
        _sigmoidPipeline?.Dispose();
        _matVecQ4KPipeline?.Dispose();
        _matVecBatchedQ4KPipeline?.Dispose();
        _matVecBatchedQ4KInt8Pipeline?.Dispose();
        _quantizeQ8_1Pipeline?.Dispose();
        _matVecBatchedQ6KPipeline?.Dispose();
        _matVecBatchedQ6KInt8Pipeline?.Dispose();
        _matVecQ6KPipeline?.Dispose();
        _matVecQ5KPipeline?.Dispose();
        _matVecQ8_0Pipeline?.Dispose();
        _matVecQ4_0Pipeline?.Dispose();
        _matVecF32Pipeline?.Dispose();
        _matVecF16Pipeline?.Dispose();
        _matVecIQ4XSPipeline?.Dispose();
        _matVecIQ3SPipeline?.Dispose();
        _matVecIQ3XXSPipeline?.Dispose();
        _matVecQ3KPipeline?.Dispose();
        _matVecIQ2SPipeline?.Dispose();
        _kvAppendPipeline?.Dispose();
        _attentionPipeline?.Dispose();
        _kvAppendBatchedPipeline?.Dispose();
        _attentionBatchedPipeline?.Dispose();
        _attentionBatchedFlashPipeline?.Dispose();
        _flashPrefillGqa128Pipeline?.Dispose();
        _flashPrefillGqa64Pipeline?.Dispose();
        _flashPrefillGqa256Pipeline?.Dispose();
        _attentionBatchedFlashBf16Pipeline?.Dispose();
        _kvAppendBatchedBf16Pipeline?.Dispose();
        _attentionBatchedBf16Pipeline?.Dispose();
        _kvAppendBatchedQ8Pipeline?.Dispose();
        _attentionBatchedQ8Pipeline?.Dispose();
        _kvAppendBf16Pipeline?.Dispose();
        _attentionBf16Pipeline?.Dispose();
        _kvAppendQ8Pipeline?.Dispose();
        _attentionQ8Pipeline?.Dispose();
        _splitKvPartialPipeline?.Dispose();
        _splitKvPartialBf16Pipeline?.Dispose();
        _splitKvPartialQ8Pipeline?.Dispose();
        _splitKvCombinePipeline?.Dispose();
        _splitKvCombineSinksPipeline?.Dispose();
        _snapKvScorePipeline?.Dispose();
        _kvCompactPipeline?.Dispose();
        _tqRotateQueryPipeline?.Dispose();
        _tqKvAppendPipeline?.Dispose();
        _tqAttentionPipeline?.Dispose();
        _embedLookupPipeline?.Dispose();
        _embedLookupQ4KPipeline?.Dispose();
        _embedLookupQ6KPipeline?.Dispose();
        _embedLookupQ3KPipeline?.Dispose();
        _bufCopyPipeline?.Dispose();
        _sgemmF32Pipeline?.Dispose();
        _sgemmF16Pipeline?.Dispose();
        _sgemmAheadF16Pipeline?.Dispose();
        _sgemmAheadQ4KPipeline?.Dispose();
        _sgemmAheadQ40Pipeline?.Dispose();
        _sgemmAheadQ4KRadeonPipeline?.Dispose();
        _halfInputsPipeline?.Dispose();
        _halfInputsSiluGatePipeline?.Dispose();
        _halfInputsSigmoidGatePipeline?.Dispose();
        _addNormHalfPipeline?.Dispose();
        _sgemmBf16WPipeline?.Dispose();
        _sgemmBf16WFullPipeline?.Dispose();
        _sgemmFp8WPipeline?.Dispose();
        foreach (var qp in _quantGemmPipelines.Values) qp.Dispose();
        _quantGemmPipelines.Clear();
        _sgemmSiluGateF16Pipeline?.Dispose();
        _sgemmSiluGateBf16WPipeline?.Dispose();
        _sgemmBf16Pipeline?.Dispose();
        _sgemmFp8Pipeline?.Dispose();
        _dequantQ5KMPipeline?.Dispose();
        _dequantQ4KMPipeline?.Dispose();
        _gdnConv1dDecodePipeline?.Dispose();
        _gdnL2NormPerHeadPipeline?.Dispose();
        _gdnTileHeadsPipeline?.Dispose();
        _qwen4GdnPreparePipeline?.Dispose();
        _qwen4SelectedGqaPipeline?.Dispose();
        _qwen4SelectedGqaBatchPipeline?.Dispose();
        _qwen4IndexerScoresPipeline?.Dispose();
        _qwen4RouteCombinePipeline?.Dispose();
        _qwen4MoeRoutePipeline?.Dispose();
        _qwen4PleStepPipeline?.Dispose();
        _qwen4PlePrepareBatchPipeline?.Dispose();
        _qwen4PleConvolveBatchPipeline?.Dispose();
        _qwen4HcTransformPipeline?.Dispose();
        _qwen4HcCombinePipeline?.Dispose();
        _gdnRecurrenceDecodePipeline?.Dispose();
        _gdnConv1dDecodeBatchedPipeline?.Dispose();
        _gdnConv1dStateUpdateBatchedPipeline?.Dispose();
        _gdnL2NormPerHeadBatchedPipeline?.Dispose();
        _gdnTileHeadsBatchedPipeline?.Dispose();
        _gdnRecurrenceScanPipeline?.Dispose();
        _gdnConv1dStateCaptureRingPipeline?.Dispose();
        _gdnChunkedPrefillPipeline?.Dispose();
        _ropeNeoxPartialPipeline?.Dispose();
        _splitQgPipeline?.Dispose();
        _ropeNeoxPartialBatchedPipeline?.Dispose();
        _splitQgBatchedPipeline?.Dispose();
        _sigmoidMulInPlacePipeline?.Dispose();
        _conv2dPipeline?.Dispose();
        _conv2dImplicitGemmPipeline?.Dispose();
        _conv2dImplicitGemmF16Pipeline?.Dispose();
        _conv2dImplicitGemmF16B64Pipeline?.Dispose();
        _packPixelsPipeline?.Dispose();
        _turnWeights3x3Pipeline?.Dispose();
        _conv3x3AheadPipeline?.Dispose();
        _conv3x3AheadHalfPipeline?.Dispose();
        _groupNormSiluPipeline?.Dispose();
        _groupNormGpuPipeline?.Dispose();
        _addChannelBroadcastPipeline?.Dispose();
        _addRowBroadcastPipeline?.Dispose();
        _layerNormGpuPipeline?.Dispose();
        _geGluPipeline?.Dispose();
        _permuteChwToHwcPipeline?.Dispose();
        _permuteHwcToChwPipeline?.Dispose();
        _multiHeadAttentionPipeline?.Dispose();
        _multiHeadAttentionTiledPipeline?.Dispose();
        _multiHeadAttentionTiled64FP16Pipeline?.Dispose();
        _multiHeadAttentionTiled64Bc32Pipeline?.Dispose();
        _castF32ToF16Pipeline?.Dispose();
        _multiHeadAttentionTiled40Pipeline?.Dispose();
        _multiHeadAttentionTiled40Br32Pipeline?.Dispose();
        _multiHeadAttentionTiled40Br32SmPipeline?.Dispose();
        _multiHeadAttentionTiled80Pipeline?.Dispose();
        _multiHeadAttentionTiled128Pipeline?.Dispose();
        foreach (var pipelines in new[] { _packHeadsPipelines, _attentionAheadPipelines, _flashAttentionPipelines })
            foreach (var attention in pipelines.Values) attention.Dispose();
        _multiHeadAttentionTiled128FP16Pipeline?.Dispose();
        _adalnModulateDualPipeline?.Dispose();
        _scaleGateAddDualPipeline?.Dispose();
        _multiHeadAttentionTiled160Pipeline?.Dispose();
        _leakyReluPipeline?.Dispose();
        _clampPipeline?.Dispose();
        _catChannelsPipeline?.Dispose();
        _pixelShufflePipeline?.Dispose();
        _pixelUnshufflePipeline?.Dispose();
        _upsample2xPipeline?.Dispose();
        _channelRmsNormPipeline?.Dispose();
        _addUpsampledShortcutPipeline?.Dispose();
        _snakePipeline?.Dispose();
        _widenPipeline?.Dispose();
        _visionPixelShufflePipeline?.Dispose();
        _visionMropePipeline?.Dispose();
        _visionContinuousRopePipeline?.Dispose();
        _visionLayerNormPipeline?.Dispose();
        _visionGeluPipeline?.Dispose();
        _visionQuickGeluPipeline?.Dispose();
        _visionSquaredReluPipeline?.Dispose();
        _adalnModulatePipeline?.Dispose();
        _scaleGateAddPipeline?.Dispose();
        _siluGateMulPipeline?.Dispose();
        _situGateMulPipeline?.Dispose();
        _moveRowsPipeline?.Dispose();
        _qkNormPipeline?.Dispose();
        _headNormRopePipeline?.Dispose();
        _rope3dPipeline?.Dispose();
        _flux2DRoPEPipeline?.Dispose();
        _flux2QkvNormRopePipeline?.Dispose();
        _flux2SingleUnpackNormRopePipeline?.Dispose();
        _flux2SingleConcatAttnMlpPipeline?.Dispose();
        _fluxQkvBiasNormRopePipeline?.Dispose();
        _fluxSingleConcatBiasGeluPipeline?.Dispose();
        _biasGeluInPlacePipeline?.Dispose();
        _fluxUnpackQkvPipeline?.Dispose();
        _diffUnpack5Pipeline?.Dispose();
        _diffUnpack2Pipeline?.Dispose();
        _fluxUnpackSingleLin1Pipeline?.Dispose();
        _fluxConcatAttnMlpPipeline?.Dispose();
        _fluxConcatTxtImgPipeline?.Dispose();
        _fluxSliceImgPipeline?.Dispose();
        _fluxEulerStepPipeline?.Dispose();
        _t5MultiHeadAttentionRelBiasPipeline?.Dispose();
        _wanQkvSplitNormRoPEPipeline?.Dispose();
        _partialHeadRoPEPipeline?.Dispose();
        _repeatInterleaveHeadsPipeline?.Dispose();
        _packProjInWindowPipeline?.Dispose();
        _unpackQkvGqaPipeline?.Dispose();
        _swiGluSplitPipeline?.Dispose();

        _downloadStaging?.Dispose();
        _uploadStaging?.Dispose();
        _asyncStaging?.Dispose();

        // Free all tracked GPU buffers
        foreach (var buf in _buffers.Values)
            buf.Dispose();
        _buffers.Clear();

        _vkd.vkDestroyFence(_fence, null);
        _vkd.vkDestroyFence(_asyncFence, null);
        _vkd.vkDestroyCommandPool(_commandPool, null);
        _vkd.vkDestroyCommandPool(_asyncPool, null);
        _vkd.vkDestroyDevice(null);

        // Tear down the validation messenger (if registered) before the instance.
        if (_validationEnabled && _debugMessenger.IsNotNull)
            _vki.vkDestroyDebugUtilsMessengerEXT(_debugMessenger);

        _vki.vkDestroyInstance(null);
    }
}
