using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using System.Diagnostics;

namespace OpenTail.Stingray.Engine;

/// <summary>Bounded Vulkan cache of the three projections for each routed Qwen4 expert.</summary>
internal sealed unsafe class Qwen4VulkanExperts(VulkanBackend gpu, int capacity = Qwen4VulkanExperts.DefaultCapacity,
    bool layerAware = true, bool batchPairs = true, bool deviceActivation = false) : IDisposable
{
    internal const int DefaultCapacity = 384;
    private sealed class Entry(Qwen4VulkanProjection gate, Qwen4VulkanProjection up, Qwen4VulkanProjection down, long weightBytes) : IDisposable
    {
        public readonly Qwen4VulkanProjection Gate = gate, Up = up, Down = down;
        public readonly long WeightBytes = weightBytes;
        public bool CanReload(Qwen4ExpTensorRef g, Qwen4ExpTensorRef u, Qwen4ExpTensorRef d) =>
            Gate.CanReload(g) && Up.CanReload(u) && Down.CanReload(d);
        public void Reload(Qwen4ExpTensorRef g, Qwen4ExpTensorRef u, Qwen4ExpTensorRef d)
        {
            Gate.Reload(g); Up.Reload(u); Down.Reload(d);
        }
        public void Dispose() { Down.Dispose(); Up.Dispose(); Gate.Dispose(); }
    }

    private readonly Dictionary<(int Layer, int Expert), Entry> _entries = [];
    private readonly Qwen4ExpertCachePolicy _policy = new();
    private readonly Qwen4VulkanProjectionScratch _scratch = new(gpu, batchPairs);
    private readonly Lock _gate = new();
    private bool _disposed;
    private long _hits, _misses, _evictions, _uploadedWeightBytes, _weightBufferReuses;
    private long _allocationTicks, _reloadTicks;
    private static readonly bool ProfileEnabled = Environment.GetEnvironmentVariable("STINGRAY_Q4E_PROFILE") == "1";
    internal (double AllocationMs, double ReloadMs) WeightSetupTimes
    {
        get { lock (_gate) return (Stopwatch.GetElapsedTime(0, _allocationTicks).TotalMilliseconds,
            Stopwatch.GetElapsedTime(0, _reloadTicks).TotalMilliseconds); }
    }
    internal Action<int, int>? TraceExpert { get; init; }
    internal long WeightBufferReuses { get { lock (_gate) return _weightBufferReuses; } }

    /// <summary>Logical bytes of resident expert weights, excluding scratch and driver overhead.</summary>
    internal long ResidentWeightBytes
    {
        get { lock (_gate) return _entries.Values.Sum(entry => entry.WeightBytes); }
    }

    internal void WriteProfile(TextWriter writer)
    {
        lock (_gate) WriteProfileLocked(writer);
    }

    private void WriteProfileLocked(TextWriter writer)
    {
        long resident = _entries.Values.Sum(entry => entry.WeightBytes);
        double allocationMs = Stopwatch.GetElapsedTime(0, _allocationTicks).TotalMilliseconds;
        double reloadMs = Stopwatch.GetElapsedTime(0, _reloadTicks).TotalMilliseconds;
        writer.WriteLine($"[q4e-vulkan-experts] entries={_entries.Count} hits={_hits} misses={_misses} " +
            $"evictions={_evictions} bufferReuses={_weightBufferReuses} residentWeightBytes={resident} " +
            $"uploadedWeightBytes={_uploadedWeightBytes} sharedProjectionScratchBytes={_scratch.LogicalBytes} " +
            $"allocationSetupMs={allocationMs:F1} reloadSetupMs={reloadMs:F1} " +
            "(logical weights and shared projection scratch only; setup includes upload)");
    }

    internal (long Hits, long Misses, long Evictions, long UploadedWeightBytes, int Entries) CacheStats
    {
        get { lock (_gate) return (_hits, _misses, _evictions, _uploadedWeightBytes, _entries.Count); }
    }

    internal static bool Supports(DType type) => type is DType.Float32 or DType.Float16 or DType.BFloat16 or DType.Q8_0
        or DType.Q4_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K;

    internal static Qwen4ExpTensorRef Slice(Qwen4ExpTensorRef tensor, int expert, int row, int rows)
    {
        int cols = checked((int)tensor.Info.Dimensions[0]);
        long rowBytes = DTypeInfo.ByteSize(cols, tensor.DType);
        int allRows = checked((int)tensor.Info.Dimensions[1]);
        byte* ptr = tensor.DataPtr + ((long)expert * allRows + row) * rowBytes;
        var info = tensor.Info with { NDimensions = 2, Dimensions = [cols, rows] };
        return new Qwen4ExpTensorRef(tensor.Name, info, ptr);
    }

    private Entry Get(Qwen4ExpLayerTensors layer, int expert, int intermediate, int embed, bool separate,
        ReadOnlySpan<int> routed)
    {
        TraceExpert?.Invoke(layer.LayerIndex, expert);
        var key = (layer.LayerIndex, expert);
        if (_entries.TryGetValue(key, out var found))
        {
            _hits++;
            _policy.Touch(key);
            return found;
        }
        _misses++;
        var gate = Slice(separate ? layer.FfnGateExps!.Value : layer.FfnGateUpExps!.Value, expert, 0, intermediate);
        var up = Slice(separate ? layer.FfnUpExps!.Value : layer.FfnGateUpExps!.Value, expert, separate ? 0 : intermediate, intermediate);
        var down = Slice(layer.FfnDownExps!.Value, expert, 0, embed);
        Entry? reusable = null;
        if (_entries.Count >= Math.Max(1, capacity))
        {
            var victim = _policy.SelectVictim(layer.LayerIndex, routed, layerAware);
            var entry = _entries[victim];
            _entries.Remove(victim);
            _policy.Remove(victim);
            if (entry.CanReload(gate, up, down)) reusable = entry;
            else entry.Dispose();
            _evictions++;
        }
        if (reusable is not null)
        {
            try
            {
                long started = ProfileEnabled ? Stopwatch.GetTimestamp() : 0;
                reusable.Reload(gate, up, down);
                if (ProfileEnabled) _reloadTicks += Stopwatch.GetTimestamp() - started;
                _entries.Add(key, reusable);
                _policy.Add(key);
                _weightBufferReuses++;
                _uploadedWeightBytes += gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize;
                return reusable;
            }
            catch { reusable.Dispose(); throw; }
        }
        long weightBytes = checked(gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize);
        long allocationStarted = ProfileEnabled ? Stopwatch.GetTimestamp() : 0;
        var g = new Qwen4VulkanProjection(gpu, gate, _scratch);
        Qwen4VulkanProjection? u = null;
        try
        {
            u = new Qwen4VulkanProjection(gpu, up, _scratch);
            var d = new Qwen4VulkanProjection(gpu, down, _scratch);
            var entry = new Entry(g, u, d, weightBytes);
            _entries.Add(key, entry);
            _policy.Add(key);
            _uploadedWeightBytes += gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize;
            if (ProfileEnabled) _allocationTicks += Stopwatch.GetTimestamp() - allocationStarted;
            return entry;
        }
        catch { u?.Dispose(); g.Dispose(); throw; }
    }

    public void Run(Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, Span<float> output,
        ReadOnlySpan<int> indices, ReadOnlySpan<float> weights, int intermediate, bool separate,
        Span<float> gate, Span<float> up, Span<float> down, bool reuseRoutedInput = true)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            bool inputResident = false;
            for (int k = 0; k < indices.Length; k++)
            {
                Entry entry = Get(layer, indices[k], intermediate, input.Length, separate, indices);
                if (deviceActivation && entry.Gate.TryRoutedDeviceActivation(entry.Up, entry.Down, input, down, inputResident))
                {
                    inputResident = reuseRoutedInput;
                    System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(down, weights[k], output, output);
                    continue;
                }
                bool paired = entry.Gate.TryProjectPair(entry.Up, input, gate, up, inputAlreadyUploaded: inputResident);
                if (!paired)
                {
                    entry.Gate.Project(input, gate);
                    entry.Up.Project(input, up);
                }
                for (int i = 0; i < intermediate; i++)
                {
                    float g = gate[i];
                    gate[i] = g / (1 + MathF.Exp(-g)) * up[i];
                }
                entry.Down.Project(gate, down);
                // Down normally uses the transposed shape and a different workspace. A square
                // projection can overwrite the input, so upload again on the next expert then.
                inputResident = reuseRoutedInput && paired && !entry.Gate.SharesInputWorkspace(entry.Down);
                System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(down, weights[k], output, output);
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            if (_misses > 0 && ProfileEnabled)
                WriteProfileLocked(Console.Error);
            foreach (var entry in _entries.Values) entry.Dispose();
            _policy.Clear();
            _entries.Clear();
            _scratch.Dispose();
        }
    }
}
