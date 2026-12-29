using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>Bounded, lazy Q4_Kx8 cache for routed gate prefill matrices.</summary>
internal sealed unsafe class Qwen4RepackedGateCache : IDisposable
{
    private sealed class Entry(nint pointer, long bytes, GgufPrivateView? view)
    {
        internal readonly nint Pointer = pointer;
        internal readonly long Bytes = bytes;
        internal readonly GgufPrivateView? View = view;
        internal int Users;
        internal long LastUse;
        internal void Free()
        {
            if (View is not null) View.Dispose();
            else NativeMemory.AlignedFree((void*)Pointer);
        }
    }

    private readonly GgufModel? _model;
    private readonly bool _cow;
    private readonly long _budget;
    private readonly Lock _gate = new();
    private readonly Dictionary<nint, Entry> _entries = [];
    private long _bytes, _clock;
    private bool _disposed;

    internal Qwen4RepackedGateCache(GgufModel? model, bool cow, long budget)
    {
        if (cow && model is null) throw new NotSupportedException("Copy-on-write repacking requires a GGUF source.");
        _model = model;
        _cow = cow;
        _budget = budget > 0 ? budget : throw new ArgumentOutOfRangeException(nameof(budget));
    }

    internal static Qwen4RepackedGateCache? FromEnvironment(IModelTensorSource model)
    {
        string? mode = Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK");
        if (mode is null or "" or "0") return null;
        if (mode is not ("1" or "copy" or "cow"))
            throw new InvalidOperationException("STINGRAY_Q4E_Q4K_REPACK must be 0, 1, copy, or cow.");
        return new(model as GgufModel, mode == "cow", 512L * 1024 * 1024);
    }

    internal bool TryMultiply(Qwen4ExpTensorRef tensor, int expert, int rowOffset, int rows, int cols,
        float[] input, float[] output, int tokens, bool q8k = false)
    {
        if (tensor.DType != DType.Q4_K || tokens < 1 || !SimdKernels.CanRepackQ4Kx8(rows, cols)) return false;
        int totalRows = (int)tensor.Info.Dimensions[1];
        if (expert < 0 || tensor.Info.Dimensions.Length < 3 || expert >= tensor.Info.Dimensions[2]
            || rowOffset < 0 || rowOffset > totalRows - rows) return false;
        long rowBytes = (long)(cols / 256) * 144;
        long offset = checked(((long)expert * totalRows + rowOffset) * rowBytes);
        byte* source = tensor.DataPtr + offset;
        long bytes = SimdKernels.Q4Kx8PackedBytes(rows, cols);
        if (bytes > _budget) return false;
        Entry entry;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_entries.TryGetValue((nint)source, out entry!))
            {
                while (_bytes + bytes > _budget)
                {
                    var victim = _entries.Where(p => p.Value.Users == 0).OrderBy(p => p.Value.LastUse).FirstOrDefault();
                    if (victim.Value is null) return false;
                    _entries.Remove(victim.Key);
                    _bytes -= victim.Value.Bytes;
                    victim.Value.Free();
                }
                GgufPrivateView? view = null;
                byte* packed = null;
                try
                {
                    if (_cow)
                    {
                        long baseOffset = source - _model!.GetTensorDataPtr(tensor.Info);
                        // The CPU packed format expands scales to floats. A private view can
                        // use adjacent file pages as backing without changing the file.
                        long viewOffset = Math.Min(baseOffset, tensor.Info.ByteSize - bytes);
                        if (viewOffset < 0) return false;
                        view = _model.MapTensorCopyOnWrite(tensor.Info, viewOffset, bytes);
                        packed = view.Pointer;
                    }
                    else
                    {
                        packed = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64);
                        if (packed == null) throw new OutOfMemoryException();
                    }
                    int blocks = cols / 256;
                    for (int g = 0; g < rows / 8; g++)
                        SimdKernels.RepackQ4K8Rows(source + (long)g * 8 * rowBytes,
                            packed + (long)g * blocks * SimdKernels.Q4Kx8BlockBytes, blocks, rowBytes);
                    entry = new((nint)packed, bytes, view);
                    _entries.Add((nint)source, entry);
                    _bytes += bytes;
                }
                catch
                {
                    if (view is not null) view.Dispose();
                    else if (packed != null) NativeMemory.AlignedFree(packed);
                    throw;
                }
            }
            entry.Users++;
            entry.LastUse = ++_clock;
        }
        try
        {
            fixed (float* x = input, y = output)
                return q8k
                    ? RepackedGemmPath2.TryMatMulBatched(y, (byte*)entry.Pointer, x, tokens, rows, cols)
                    : SimdKernels.TryMatMulBatchedQ4Kx8Q8KS(y, (byte*)entry.Pointer, x, tokens, rows, cols);
        }
        finally { lock (_gate) entry.Users--; }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            if (_entries.Values.Any(e => e.Users != 0)) throw new InvalidOperationException("Repacked gate cache is in use.");
            _disposed = true;
            foreach (var entry in _entries.Values) entry.Free();
            _entries.Clear();
            _bytes = 0;
        }
    }
}
