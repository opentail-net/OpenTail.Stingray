using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Engine;

/// <summary>Owns optional Q4_0 copies of selected Qwen4 weights for the lifetime of a model.</summary>
internal sealed unsafe class Qwen4ExpReducedWeights : IDisposable
{
    private readonly List<nint> _buffers = [];
    private bool _disposed;

    public Qwen4ExpTensorSet ApplyConfigured(Qwen4ExpTensorSet source)
    {
        string? setting = Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4_WEIGHTS");
        if (setting is null or "" or "0") return source;
        if (setting is not ("gdn" or "output" or "all"))
            throw new InvalidOperationException("STINGRAY_Q4E_Q4_WEIGHTS must be gdn, output, all, or 0.");
        return Apply(source, setting is "gdn" or "all", setting is "output" or "all");
    }

    public Qwen4ExpTensorSet Apply(Qwen4ExpTensorSet source, bool gdn, bool output)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layers = new List<Qwen4ExpLayerTensors>(source.Layers.Count);
        foreach (var original in source.Layers)
        {
            var layer = original.ShallowCopy();
            if (gdn && layer.IsRecurrent)
            {
                layer.AttnQkv = Reduce(layer.AttnQkv);
                layer.AttnGate = Reduce(layer.AttnGate);
                layer.SsmOut = Reduce(layer.SsmOut);
            }
            layers.Add(layer);
        }
        return new Qwen4ExpTensorSet(source.TokEmbd, output ? Reduce(source.Output)!.Value : source.Output,
            source.HcHeadNorm, source.HcHeadDown, source.HcHeadUp, source.PerLayerTokEmbd, layers);
    }

    private Qwen4ExpTensorRef? Reduce(Qwen4ExpTensorRef? tensor)
    {
        if (tensor is not { } t || t.DType != DType.Q8_0 || t.Info.Dimensions.Length != 2) return tensor;
        long cols = t.Info.Dimensions[0], rows = t.Info.Dimensions[1];
        if (cols <= 0 || rows <= 0 || cols % 32 != 0) return tensor;
        long blocks = checked(cols / 32 * rows);
        byte* data = (byte*)NativeMemory.Alloc(checked((nuint)(blocks * 18)));
        try
        {
            for (long i = 0; i < blocks; i++)
                QuantizeBlock(new ReadOnlySpan<byte>(t.DataPtr + i * 34, 34), new Span<byte>(data + i * 18, 18));
            _buffers.Add((nint)data);
        }
        catch
        {
            NativeMemory.Free(data);
            throw;
        }
        var info = t.Info with { DType = DType.Q4_0 };
        return new Qwen4ExpTensorRef(t.Name, info, data);
    }

    /// <summary>Converts one stored Q8_0 block to the GGML Q4_0 block format.</summary>
    internal static void QuantizeBlock(ReadOnlySpan<byte> source, Span<byte> destination)
    {
        if (source.Length != 34 || destination.Length != 18) throw new ArgumentException("Invalid block size.");
        float scale = (float)BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(source));
        int peak = 0;
        for (int i = 0; i < 32; i++)
        {
            int value = (sbyte)source[i + 2];
            if (Math.Abs(value) > Math.Abs(peak)) peak = value;
        }
        float d = peak == 0 ? 0 : -(scale * peak) / 8;
        BitConverter.TryWriteBytes(destination, BitConverter.HalfToUInt16Bits((Half)d));
        float inverse = d == 0 ? 0 : 1 / d;
        for (int i = 0; i < 16; i++)
        {
            int lo = Math.Clamp((int)(scale * (sbyte)source[2 + i] * inverse + 8.5f), 0, 15);
            int hi = Math.Clamp((int)(scale * (sbyte)source[18 + i] * inverse + 8.5f), 0, 15);
            destination[i + 2] = (byte)(lo | hi << 4);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (nint buffer in _buffers) NativeMemory.Free((void*)buffer);
        _buffers.Clear();
    }
}
