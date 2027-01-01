using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Vulkan hyper-connection residual operations for Qwen4.</summary>
internal sealed unsafe class Qwen4VulkanHc(VulkanBackend gpu, bool roundQ8Activations = false) : IDisposable
{
    private Tensor? _res, _block, _inject, _transformX, _transformW, _transformOut;
    private readonly Qwen4VulkanMixers _projections = new(gpu, 512L * 1024 * 1024, shareProjectionScratch: true, profileName: "hc");
    private float[] _xn = [], _lo = [], _activated = [], _gates = [];
    private float[] _batchInput = [], _batchMixed = [], _batchInject = [], _batchBoth = [];
    private float[] _roundedInput = [];
    private byte[] _quantizedInput = [];
    internal int MixCalls { get; private set; }
    internal int CombinedProjections { get; private set; }

    // GGUF may store down and injection rows in one contiguous tensor.
    private static bool TryCombined(Qwen4ExpTensorRef down, Qwen4ExpTensorRef? inject, int cols, int rank, int hc,
        out Qwen4ExpTensorRef combined)
    {
        combined = default;
        if (inject is not { } j || j.DType != down.DType
            || j.DataPtr != down.DataPtr + down.Info.ByteSize) return false;
        var info = down.Info with { Name = down.Name + "+inject", Dimensions = [cols, checked(rank + hc)] };
        if (info.ByteSize > 512L * 1024 * 1024) return false;
        combined = new Qwen4ExpTensorRef(info.Name, info, down.DataPtr);
        return true;
    }
    private readonly Lock _gate = new();
    private bool _disposed;
    internal int CombineCalls { get; private set; }

    // CPU Q8_0 matvecs quantize each activation row before the dot product. Preserve that
    // rounding when requested while leaving the original values available for HC collapse.
    private ReadOnlySpan<float> ProjectionInput(ReadOnlySpan<float> input, int cols, int tokens, DType type)
    {
        if (type == DType.BFloat16)
        {
            int n = checked(cols * tokens);
            if (_roundedInput.Length < n) _roundedInput = new float[n];
            for (int i = 0; i < n; i++) _roundedInput[i] = Qwen4ExpGatedResidual.RoundToBf16(input[i]);
            return _roundedInput.AsSpan(0, n);
        }
        if (!roundQ8Activations || type != DType.Q8_0) return input;
        if (cols % 32 != 0) throw new ArgumentException("Q8_0 activation width must be divisible by 32.");
        int count = checked(cols * tokens), stride = SimdKernels.Q8_0ScratchBytes(cols);
        if (_roundedInput.Length < count) _roundedInput = new float[count];
        if (_quantizedInput.Length < checked(stride * tokens)) _quantizedInput = new byte[stride * tokens];
        fixed (float* src = input, dst = _roundedInput)
        fixed (byte* scratch = _quantizedInput)
        {
            for (int t = 0; t < tokens; t++)
            {
                byte* row = scratch + t * stride;
                SimdKernels.QuantizeRowToQ8_0(src + t * cols, cols, row);
                for (int b = 0; b < cols / 32; b++)
                {
                    float scale = *(float*)(row + b * 36);
                    sbyte* values = (sbyte*)(row + b * 36 + 4);
                    for (int i = 0; i < 32; i++) dst[t * cols + b * 32 + i] = scale * values[i];
                }
            }
        }
        return _roundedInput.AsSpan(0, count);
    }

    private Tensor Ensure(ref Tensor? tensor, int n)
    {
        if (tensor != null && tensor.ElementCount >= n) return tensor;
        if (tensor != null) gpu.Free(tensor);
        return tensor = gpu.Allocate(TensorShape.D1(n), exact: true);
    }

    private void Transform(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, Span<float> output,
        int width, int hc, int mode, float eps, int tokens = 1)
    {
        var xt = Ensure(ref _transformX, x.Length);
        var wt = Ensure(ref _transformW, Math.Max(1, weight.Length));
        var ot = Ensure(ref _transformOut, output.Length);
        gpu.UploadInto(xt, x);
        if (!weight.IsEmpty) gpu.UploadInto(wt, weight);
        gpu.Qwen4HcTransform(xt, wt, ot, width, hc, tokens, mode, eps);
        gpu.Download(ot, output);
    }

    /// <summary>Runs the Qwen4 HC norm, projections, gates and stream collapse on Vulkan.</summary>
    public bool TryMix(ReadOnlySpan<float> residual, ReadOnlySpan<float> norm, Qwen4ExpTensorRef down,
        Qwen4ExpTensorRef up, Qwen4ExpTensorRef? injectWeight, Span<float> mixed, Span<float> inject,
        int hc, int width, int rank, float eps)
    {
        int full = checked(hc * width);
        static bool Shape(Qwen4ExpTensorRef w, int cols, int rows) =>
            w.DType is DType.Q8_0 or DType.BFloat16 && w.Info.Dimensions.Length == 2
            && w.Info.Dimensions[0] == cols && w.Info.Dimensions[1] == rows
            && w.Info.ByteSize <= 512L * 1024 * 1024;
        if (hc < 1 || width < 1 || rank < 1 || residual.Length < full || norm.Length < full || mixed.Length < width
            || !Shape(down, full, rank) || !Shape(up, rank, full)
            || (injectWeight is { } iw && (inject.Length < hc || !Shape(iw, full, hc)))) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_xn.Length < full) { _xn = new float[full]; _gates = new float[full]; }
            if (_lo.Length < checked(rank + hc)) _lo = new float[rank + hc];
            if (_activated.Length < rank) _activated = new float[rank];
            Transform(residual[..full], norm[..full], _xn.AsSpan(0, full), width, hc, 0, eps);
            var projectedInput = ProjectionInput(_xn.AsSpan(0, full), full, 1, down.DType);
            if (TryCombined(down, injectWeight, full, rank, hc, out var combined))
            {
                if (!_projections.TryProject(combined, projectedInput, _lo.AsSpan(0, rank + hc))) return false;
                _lo.AsSpan(rank, hc).CopyTo(inject);
                CombinedProjections++;
            }
            else
            {
                if (!_projections.TryProject(down, projectedInput, _lo.AsSpan(0, rank))) return false;
                if (injectWeight is { } w)
                {
                    var injectInput = w.DType == down.DType ? projectedInput
                        : ProjectionInput(_xn.AsSpan(0, full), full, 1, w.DType);
                    if (!_projections.TryProject(w, injectInput, inject[..hc])) return false;
                }
            }
            Transform(_lo.AsSpan(0, rank), ReadOnlySpan<float>.Empty, _activated.AsSpan(0, rank), rank, hc, 1, eps);
            if (!_projections.TryProject(up, ProjectionInput(_activated.AsSpan(0, rank), rank, 1, up.DType), _gates.AsSpan(0, full))) return false;
            Transform(_xn.AsSpan(0, full), _gates.AsSpan(0, full), mixed[..width], width, hc, 2, eps);
            MixCalls++;
            return true;
        }
    }

    /// <summary>Runs prefill HC mixes in bounded token tiles, sharing the weight uploads.</summary>
    public bool TryMixBatch(float[] residual, ReadOnlySpan<float> norm, Qwen4ExpTensorRef down,
        Qwen4ExpTensorRef up, Qwen4ExpTensorRef? injectWeight, float[] mixed, float[] inject,
        int tokens, int hc, int width, int rank, float eps)
    {
        static bool Shape(Qwen4ExpTensorRef w, int cols, int rows) =>
            w.DType is DType.Q8_0 or DType.BFloat16 && w.Info.Dimensions.Length == 2
            && w.Info.Dimensions[0] == cols && w.Info.Dimensions[1] == rows
            && w.Info.ByteSize <= 512L * 1024 * 1024;
        if (tokens < 2 || hc < 1 || width < 1 || rank < 1) return false;
        int full = checked(hc * width);
        if (residual.Length < checked(tokens * full) || norm.Length < full || mixed.Length < checked(tokens * width)
            || !Shape(down, full, rank) || !Shape(up, rank, full)
            || (injectWeight is { } iw && (inject.Length < checked(tokens * hc) || !Shape(iw, full, hc)))) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            const int tile = 16;
            int capacity = Math.Min(tile, tokens);
            static void Grow(ref float[] a, int n) { if (a.Length < n) a = new float[n]; }
            Grow(ref _batchInput, checked(capacity * full)); Grow(ref _xn, checked(capacity * full));
            Grow(ref _gates, checked(capacity * full)); Grow(ref _lo, checked(capacity * rank));
            Grow(ref _activated, checked(capacity * rank)); Grow(ref _batchMixed, checked(capacity * width));
            Grow(ref _batchInject, checked(capacity * hc));
            bool Project(Qwen4ExpTensorRef w, float[] input, float[] output, int count, int cols, int rows, bool reuseInput = false)
            {
                if (w.DType == DType.BFloat16 || (roundQ8Activations && w.DType == DType.Q8_0))
                {
                    if (!reuseInput) ProjectionInput(input.AsSpan(0, count * cols), cols, count, w.DType);
                    input = _roundedInput;
                }
                if (_projections.TryProjectBatch(w, input, output, count, cols, rows)) return true;
                for (int t = 0; t < count; t++)
                    if (!_projections.TryProject(w, input.AsSpan(t * cols, cols), output.AsSpan(t * rows, rows))) return false;
                return true;
            }
            for (int start = 0; start < tokens; start += tile)
            {
                int count = Math.Min(tile, tokens - start);
                residual.AsSpan(start * full, count * full).CopyTo(_batchInput);
                Transform(_batchInput.AsSpan(0, count * full), norm[..full], _xn.AsSpan(0, count * full), width, hc, 0, eps, count);
                if (TryCombined(down, injectWeight, full, rank, hc, out var combined))
                {
                    Grow(ref _batchBoth, checked(capacity * (rank + hc)));
                    if (!Project(combined, _xn, _batchBoth, count, full, rank + hc)) return false;
                    for (int t = 0; t < count; t++)
                    {
                        _batchBoth.AsSpan(t * (rank + hc), rank).CopyTo(_lo.AsSpan(t * rank));
                        _batchBoth.AsSpan(t * (rank + hc) + rank, hc).CopyTo(_batchInject.AsSpan(t * hc));
                    }
                    CombinedProjections++;
                }
                else
                {
                    if (!Project(down, _xn, _lo, count, full, rank)) return false;
                    if (injectWeight is { } w && !Project(w, _xn, _batchInject, count, full, hc, reuseInput: w.DType == down.DType)) return false;
                }
                Transform(_lo.AsSpan(0, count * rank), ReadOnlySpan<float>.Empty, _activated.AsSpan(0, count * rank), rank, hc, 1, eps, count);
                if (!Project(up, _activated, _gates, count, rank, full)) return false;
                Transform(_xn.AsSpan(0, count * full), _gates.AsSpan(0, count * full), _batchMixed.AsSpan(0, count * width), width, hc, 2, eps, count);
                _batchMixed.AsSpan(0, count * width).CopyTo(mixed.AsSpan(start * width));
                if (injectWeight != null) _batchInject.AsSpan(0, count * hc).CopyTo(inject.AsSpan(start * hc));
                MixCalls += count;
            }
            return true;
        }
    }

    public void Combine(Span<float> residual, ReadOnlySpan<float> block, ReadOnlySpan<float> inject,
        int hc, int width, int tokens)
    {
        int r = checked(tokens * hc * width), b = checked(tokens * width), j = checked(tokens * hc);
        if (hc < 1 || width < 1 || tokens < 1 || residual.Length < r || block.Length < b || inject.Length < j)
            throw new ArgumentException("Qwen4 HC combine shape mismatch.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Tensor Ensure(ref Tensor? tensor, int n)
            {
                if (tensor != null && tensor.ElementCount >= n) return tensor;
                if (tensor != null) gpu.Free(tensor);
                return tensor = gpu.Allocate(TensorShape.D1(n), exact: true);
            }
            var rt = Ensure(ref _res, r); var bt = Ensure(ref _block, b); var it = Ensure(ref _inject, j);
            gpu.UploadInto(rt, residual[..r]); gpu.UploadInto(bt, block[..b]); gpu.UploadInto(it, inject[..j]);
            gpu.Qwen4HcCombine(rt, bt, it, width, hc, tokens);
            gpu.Download(rt, residual[..r]);
            CombineCalls++;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _projections.Dispose();
            foreach (var t in new[] { _res, _block, _inject, _transformX, _transformW, _transformOut }) if (t != null) gpu.Free(t);
            _res = _block = _inject = null;
        }
    }
}
