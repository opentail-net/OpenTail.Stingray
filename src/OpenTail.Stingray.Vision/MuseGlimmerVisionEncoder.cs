// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Adapted from TensorSharp's MuseGlimmerVisionTower under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Vision;

/// <summary>CPU Muse-Glimmer vision tower and adapter. Inputs are normalized CHW frames.</summary>
internal sealed unsafe class MuseGlimmerVisionEncoder : IDisposable
{
    private const int Hidden = 1536, Heads = 16, HeadDim = Hidden / Heads;
    private const int Ffn = 8960, Layers = 50, Patch = 14, Merge = 2, PositionSide = 32;
    private const int Adapter = 4096, Projection = 6656, PatchValues = 3 * Patch * Patch;
    private const float Eps = 1e-5f, Theta = 10000f;
    private readonly GgufModel _model;
    private readonly VisionTensorRef _patch0, _patch1, _preW, _preB, _postW, _postB, _mm0, _mm1, _mm2;
    private readonly float[] _positions;
    private readonly Block[] _blocks;
    private bool _disposed;

    private sealed record Block(VisionTensorRef Ln1W, VisionTensorRef Ln1B, VisionTensorRef Ln2W, VisionTensorRef Ln2B,
        VisionTensorRef Q, VisionTensorRef QB, VisionTensorRef K, VisionTensorRef KB, VisionTensorRef V, VisionTensorRef VB,
        VisionTensorRef Out, VisionTensorRef OutB, VisionTensorRef Up, VisionTensorRef UpB, VisionTensorRef Down, VisionTensorRef DownB);

    public int ProjectionDimension => Projection;
    public bool SupportsVideo { get; }

    private MuseGlimmerVisionEncoder(GgufModel model)
    {
        _model = model;
        string type = model.GetMetadata("clip.vision.projector_type", model.GetMetadata("clip.projector_type", ""));
        SupportsVideo = type == "muse-glimmer-1.5";
        if ((!SupportsVideo && type != "muse-glimmer") || !model.GetMetadata("clip.has_vision_encoder", false))
            throw new NotSupportedException("The mmproj is not a Muse-Glimmer vision projector.");
        Check("clip.vision.patch_size", Patch);
        Check("clip.vision.spatial_merge_size", Merge);
        Check("clip.vision.embedding_length", Hidden);
        Check("clip.vision.feed_forward_length", Ffn);
        Check("clip.vision.block_count", Layers);
        Check("clip.vision.attention.head_count", Heads);
        Check("clip.vision.projection_dim", Projection);
        float eps = model.GetMetadata("clip.vision.attention.layer_norm_epsilon", 0f);
        if (Math.Abs(eps - Eps) > 1e-9f || !float.IsFinite(eps))
            throw new NotSupportedException("Unsupported Muse-Glimmer normalization epsilon.");
        CheckRgb("clip.vision.image_mean");
        CheckRgb("clip.vision.image_std");

        _patch0 = Weight("v.patch_embd.weight", Patch, Patch, 3, Hidden);
        if (SupportsVideo) _patch1 = Weight("v.patch_embd.weight.1", Patch, Patch, 3, Hidden);
        else if (model.FindTensor("v.patch_embd.weight.1").HasValue)
            throw new InvalidDataException("A folded Muse-Glimmer projector cannot have a second patch kernel.");
        _positions = VisionOps.DequantizeToFloat32(Weight("v.position_embd.weight", Hidden, PositionSide * PositionSide));
        _preW = Vector("v.pre_ln.weight", Hidden); _preB = Vector("v.pre_ln.bias", Hidden);
        _postW = Vector("v.post_ln.weight", Hidden); _postB = Vector("v.post_ln.bias", Hidden);
        _mm0 = Weight("mm.0.weight", Hidden * Merge * Merge, Adapter);
        _mm1 = Weight("mm.1.weight", Adapter, Adapter);
        _mm2 = Weight("mm.2.weight", Adapter, Projection);
        _blocks = new Block[Layers];
        for (int i = 0; i < Layers; i++)
        {
            string p = $"v.blk.{i}.";
            _blocks[i] = new(Vector(p + "ln1.weight", Hidden), Vector(p + "ln1.bias", Hidden),
                Vector(p + "ln2.weight", Hidden), Vector(p + "ln2.bias", Hidden),
                Weight(p + "attn_q.weight", Hidden, Hidden), Vector(p + "attn_q.bias", Hidden),
                Weight(p + "attn_k.weight", Hidden, Hidden), Vector(p + "attn_k.bias", Hidden),
                Weight(p + "attn_v.weight", Hidden, Hidden), Vector(p + "attn_v.bias", Hidden),
                Weight(p + "attn_out.weight", Hidden, Hidden), Vector(p + "attn_out.bias", Hidden),
                Weight(p + "ffn_up.weight", Hidden, Ffn), Vector(p + "ffn_up.bias", Ffn),
                Weight(p + "ffn_down.weight", Ffn, Hidden), Vector(p + "ffn_down.bias", Hidden));
        }
    }

    public static MuseGlimmerVisionEncoder Open(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var model = GgufModel.Open(path);
        try { return new(model); }
        catch { model.Dispose(); throw; }
    }

    public float[] Forward(ReadOnlySpan<float> chw, int width, int height) => Encode(chw, default, width, height, false);

    public float[] ForwardPair(ReadOnlySpan<float> first, ReadOnlySpan<float> second, int width, int height) =>
        ForwardVideoPair(first, second, width, height);

    public float[] ForwardVideoPair(ReadOnlySpan<float> first, ReadOnlySpan<float> second, int width, int height)
    {
        if (!SupportsVideo) throw new NotSupportedException("Muse-Glimmer 1.0 has no verified video lane.");
        return Encode(first, second, width, height, true);
    }

    private float[] Encode(ReadOnlySpan<float> first, ReadOnlySpan<float> second, int width, int height, bool video)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int unit = Patch * Merge * (video ? 2 : 1);
        if (width < unit || height < unit || width % unit != 0 || height % unit != 0 ||
            first.Length != checked(3 * width * height) || (video && second.Length != first.Length))
            throw new ArgumentException($"Muse-Glimmer expects {unit}-aligned normalized CHW frames.");
        int gw = width / Patch, gh = height / Patch, n = checked(gw * gh);
        if (n > 16384) throw new ArgumentOutOfRangeException(nameof(width), "Muse-Glimmer patch budget exceeded.");
        int[] order = MuseGlimmerVisionGrid.WindowOrder(gw, gh, PositionSide, out int[] windows);
        float[] position = MuseGlimmerVisionGrid.ResamplePositionTable(_positions, PositionSide, Hidden, gw, gh, order, !SupportsVideo);
        float[] patches = MuseGlimmerVisionGrid.Patchify(first.ToArray(), width, height, Patch, order);
        float[] x = new float[checked(n * Hidden)], temp = new float[x.Length];
        Multiply(patches, _patch0, default, n, PatchValues, Hidden, x);
        if (SupportsVideo)
        {
            if (video) patches = MuseGlimmerVisionGrid.Patchify(second.ToArray(), width, height, Patch, order);
            Multiply(patches, _patch1, default, n, PatchValues, Hidden, temp);
            TensorPrimitives.Add(x, temp, x);
        }
        TensorPrimitives.Add(x, position, x);
        Norm(x, n, _preW, _preB);

        float[] q = new float[x.Length], k = new float[x.Length], v = new float[x.Length], attn = new float[x.Length];
        float[] norm = new float[x.Length], up = new float[checked(n * Ffn)];
        var ranges = new (int From, int To)[n];
        for (int w = 0; w + 1 < windows.Length; w++)
            ranges.AsSpan(windows[w], windows[w + 1] - windows[w]).Fill((windows[w], windows[w + 1]));
        for (int l = 0; l < Layers; l++)
        {
            Block b = _blocks[l];
            x.CopyTo(norm, 0); Norm(norm, n, b.Ln1W, b.Ln1B);
            Multiply(norm, b.Q, b.QB, n, Hidden, Hidden, q);
            Multiply(norm, b.K, b.KB, n, Hidden, Hidden, k);
            Multiply(norm, b.V, b.VB, n, Hidden, Hidden, v);
            Rotate(q, k, order, gw);
            bool global = l == Layers - 1 || (l + 1) % 4 == 0;
            PackedAttention.Run(q, k, v, attn, n, n, Heads, HeadDim,
                range: global ? null : i => ranges[i]);
            Multiply(attn, b.Out, b.OutB, n, Hidden, Hidden, temp);
            TensorPrimitives.Add(x, temp, x);
            x.CopyTo(norm, 0); Norm(norm, n, b.Ln2W, b.Ln2B);
            Multiply(norm, b.Up, b.UpB, n, Hidden, Ffn, up);
            ErfGelu.InPlace(up);
            Multiply(up, b.Down, b.DownB, n, Ffn, Hidden, temp);
            TensorPrimitives.Add(x, temp, x);
        }
        Norm(x, n, _postW, _postB);
        int[][] gather = video ? MuseGlimmerVisionGrid.PooledMergeGather(gw, gh, Merge, 2, order)
            : [MuseGlimmerVisionGrid.MergeGather(gw, gh, Merge, order)];
        int tokens = gather[0].Length / (Merge * Merge);
        var merged = new float[checked(tokens * Hidden * Merge * Merge)];
        for (int t = 0; t < tokens; t++)
            for (int c = 0; c < Hidden; c++)
                for (int s = 0; s < Merge * Merge; s++)
                {
                    float sum = 0;
                    foreach (int[] slot in gather) sum += x[slot[t * Merge * Merge + s] * Hidden + c];
                    merged[(t * Hidden + c) * Merge * Merge + s] = sum / gather.Length;
                }
        var a0 = new float[checked(tokens * Adapter)];
        var a1 = new float[a0.Length];
        Multiply(merged, _mm0, default, tokens, Hidden * Merge * Merge, Adapter, a0);
        ErfGelu.InPlace(a0);
        Multiply(a0, _mm1, default, tokens, Adapter, Adapter, a1);
        ErfGelu.InPlace(a1);
        var output = new float[checked(tokens * Projection)];
        Multiply(a1, _mm2, default, tokens, Adapter, Projection, output);
        return output;
    }

    private static void Multiply(float[] x, VisionTensorRef w, VisionTensorRef bias, int n, int input, int output, float[] dest)
    {
        // The packed GEMM path otherwise retains F32 activations for K-quant weights.
        // Match the CPU dot-product's Q8_K activation representation for these matrices.
        float[] activations = n >= VisionOps.MinTokensForGemm
            ? MuseGlimmerQ8KActivations.Round(x, w.Info.DType) : x;
        VisionOps.MatVecAny(activations, w.Data, w.Info.DType, bias.IsValid ? (float*)bias.Data : null,
            n, input, output, dest, MidpointRounding.ToEven);
    }

    private static void Norm(float[] x, int n, VisionTensorRef w, VisionTensorRef b) =>
        VisionOps.LayerNorm(x, n, Hidden, (float*)w.Data, (float*)b.Data, Eps);

    private static void Rotate(float[] q, float[] k, int[] order, int width)
    {
        const int half = HeadDim / 2;
        var freq = new float[half / 2];
        for (int i = 0; i < freq.Length; i++) freq[i] = MathF.Pow(Theta, -2f * i / half);
        Parallel.For(0, order.Length, t =>
        {
            int x = order[t] % width + 1, y = order[t] / width + 1;
            for (int h = 0; h < Heads; h++)
                for (int part = 0; part < 2; part++)
                    for (int i = 0; i < freq.Length; i++)
                    {
                        int at = (t * Heads + h) * HeadDim + part * half + i * 2;
                        float angle = (part == 0 ? x : y) * freq[i];
                        float cos = MathF.Cos(angle), sin = MathF.Sin(angle);
                        float a = q[at], b = q[at + 1];
                        q[at] = a * cos - b * sin; q[at + 1] = a * sin + b * cos;
                        a = k[at]; b = k[at + 1];
                        k[at] = a * cos - b * sin; k[at + 1] = a * sin + b * cos;
                    }
        });
    }

    private void Check(string key, int expected)
    {
        int value = _model.GetMetadata(key, 0);
        if (value != expected) throw new NotSupportedException($"Muse-Glimmer {key} is {value}, expected {expected}.");
    }

    private void CheckRgb(string key)
    {
        if (!_model.Metadata.TryGetValue(key, out object? value) || value is not Array a || a.Length != 3 ||
            a.Cast<object>().Any(x => Convert.ToSingle(x) != 0.5f))
            throw new NotSupportedException($"Muse-Glimmer requires {key} = [0.5,0.5,0.5].");
    }

    private VisionTensorRef Vector(string name, int length) => Require(name, true, [length]);
    private VisionTensorRef Weight(string name, params long[] shape) => Require(name, false, shape);

    private VisionTensorRef Require(string name, bool vector, long[] shape)
    {
        var info = _model.FindTensor(name) ?? throw new InvalidDataException($"Muse-Glimmer is missing '{name}'.");
        bool supported = vector ? info.DType == DType.Float32 : info.DType is DType.Float32 or DType.Float16 or
            DType.BFloat16 or DType.Q4_0 or DType.Q4_1 or DType.Q4_K or DType.Q6_K or DType.Q8_0;
        if (!supported || !info.Dimensions.SequenceEqual(shape))
            throw new NotSupportedException($"Muse-Glimmer tensor '{name}' has {info.DType} [{string.Join(',', info.Dimensions)}], expected [{string.Join(',', shape)}].");
        return new(info, _model.GetTensorDataPtr(info));
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _model.Dispose();
    }
}
