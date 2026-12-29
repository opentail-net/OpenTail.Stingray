using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Internal CPU LFM3 audio tower. Output consists of contiguous language-model embedding rows.</summary>
internal sealed unsafe class Lfm3AudioEncoder : IDisposable
{
    private const int Width = 768, Ffn = 1792, Heads = 8, KvHeads = 4, HeadDim = 96;
    private const int Layers = 17, Window = 32, OutputWidth = 2048;
    private readonly GgufModel _model;
    private readonly Lfm3AudioDownsampler _downsampler;
    private readonly Layer[] _layers = new Layer[Layers];
    private readonly VisionTensorRef _postNorm, _projectorNorm, _projectorNormBias, _projector1, _projector1Bias, _projector3, _projector3Bias;
    private readonly float _eps;
    private bool _disposed;

    private sealed class Layer
    {
        internal VisionTensorRef Norm1, Norm2, Gate, Up, Down;
        internal VisionTensorRef ConvIn, ConvOut, Q, K, V, Out, QNorm, KNorm;
        internal float[]? ConvKernel;
    }

    private Lfm3AudioEncoder(GgufModel model, Lfm3AudioDownsampler downsampler)
    {
        _model = model;
        _downsampler = downsampler;
        if (model.GetMetadata("clip.audio.projector_type", "") != "lfm3a" ||
            !model.GetMetadata("clip.has_audio_encoder", false))
            throw new NotSupportedException("An LFM3 audio projector is required.");
        CheckMetadata("clip.audio.embedding_length", Width);
        CheckMetadata("clip.audio.feed_forward_length", Ffn);
        CheckMetadata("clip.audio.block_count", Layers);
        CheckMetadata("clip.audio.attention.head_count", Heads);
        CheckMetadata("clip.audio.attention.head_count_kv", KvHeads);
        CheckMetadata("clip.audio.window_size", Window);
        CheckMetadata("clip.audio.projection_dim", OutputWidth);
        _eps = model.GetMetadata("clip.audio.attention.layer_norm_epsilon", 0f);
        if (!float.IsFinite(_eps) || _eps <= 0)
            throw new InvalidDataException("Invalid LFM3 audio normalization epsilon.");
        for (int i = 0; i < Layers; i++)
        {
            string p = $"a.blk.{i}.";
            var l = new Layer
            {
                Norm1 = Require(p + "ln1.weight", DType.Float32, [Width]),
                Norm2 = Require(p + "ln2.weight", DType.Float32, [Width]),
                Gate = Require(p + "ffn_gate.weight", DType.Q8_0, [Width, Ffn]),
                Up = Require(p + "ffn_up.weight", DType.Q8_0, [Width, Ffn]),
                Down = Require(p + "ffn_down.weight", DType.Q8_0, [Ffn, Width]),
            };
            bool conv = model.FindTensor(p + "conv_dw.weight").HasValue;
            bool attn = model.FindTensor(p + "attn_q.weight").HasValue;
            if (conv == attn) throw new InvalidDataException($"Invalid LFM3 audio layer {i}.");
            if (conv)
            {
                l.ConvIn = Require(p + "conv_pw1.weight", DType.Q8_0, [Width, 3 * Width]);
                l.ConvKernel = VisionOps.DequantizeToFloat32(Require(p + "conv_dw.weight", DType.Float32, [3, Width]));
                l.ConvOut = Require(p + "conv_pw2.weight", DType.Q8_0, [Width, Width]);
            }
            else
            {
                l.Q = Require(p + "attn_q.weight", DType.Q8_0, [Width, Width]);
                l.K = Require(p + "attn_k.weight", DType.Q8_0, [Width, KvHeads * HeadDim]);
                l.V = Require(p + "attn_v.weight", DType.Q8_0, [Width, KvHeads * HeadDim]);
                l.Out = Require(p + "attn_out.weight", DType.Q8_0, [Width, Width]);
                l.QNorm = Require(p + "attn_q_norm.weight", DType.Float32, [HeadDim]);
                l.KNorm = Require(p + "attn_k_norm.weight", DType.Float32, [HeadDim]);
            }
            _layers[i] = l;
        }
        _postNorm = Require("a.post_ln.weight", DType.Float32, [Width]);
        _projectorNorm = Require("mm.a.mlp.0.weight", DType.Float32, [Width]);
        _projectorNormBias = Require("mm.a.mlp.0.bias", DType.Float32, [Width]);
        _projector1 = Require("mm.a.mlp.1.weight", DType.Q8_0, [Width, OutputWidth]);
        _projector1Bias = Require("mm.a.mlp.1.bias", DType.Float32, [OutputWidth]);
        _projector3 = Require("mm.a.mlp.3.weight", DType.Q8_0, [OutputWidth, OutputWidth]);
        _projector3Bias = Require("mm.a.mlp.3.bias", DType.Float32, [OutputWidth]);
    }

    internal static Lfm3AudioEncoder Open(string path)
    {
        var model = GgufModel.Open(path);
        Lfm3AudioDownsampler? downsampler = null;
        try
        {
            downsampler = Lfm3AudioDownsampler.FromModel(model);
            return new Lfm3AudioEncoder(model, downsampler);
        }
        catch
        {
            downsampler?.Dispose();
            model.Dispose();
            throw;
        }
    }

    private void CheckMetadata(string key, int expected)
    {
        if (_model.GetMetadata(key, 0) != expected)
            throw new NotSupportedException($"LFM3 audio metadata '{key}' must be {expected}.");
    }

    private VisionTensorRef Require(string name, DType dtype, long[] shape)
    {
        var t = VisionOps.GetTensor(_model, name);
        if (!t.IsValid || t.Info.DType != dtype || !t.Info.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LFM3 audio tensor '{name}' has an unexpected type or shape.");
        return t;
    }

    private static float[] Linear(float[] input, int rows, int inputWidth, int outputWidth,
        VisionTensorRef weight, VisionTensorRef bias = default)
    {
        var output = new float[checked(rows * outputWidth)];
        VisionOps.MatVecAny(input, weight, bias.IsValid ? (float*)bias.Data : null,
            rows, inputWidth, outputWidth, output, MidpointRounding.ToEven);
        return output;
    }

    /// <summary>Encode [mel, time] features into contiguous 2048-wide language-model rows.</summary>
    internal float[] Forward(float[] mel, int frames, out int rows)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float[] hidden = _downsampler.Forward(mel, frames, out rows);
        foreach (var l in _layers)
        {
            float[] norm = (float[])hidden.Clone();
            VisionOps.RmsNorm(norm, rows, Width, (float*)l.Norm1.Data, _eps);
            float[] mixed;
            if (l.ConvKernel is not null)
            {
                float[] bcx = Linear(norm, rows, Width, 3 * Width, l.ConvIn);
                float[] conv = Lfm3AudioOperators.ShortConv(bcx, l.ConvKernel, Width);
                mixed = Linear(conv, rows, Width, Width, l.ConvOut);
            }
            else
            {
                float[] q = Linear(norm, rows, Width, Width, l.Q);
                float[] k = Linear(norm, rows, Width, KvHeads * HeadDim, l.K);
                float[] v = Linear(norm, rows, Width, KvHeads * HeadDim, l.V);
                VisionOps.RmsNorm(q, rows * Heads, HeadDim, (float*)l.QNorm.Data, _eps);
                VisionOps.RmsNorm(k, rows * KvHeads, HeadDim, (float*)l.KNorm.Data, _eps);
                Lfm3AudioOperators.ApplyRope(q, rows, Heads, HeadDim);
                Lfm3AudioOperators.ApplyRope(k, rows, KvHeads, HeadDim);
                float[] attention = Lfm3AudioOperators.Attention(q, k, v, rows, Heads, KvHeads, HeadDim, Window);
                mixed = Linear(attention, rows, Width, Width, l.Out);
            }
            TensorPrimitives.Add(hidden, mixed, hidden);
            Array.Copy(hidden, norm, hidden.Length);
            VisionOps.RmsNorm(norm, rows, Width, (float*)l.Norm2.Data, _eps);
            float[] gate = Linear(norm, rows, Width, Ffn, l.Gate);
            float[] up = Linear(norm, rows, Width, Ffn, l.Up);
            for (int j = 0; j < gate.Length; j++) gate[j] /= 1f + MathF.Exp(-gate[j]);
            TensorPrimitives.Multiply(gate, up, gate);
            float[] down = Linear(gate, rows, Ffn, Width, l.Down);
            TensorPrimitives.Add(hidden, down, hidden);
        }
        VisionOps.RmsNorm(hidden, rows, Width, (float*)_postNorm.Data, _eps);
        VisionOps.LayerNorm(hidden, rows, Width, (float*)_projectorNorm.Data, (float*)_projectorNormBias.Data, 1e-5f);
        float[] projected = Linear(hidden, rows, Width, OutputWidth, _projector1, _projector1Bias);
        ErfGelu.InPlace(projected);
        return Linear(projected, rows, OutputWidth, OutputWidth, _projector3, _projector3Bias);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _downsampler.Dispose();
        _model.Dispose();
    }
}
