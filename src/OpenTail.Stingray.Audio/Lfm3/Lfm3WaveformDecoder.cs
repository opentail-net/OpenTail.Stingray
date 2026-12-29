using System.Numerics.Tensors;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Internal LFM3 FSQ-to-waveform decoder. Each input frame has 12 codes.</summary>
internal sealed unsafe class Lfm3WaveformDecoder : IDisposable
{
    private const int Width = 512, Ffn = 2304, Heads = 8, KvHeads = 2, HeadDim = 64;
    private const int Window = 30, Stack = 6, Codebooks = 12, Vocabulary = 2016;
    private const float Eps = 1e-5f;
    private readonly GgufModel _model;
    private readonly VisionTensorRef _codebook, _quantOut, _quantBias, _input, _inputBias;
    private readonly VisionTensorRef _output, _outputBias, _outputNorm;
    private readonly Layer[] _layers = new Layer[8];
    private readonly Lfm3StreamingIstft _istft = new();
    private int _position;
    private bool _finished, _disposed;

    private sealed class Layer
    {
        public VisionTensorRef Norm1, Norm2, Post1, Post2, Gate, Up, Down;
        public VisionTensorRef ConvIn, ConvOut, Q, K, V, Out, QNorm, KNorm, HeadGate;
        public float[]? Kernel;
        public float[] ConvHistory = new float[(7 - 1) * Width];
        public float[] Keys = [], Values = [];
    }

    private Lfm3WaveformDecoder(GgufModel model)
    {
        _model = model;
        if (model.GetMetadata("clip.gen.audio.projector_type", "") != "lfm3a_gen" ||
            model.GetMetadata("clip.gen.audio.projection_dim", 0) != 2048)
            throw new NotSupportedException("An LFM3 audio generation projector is required.");
        _codebook = Require("a.gen.wav.quant.first.codebook.weight", DType.Float32, [4, Vocabulary]);
        _quantOut = Require("a.gen.wav.quant.first.out_proj.weight", DType.Float32, [48, 256]);
        _quantBias = Require("a.gen.wav.quant.first.out_proj.bias", DType.Float32, [256]);
        _input = Require("a.gen.wav.tfm.in_proj.weight", DType.Q8_0, [256, Width]);
        _inputBias = Require("a.gen.wav.tfm.in_proj.bias", DType.Float32, [Width]);
        _output = Require("a.gen.wav.tfm.out_proj.weight", DType.Q8_0, [Width, 1282]);
        _outputBias = Require("a.gen.wav.tfm.out_proj.bias", DType.Float32, [1282]);
        _outputNorm = Require("a.gen.wav.tfm.output_norm.weight", DType.Float32, [Width]);
        for (int i = 0; i < _layers.Length; i++)
        {
            string p = $"a.gen.wav.tfm.blk.{i}.";
            var layer = new Layer
            {
                Norm1 = Require(p + "ln1.weight", DType.Float32, [Width]),
                Norm2 = Require(p + "ln2.weight", DType.Float32, [Width]),
                Post1 = Require(p + "attn_post_norm.weight", DType.Float32, [Width]),
                Post2 = Require(p + "ffn_post_norm.weight", DType.Float32, [Width]),
                Gate = Require(p + "ffn_gate.weight", DType.Q8_0, [Width, Ffn]),
                Up = Require(p + "ffn_up.weight", DType.Q8_0, [Width, Ffn]),
                Down = Require(p + "ffn_down.weight", DType.Q8_0, [Ffn, Width])
            };
            if (i is 0 or 1 or 3 or 5 or 7)
            {
                layer.ConvIn = Require(p + "conv_pw1.weight", DType.Q8_0, [Width, 3 * Width]);
                layer.ConvOut = Require(p + "conv_pw2.weight", DType.Q8_0, [Width, Width]);
                layer.Kernel = VisionOps.DequantizeToFloat32(Require(p + "conv_dw.weight", DType.Float32, [7, Width]));
            }
            else
            {
                layer.Q = Require(p + "attn_q.weight", DType.Q8_0, [Width, Width]);
                layer.K = Require(p + "attn_k.weight", DType.Q8_0, [Width, KvHeads * HeadDim]);
                layer.V = Require(p + "attn_v.weight", DType.Q8_0, [Width, KvHeads * HeadDim]);
                layer.Out = Require(p + "attn_out.weight", DType.Q8_0, [Width, Width]);
                layer.QNorm = Require(p + "attn_q_norm.weight", DType.Float32, [HeadDim]);
                layer.KNorm = Require(p + "attn_k_norm.weight", DType.Float32, [HeadDim]);
                layer.HeadGate = Require(p + "attn_gate.weight", DType.Q8_0, [Width, Heads]);
            }
            _layers[i] = layer;
        }
    }

    internal static Lfm3WaveformDecoder Open(string path)
    {
        var model = GgufModel.Open(path);
        try { return new Lfm3WaveformDecoder(model); }
        catch { model.Dispose(); throw; }
    }

    private VisionTensorRef Require(string name, DType dtype, long[] shape)
    {
        var t = VisionOps.GetTensor(_model, name);
        if (!t.IsValid || t.Info.DType != dtype || !t.Info.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LFM3 waveform tensor '{name}' has an unexpected type or shape.");
        return t;
    }

    private static float[] Linear(float[] input, int rows, int from, int to, VisionTensorRef w, VisionTensorRef bias = default)
    {
        var output = new float[checked(rows * to)];
        VisionOps.MatVecAny(input, w, bias.IsValid ? (float*)bias.Data : null, rows, from, to, output, MidpointRounding.ToEven);
        return output;
    }

    private static void Norm(float[] x, int rows, int width, VisionTensorRef weight) =>
        VisionOps.RmsNorm(x, rows, width, (float*)weight.Data, Eps);

    /// <summary>Decode frame-major codes. Values 2016 and above are not codec entries.</summary>
    internal float[] Push(ReadOnlySpan<int> codes, Action<ReadOnlyMemory<float>>? onPolar = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) throw new InvalidOperationException("The waveform decoder has been flushed.");
        if (codes.Length % Codebooks != 0) throw new ArgumentException("Expected 12 codes per frame.", nameof(codes));
        foreach (int code in codes)
            if ((uint)code >= Vocabulary) throw new ArgumentOutOfRangeException(nameof(codes), "EOS and out-of-range codes cannot be decoded.");
        var pcm = new List<float>();
        for (int frame = 0; frame < codes.Length / Codebooks; frame++)
        {
            var levels = new float[48];
            float* table = (float*)_codebook.Data;
            for (int cb = 0; cb < Codebooks; cb++)
            for (int j = 0; j < 4; j++) levels[cb * 4 + j] = table[codes[frame * Codebooks + cb] * 4 + j];
            float[] quant = Linear(levels, 1, 48, 256, _quantOut, _quantBias);
            float[] projected = Linear(quant, 1, 256, Width, _input, _inputBias);
            var hidden = new float[Stack * Width];
            for (int t = 0; t < Stack; t++) Array.Copy(projected, 0, hidden, t * Width, Width);
            foreach (var layer in _layers) Transform(hidden, layer);
            Norm(hidden, Stack, Width, _outputNorm);
            float[] polar = Linear(hidden, Stack, Width, 1282, _output, _outputBias);
            onPolar?.Invoke(polar);
            for (int t = 0; t < Stack; t++) pcm.AddRange(_istft.ProcessFrame(polar.AsSpan(t * 1282, 1282)));
            _position = checked(_position + Stack);
        }
        return pcm.ToArray();
    }

    private void Transform(float[] hidden, Layer layer)
    {
        float[] norm = (float[])hidden.Clone();
        Norm(norm, Stack, Width, layer.Norm1);
        float[] mixed;
        if (layer.Kernel is not null)
        {
            float[] bcx = Linear(norm, Stack, Width, 3 * Width, layer.ConvIn);
            const int prefix = 6;
            var extended = new float[(prefix + Stack) * 3 * Width];
            for (int t = 0; t < prefix; t++)
            for (int c = 0; c < Width; c++)
            {
                extended[t * 3 * Width + c] = 1;
                extended[t * 3 * Width + Width + c] = 1;
                extended[t * 3 * Width + 2 * Width + c] = layer.ConvHistory[t * Width + c];
            }
            Array.Copy(bcx, 0, extended, prefix * 3 * Width, bcx.Length);
            float[] conv = Lfm3AudioOperators.ShortConv(extended, layer.Kernel, Width);
            for (int t = 0; t < prefix; t++)
            for (int c = 0; c < Width; c++)
                layer.ConvHistory[t * Width + c] = extended[(Stack + t) * 3 * Width + c] *
                    extended[(Stack + t) * 3 * Width + 2 * Width + c];
            mixed = Linear(conv.AsSpan(prefix * Width, Stack * Width).ToArray(), Stack, Width, Width, layer.ConvOut);
        }
        else
        {
            float[] q = Linear(norm, Stack, Width, Width, layer.Q);
            float[] k = Linear(norm, Stack, Width, KvHeads * HeadDim, layer.K);
            float[] v = Linear(norm, Stack, Width, KvHeads * HeadDim, layer.V);
            Norm(q, Stack * Heads, HeadDim, layer.QNorm);
            Norm(k, Stack * KvHeads, HeadDim, layer.KNorm);
            ApplyRope(q, Heads);
            ApplyRope(k, KvHeads);
            int prior = layer.Keys.Length / (KvHeads * HeadDim);
            int kvWidth = KvHeads * HeadDim;
            var allK = new float[layer.Keys.Length + k.Length];
            var allV = new float[layer.Values.Length + v.Length];
            layer.Keys.CopyTo(allK, 0); k.CopyTo(allK, layer.Keys.Length);
            layer.Values.CopyTo(allV, 0); v.CopyTo(allV, layer.Values.Length);
            var allQ = new float[(prior + Stack) * Width];
            q.CopyTo(allQ, prior * Width);
            float[] attention = Lfm3AudioOperators.Attention(allQ, allK, allV, prior + Stack, Heads, KvHeads, HeadDim, Window);
            float[] current = attention.AsSpan(prior * Width, Stack * Width).ToArray();
            float[] gates = Linear(norm, Stack, Width, Heads, layer.HeadGate);
            for (int t = 0; t < Stack; t++)
            for (int h = 0; h < Heads; h++)
            {
                float gate = 1 / (1 + MathF.Exp(-gates[t * Heads + h]));
                TensorPrimitives.Multiply(current.AsSpan((t * Heads + h) * HeadDim, HeadDim), gate,
                    current.AsSpan((t * Heads + h) * HeadDim, HeadDim));
            }
            int keep = Math.Min(Window - 1, prior + Stack);
            layer.Keys = allK.AsSpan((prior + Stack - keep) * kvWidth, keep * kvWidth).ToArray();
            layer.Values = allV.AsSpan((prior + Stack - keep) * kvWidth, keep * kvWidth).ToArray();
            mixed = Linear(current, Stack, Width, Width, layer.Out);
        }
        Norm(mixed, Stack, Width, layer.Post1);
        TensorPrimitives.Add(hidden, mixed, hidden);
        Array.Copy(hidden, norm, hidden.Length);
        Norm(norm, Stack, Width, layer.Norm2);
        float[] gateFfn = Linear(norm, Stack, Width, Ffn, layer.Gate);
        float[] up = Linear(norm, Stack, Width, Ffn, layer.Up);
        for (int i = 0; i < gateFfn.Length; i++) gateFfn[i] /= 1 + MathF.Exp(-gateFfn[i]);
        TensorPrimitives.Multiply(gateFfn, up, gateFfn);
        float[] down = Linear(gateFfn, Stack, Ffn, Width, layer.Down);
        Norm(down, Stack, Width, layer.Post2);
        TensorPrimitives.Add(hidden, down, hidden);
    }

    private void ApplyRope(float[] values, int heads)
    {
        int half = HeadDim / 2;
        for (int t = 0; t < Stack; t++)
        for (int h = 0; h < heads; h++)
        for (int i = 0; i < half; i++)
        {
            float angle = (_position + t) * MathF.Pow(1_000_000f, -2f * i / HeadDim);
            (float sin, float cos) = MathF.SinCos(angle);
            int p = (t * heads + h) * HeadDim + i;
            float a = values[p], b = values[p + half];
            values[p] = a * cos - b * sin;
            values[p + half] = a * sin + b * cos;
        }
    }

    internal float[] Finish()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) throw new InvalidOperationException("The waveform decoder has been flushed.");
        _finished = true;
        return _istft.Finish();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _model.Dispose();
    }
}
