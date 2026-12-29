using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Internal CPU MaskGIT depthformer for LFM3 speech codes. Speech output remains unexposed.</summary>
internal sealed unsafe class Lfm3SpeechDepthformer : IDisposable
{
    internal const int Codebooks = 12;
    internal const int Vocabulary = 2017;
    internal const int EndCode = Vocabulary - 1;
    internal const int LanguageWidth = 2048;
    private const int Width = 1024, Ffn = 2816, Heads = 32, KvHeads = 8, HeadDim = 32, Layers = 3;
    private const float Eps = 1e-5f;
    private readonly GgufModel _model;
    private readonly VisionTensorRef _embedding, _feedback, _input, _inputBias, _mask, _norm, _headNorm;
    private readonly Layer[] _layers = new Layer[Layers];
    private bool _disposed;

    private sealed class Layer
    {
        internal VisionTensorRef Norm1, Norm2, Q, K, V, QNorm, KNorm, Gate, Out, FfnGate, Up, Down;
    }

    private Lfm3SpeechDepthformer(GgufModel model)
    {
        _model = model;
        if (model.GetMetadata("clip.gen.audio.projector_type", "") != "lfm3a_gen" ||
            model.GetMetadata("clip.gen.audio.projection_dim", 0) != LanguageWidth ||
            model.GetMetadata("clip.gen.audio.embedding_length", 0) != Width ||
            model.GetMetadata("clip.gen.audio.feed_forward_length", 0) != Ffn ||
            model.GetMetadata("clip.gen.audio.block_count", 0) != Layers ||
            model.GetMetadata("clip.gen.audio.attention.head_count", 0) != Heads ||
            model.GetMetadata("clip.gen.audio.attention.head_count_kv", 0) != KvHeads ||
            model.GetMetadata("clip.gen.audio.attention.layer_norm_epsilon", 0f) != Eps)
            throw new NotSupportedException("The projector does not match the supported LFM3 speech depthformer.");

        _embedding = Require("a.gen.code.embd.weight", DType.Q8_0, [Width, Vocabulary, Codebooks]);
        _feedback = Require("a.gen.code.out_embd.weight", DType.Q8_0, [LanguageWidth, Vocabulary * Codebooks]);
        _input = Require("a.gen.code.proj_in.weight", DType.Q8_0, [LanguageWidth, Width * Codebooks]);
        _inputBias = Require("a.gen.code.proj_in.bias", DType.Float32, [Width * Codebooks]);
        _mask = Require("a.gen.code.mask_embd", DType.Float32, [Width]);
        _norm = Require("a.gen.code.output_norm.weight", DType.Float32, [Width]);
        _headNorm = Require("a.gen.code.head_norm.weight", DType.Float32, [Width, Codebooks]);
        for (int i = 0; i < Layers; i++)
        {
            string p = $"a.gen.code.blk.{i}.";
            _layers[i] = new Layer
            {
                Norm1 = Require(p + "ln1.weight", DType.Float32, [Width]),
                Norm2 = Require(p + "ln2.weight", DType.Float32, [Width]),
                Q = Require(p + "attn_q.weight", DType.Q8_0, [Width, Width]),
                K = Require(p + "attn_k.weight", DType.Q8_0, [Width, KvHeads * HeadDim]),
                V = Require(p + "attn_v.weight", DType.Q8_0, [Width, KvHeads * HeadDim]),
                QNorm = Require(p + "attn_q_norm.weight", DType.Float32, [HeadDim]),
                KNorm = Require(p + "attn_k_norm.weight", DType.Float32, [HeadDim]),
                Gate = Require(p + "attn_gate.weight", DType.Q8_0, [Width, Heads]),
                Out = Require(p + "attn_out.weight", DType.Q8_0, [Width, Width]),
                FfnGate = Require(p + "ffn_gate.weight", DType.Q8_0, [Width, Ffn]),
                Up = Require(p + "ffn_up.weight", DType.Q8_0, [Width, Ffn]),
                Down = Require(p + "ffn_down.weight", DType.Q8_0, [Ffn, Width]),
            };
        }
    }

    internal static Lfm3SpeechDepthformer Open(string path)
    {
        var model = GgufModel.Open(path);
        try { return new Lfm3SpeechDepthformer(model); }
        catch { model.Dispose(); throw; }
    }

    private VisionTensorRef Require(string name, DType type, long[] shape)
    {
        var tensor = VisionOps.GetTensor(_model, name);
        if (!tensor.IsValid || tensor.Info.DType != type || !tensor.Info.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LFM3 speech tensor '{name}' has an unexpected type or shape.");
        return tensor;
    }

    internal static void ValidateCodes(ReadOnlySpan<int> codes, bool allowMask)
    {
        if (codes.Length != Codebooks) throw new ArgumentException("Expected 12 speech codes.", nameof(codes));
        foreach (int code in codes)
            if (code < (allowMask ? -1 : 0) || code >= Vocabulary)
                throw new ArgumentOutOfRangeException(nameof(codes), "Speech code is outside the vocabulary.");
    }

    private static float[] Linear(float[] input, int rows, int inputWidth, int outputWidth,
        VisionTensorRef weight, float* bias = null)
    {
        var output = new float[checked(rows * outputWidth)];
        VisionOps.MatVecAny(input, weight, bias, rows, inputWidth, outputWidth, output, MidpointRounding.ToEven);
        return output;
    }

    private static void ReadQ8Row(VisionTensorRef tensor, int row, int width, Span<float> output)
    {
        // Q8_0 stores 32 values in 34 bytes.
        int bytes = checked(width / 32 * 34);
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(tensor.Data + (long)row * bytes, bytes), output, DType.Q8_0, width);
    }

    /// <summary>Compute 12 codebook logits from a post-final-norm LM state and partially revealed codes (-1 means masked).</summary>
    internal float[] Predict(ReadOnlySpan<float> hidden, ReadOnlySpan<int> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (hidden.Length != LanguageWidth) throw new ArgumentException("Invalid LFM3 language state width.", nameof(hidden));
        ValidateCodes(codes, allowMask: true);
        float[] x = Linear(hidden.ToArray(), 1, LanguageWidth, Width * Codebooks, _input, (float*)_inputBias.Data);
        for (int cb = 0; cb < Codebooks; cb++)
        {
            var row = x.AsSpan(cb * Width, Width);
            if (codes[cb] < 0) TensorPrimitives.Add(row, new ReadOnlySpan<float>(_mask.Data, Width), row);
            else
            {
                var token = new float[Width];
                ReadQ8Row(_embedding, cb * Vocabulary + codes[cb], Width, token);
                TensorPrimitives.Add(row, token, row);
            }
        }

        foreach (var layer in _layers)
        {
            var norm = (float[])x.Clone();
            VisionOps.RmsNorm(norm, Codebooks, Width, (float*)layer.Norm1.Data, Eps);
            float[] q = Linear(norm, Codebooks, Width, Width, layer.Q);
            float[] k = Linear(norm, Codebooks, Width, KvHeads * HeadDim, layer.K);
            float[] v = Linear(norm, Codebooks, Width, KvHeads * HeadDim, layer.V);
            VisionOps.RmsNorm(q, Codebooks * Heads, HeadDim, (float*)layer.QNorm.Data, Eps);
            VisionOps.RmsNorm(k, Codebooks * KvHeads, HeadDim, (float*)layer.KNorm.Data, Eps);
            Lfm3AudioOperators.ApplyRope(q, Codebooks, Heads, HeadDim);
            Lfm3AudioOperators.ApplyRope(k, Codebooks, KvHeads, HeadDim);
            var attention = new float[q.Length];
            // Depthformer attention is bidirectional across codebooks.
            VisionOps.AttentionGqa(q, k, v, Codebooks, Heads, KvHeads, HeadDim, attention);
            float[] gates = Linear(norm, Codebooks, Width, Heads, layer.Gate);
            ApplyHeadGate(attention, gates, Codebooks, Heads, HeadDim);
            float[] mixed = Linear(attention, Codebooks, Width, Width, layer.Out);
            TensorPrimitives.Add(x, mixed, x);
            Array.Copy(x, norm, x.Length);
            VisionOps.RmsNorm(norm, Codebooks, Width, (float*)layer.Norm2.Data, Eps);
            float[] gate = Linear(norm, Codebooks, Width, Ffn, layer.FfnGate);
            float[] up = Linear(norm, Codebooks, Width, Ffn, layer.Up);
            for (int j = 0; j < gate.Length; j++) gate[j] /= 1f + MathF.Exp(-gate[j]);
            TensorPrimitives.Multiply(gate, up, gate);
            float[] down = Linear(gate, Codebooks, Ffn, Width, layer.Down);
            TensorPrimitives.Add(x, down, x);
        }
        VisionOps.RmsNorm(x, Codebooks, Width, (float*)_norm.Data, Eps);
        for (int cb = 0; cb < Codebooks; cb++)
        {
            // The per-codebook RMSNorm weights differ for each row.
            var row = x.AsSpan(cb * Width, Width);
            float scale = 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(row) / Width + Eps);
            TensorPrimitives.Multiply(row, scale, row);
            TensorPrimitives.Multiply(row, new ReadOnlySpan<float>(_headNorm.Data + cb * Width * sizeof(float), Width), row);
        }
        var logits = new float[Codebooks * Vocabulary];
        int tableBytes = checked(Width / 32 * 34 * Vocabulary);
        for (int cb = 0; cb < Codebooks; cb++)
        {
            var row = x.AsSpan(cb * Width, Width).ToArray();
            var values = new float[Vocabulary];
            VisionOps.MatVecAny(row, _embedding.Data + (long)cb * tableBytes, DType.Q8_0, null,
                1, Width, Vocabulary, values, MidpointRounding.ToEven);
            values.CopyTo(logits, cb * Vocabulary);
        }
        return logits;
    }

    internal static void ApplyHeadGate(float[] attention, float[] gates, int rows, int heads, int headDim)
    {
        if (rows < 0 || heads <= 0 || headDim <= 0 || gates.Length != checked(rows * heads) ||
            attention.Length != checked(rows * heads * headDim))
            throw new ArgumentException("Invalid gated attention shape.");
        for (int i = 0; i < gates.Length; i++)
        {
            float scale = 1f / (1f + MathF.Exp(-gates[i]));
            TensorPrimitives.Multiply(attention.AsSpan(i * headDim, headDim), scale, attention.AsSpan(i * headDim, headDim));
        }
    }

    /// <summary>Sum the selected feedback rows for a fully revealed frame.</summary>
    internal float[] Feedback(ReadOnlySpan<int> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateCodes(codes, allowMask: false);
        var result = new float[LanguageWidth];
        var row = new float[LanguageWidth];
        for (int cb = 0; cb < Codebooks; cb++)
        {
            ReadQ8Row(_feedback, cb * Vocabulary + codes[cb], LanguageWidth, row);
            TensorPrimitives.Add(result, row, result);
        }
        return result;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _model.Dispose();
    }
}
