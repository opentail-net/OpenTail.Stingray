using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using static OpenTail.Stingray.Engine.Encoders.GemmaEmbeddingEncoder;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>CPU text encoder for the GGUF gemma-embedding2 architecture.</summary>
public sealed unsafe class GemmaEmbedding2Encoder : IDisposable
{
    private sealed class Layer : IDisposable
    {
        public required bool Local;
        public required int Head, Kv;
        public required float Scale;
        public required float[] AttnNorm, QNorm, KNorm, AttnPost, FfnNorm, FfnPost, PlePost;
        public required PackedLinearF32 Q, K, V, O, Gate, Up, Down, PleGate, PleProj;

        public void Dispose()
        {
            Q.Dispose(); K.Dispose(); V.Dispose(); O.Dispose(); Gate.Dispose(); Up.Dispose(); Down.Dispose();
            PleGate.Dispose(); PleProj.Dispose();
        }
    }

    private readonly byte* _tokens;
    private readonly DType _tokenType;
    private readonly int _tokenStride, _vocab, _dim, _heads, _ff, _pleDim, _window;
    private readonly float _eps, _localRope, _globalRope;
    private readonly Layer[] _layers;
    private readonly float[] _pleNorm, _outNorm;
    private readonly PackedLinearF32 _pleProjection, _output;
    public int EmbeddingDimensions => _output.OutDim;
    internal int HiddenSize => _dim;
    // The GGUF records the backbone's rotary range. The embedding model supports 8192 tokens.
    public int MaxSequenceLength { get; }

    private GemmaEmbedding2Encoder(byte* tokens, DType tokenType, int tokenStride, int vocab, int dim, int heads,
        int ff, int pleDim, int window, int maxSequenceLength, float eps, float localRope, float globalRope,
        Layer[] layers, float[] pleNorm, float[] outNorm, PackedLinearF32 pleProjection, PackedLinearF32 output)
    {
        _tokens = tokens; _tokenType = tokenType; _tokenStride = tokenStride; _vocab = vocab; _dim = dim;
        _heads = heads; _ff = ff; _pleDim = pleDim; _window = window; MaxSequenceLength = maxSequenceLength;
        _eps = eps; _localRope = localRope; _globalRope = globalRope; _layers = layers;
        _pleNorm = pleNorm; _outNorm = outNorm; _pleProjection = pleProjection; _output = output;
    }

    public static GemmaEmbedding2Encoder Load(GgufModel model)
    {
        const string prefix = "gemma-embedding2.";
        if (!model.Metadata.TryGetValue("general.architecture", out var arch) || arch as string != "gemma-embedding2")
            throw new NotSupportedException("Expected a gemma-embedding2 GGUF.");
        int I(string key) => model.Metadata.TryGetValue(prefix + key, out var value)
            ? Convert.ToInt32(value, System.Globalization.CultureInfo.InvariantCulture)
            : throw new InvalidDataException($"GGUF is missing '{prefix}{key}'.");
        float F(string key, float fallback) => model.Metadata.TryGetValue(prefix + key, out var value)
            ? Convert.ToSingle(value, System.Globalization.CultureInfo.InvariantCulture) : fallback;
        int dim = I("embedding_length"), heads = I("attention.head_count"), count = I("block_count");
        int ff = I("feed_forward_length"), ple = I("embedding_length_per_layer_input");
        int globalHead = I("attention.key_length"), localHead = I("attention.key_length_swa");
        int outputDim = I("embedding_length_out"), window = I("attention.sliding_window"), context = I("context_length");
        var local = model.Metadata.TryGetValue(prefix + "attention.sliding_window_pattern", out var pattern) && pattern is object[] flags
            ? flags.Select(Convert.ToBoolean).ToArray() : null;
        var kv = model.Metadata.TryGetValue(prefix + "attention.head_count_kv", out var counts) && counts is object[] headsPerLayer
            ? headsPerLayer.Select(Convert.ToInt32).ToArray() : null;
        if (dim <= 0 || heads <= 0 || count <= 0 || count > 128 || ff <= 0 || ple <= 0 || outputDim <= 0 ||
            globalHead <= 0 || localHead <= 0 || globalHead % 2 != 0 || localHead % 2 != 0 ||
            window <= 0 || context <= 0 || local?.Length != count || kv?.Length != count)
            throw new InvalidDataException("Invalid EmbeddingGemma 2 dimensions or layer metadata.");
        if (I("attention.value_length") != globalHead || I("attention.value_length_swa") != localHead ||
            I("rope.dimension_count") != globalHead || I("rope.dimension_count_swa") != localHead ||
            I("pooling_type") != 1 || (model.Metadata.TryGetValue(prefix + "attention.causal", out var causal) && Convert.ToBoolean(causal)) ||
            F("rope.scaling.factor", 1) != 1)
            throw new NotSupportedException("EmbeddingGemma 2 requires full-width unscaled rotary, equal key/value widths and bidirectional mean pooling.");
        float eps = F("attention.layer_norm_rms_epsilon", 1e-6f), localRope = F("rope.freq_base_swa", 10000), globalRope = F("rope.freq_base", 1e6f);
        if (!float.IsFinite(eps) || eps <= 0 || !float.IsFinite(localRope) || localRope <= 0 || !float.IsFinite(globalRope) || globalRope <= 0)
            throw new InvalidDataException("Invalid EmbeddingGemma 2 normalization or rotary metadata.");
        var tok = model.FindTensor("token_embd.weight") ?? throw new InvalidDataException("Missing token_embd.weight.");
        if (tok.Dimensions.Length != 2 || tok.Dimensions[0] != dim || dim % DTypeInfo.BlockSize(tok.DType) != 0)
            throw new InvalidDataException("Invalid EmbeddingGemma 2 token table.");
        float[] R(string name) => TransformerEncoder.ReadGgufF32(model, name + ".weight");
        PackedLinearF32 Lin(string name, int input, int output)
        {
            var linear = TransformerEncoder.ReadGgufLinear(model, null, name + ".weight");
            if (linear.InDim == input && linear.OutDim == output) return linear;
            linear.Dispose();
            throw new InvalidDataException($"Invalid EmbeddingGemma 2 tensor shape for {name}.");
        }
        var layers = new Layer[count];
        PackedLinearF32? projection = null, output = null;
        try
        {
            for (int i = 0; i < count; i++)
            {
                if (kv[i] <= 0 || heads % kv[i] != 0) throw new InvalidDataException("Invalid EmbeddingGemma 2 KV head count.");
                int hd = local[i] ? localHead : globalHead, qd = checked(heads * hd), kd = checked(kv[i] * hd);
                string p = $"blk.{i}.";
                layers[i] = new Layer
                {
                    Local = local[i], Head = hd, Kv = kv[i], Scale = R(p + "layer_output_scale")[0],
                    AttnNorm = R(p + "attn_norm"), QNorm = R(p + "attn_q_norm"), KNorm = R(p + "attn_k_norm"),
                    AttnPost = R(p + "post_attention_norm"), FfnNorm = R(p + "ffn_norm"), FfnPost = R(p + "post_ffw_norm"),
                    PlePost = R(p + "post_norm"),
                    Q = Lin(p + "attn_q", dim, qd), K = Lin(p + "attn_k", dim, kd), V = Lin(p + "attn_v", dim, kd),
                    O = Lin(p + "attn_output", qd, dim), Gate = Lin(p + "ffn_gate", dim, ff), Up = Lin(p + "ffn_up", dim, ff),
                    Down = Lin(p + "ffn_down", ff, dim), PleGate = Lin(p + "inp_gate", dim, ple), PleProj = Lin(p + "proj", ple, dim),
                };
            }
            projection = Lin("per_layer_model_proj", dim, checked(ple * count));
            output = Lin("output", dim, outputDim);
            return new GemmaEmbedding2Encoder(model.GetTensorDataPtr(tok), tok.DType,
                dim / DTypeInfo.BlockSize(tok.DType) * DTypeInfo.BytesPerBlock(tok.DType), checked((int)tok.Dimensions[1]),
                dim, heads, ff, ple, window / 2, Math.Min(context, 8192), eps, localRope, globalRope,
                layers, R("per_layer_proj_norm"), R("output_norm"), projection, output);
        }
        catch
        {
            foreach (var layer in layers) layer?.Dispose();
            projection?.Dispose(); output?.Dispose();
            throw;
        }
    }

    public float[] Encode(IReadOnlyList<int> ids)
    {
        int n = ids.Count;
        if (n == 0 || n > MaxSequenceLength) throw new ArgumentException($"Input must contain 1 to {MaxSequenceLength} tokens.", nameof(ids));
        var x = new float[checked(n * _dim)];
        for (int i = 0; i < n; i++)
        {
            if ((uint)ids[i] >= (uint)_vocab) throw new ArgumentException("Token outside vocabulary.", nameof(ids));
            fixed (float* dst = x) SimdKernels.DequantRow(_tokens + (long)ids[i] * _tokenStride, dst + i * _dim, _dim, _tokenType);
        }
        TensorPrimitives.Multiply(x, MathF.Sqrt(_dim), x);
        return EncodePrepared(x, n);
    }

    /// <summary>Encode token rows and unscaled projected image rows in their original order.</summary>
    internal float[] EncodeMixed(IReadOnlyList<int> ids, ReadOnlySpan<float> imageRows)
    {
        int n = ids.Count;
        if (n == 0 || n > MaxSequenceLength)
            throw new ArgumentException($"Input must contain 1 to {MaxSequenceLength} tokens.", nameof(ids));
        int images = ids.Count(id => id == -1);
        if (imageRows.Length != checked(images * _dim))
            throw new ArgumentException("Image rows must match the number of -1 placeholders.", nameof(imageRows));
        var x = new float[checked(n * _dim)];
        float scale = MathF.Sqrt(_dim);
        int image = 0;
        for (int i = 0; i < n; i++)
        {
            var row = x.AsSpan(i * _dim, _dim);
            int id = ids[i];
            if (id == -1)
            {
                imageRows.Slice(image++ * _dim, _dim).CopyTo(row);
                continue;
            }
            if ((uint)id >= (uint)_vocab) throw new ArgumentException("Token outside vocabulary.", nameof(ids));
            fixed (float* dst = row) SimdKernels.DequantRow(_tokens + (long)id * _tokenStride, dst, _dim, _tokenType);
            TensorPrimitives.Multiply(row, scale, row);
        }
        return EncodePrepared(x, n);
    }

    private float[] EncodePrepared(float[] x, int n)
    {
        int pleWidth = checked(_pleDim * _layers.Length);
        var ple = new float[checked(n * pleWidth)];
        _pleProjection.Forward(x, ple, n);
        TensorPrimitives.Multiply(ple, 1 / MathF.Sqrt(_dim), ple);
        ple = RmsRows(ple, checked(n * _layers.Length), _pleDim, _pleNorm, _eps);
        for (int index = 0; index < _layers.Length; index++)
        {
            var l = _layers[index];
            int qd = _heads * l.Head, kd = l.Kv * l.Head;
            var norm = RmsRows(x, n, _dim, l.AttnNorm, _eps);
            var q = new float[n * qd]; var k = new float[n * kd]; var v = new float[n * kd];
            l.Q.Forward(norm, q, n); l.K.Forward(norm, k, n); l.V.Forward(norm, v, n);
            q = RmsRows(q, n * _heads, l.Head, l.QNorm, _eps);
            k = RmsRows(k, n * l.Kv, l.Head, l.KNorm, _eps);
            v = RmsRows(v, n * l.Kv, l.Head, null, _eps);
            float rope = l.Local ? _localRope : _globalRope;
            Rope(q, n, _heads, l.Head, rope); Rope(k, n, l.Kv, l.Head, rope);
            var ctx = new float[n * qd];
            var scores = new float[n];
            for (int h = 0; h < _heads; h++)
            for (int i = 0; i < n; i++)
            {
                int start = l.Local ? Math.Max(0, i - _window) : 0;
                int end = l.Local ? Math.Min(n, i + _window + 1) : n;
                int kh = h / (_heads / l.Kv);
                var qi = q.AsSpan(i * qd + h * l.Head, l.Head);
                float max = float.NegativeInfinity;
                for (int j = start; j < end; j++)
                {
                    scores[j] = TensorPrimitives.Dot(qi, k.AsSpan(j * kd + kh * l.Head, l.Head));
                    max = Math.Max(max, scores[j]);
                }
                float sum = 0;
                for (int j = start; j < end; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
                var row = ctx.AsSpan(i * qd + h * l.Head, l.Head);
                for (int j = start; j < end; j++)
                    TensorPrimitives.MultiplyAdd(v.AsSpan(j * kd + kh * l.Head, l.Head), scores[j] / sum, row, row);
            }
            var attn = new float[n * _dim]; l.O.Forward(ctx, attn, n);
            attn = RmsRows(attn, n, _dim, l.AttnPost, _eps);
            TensorPrimitives.Add(x, attn, x);
            norm = RmsRows(x, n, _dim, l.FfnNorm, _eps);
            var gate = new float[n * _ff]; var up = new float[n * _ff];
            l.Gate.Forward(norm, gate, n); l.Up.Forward(norm, up, n);
            TransformerEncoder.GeluTanhInPlace(gate); TensorPrimitives.Multiply(gate, up, gate);
            var down = new float[n * _dim]; l.Down.Forward(gate, down, n);
            down = RmsRows(down, n, _dim, l.FfnPost, _eps);
            TensorPrimitives.Add(x, down, x);
            var pg = new float[n * _pleDim]; l.PleGate.Forward(x, pg, n);
            TransformerEncoder.GeluTanhInPlace(pg);
            for (int i = 0; i < n; i++)
                TensorPrimitives.Multiply(pg.AsSpan(i * _pleDim, _pleDim),
                    ple.AsSpan(i * pleWidth + index * _pleDim, _pleDim), pg.AsSpan(i * _pleDim, _pleDim));
            var pp = new float[n * _dim]; l.PleProj.Forward(pg, pp, n);
            pp = RmsRows(pp, n, _dim, l.PlePost, _eps);
            TensorPrimitives.Add(x, pp, x); TensorPrimitives.Multiply(x, l.Scale, x);
        }
        x = RmsRows(x, n, _dim, _outNorm, _eps);
        var pooled = new float[_dim];
        for (int i = 0; i < n; i++) TensorPrimitives.Add(pooled, x.AsSpan(i * _dim, _dim), pooled);
        TensorPrimitives.Divide(pooled, n, pooled);
        var result = new float[EmbeddingDimensions]; _output.Forward(pooled, result, 1);
        return result;
    }

    public void Dispose()
    {
        foreach (var layer in _layers) layer.Dispose();
        _pleProjection.Dispose(); _output.Dispose();
    }
}
