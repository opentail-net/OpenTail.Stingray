using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Audio.PersonaPlex;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>Bark causal GPT dimensions (suno/bark-small config; the semantic and coarse stages share them).</summary>
public static class BarkArchitecture
{
    public const int Layers = 12;
    public const int Heads = 12;
    public const int Hidden = 768;
    public const int HeadDim = 64;
    public const int MlpHidden = 3072;
    public const int BlockSize = 1024;
    public const float LayerNormEps = 1e-5f;
    public const int SemanticInputVocab = 129600;
    public const int SemanticOutputVocab = 10048;
    public const int CoarseInputVocab = 12096;
    public const int CoarseOutputVocab = 12096;
}

/// <summary>
/// Bark causal GPT (stage B2 for the semantic model, and the coarse model's shape): token and position embeddings, 12 pre-norm
/// blocks (LayerNorm without bias, fused QKV without bias, causal attention with scale 1/sqrt(64), GELU MLP), a final LayerNorm and
/// a bias-free head. Port of <c>transformers</c> <c>models/bark/modeling_bark.py</c> (<c>BarkCausalModel</c>, <c>BarkBlock</c>,
/// <c>BarkSelfAttention</c>, <c>BarkMLP</c>), read 2026-12-18.
/// <para>
/// Not verified against reference values (no Python here). The step is checked for shapes, finiteness and determinism on the real
/// checkpoint. Sampling and the generation loop are later stages.
/// </para>
/// </summary>
public sealed class BarkCausalGpt
{
    private readonly float[] _tokenEmbed;     // [vocabIn * 768]
    private readonly float[] _positionEmbed;  // [1024 * 768]
    private readonly Block[] _blocks;
    private readonly float[] _finalNormWeight;
    private readonly float[] _head;           // [vocabOut * 768]
    private readonly int _vocabIn;
    private readonly int _vocabOut;

    private sealed class Block
    {
        public required float[] Norm1, Norm2;   // [768]
        public required float[] AttProj;        // [2304 * 768]
        public required float[] OutProj;        // [768 * 768]
        public required float[] MlpIn;          // [3072 * 768]
        public required float[] MlpOut;         // [768 * 3072]
    }

    /// <summary>The KV cache of one sequence.</summary>
    public sealed class State
    {
        public int Position;
        public required float[][] K;   // [layer][1024 * 768]
        public required float[][] V;
    }

    private BarkCausalGpt(float[] tokenEmbed, float[] positionEmbed, Block[] blocks, float[] finalNorm, float[] head, int vocabIn, int vocabOut)
    {
        _tokenEmbed = tokenEmbed;
        _positionEmbed = positionEmbed;
        _blocks = blocks;
        _finalNormWeight = finalNorm;
        _head = head;
        _vocabIn = vocabIn;
        _vocabOut = vocabOut;
    }

    /// <summary>
    /// Loads a causal stage. <paramref name="prefix"/> is the checkpoint prefix (<c>semantic.</c> or <c>coarse_acoustics.</c>).
    /// Throws <see cref="InvalidDataException"/> on a missing tensor or a wrong length.
    /// </summary>
    public static BarkCausalGpt Load(Func<string, float[]> read, Func<string, bool> contains, string prefix, int vocabIn, int vocabOut)
    {
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(contains);
        const int D = BarkArchitecture.Hidden;

        float[] Need(string name, int length)
        {
            if (!contains(name)) throw new InvalidDataException($"Bark checkpoint is missing tensor '{name}'.");
            float[] v = read(name);
            if (v.Length != length) throw new InvalidDataException($"Bark tensor '{name}' has {v.Length} values; expected {length}.");
            return v;
        }

        var blocks = new Block[BarkArchitecture.Layers];
        for (int l = 0; l < blocks.Length; l++)
        {
            string p = $"{prefix}layers.{l}.";
            blocks[l] = new Block
            {
                Norm1 = Need(p + "layernorm_1.weight", D),
                Norm2 = Need(p + "layernorm_2.weight", D),
                AttProj = Need(p + "attn.att_proj.weight", 3 * D * D),
                OutProj = Need(p + "attn.out_proj.weight", D * D),
                MlpIn = Need(p + "mlp.in_proj.weight", BarkArchitecture.MlpHidden * D),
                MlpOut = Need(p + "mlp.out_proj.weight", D * BarkArchitecture.MlpHidden),
            };
        }

        return new BarkCausalGpt(
            tokenEmbed: Need(prefix + "input_embeds_layer.weight", vocabIn * D),
            positionEmbed: Need(prefix + "position_embeds_layer.weight", BarkArchitecture.BlockSize * D),
            blocks: blocks,
            finalNorm: Need(prefix + "layernorm_final.weight", D),
            head: Need(prefix + "lm_head.weight", vocabOut * D),
            vocabIn: vocabIn,
            vocabOut: vocabOut);
    }

    /// <summary>A fresh cache for one sequence.</summary>
    public State NewState()
    {
        var k = new float[BarkArchitecture.Layers][];
        var v = new float[BarkArchitecture.Layers][];
        for (int l = 0; l < k.Length; l++)
        {
            k[l] = new float[BarkArchitecture.BlockSize * BarkArchitecture.Hidden];
            v[l] = new float[BarkArchitecture.BlockSize * BarkArchitecture.Hidden];
        }
        return new State { Position = 0, K = k, V = v };
    }

    /// <summary>
    /// One position: feeds <paramref name="token"/> at the next position and returns the logits over the output vocabulary.
    /// </summary>
    public float[] Step(int token, State st) => StepVector(TokenEmbedding(token), st);

    /// <summary>The input-embedding row for one token id, before the position embedding is added.</summary>
    public float[] TokenEmbedding(int token)
    {
        if (token < 0 || token >= _vocabIn) throw new ArgumentOutOfRangeException(nameof(token), token, "Token outside the input vocabulary.");
        return _tokenEmbed.AsSpan(token * BarkArchitecture.Hidden, BarkArchitecture.Hidden).ToArray();
    }

    /// <summary>
    /// One position from an input embedding. The semantic stage's prompt is a sum of two embeddings per position (text and
    /// history), so it enters here rather than as a token id. The position embedding is added inside, as in the reference.
    /// </summary>
    public float[] StepVector(ReadOnlySpan<float> tokenEmbedding, State st)
    {
        ArgumentNullException.ThrowIfNull(st);
        if (tokenEmbedding.Length != BarkArchitecture.Hidden) throw new ArgumentException("Embedding must be 768 wide.", nameof(tokenEmbedding));
        if (st.Position >= BarkArchitecture.BlockSize) throw new InvalidOperationException("Bark sequence is past the block size (1024).");

        const int D = BarkArchitecture.Hidden;
        int pos = st.Position;
        var x = new float[D];
        for (int i = 0; i < D; i++) x[i] = tokenEmbedding[i] + _positionEmbed[pos * D + i];

        for (int l = 0; l < _blocks.Length; l++)
        {
            Block b = _blocks[l];
            var h = LayerNorm(x, b.Norm1);
            var qkv = Project(h, b.AttProj, D, 3 * D);
            Array.Copy(qkv, D, st.K[l], pos * D, D);
            Array.Copy(qkv, 2 * D, st.V[l], pos * D, D);
            var merged = Attend(qkv.AsSpan(0, D), st.K[l], st.V[l], pos);
            var attnOut = Project(merged, b.OutProj, D, D);
            for (int i = 0; i < D; i++) x[i] += attnOut[i];

            var h2 = LayerNorm(x, b.Norm2);
            var mlp = Project(h2, b.MlpIn, D, BarkArchitecture.MlpHidden);
            MimiCodecDecoder.GeluErfInPlace(mlp);
            var mlpOut = Project(mlp, b.MlpOut, BarkArchitecture.MlpHidden, D);
            for (int i = 0; i < D; i++) x[i] += mlpOut[i];
        }

        st.Position = pos + 1;
        var final = LayerNorm(x, _finalNormWeight);
        return Project(final, _head, D, _vocabOut);
    }

    /// <summary>Token embeddings for a list of ids, row-major [count, 768]; a stage's prompt is built from these.</summary>
    public float[] TokenEmbeddings(ReadOnlySpan<int> tokens)
    {
        const int D = BarkArchitecture.Hidden;
        var output = new float[tokens.Length * D];
        for (int i = 0; i < tokens.Length; i++)
        {
            int token = tokens[i];
            if (token < 0 || token >= _vocabIn) throw new ArgumentOutOfRangeException(nameof(tokens), token, "Token outside the input vocabulary.");
            _tokenEmbed.AsSpan(token * D, D).CopyTo(output.AsSpan(i * D, D));
        }
        return output;
    }

    /// <summary>
    /// Feeds a whole prompt at once into an empty state. Each projection is one batched GEMM over the rows, so every weight is
    /// read once per prompt, not once per token: a single-token step reads about 0.4 GB of weights and is memory-bound.
    /// Returns the logits of the last row, equal to <see cref="StepVector"/> over the same rows to FP32 rounding.
    /// </summary>
    /// <param name="embeddings">Row-major [length, 768] input embeddings; the position embedding is added inside.</param>
    public float[] Prefill(ReadOnlySpan<float> embeddings, State st)
    {
        ArgumentNullException.ThrowIfNull(st);
        const int D = BarkArchitecture.Hidden;
        const int Mlp = BarkArchitecture.MlpHidden;
        if (embeddings.Length == 0 || embeddings.Length % D != 0)
            throw new ArgumentException("Embeddings must be a non-empty [length, 768] block.", nameof(embeddings));
        if (st.Position != 0) throw new InvalidOperationException("Prefill needs an empty state.");
        int len = embeddings.Length / D;
        if (len > BarkArchitecture.BlockSize) throw new InvalidOperationException("Bark sequence is past the block size (1024).");

        var x = new float[len * D];
        for (int i = 0; i < x.Length; i++) x[i] = embeddings[i] + _positionEmbed[i];
        var h = new float[len * D];
        var qkv = new float[len * 3 * D];
        var merged = new float[len * D];
        var attn = new float[len * D];
        var mlp = new float[len * Mlp];
        var mlpOut = new float[len * D];

        for (int l = 0; l < _blocks.Length; l++)
        {
            Block b = _blocks[l];
            LayerNormRows(x, len, b.Norm1, h);
            DenseKernels.LinearBatchedNoBias(h, b.AttProj, qkv, len, D, 3 * D);
            for (int i = 0; i < len; i++)
            {
                qkv.AsSpan(i * 3 * D + D, D).CopyTo(st.K[l].AsSpan(i * D, D));
                qkv.AsSpan(i * 3 * D + 2 * D, D).CopyTo(st.V[l].AsSpan(i * D, D));
            }
            BarkAttention.Multihead(qkv, len, merged, causal: true);
            DenseKernels.LinearBatchedNoBias(merged, b.OutProj, attn, len, D, D);
            for (int i = 0; i < x.Length; i++) x[i] += attn[i];

            LayerNormRows(x, len, b.Norm2, h);
            DenseKernels.LinearBatchedNoBias(h, b.MlpIn, mlp, len, D, Mlp);
            MimiCodecDecoder.GeluErfInPlace(mlp);
            DenseKernels.LinearBatchedNoBias(mlp, b.MlpOut, mlpOut, len, Mlp, D);
            for (int i = 0; i < x.Length; i++) x[i] += mlpOut[i];
        }

        st.Position = len;
        float[] last = LayerNorm(x.AsSpan((len - 1) * D, D), _finalNormWeight);
        return Project(last, _head, D, _vocabOut);
    }

    /// <summary>LayerNorm over each row of a [rows, 768] block, with an optional bias (the fine model's).</summary>
    internal static void LayerNormRows(float[] x, int rows, float[] weight, float[] output, float[]? bias = null)
    {
        const int D = BarkArchitecture.Hidden;
        for (int i = 0; i < rows; i++)
            LayerNorm(x.AsSpan(i * D, D), weight, bias).CopyTo(output.AsSpan(i * D, D));
    }

    /// <summary>LayerNorm over one vector, weight only (Bark's causal stages have no LayerNorm bias), eps 1e-5.</summary>
    internal static float[] LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight) => LayerNorm(x, weight, default);

    /// <summary>
    /// LayerNorm over one vector with an optional bias (the fine model has one; an empty bias adds nothing), eps 1e-5.
    /// Mean and variance in double, as both Bark models need for the reference's numbers.
    /// </summary>
    internal static float[] LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias)
    {
        var y = new float[x.Length];
        double mean = 0;
        for (int i = 0; i < x.Length; i++) mean += x[i];
        mean /= x.Length;
        double variance = 0;
        for (int i = 0; i < x.Length; i++) { double d = x[i] - mean; variance += d * d; }
        variance /= x.Length;
        float inv = (float)(1.0 / Math.Sqrt(variance + BarkArchitecture.LayerNormEps));
        if (bias.IsEmpty)
            for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i];
        else
            for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i] + bias[i];
        return y;
    }

    /// <summary>
    /// y = W x for one vector. Each output row is one managed dot product, and large projections split their rows over the
    /// threads, so every output is computed the same way at any thread count. The shared pointer mat-vec kernel gave wrong and
    /// nondeterministic results under this pattern (many small calls per decode step) with more than one thread; see
    /// docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md, "Open findings".
    /// </summary>
    private static float[] Project(float[] x, float[] weight, int inDim, int outDim)
    {
        var y = new float[outDim];
        if (outDim < 2048)
        {
            for (int o = 0; o < outDim; o++) y[o] = System.Numerics.Tensors.TensorPrimitives.Dot(weight.AsSpan(o * inDim, inDim), x);
            return y;
        }
        int chunks = Math.Min(Environment.ProcessorCount, outDim);
        int per = (outDim + chunks - 1) / chunks;
        System.Threading.Tasks.Parallel.For(0, chunks, c =>
        {
            int from = c * per, to = Math.Min(outDim, from + per);
            for (int o = from; o < to; o++) y[o] = System.Numerics.Tensors.TensorPrimitives.Dot(weight.AsSpan(o * inDim, inDim), x);
        });
        return y;
    }

    /// <summary>Causal multi-head attention of one query over cache positions 0..pos (scale 1/sqrt(head dim)).</summary>
    private static float[] Attend(ReadOnlySpan<float> q, float[] keys, float[] values, int pos)
    {
        const int D = BarkArchitecture.Hidden;
        const int H = BarkArchitecture.HeadDim;
        var outBuf = new float[D];
        int n = pos + 1;
        float scale = 1f / MathF.Sqrt(H);
        var scores = new float[n];
        for (int h = 0; h < BarkArchitecture.Heads; h++)
        {
            int qo = h * H;
            ReadOnlySpan<float> qh = q.Slice(qo, H);
            float max = float.NegativeInfinity;
            for (int j = 0; j < n; j++)
            {
                float s = System.Numerics.Tensors.TensorPrimitives.Dot(qh, keys.AsSpan(j * D + qo, H)) * scale;
                scores[j] = s;
                if (s > max) max = s;
            }
            float sum = 0f;
            for (int j = 0; j < n; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
            Span<float> oh = outBuf.AsSpan(qo, H);
            for (int j = 0; j < n; j++)
                System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(values.AsSpan(j * D + qo, H), scores[j] / sum, oh, oh);
        }
        return outBuf;
    }
}
