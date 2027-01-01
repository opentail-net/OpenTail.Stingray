using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Cpu;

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
/// <para>
/// Precision of the layers' matrices and the head (<see cref="Q8EnvironmentVariable"/>): a step reads all of them, so its time goes with their size. Float32 is the default: over 32 clips
/// each (2027-01-01) Whisper base read 30 of them back word for word, 28 in Q8_0 and 25 in bfloat16, with 4.31, 4.17 and 4.22 of 5 for predicted naturalness. That bfloat16 is worse than
/// Q8_0 there says how much of it is chance, but it was not shown to be as good. The embeddings, the LayerNorms and the fine model always stay float32.
/// </para>
/// </summary>
public sealed class BarkCausalGpt
{
    /// <summary>Environment switch for the precision: <c>1</c> means Q8_0, <c>16</c> bfloat16; unset or any other value means float32.</summary>
    public const string Q8EnvironmentVariable = "STINGRAY_TTS_BARK_Q8";

    private readonly float[] _tokenEmbed;     // [vocabIn * 768]
    private readonly float[] _positionEmbed;  // [1024 * 768]
    private readonly Gpt2Network _layers;
    private readonly float[] _finalNormWeight;
    private readonly DenseMatrix _head;       // [vocabOut * 768]
    private readonly int _vocabIn;
    private readonly int _vocabOut;

    /// <summary>How the block projections and the head are stored (see the class remarks).</summary>
    public DensePrecision Precision => _head.Precision;

    /// <summary>One sequence: how far it is, and each layer's keys and values.</summary>
    public sealed class State
    {
        public int Position;
        public required HeadKvCache[] Layers;
    }

    private BarkCausalGpt(float[] tokenEmbed, float[] positionEmbed, Gpt2Network layers, float[] finalNorm, DenseMatrix head, int vocabIn, int vocabOut)
    {
        _tokenEmbed = tokenEmbed;
        _positionEmbed = positionEmbed;
        _layers = layers;
        _finalNormWeight = finalNorm;
        _head = head;
        _vocabIn = vocabIn;
        _vocabOut = vocabOut;
    }

    /// <summary>
    /// Loads a causal stage. <paramref name="prefix"/> is the checkpoint prefix (<c>semantic.</c> or <c>coarse_acoustics.</c>).
    /// <paramref name="precision"/> is that of the projections and the head (see the class remarks); null reads <see cref="Q8EnvironmentVariable"/>
    /// once, here. Throws <see cref="InvalidDataException"/> on a missing tensor or a wrong length.
    /// </summary>
    public static BarkCausalGpt Load(Func<string, float[]> read, Func<string, bool> contains, string prefix, int vocabIn, int vocabOut, DensePrecision? precision = null)
    {
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(contains);
        const int D = BarkArchitecture.Hidden;
        DensePrecision stored = precision ?? DenseMatrix.PrecisionFrom(Q8EnvironmentVariable, DensePrecision.Float32);

        var weights = new BarkWeights(read, contains, prefix);
        return new BarkCausalGpt(
            tokenEmbed: weights.Read("input_embeds_layer.weight", vocabIn * D),
            positionEmbed: weights.Read("position_embeds_layer.weight", BarkArchitecture.BlockSize * D),
            layers: weights.Layers(stored, normBias: false),
            finalNorm: weights.Read("layernorm_final.weight", D),
            head: weights.Matrix("lm_head.weight", vocabOut, D, stored),
            vocabIn: vocabIn,
            vocabOut: vocabOut);
    }

    /// <summary>A fresh cache for one sequence.</summary>
    public State NewState() => new() { Position = 0, Layers = _layers.NewCache(BarkArchitecture.BlockSize) };

    /// <summary>
    /// One position: feeds <paramref name="token"/> at the next position and returns the logits over the output vocabulary, or over <paramref name="outputs"/> of it.
    /// </summary>
    public float[] Step(int token, State st, Range? outputs = null) => StepVector(TokenEmbedding(token), st, outputs);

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
    public float[] StepVector(ReadOnlySpan<float> tokenEmbedding, State st, Range? outputs = null)
    {
        ArgumentNullException.ThrowIfNull(st);
        if (tokenEmbedding.Length != BarkArchitecture.Hidden) throw new ArgumentException("Embedding must be 768 wide.", nameof(tokenEmbedding));
        if (st.Position >= BarkArchitecture.BlockSize) throw new InvalidOperationException("Bark sequence is past the block size (1024).");

        const int D = BarkArchitecture.Hidden;
        int pos = st.Position;
        var x = new float[D];
        TensorPrimitives.Add(tokenEmbedding, _positionEmbed.AsSpan(pos * D, D), x);
        _layers.Step(x, st.Layers);
        st.Position = pos + 1;
        var final = LayerNorm(x, _finalNormWeight);
        return _head.Apply(final, outputs ?? Range.All);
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
    /// <param name="outputs">The part of the output vocabulary to return the logits of; left out, all of it.</param>
    public float[] Prefill(ReadOnlySpan<float> embeddings, State st, Range? outputs = null)
    {
        ArgumentNullException.ThrowIfNull(st);
        const int D = BarkArchitecture.Hidden;
        if (embeddings.Length == 0 || embeddings.Length % D != 0)
            throw new ArgumentException("Embeddings must be a non-empty [length, 768] block.", nameof(embeddings));
        if (st.Position != 0) throw new InvalidOperationException("Prefill needs an empty state.");
        int len = embeddings.Length / D;
        if (len > BarkArchitecture.BlockSize) throw new InvalidOperationException("Bark sequence is past the block size (1024).");

        var x = new float[len * D];
        TensorPrimitives.Add(embeddings, _positionEmbed.AsSpan(0, x.Length), x);
        x = _layers.Run(x, len, from: len - 1, st.Layers);

        st.Position = len;
        return _head.Apply(LayerNorm(x, _finalNormWeight), outputs ?? Range.All);
    }

    /// <summary>LayerNorm over one vector, weight only (Bark's causal stages have no LayerNorm bias).</summary>
    internal static float[] LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight)
    {
        var y = new float[x.Length];
        Gpt2Network.Norm(x, weight, default, y);
        return y;
    }
}
