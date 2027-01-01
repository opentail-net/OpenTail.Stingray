using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// Native C# port of VoxCPM2's "residual LM" -- a real, SEPARATE small (8-layer) MiniCPM-style
/// CAUSAL autoregressive decoder, from `minicpm.cpp`'s `residual_lm_config`/`minicpm_layer`
/// (`is_causal=true` for this model, unlike the local encoder/DiT decoder's bidirectional use of
/// the same per-layer math) and `minicpm_blocks.h` (not guessed). Real config: same
/// `hidden_size=2048`/`num_attention_heads=16`/`num_key_value_heads=2`/`head_dim=128`/
/// `intermediate_size=6144` as `base_lm` (inherited via `residual_lm_config`), but only 8 layers
/// and `no_rope=true` (RoPE completely disabled -- confirmed via `apply_minicpm_rope`'s real
/// `if (config.no_rope) return input;` early-out). No token embedding or LM head at all (real
/// tensor dump confirms neither `embed_tokens` nor `lm_head` exist for `residual_lm` -- this
/// model NEVER does a vocabulary lookup or computes logits, it only ever consumes precomputed
/// embeddings and returns hidden states, exactly like `base_lm`'s own per-step
/// `ForwardEmbedding` calls -- but unlike `base_lm`, `ForwardPass`'s generic `minicpm`-
/// architecture graph cannot be reused here because it has no way to disable RoPE per
/// checkpoint, so this is a genuinely bespoke, from-scratch causal decoder with its own real
/// persistent per-step KV cache (`use_mup=false` inherited too, so no residual/embedding
/// scaling anywhere, same as `base_lm`).
/// </summary>
public sealed class VoxCpm2ResidualLm
{
    public const int HiddenDim = 2048;
    public const int NumHeads = 16;
    public const int NumKvHeads = 2;
    public const int HeadDim = 128;
    public const int FfnDim = 6144;
    public const int NumLayers = 8;
    public const float RmsNormEps = 1e-5f;

    private sealed record Layer(float[] InputNorm, DenseMatrix Q, DenseMatrix K, DenseMatrix V, DenseMatrix O, float[] PostNorm, DenseMatrix Gate, DenseMatrix Up, DenseMatrix Down);

    private readonly Layer[] _layers;
    private readonly float[] _finalNorm;
    private readonly HeadKvCache[] _cache = new HeadKvCache[NumLayers];

    private VoxCpm2ResidualLm(Layer[] layers, float[] finalNorm)
    {
        _layers = layers;
        _finalNorm = finalNorm;
        Reset();
    }

    /// <summary>The model reads its weights from <paramref name="source"/> while it runs, so the checkpoint must stay open.</summary>
    public static VoxCpm2ResidualLm Load(AudioCppPackedTensorSource source)
    {
        const int qOut = NumHeads * HeadDim, kvOut = NumKvHeads * HeadDim;
        var layers = new Layer[NumLayers];
        for (int i = 0; i < NumLayers; i++)
        {
            string p = $"weights/residual_lm.layers.{i}.";
            DenseMatrix Weight(string name, int rows, int columns) => source.GetStepMatrixInFile(p + name + ".weight", rows, columns);
            layers[i] = new Layer(
                source.GetTensor(p + "input_layernorm.weight"),
                Weight("self_attn.q_proj", qOut, HiddenDim), Weight("self_attn.k_proj", kvOut, HiddenDim),
                Weight("self_attn.v_proj", kvOut, HiddenDim), Weight("self_attn.o_proj", HiddenDim, qOut),
                source.GetTensor(p + "post_attention_layernorm.weight"),
                Weight("mlp.gate_proj", FfnDim, HiddenDim), Weight("mlp.up_proj", FfnDim, HiddenDim), Weight("mlp.down_proj", HiddenDim, FfnDim));
        }
        var finalNorm = source.GetTensor("weights/residual_lm.norm.weight");
        return new VoxCpm2ResidualLm(layers, finalNorm);
    }

    /// <summary>Clears the KV cache (real `.reset()` before a fresh generation).</summary>
    public void Reset()
    {
        for (int l = 0; l < NumLayers; l++)
        {
            _cache[l] = new HeadKvCache(NumKvHeads, HeadDim, queryHeads: NumHeads);
        }
    }

    /// <summary>Appends one row as the next position and returns the state there, after the final norm. There is no rotation by position anywhere (`no_rope=true` for this model).</summary>
    public float[] Step(float[] row) => Run(row, 1);

    /// <summary>The same for <paramref name="rows"/> rows, laid one after another: each sees those before it. Returns the last one's state.</summary>
    public float[] Run(float[] input, int rows)
    {
        if (rows < 1 || input.Length != rows * HiddenDim) throw new ArgumentException($"{input.Length} values are not {rows} rows of {HiddenDim}.", nameof(input));
        const int qOut = NumHeads * HeadDim, kvOut = NumKvHeads * HeadDim;
        float[] hidden = [.. input], normed = new float[hidden.Length], change = new float[hidden.Length];
        float[] q = new float[rows * qOut], k = new float[rows * kvOut], v = new float[rows * kvOut], context = new float[rows * qOut];
        float[] gate = new float[rows * FfnDim], up = new float[rows * FfnDim];
        for (int l = 0; l < NumLayers; l++)
        {
            Layer layer = _layers[l];
            Norm(hidden, normed, layer.InputNorm);
            layer.Q.ApplyRows(normed, q, rows);
            layer.K.ApplyRows(normed, k, rows);
            layer.V.ApplyRows(normed, v, rows);
            for (int r = 0; r < rows; r++)
            {
                _cache[l].Append(k.AsSpan(r * kvOut, kvOut), v.AsSpan(r * kvOut, kvOut));
                _cache[l].Attend(q, context, r * qOut);
            }
            layer.O.ApplyRows(context, change, rows);
            TensorPrimitives.Add(hidden, change, hidden);

            Norm(hidden, normed, layer.PostNorm);
            layer.Gate.ApplyRows(normed, gate, rows);
            layer.Up.ApplyRows(normed, up, rows);
            unsafe { fixed (float* g = gate, u = up) SimdKernels.SiLuMul(g, u, gate.Length); }
            layer.Down.ApplyRows(gate, change, rows);
            TensorPrimitives.Add(hidden, change, hidden);
        }
        float[] last = hidden[^HiddenDim..], state = new float[HiddenDim];
        Norm(last, state, _finalNorm);
        return state;
    }

    private static unsafe void Norm(float[] x, float[] y, float[] weight)
    {
        fixed (float* from = x, to = y, w = weight)
            for (int at = 0; at < x.Length; at += HiddenDim) SimdKernels.RmsNorm(to + at, from + at, w, HiddenDim, RmsNormEps);
    }
}
