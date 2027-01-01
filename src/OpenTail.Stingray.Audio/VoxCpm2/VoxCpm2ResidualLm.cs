using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// The second, small language model of VoxCPM: a causal MiniCPM decoder without words of its own. It reads states and gives states, from <c>minicpm.cpp</c>'s <c>residual_lm_config</c> and
/// <c>minicpm_layer</c>. It has the sizes of the first language model with fewer layers: eight in VoxCPM2, where no position is rotated (<c>residual_lm_no_rope</c>), which is why it is not a
/// <see cref="ForwardPass"/>, and six in the first VoxCPM, which rotates them.
/// </summary>
public sealed class VoxCpm2ResidualLm
{
    public const float RmsNormEps = 1e-5f;

    private readonly int _hidden, _ffn, _heads, _kvHeads, _headDim;
    private readonly float[] _factors;
    private readonly float[]? _cos, _sin; // where the model knows positions

    private sealed record Layer(float[] InputNorm, DenseMatrix Q, DenseMatrix K, DenseMatrix V, DenseMatrix O, float[] PostNorm, DenseMatrix Gate, DenseMatrix Up, DenseMatrix Down);

    private readonly Layer[] _layers;
    private readonly float[] _finalNorm;
    private readonly HeadKvCache[] _cache;

    private VoxCpm2ResidualLm(Layer[] layers, float[] finalNorm, VoxCpm2Config config)
    {
        _layers = layers;
        _finalNorm = finalNorm;
        _cache = new HeadKvCache[layers.Length];
        (_hidden, _ffn, _heads, _kvHeads, _factors) = (config.HiddenDim, config.FfnDim, config.NumHeads, config.NumKvHeads, config.RopeFactors);
        _headDim = 2 * _factors.Length;
        if (config.ResidualHasPositions) (_cos, _sin) = VoxCpm2MiniCpmBidirectionalStack.RopeTable(_factors, config.MaxRows);
        Reset();
    }

    /// <summary>The model reads its weights from <paramref name="source"/> while it runs, so the checkpoint must stay open.</summary>
    public static VoxCpm2ResidualLm Load(AudioCppPackedTensorSource source)
    {
        var config = VoxCpm2Config.Read(source.Model);
        int headDim = 2 * config.RopeFactors.Length, qOut = config.NumHeads * headDim, kvOut = config.NumKvHeads * headDim, hidden = config.HiddenDim, ffn = config.FfnDim;
        var layers = new Layer[config.ResidualLayers];
        for (int i = 0; i < layers.Length; i++)
        {
            string p = $"weights/residual_lm.layers.{i}.";
            DenseMatrix Weight(string name, int rows, int columns) => source.GetStepMatrixInFile(p + name + ".weight", rows, columns);
            layers[i] = new Layer(
                source.GetTensor(p + "input_layernorm.weight"),
                Weight("self_attn.q_proj", qOut, hidden), Weight("self_attn.k_proj", kvOut, hidden),
                Weight("self_attn.v_proj", kvOut, hidden), Weight("self_attn.o_proj", hidden, qOut),
                source.GetTensor(p + "post_attention_layernorm.weight"),
                Weight("mlp.gate_proj", ffn, hidden), Weight("mlp.up_proj", ffn, hidden), Weight("mlp.down_proj", hidden, ffn));
        }
        var finalNorm = source.GetTensor("weights/residual_lm.norm.weight");
        return new VoxCpm2ResidualLm(layers, finalNorm, config);
    }

    /// <summary>Clears the KV cache (real `.reset()` before a fresh generation).</summary>
    public void Reset()
    {
        for (int l = 0; l < _cache.Length; l++) _cache[l] = new HeadKvCache(_kvHeads, _headDim, queryHeads: _heads);
    }

    /// <summary>Appends one row as the next position and returns the state there, after the final norm. VoxCPM2 has no rotation by position here (`no_rope=true`); the first VoxCPM does.</summary>
    public float[] Step(float[] row) => Run(row, 1);

    /// <summary>The same for <paramref name="rows"/> rows, laid one after another: each sees those before it. Returns the last one's state.</summary>
    public float[] Run(float[] input, int rows)
    {
        if (rows < 1 || input.Length != rows * _hidden) throw new ArgumentException($"{input.Length} values are not {rows} rows of {_hidden}.", nameof(input));
        int qOut = _heads * _headDim, kvOut = _kvHeads * _headDim, from = _cache[0].Count;
        float[] hidden = [.. input], normed = new float[hidden.Length], change = new float[hidden.Length];
        float[] q = new float[rows * qOut], k = new float[rows * kvOut], v = new float[rows * kvOut], context = new float[rows * qOut];
        float[] gate = new float[rows * _ffn], up = new float[rows * _ffn];
        for (int l = 0; l < _layers.Length; l++)
        {
            Layer layer = _layers[l];
            Norm(hidden, normed, layer.InputNorm);
            layer.Q.ApplyRows(normed, q, rows);
            layer.K.ApplyRows(normed, k, rows);
            layer.V.ApplyRows(normed, v, rows);
            for (int r = 0; r < rows; r++)
            {
                if (_cos is not null)
                {
                    Turn(q.AsSpan(r * qOut, qOut), from + r);
                    Turn(k.AsSpan(r * kvOut, kvOut), from + r);
                }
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
        float[] last = hidden[^_hidden..], state = new float[_hidden];
        Norm(last, state, _finalNorm);
        return state;
    }

    private void Turn(Span<float> heads, int position)
    {
        int half = _factors.Length;
        for (int at = 0; at < heads.Length; at += _headDim) VoxCpm2MiniCpmBidirectionalStack.Rotate(heads.Slice(at, _headDim), _cos.AsSpan(position * half, half), _sin.AsSpan(position * half, half));
    }

    private unsafe void Norm(float[] x, float[] y, float[] weight)
    {
        fixed (float* from = x, to = y, w = weight)
            for (int at = 0; at < x.Length; at += _hidden) SimdKernels.RmsNorm(to + at, from + at, w, _hidden, RmsNormEps);
    }
}
