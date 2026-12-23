using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// A prompt as the picture's steps use it: the text tokens' keys and values in every block. Text sees only text before it and is
/// modulated with time zero, so these depend on neither the picture nor the step.
/// </summary>
public sealed class QwenImage21Prompt
{
    internal readonly float[][] Keys, Values;
    public int Tokens { get; }

    internal QwenImage21Prompt(int tokens, int layers) => (Tokens, Keys, Values) = (tokens, new float[layers][], new float[layers][]);
}

/// <summary>
/// Qwen-Image 2.1 transformer, text to picture, on the processor or with its blocks on a graphics device. The sequence is the text
/// tokens followed by the picture tokens; all blocks share one modulation and nothing has a bias. Weights stay as the file stores them.
/// Reference: diffusers transformer_qwenimage21.py and stable-diffusion.cpp qwen_image_2_1.hpp.
/// </summary>
public sealed class QwenImage21Model : IDisposable
{
    private readonly QwenImage21Params _p;
    private readonly IWeightLoader _weights;
    private readonly IComputeBackend? _device;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private QwenImage21GpuBlocks? _gpuBlocks;

    /// <summary>Sees the picture tokens [tokens, hidden] after each block on the processor, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    /// <param name="device">Runs the blocks of every step there when it can (see <see cref="QwenImage21GpuBlocks.FitsOn"/>).</param>
    public QwenImage21Model(IWeightLoader weights, QwenImage21Params? parameters = null, IComputeBackend? device = null)
    {
        _p = parameters ?? new QwenImage21Params();
        _p.Validate();
        _weights = weights;
        _device = QwenImage21GpuBlocks.FitsOn(device, weights, _p) ? device : null;
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
    }

    public bool RunsOnDevice => _device is not null;

    /// <summary>The text tokens through every block.</summary>
    /// <param name="textEmbeds">Text encoder states [tokens, TextDim].</param>
    public QwenImage21Prompt ReadPrompt(float[] textEmbeds)
    {
        if (textEmbeds.Length == 0 || textEmbeds.Length % _p.TextDim != 0)
            throw new ArgumentException($"Text states have {textEmbeds.Length} values, not a multiple of {_p.TextDim}.", nameof(textEmbeds));
        int count = textEmbeds.Length / _p.TextDim;
        var x = ProjectText(textEmbeds, count);
        var modulation = Modulation(TimeEmbedding(0f));
        var rope = QwenImage21RoPE.Build(QwenImage21RoPE.TextPositions(count), _p.AxesDim, _p.RopeTheta);
        var prompt = new QwenImage21Prompt(count, _p.NumLayers);
        for (int layer = 0; layer < _p.NumLayers; layer++)
            (prompt.Keys[layer], prompt.Values[layer]) = Block(layer, x, modulation, rope, null);
        return prompt;
    }

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">Noisy latent [channels, latentHeight, latentWidth].</param>
    /// <param name="sigma">Noise level of this step, 0 to 1.</param>
    /// <returns>Velocity [channels, latentHeight, latentWidth].</returns>
    public float[] Forward(float[] latent, int latentHeight, int latentWidth, float sigma, QwenImage21Prompt prompt)
    {
        int c = _p.LatentChannels, d = _p.HiddenSize, count = latentHeight * latentWidth;
        if (latent.Length != c * count)
            throw new ArgumentException($"Latent has {latent.Length} values, expected {c} x {latentHeight} x {latentWidth}.", nameof(latent));

        var tokens = new float[count * c];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < count; i++) tokens[i * c + ch] = latent[ch * count + i];
        var x = Linear("img_in.weight", tokens, count, c, d);

        float[] temb = TimeEmbedding(sigma);
        float[][] modulation = Modulation(temb);
        if (_device is not null)
        {
            if (_gpuBlocks?.Fits(prompt, latentHeight, latentWidth) != true)
            {
                var (weights, old) = (_gpuBlocks?.TakeWeights(), _gpuBlocks);
                old?.Dispose();
                var rope = QwenImage21RoPE.Build(QwenImage21RoPE.ImagePositions(prompt.Tokens, latentHeight, latentWidth), _p.AxesDim, _p.RopeTheta);
                _gpuBlocks = new QwenImage21GpuBlocks(_device, _weights, _p, prompt, latentHeight, latentWidth, rope, weights);
            }
            _gpuBlocks.Run(x, modulation);
        }
        else
        {
            var rope = QwenImage21RoPE.Build(QwenImage21RoPE.ImagePositions(prompt.Tokens, latentHeight, latentWidth), _p.AxesDim, _p.RopeTheta);
            for (int layer = 0; layer < _p.NumLayers; layer++)
            {
                Block(layer, x, modulation, rope, prompt);
                BlockOutput?.Invoke(layer, x);
            }
        }

        var scale = Linear("norm_out.linear.weight", Silu(temb), 1, d, d);
        TensorPrimitives.Add(scale, 1f, scale);
        var projected = Linear("proj_out.weight", NormScale(x, scale), count, d, c);
        var velocity = new float[c * count];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < count; i++) velocity[ch * count + i] = projected[i * c + ch];
        return velocity;
    }

    /// <summary>
    /// One block on <paramref name="x"/> in place: picture tokens, which see the prompt and all of the picture, or without a prompt the
    /// text tokens themselves, each of which sees itself and what is before it.
    /// </summary>
    /// <returns>The keys and values of these tokens.</returns>
    private (float[] Keys, float[] Values) Block(int layer, float[] x, float[][] modulation, (float[] Cos, float[] Sin) rope, QwenImage21Prompt? prompt)
    {
        int d = _p.HiddenSize, rows = x.Length / d, mlp = _p.MlpHidden;
        string block = $"transformer_blocks.{layer}.";

        var h = NormScale(x, modulation[0]);
        var q = Linear(block + "attn.to_q.weight", h, rows, d, d);
        var k = Linear(block + "attn.to_k.weight", h, rows, d, d);
        var v = Linear(block + "attn.to_v.weight", h, rows, d, d);
        DiffusionOps.RmsNorm(q, _reader.Get(block + "attn.norm_q.weight"), _p.HeadDim, _p.Eps);
        DiffusionOps.RmsNorm(k, _reader.Get(block + "attn.norm_k.weight"), _p.HeadDim, _p.Eps);
        QwenImage21RoPE.Apply(q, rope.Cos, rope.Sin, rows, _p.NumHeads, _p.HeadDim);
        QwenImage21RoPE.Apply(k, rope.Cos, rope.Sin, rows, _p.NumHeads, _p.HeadDim);

        var attention = new float[rows * d];
        if (prompt is null)
            PackedAttention.Run(q, k, v, attention, rows, rows, _p.NumHeads, _p.HeadDim, parallel: DiffusionParallel.Options(), range: row => (0, row + 1));
        else
            PackedAttention.Run(q, [.. prompt.Keys[layer], .. k], [.. prompt.Values[layer], .. v], attention, rows, prompt.Tokens + rows,
                _p.NumHeads, _p.HeadDim, parallel: DiffusionParallel.Options());
        DiffusionOps.ApplyGatedResidualRows(x, Linear(block + "attn.to_out.0.weight", attention, rows, d, d), rows, d, modulation[1]);

        var gateUp = Linear(block + "img_mlp.gate_up.weight", NormScale(x, modulation[2]), rows, d, 2 * mlp);
        var up = new float[rows * mlp];
        DiffusionParallel.For(0, rows, row =>
        {
            var gate = gateUp.AsSpan(row * 2 * mlp, mlp);
            DiffusionOps.SiluInPlace(gate);
            TensorPrimitives.Multiply(gate, gateUp.AsSpan(row * 2 * mlp + mlp, mlp), up.AsSpan(row * mlp, mlp));
        });
        DiffusionOps.ApplyGatedResidualRows(x, Linear(block + "img_mlp.out.weight", up, rows, mlp, d), rows, d, modulation[3]);
        return (k, v);
    }

    /// <summary>Text states through the text norm and the two text layers, [tokens, hidden].</summary>
    public float[] ProjectText(float[] textEmbeds, int count)
    {
        // The norm's weight is stored as scale - 1.
        var scale = (float[])_reader.Get("txt_in.text_norm.weight").Clone();
        TensorPrimitives.Add(scale, 1f, scale);
        var normed = (float[])textEmbeds.Clone();
        DiffusionOps.RmsNorm(normed, scale, _p.TextDim, _p.Eps);
        var h = Linear("txt_in.in_layer.weight", normed, count, _p.TextDim, _p.HiddenSize);
        DiffusionOps.GeluInPlace(h);
        return Linear("txt_in.out_layer.weight", h, count, _p.HiddenSize, _p.HiddenSize);
    }

    /// <summary>Sinusoid (cosines first) of 1000 sigma through the two time layers.</summary>
    public float[] TimeEmbedding(float sigma)
    {
        var sinusoid = DiffusionOps.SinusoidalTimestepEmbedding(sigma * 1000f, _p.TimeSinusoidDim, 10000f, flipSinToCos: true);
        var h = Linear("time_text_embed.timestep_embedder.linear_1.weight", sinusoid, 1, _p.TimeSinusoidDim, _p.HiddenSize);
        DiffusionOps.SiluInPlace(h);
        return Linear("time_text_embed.timestep_embedder.linear_2.weight", h, 1, _p.HiddenSize, _p.HiddenSize);
    }

    /// <summary>The shared modulation of one time: (1 + scale1), tanh(gate1), (1 + scale2), tanh(gate2).</summary>
    private float[][] Modulation(float[] temb)
    {
        int d = _p.HiddenSize;
        var all = Linear("modulation.1.weight", Silu(temb), 1, d, 4 * d);
        var parts = new float[4][];
        for (int i = 0; i < 4; i++)
        {
            parts[i] = all.AsSpan(i * d, d).ToArray();
            if (i % 2 == 0) TensorPrimitives.Add(parts[i], 1f, parts[i]);
            else TensorPrimitives.Tanh(parts[i], parts[i]);
        }
        return parts;
    }

    private static float[] Silu(float[] x)
    {
        var result = (float[])x.Clone();
        DiffusionOps.SiluInPlace(result);
        return result;
    }

    /// <summary>Every row normalised, then times <paramref name="scale"/>.</summary>
    private float[] NormScale(float[] x, float[] scale)
    {
        int d = _p.HiddenSize;
        var h = (float[])x.Clone();
        DiffusionOps.LayerNormNoAffine(h, d, _p.Eps);
        DiffusionParallel.For(0, h.Length / d, row => TensorPrimitives.Multiply(h.AsSpan(row * d, d), scale, h.AsSpan(row * d, d)));
        return h;
    }

    // Activations stay in FP32: the int8 ones are too coarse for diffusion modulation.
    private float[] Linear(string name, float[] x, int n, int inDim, int outDim) =>
        _linear.Linear(name, x, default, n, inDim, outDim, allowQ8: false);

    public void Dispose()
    {
        _gpuBlocks?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
