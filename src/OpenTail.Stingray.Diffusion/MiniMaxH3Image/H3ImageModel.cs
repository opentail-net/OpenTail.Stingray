using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.Krea2;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary>
/// MiniMax-H3-Image's transformer, on the processor or with its blocks on a graphics device: equal blocks over the prompt's tokens followed by the picture's, where the two
/// kinds have a modulation of their own. It is distilled to six noise levels, with a correction to its last layer for each.
/// Reference: stable-diffusion.cpp src/model/diffusion/minimax_h3.hpp.
/// </summary>
public sealed class H3ImageModel : IDisposable
{
    /// <summary>The kinds of rows, in the order in which a block's modulation holds them. The third kind, sound, is not used.</summary>
    private const int Picture = 0, Text = 1;

    private const int Kinds = 3;

    /// <summary>The noise levels that the model was distilled for.</summary>
    private static readonly float[] Levels = [1f, 0.9675236940383911f, 0.8875485062599182f, 0.75f, 0.5327739119529724f, 0.23200887441635132f, 0f];

    public const int DefaultSteps = 6;

    private readonly H3ImageParams _p;
    private readonly IWeightLoader _weights;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly H3BlockShape _shape;
    private readonly IComputeBackend? _device;
    private readonly int _rotaryPairsPerAxis;
    private IH3Blocks? _blocks;

    /// <summary>Sees the rows [text + picture, hidden] after each block on the processor, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    /// <param name="device">Runs the blocks of every step there when their weights fit.</param>
    public H3ImageModel(IWeightLoader weights, IComputeBackend? device = null)
    {
        _p = H3ImageParams.FromWeights(weights);
        _weights = weights;
        _reader = new CachedWeightReader(weights, "");
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        _rotaryPairsPerAxis = _reader.Get("rope.inv_freq").Length;
        _shape = Blocks("blocks", _p.NumLayers, 3 * _rotaryPairsPerAxis);
        _device = H3BlocksOnDevice.FitsOn(device, weights, _shape) ? device : null;
    }

    private H3BlockShape Blocks(string prefix, int count, int rotaryPairs) => new(prefix, count, _p.HiddenSize, _p.NumHeads, _p.HeadDim, _p.MlpHidden, rotaryPairs, _p.Eps,
        "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "attn.q_norm.weight", "attn.k_norm.weight", QkvByHead: false, Bias: false);

    public H3ImageParams Params => _p;
    public bool RunsOnDevice => _device is not null;

    /// <summary>The noise levels of a number of steps: the six the model knows, or as many evenly along the line through them.</summary>
    public static float[] Sigmas(int steps = DefaultSteps)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        var sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            float at = (float)i / steps * (Levels.Length - 1);
            int level = Math.Min((int)at, Levels.Length - 2);
            sigmas[i] = Levels[level] + (at - level) * (Levels[level + 1] - Levels[level]);
        }
        return sigmas;
    }

    /// <summary>
    /// How much of each last layer a step uses. The first is always whole. Each other one corrects one stretch between two levels, and a step that spans several uses each by
    /// its share of the way.
    /// </summary>
    internal static float[] HeadWeights(float sigma, float next)
    {
        static int Nearest(float value) => Enumerable.Range(0, Levels.Length).MinBy(i => MathF.Abs(Levels[i] - value));
        int start = Math.Min(Nearest(sigma), Levels.Length - 2), stop = Math.Max(Nearest(next), start + 1);
        var weights = new float[Levels.Length - 1];
        weights[0] = 1f;
        for (int i = Math.Max(start, 1); i < stop; i++) weights[i] = (Levels[i] - Levels[i + 1]) / (Levels[start] - Levels[stop]);
        return weights;
    }

    /// <summary>The prompt's part of the transformer, which depends on neither time nor step.</summary>
    /// <param name="states">[tokens, TextDim].</param>
    /// <returns>[tokens, hidden].</returns>
    public float[] ProjectText(float[] states)
    {
        int d = _p.HiddenSize, tokens = states.Length / _p.TextDim;
        if (tokens == 0 || states.Length % _p.TextDim != 0) throw new ArgumentException($"The prompt's states have {states.Length} values, not a multiple of {_p.TextDim}.", nameof(states));
        var x = Affine("condition_proj", states, tokens, _p.TextDim, d);
        var shape = Blocks("token_refiner.blocks", _p.RefinerLayers, rotaryPairs: 0);
        using (var blocks = new H3BlocksOnProcessor(_weights, shape))
            blocks.Run(x, shape.Rope(tokens, (_, _) => { }), [new(0, tokens)], block => [shape.Modulation([], Norm(shape, block, 1), Norm(shape, block, 2))]);
        return Normed(x, "token_refiner.final_norm.weight");
    }

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">Noisy latent [channels, latentHeight, latentWidth]; both sides even.</param>
    /// <param name="sigma">Noise level of this step.</param>
    /// <param name="next">Noise level after this step.</param>
    /// <param name="context">The prompt as <see cref="ProjectText"/> returns it.</param>
    /// <returns>Velocity [channels, latentHeight, latentWidth].</returns>
    public float[] Forward(float[] latent, int latentHeight, int latentWidth, float sigma, float next, float[] context)
    {
        const int patch = H3ImageParams.PatchSize;
        int c = _p.LatentChannels, d = _p.HiddenSize;
        if (latent.Length != c * latentHeight * latentWidth || latentHeight % patch != 0 || latentWidth % patch != 0)
            throw new ArgumentException($"Latent has {latent.Length} values, expected {c} x {latentHeight} x {latentWidth} with even sides.", nameof(latent));
        if (context.Length == 0 || context.Length % d != 0)
            throw new ArgumentException($"The context has {context.Length} values, not a multiple of {d}.", nameof(context));
        int text = context.Length / d, cells = latentHeight / patch * (latentWidth / patch);

        var x = new float[(text + cells) * d];
        context.CopyTo(x, 0);
        Affine("video_patch_proj", EulerFlowScheduler.PackLatent(latent, c, latentHeight, latentWidth), cells, _p.CellSize, d).CopyTo(x, text * d);

        float[] time = TimeEmbedding(1f - sigma);
        _blocks ??= _device is null ? new H3BlocksOnProcessor(_weights, _shape) { BlockOutput = BlockOutput } : new H3BlocksOnDevice(_device, _weights, _shape);
        _blocks.Run(x, Rope(text, latentHeight, latentWidth), [new(0, text), new(text, cells)], block =>
        {
            float[] all = Modulation($"blocks.{block}.adaln_proj.linear", time), norm1 = Norm(_shape, block, 1), norm2 = Norm(_shape, block, 2);
            float[] Kind(int kind) => _shape.Modulation(all.AsSpan(kind * 6 * d, 6 * d), norm1, norm2);
            return [Kind(Text), Kind(Picture)];
        });

        float[] final = Modulation("final_layer.adaln_proj.linear", time);
        var picture = DiffusionOps.ModulateRows(Normed(x.AsSpan(text * d).ToArray(), "final_layer.norm.weight"), cells, d, final.AsSpan(0, d), final.AsSpan(d, d));
        var heads = Affine("final_layer.video_out", picture, cells, d, _p.CellSize * _p.StepHeads);
        return EulerFlowScheduler.UnpackLatent(Joined(heads, cells, HeadWeights(sigma, next)), c, latentHeight, latentWidth);
    }

    /// <summary>The last layers' results as one, with the sign of a velocity from picture to noise.</summary>
    private float[] Joined(float[] heads, int cells, float[] weights)
    {
        int cell = _p.CellSize;
        var result = new float[cells * cell];
        for (int row = 0; row < cells; row++)
            for (int head = 0; head < _p.StepHeads; head++)
                if (weights[head] != 0f)
                    TensorPrimitives.MultiplyAdd(heads.AsSpan((row * _p.StepHeads + head) * cell, cell), -weights[head], result.AsSpan(row * cell, cell), result.AsSpan(row * cell, cell));
        return result;
    }

    /// <summary>The time's place on the curves that all modulation is made from.</summary>
    private float[] TimeEmbedding(float t)
    {
        var table = _reader.Get("adaln_t_table");
        int size = _reader.Get("final_layer.adaln_proj.linear.weight").Length / (2 * _p.HiddenSize), points = table.Length / size;
        float at = Math.Clamp(t, 0f, 1f) * (points - 1);
        int lower = Math.Min((int)at, points - 2);
        var result = new float[size];
        for (int i = 0; i < size; i++) result[i] = table[lower * size + i] + (at - lower) * (table[(lower + 1) * size + i] - table[lower * size + i]);
        return result;
    }

    private float[] Modulation(string name, float[] time)
    {
        float[] weight = _reader.Get(name + ".weight"), result = (float[])_reader.Get(name + ".bias").Clone();
        for (int i = 0; i < result.Length; i++) result[i] += TensorPrimitives.Dot(weight.AsSpan(i * time.Length, time.Length), time);
        return result;
    }

    /// <summary>
    /// A prompt token's position is its number, on the first axis. The picture stands at the number after the last of them, and its rows and columns are spread over 32 units
    /// for a square, around the same middle for every size.
    /// </summary>
    private (float[] Cos, float[] Sin) Rope(int text, int latentHeight, int latentWidth)
    {
        var frequencies = _reader.Get("rope.inv_freq");
        float[] down = Axis(latentHeight, latentHeight * latentWidth), across = Axis(latentWidth, latentHeight * latentWidth);
        return _shape.Rope(text + down.Length * across.Length, (row, angles) =>
        {
            int cell = row - text;
            ReadOnlySpan<float> position = cell < 0 ? [row, 0f, 0f] : [text, down[cell / across.Length], across[cell % across.Length]];
            for (int axis = 0; axis < position.Length; axis++)
                for (int i = 0; i < frequencies.Length; i++) angles[axis * frequencies.Length + i] = frequencies[i] * position[axis];
        });
    }

    internal static float[] Axis(int side, int area)
    {
        int count = side / H3ImageParams.PatchSize;
        float ratio = side / MathF.Sqrt(area);
        return [.. Enumerable.Range(0, count).Select(i => (i * (ratio / count) + (1f - ratio) * 0.5f) * 32f)];
    }

    private float[] Norm(H3BlockShape shape, int block, int number) => _reader.Get(shape.Name(block, $"norm{number}.weight"));

    private float[] Normed(float[] x, string weight)
    {
        var result = new float[x.Length];
        RowKernels.RmsNormRows(x, result, x.Length / _p.HiddenSize, _p.HiddenSize, _reader.Get(weight), _p.Eps);
        return result;
    }

    private float[] Affine(string layer, float[] x, int rows, int inDim, int outDim) =>
        _linear.Linear(layer + ".weight", x, _reader.Get(layer + ".bias"), rows, inDim, outDim, allowQ8: false);

    public void Dispose()
    {
        _blocks?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
