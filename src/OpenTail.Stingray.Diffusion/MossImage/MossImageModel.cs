using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using OpenTail.Stingray.Diffusion.Krea2;

namespace OpenTail.Stingray.Diffusion.MossImage;

/// <summary>
/// MOSS-Image's transformer, on the processor or with its blocks on a graphics device: equal blocks over the picture's tokens, then the prompt's, which first go through two
/// blocks of their own. One modulation, made from the time, serves all rows of all blocks.
/// Reference: stable-diffusion.cpp src/model/diffusion/moss_image.hpp.
/// </summary>
public sealed class MossImageModel : IDisposable
{
    /// <summary>The block that is left out for the prompt that guidance leads away from.</summary>
    public const int GuidanceSkips = 22;

    /// <summary>The axes of a token's position: which given picture, the order, the row and the column.</summary>
    private const int Axes = 4, Order = 1, Row = 2, Column = 3;

    private const int TimeFrequencies = 256;
    private const float Eps = 1e-6f, FrequencyBase = 10000f, TimeScale = 1000f;

    private readonly IWeightLoader _weights;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly GatedBlockShape _shape, _textShape;
    private readonly IComputeBackend? _device;
    private readonly int _hidden;
    private readonly LowRankPairs? _addOns;
    private IGatedBlocks? _blocks;

    /// <summary>Values in one token of the picture.</summary>
    public int Channels { get; }

    /// <summary>Values in one of the prompt's states.</summary>
    public int TextDim { get; }

    public bool RunsOnDevice => _device is not null;

    /// <param name="device">Runs the blocks of every step there when their weights fit.</param>
    /// <param name="loras">Add-ons for the blocks, whose files are read until this object is disposed.</param>
    public MossImageModel(IWeightLoader weights, IComputeBackend? device = null, IReadOnlyList<LoraFile>? loras = null)
    {
        const string blocks = "layers", textBlocks = "text_embedder.blocks", states = "text_embedder.proj.weight";
        if (!weights.Contains("shared_block_modulation.weight") || !weights.Contains("video_embedder.weight") || !weights.Contains(states))
            throw new InvalidDataException("Not a MOSS-Image transformer: its tensor names (shared_block_modulation, video_embedder, text_embedder) are not there.");
        _weights = weights;
        _reader = new CachedWeightReader(weights, "");
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        _hidden = _reader.Get("video_embedder.bias").Length;
        Channels = _reader.Get("video_embedder.weight").Length / _hidden;
        TextDim = weights.TryGetRaw(states, out _, out _, out _, out _, out int columns) ? columns : weights.ReadF32(states).Length / _hidden;

        int headDim = _reader.Get(blocks + ".0.q_norm.weight").Length, mlp = _reader.Get(textBlocks + ".0.ffn_up.bias").Length;
        GatedBlockShape Shape(string prefix, string[] qkv, string output, string[] valueAndGate, string down, bool bias)
        {
            int count = 0;
            while (weights.Contains($"{prefix}.{count}.norm1.weight")) count++;
            return new(prefix, count, _hidden, _hidden / headDim, headDim, mlp, RotaryPairs: headDim / 2, Eps, qkv, output, valueAndGate, down, "q_norm.weight", "k_norm.weight", QkvByHead: false, bias, BlockGate.Situ);
        }
        _shape = Shape(blocks, ["proj.q", "proj.k", "proj.v"], "proj.o", ["proj.ffn_up_gate"], "proj.ffn_down", bias: false);
        _textShape = Shape(textBlocks, ["qkv"], "proj", ["ffn_up", "ffn_gate"], "ffn_down", bias: true);
        _device = GatedBlocksOnDevice.FitsOn(device, weights, _shape) ? device : null;
        if (loras is [_, ..]) _addOns = new LowRankPairs(loras, _shape.Layers());
    }

    /// <summary>The prompt's part of the transformer, which depends on neither time nor step.</summary>
    /// <param name="states">[tokens, TextDim].</param>
    /// <returns>[tokens, hidden].</returns>
    public float[] ProjectText(float[] states)
    {
        int tokens = states.Length / TextDim;
        if (tokens == 0 || states.Length % TextDim != 0) throw new ArgumentException($"The prompt's states have {states.Length} values, not a multiple of {TextDim}.", nameof(states));
        var x = Product("text_embedder.proj", states, TextDim, _hidden);
        using var blocks = new GatedBlocksOnProcessor(_weights, _textShape);
        blocks.Run(x, Rope(_textShape, 0, 0, tokens), [new(0, tokens)], block => [_textShape.Modulation([], Norm(_textShape, block, 1), Norm(_textShape, block, 2))]);
        return x;
    }

    /// <summary>One evaluation: the velocity from picture to noise.</summary>
    /// <param name="picture">Noisy picture tokens [height * width, Channels] in row order.</param>
    /// <param name="sigma">Noise level, from 1 (noise) to 0.</param>
    /// <param name="context">The prompt as <see cref="ProjectText"/> returns it.</param>
    /// <param name="skippedBlock">A block to leave out (<see cref="GuidanceSkips"/>), or none below 0.</param>
    /// <returns>[height * width, Channels].</returns>
    public float[] Forward(float[] picture, int height, int width, float sigma, float[] context, int skippedBlock = -1)
    {
        int d = _hidden, cells = height * width, text = context.Length / d, rows = cells + text;
        if (cells == 0 || picture.Length != cells * Channels) throw new ArgumentException($"The picture has {picture.Length} values, expected {height} x {width} x {Channels}.", nameof(picture));
        if (text == 0 || context.Length % d != 0) throw new ArgumentException($"The context has {context.Length} values, not a multiple of {d}.", nameof(context));

        var x = new float[rows * d];
        Product("video_embedder", picture, Channels, d).CopyTo(x, 0);
        context.CopyTo(x, cells * d);

        var time = Product("time_embedding.0", DiffusionOps.SinusoidalTimestepEmbedding(TimeScale * sigma, TimeFrequencies, FrequencyBase, flipSinToCos: true), TimeFrequencies, d);
        DiffusionOps.SiluInPlace(time);
        time = Product("time_embedding.2", time, d, d);
        float[] shared = Product("shared_block_modulation", time, d, 6 * d), last = Product("video_head_modulation", time, d, 2 * d);

        _blocks ??= _device is null ? new GatedBlocksOnProcessor(_weights, _shape, _addOns) : new GatedBlocksOnDevice(_device, _weights, _shape, _addOns);
        _blocks.Run(x, Rope(_shape, height, width, text), [new(0, rows)], block => block == skippedBlock ? null : [_shape.Modulation(shared, Norm(_shape, block, 1), Norm(_shape, block, 2))]);

        var drawn = new float[cells * d];
        RowKernels.RmsNormRows(x[..drawn.Length], drawn, cells, d, _reader.Get("final_norm_video.weight"), Eps);
        return Product("final_linear_video", DiffusionOps.ModulateRows(drawn, cells, d, last.AsSpan(0, d), last.AsSpan(d, d)), d, Channels, bias: false);
    }

    /// <summary>
    /// A prompt token's position is its number, on the axis of the order. The picture stands at the number after the last of them, its rows and columns counted from its middle.
    /// </summary>
    private static (float[] Cos, float[] Sin) Rope(GatedBlockShape shape, int height, int width, int text)
    {
        int pairs = shape.RotaryPairs / Axes, cells = height * width;
        return shape.Rope(cells + text, (row, angles) =>
        {
            Span<float> position = stackalloc float[Axes];
            position[Order] = row < cells ? text : row - cells;
            if (row < cells)
            {
                position[Row] = row / width - (height - 1) / 2f;
                position[Column] = row % width - (width - 1) / 2f;
            }
            for (int axis = 0; axis < Axes; axis++)
                for (int i = 0; i < pairs; i++) angles[axis * pairs + i] = position[axis] * MathF.Pow(FrequencyBase, -(float)i / pairs);
        });
    }

    private float[] Norm(GatedBlockShape shape, int block, int number) => _reader.Get(shape.Name(block, $"norm{number}.weight"));

    private float[] Product(string layer, float[] x, int inDim, int outDim, bool bias = true) =>
        _linear.Linear(layer + ".weight", x, bias ? _reader.Get(layer + ".bias") : default, x.Length / inDim, inDim, outDim, allowQ8: false);

    public void Dispose()
    {
        _blocks?.Dispose();
        _addOns?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
