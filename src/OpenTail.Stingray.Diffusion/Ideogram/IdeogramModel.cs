using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.GatedBlocks;

namespace OpenTail.Stingray.Diffusion.Ideogram;

/// <summary>
/// Ideogram 4.6's transformer, on the processor or with its blocks on a graphics device: equal blocks over the prompt's tokens, the given pictures' and the picture's.
/// Each block scales what goes into its two halves by the time, and normalises what comes out of them.
/// Reference: stable-diffusion.cpp src/model/diffusion/ideogram4.hpp and ComfyUI ldm/ideogram4/model.py.
/// </summary>
public sealed class IdeogramModel : IDisposable
{
    /// <summary>Layers of the prompt reader whose states make up one token of the prompt.</summary>
    public const int PromptLayers = 13;

    /// <summary>The picture's rows and columns are counted from here, far from the prompt's and the given pictures' places.</summary>
    private const int PicturePlace = 65536;

    /// <summary>The first 60 of a head's rotated pairs go by order, row and column in turn, the others by order.</summary>
    private const int Axes = 3, SharedPairs = 3 * 20;

    /// <summary>A block's product that turns the time into its scales and weights.</summary>
    private const string Steering = "adaln_modulation";

    private const float Eps = 1e-5f, OuterEps = 1e-6f;
    private const double RotaryBase = 5_000_000, TimeScale = 10_000, TimeBase = 10_000;

    private readonly IWeightLoader _weights;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly GatedBlockShape _shape;
    private readonly IComputeBackend? _device;
    private readonly LowRankPairs? _addOns;
    private readonly int _hidden, _timeDim;
    private IGatedBlocks? _blocks;

    /// <summary>A given picture as <see cref="IdeogramLatent.Grouped"/> returns it, with the rows and columns of those tokens.</summary>
    public sealed record GivenPicture(float[] Tokens, int Height, int Width);

    /// <summary>Values in one of the prompt's states: <see cref="PromptLayers"/> layers side by side.</summary>
    public int TextDim { get; }

    public bool RunsOnDevice => _device is not null;

    /// <param name="device">Runs the blocks of every step there when their weights fit.</param>
    /// <param name="loras">Add-ons for the blocks, whose files are read until this object is disposed.</param>
    public IdeogramModel(IWeightLoader weights, IComputeBackend? device = null, IReadOnlyList<LoraFile>? loras = null)
    {
        const string blocks = "layers";
        if (!weights.Contains("embed_image_indicator.weight") || !weights.Contains("llm_cond_proj.weight"))
            throw new InvalidDataException("Not an Ideogram 4 transformer: its tensor names (embed_image_indicator, llm_cond_proj) are not there.");
        if (!weights.Contains("ref_latent_proj.weight"))
            throw new NotSupportedException("This is Ideogram 4, which needs a second transformer beside it. Only Ideogram 4.6 is supported.");
        _weights = weights;
        _reader = new CachedWeightReader(weights, "");
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        _hidden = _reader.Get("input_proj.bias").Length;
        _timeDim = _reader.Get("adaln_proj.bias").Length;
        TextDim = _reader.Get("llm_cond_norm.weight").Length;

        int count = 0, headDim = _reader.Get(blocks + ".0.attention.norm_q.weight").Length;
        while (weights.Contains($"{blocks}.{count}.attention_norm1.weight")) count++;
        int mlp = weights.TryGetRaw(blocks + ".0.feed_forward.w1.weight", out _, out _, out _, out int rows, out _) ? rows : weights.ReadF32(blocks + ".0.feed_forward.w1.weight").Length / _hidden;
        _shape = new(blocks, count, _hidden, _hidden / headDim, headDim, mlp, RotaryPairs: headDim / 2, Eps, ["attention.qkv"], "attention.o", ["feed_forward.w1", "feed_forward.w3"], "feed_forward.w2",
            "attention.norm_q.weight", "attention.norm_k.weight", QkvByHead: false, Bias: false, NormedResults: true);
        _device = GatedBlocksOnDevice.FitsOn(device, weights, _shape) ? device : null;
        if (loras is [_, ..]) _addOns = new LowRankPairs(loras, Layers(_shape, _timeDim));
    }

    /// <summary>What an add-on may change. Diffusers has a layer each for queries, keys and values.</summary>
    internal static IEnumerable<LoraLayer> Layers(GatedBlockShape shape, int timeDim)
    {
        foreach (var layer in shape.Layers()) yield return layer;
        for (int block = 0; block < shape.Count; block++)
        {
            string joint = shape.Name(block, shape.Qkv[0]), modulation = shape.Name(block, Steering);
            yield return new(modulation, modulation, 4 * shape.Hidden, timeDim);
            foreach (var (part, name) in new[] { (GatedBlockShape.Queries, "to_q"), (GatedBlockShape.Keys, "to_k"), (GatedBlockShape.Values, "to_v") })
                yield return new(joint, shape.Name(block, "attention." + name), shape.Inner, shape.Hidden, JointRows: 3 * shape.Inner, FirstRow: part * shape.Inner);
            yield return new(shape.Name(block, shape.Out), shape.Name(block, "attention.to_out.0"), shape.Hidden, shape.Inner);
        }
    }

    /// <summary>The prompt's rows in the transformer, which depend on neither time nor step.</summary>
    /// <param name="states">[tokens, TextDim], the layers one after another in each row.</param>
    /// <returns>[tokens, hidden].</returns>
    public float[] ProjectText(float[] states)
    {
        int tokens = states.Length / TextDim, width = TextDim / PromptLayers;
        if (tokens == 0 || states.Length % TextDim != 0) throw new ArgumentException($"The prompt's states have {states.Length} values, not a multiple of {TextDim}.", nameof(states));
        // The model was trained on each value's thirteen layers side by side.
        var mixed = new float[states.Length];
        DiffusionParallel.For(0, tokens, token =>
        {
            var from = states.AsSpan(token * TextDim, TextDim);
            var to = mixed.AsSpan(token * TextDim, TextDim);
            for (int layer = 0; layer < PromptLayers; layer++)
                for (int i = 0; i < width; i++) to[i * PromptLayers + layer] = from[layer * width + i];
        });
        DiffusionOps.RmsNorm(mixed, _reader.Get("llm_cond_norm.weight"), TextDim, OuterEps);
        return Marked(Product("llm_cond_proj", mixed, TextDim, _hidden), isPicture: false, isGiven: false);
    }

    /// <summary>The given pictures' rows in the transformer, which do not change between steps either.</summary>
    /// <returns>[all their tokens, hidden].</returns>
    public float[] ProjectGiven(IReadOnlyList<GivenPicture> pictures) =>
        pictures.Count == 0 ? [] : Marked(Product("ref_latent_proj", [.. pictures.SelectMany(p => p.Tokens)], IdeogramLatent.GivenChannels, _hidden), isPicture: false, isGiven: true);

    /// <summary>One evaluation: the velocity from picture to noise.</summary>
    /// <param name="picture">Noisy picture tokens [height * width, 128] in row order, as <see cref="IdeogramLatent"/> has them.</param>
    /// <param name="sigma">Noise level, from 1 (noise) to 0.</param>
    /// <param name="context">The prompt as <see cref="ProjectText"/> returns it.</param>
    /// <param name="given">The pictures behind <paramref name="givenRows"/>.</param>
    /// <param name="givenRows">What <see cref="ProjectGiven"/> returned for them.</param>
    /// <returns>[height * width, 128].</returns>
    public float[] Forward(float[] picture, int height, int width, float sigma, float[] context, IReadOnlyList<GivenPicture>? given = null, float[]? givenRows = null)
    {
        int d = _hidden, cells = height * width, before = (context.Length + (givenRows?.Length ?? 0)) / d;
        if (cells == 0 || picture.Length != cells * IdeogramLatent.Channels)
            throw new ArgumentException($"The picture has {picture.Length} values, expected {height} x {width} x {IdeogramLatent.Channels}.", nameof(picture));
        if (context.Length == 0 || context.Length % d != 0) throw new ArgumentException($"The context has {context.Length} values, not a multiple of {d}.", nameof(context));

        float[] x = [.. context, .. givenRows ?? [], .. Marked(Product("input_proj", picture, IdeogramLatent.Channels, d), isPicture: true, isGiven: false)];
        var time = Time(1f - sigma);
        var places = Places(context.Length / d, given ?? [], height, width);
        if (places.Count != before + cells) throw new ArgumentException($"The given pictures' rows are {before - context.Length / d}, not {places.Count - cells - context.Length / d}.", nameof(givenRows));

        _blocks ??= _device is null ? new GatedBlocksOnProcessor(_weights, _shape, _addOns) : new GatedBlocksOnDevice(_device, _weights, _shape, _addOns);
        _blocks.Run(x, Rope(places), [new(0, places.Count)], block => [Modulation(block, time)]);

        var drawn = x[(before * d)..];
        DiffusionOps.LayerNormNoAffine(drawn, d, OuterEps);
        var last = (float[])time.Clone();
        DiffusionOps.SiluInPlace(last);   // a second time, as the reference does
        drawn = DiffusionOps.ModulateRows(drawn, cells, d, new float[d], Product("final_layer.adaln_modulation", last, _timeDim, d));
        var velocity = Product("final_layer.linear", drawn, d, IdeogramLatent.Channels);
        System.Numerics.Tensors.TensorPrimitives.Negate(velocity, velocity);   // the model points from noise to picture
        return velocity;
    }

    /// <summary>What every block is steered by: the time as waves, through two products and one that narrows it.</summary>
    /// <param name="time">From 0 (noise) to 1 (picture).</param>
    private float[] Time(float time)
    {
        int half = _hidden / 2;
        var waves = new float[_hidden];
        for (int i = 0; i < half; i++)
        {
            var (sin, cos) = Math.SinCos(TimeScale * time * Math.Exp(-Math.Log(TimeBase) * i / (half - 1)));
            (waves[i], waves[half + i]) = ((float)sin, (float)cos);
        }
        waves = Product("t_embedding.mlp_in", waves, _hidden, _hidden);
        DiffusionOps.SiluInPlace(waves);
        waves = Product("adaln_proj", Product("t_embedding.mlp_out", waves, _hidden, _hidden), _hidden, _timeDim);
        DiffusionOps.SiluInPlace(waves);
        return waves;
    }

    /// <summary>
    /// A block has a scale and a weight for each half, and no shift. The weights of the normalisation behind each half go into that half's weight.
    /// </summary>
    private float[] Modulation(int block, float[] time)
    {
        int d = _hidden;
        var made = Product(_shape.Name(block, Steering), time, _timeDim, 4 * d);
        _addOns?.AddTo(made, _shape.Name(block, Steering), time, 1);
        var values = new float[6 * d];
        for (int half = 0; half < 2; half++)
        {
            var behind = _reader.Get(_shape.Name(block, half == 0 ? "attention_norm2.weight" : "ffn_norm2.weight"));
            made.AsSpan(2 * half * d, d).CopyTo(values.AsSpan((3 * half + 1) * d));
            for (int i = 0; i < d; i++) values[(3 * half + 2) * d + i] = MathF.Tanh(made[(2 * half + 1) * d + i]) * behind[i];
        }
        return _shape.Modulation(values, _reader.Get(_shape.Name(block, "attention_norm1.weight")), _reader.Get(_shape.Name(block, "ffn_norm1.weight")));
    }

    /// <summary>Adds what tells the picture's rows, the given pictures' and the prompt's apart.</summary>
    private float[] Marked(float[] rows, bool isPicture, bool isGiven)
    {
        int d = _hidden;
        ReadOnlySpan<float> picture = _reader.Get("embed_image_indicator.weight").AsSpan(isPicture ? d : 0, d), given = _reader.Get("reference_latent_indicator.weight").AsSpan(isGiven ? d : 0, d);
        for (int start = 0; start < rows.Length; start += d)
        {
            var row = rows.AsSpan(start, d);
            System.Numerics.Tensors.TensorPrimitives.Add(row, picture, row);
            System.Numerics.Tensors.TensorPrimitives.Add(row, given, row);
        }
        return rows;
    }

    /// <summary>
    /// Each row's order, row and column. A prompt token has its number three times. A given picture starts one place past the longest side of the one before it, the first right
    /// behind the prompt. The picture stands far away from both.
    /// </summary>
    internal static List<(int Order, int Row, int Column)> Places(int text, IReadOnlyList<GivenPicture> given, int height, int width)
    {
        var places = new List<(int, int, int)>();
        for (int i = 0; i < text; i++) places.Add((i, i, i));
        void Grid(int start, int rows, int columns)
        {
            for (int row = 0; row < rows; row++)
                for (int column = 0; column < columns; column++) places.Add((start, start + row, start + column));
        }
        int next = text;
        foreach (var picture in given)
        {
            Grid(next, picture.Height, picture.Width);
            next += Math.Max(picture.Height, picture.Width) + 1;
        }
        Grid(PicturePlace, height, width);
        return places;
    }

    private (float[] Cos, float[] Sin) Rope(List<(int Order, int Row, int Column)> places)
    {
        double[] speeds = [.. Enumerable.Range(0, _shape.RotaryPairs).Select(i => Math.Pow(RotaryBase, -(double)i / _shape.RotaryPairs))];
        return _shape.Rope(places.Count, (row, angles) =>
        {
            var (order, line, column) = places[row];
            for (int i = 0; i < angles.Length; i++)
            {
                int place = i >= SharedPairs ? order : (i % Axes) switch { 1 => line, 2 => column, _ => order };
                angles[i] = (float)Math.IEEERemainder(place * speeds[i], 2 * Math.PI);   // places reach 65536 and more, too large for single precision
            }
        });
    }

    private float[] Product(string layer, float[] x, int inDim, int outDim) =>
        _linear.Linear(layer + ".weight", x, _reader.Get(layer + ".bias"), x.Length / inDim, inDim, outDim);

    public void Dispose()
    {
        _blocks?.Dispose();
        _addOns?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
