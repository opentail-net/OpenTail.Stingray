using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.Krea2;

/// <summary>
/// Krea-2 transformer, text to picture, on the processor or with its blocks on a graphics device: a small text fusion transformer over several layers of the text encoder,
/// then equal blocks on the text tokens followed by the picture tokens. Weights stay as the file stores them.
/// Reference: stable-diffusion.cpp src/model/diffusion/krea2.hpp.
/// </summary>
public sealed class Krea2Model : IDisposable
{
    private readonly Krea2Params _p;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly IWeightLoader _weights;
    private readonly IComputeBackend? _device;
    private readonly LowRankPairs? _addOns;
    private Krea2GpuBlocks? _gpuBlocks;

    /// <summary>Sees the hidden states [tokens, hidden] after each block on the processor, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    /// <param name="device">Runs the blocks of every step there when their weights fit.</param>
    /// <param name="loras">Add-ons, whose files are read until this object is disposed.</param>
    public Krea2Model(IWeightLoader weights, Krea2Params? parameters = null, IComputeBackend? device = null, IReadOnlyList<LoraFile>? loras = null)
    {
        _p = parameters ?? Krea2Params.FromWeights(weights);
        _p.Validate();
        _weights = weights;
        _device = Krea2GpuBlocks.FitsOn(device, weights, _p) ? device : null;
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        if (loras is [_, ..]) _addOns = new LowRankPairs(loras, Layers(_p));
    }

    /// <summary>The layers that an add-on may change, by their names in the model's file and in Diffusers.</summary>
    internal static IEnumerable<LoraLayer> Layers(Krea2Params p)
    {
        int d = p.HiddenSize, text = p.TextDim, cell = p.LatentChannels * Krea2Params.PatchSize * Krea2Params.PatchSize;
        yield return new("first", "img_in", d, cell);
        yield return new("tmlp.0", "time_embed.linear_1", d, p.TimeSinusoidDim);
        yield return new("tmlp.2", "time_embed.linear_2", d, d);
        yield return new("tproj.1", "time_mod_proj", 6 * d, d);
        yield return new("txtmlp.1", "txt_in.linear_1", d, text);
        yield return new("txtmlp.3", "txt_in.linear_2", d, d);
        yield return new(Projector, "text_fusion.projector", 1, p.TextLayers);
        yield return new("last.linear", "final_layer.linear", cell, d);
        foreach (string part in new[] { "layerwise_blocks", "refiner_blocks" })
            for (int i = 0; i < 2; i++)
                foreach (var layer in Block($"txtfusion.{part}.{i}.", $"text_fusion.{part}.{i}.", text, p.TextKvHeads * p.TextHeadDim, p.TextMlpHidden)) yield return layer;
        for (int i = 0; i < p.NumLayers; i++)
            foreach (var layer in Block($"blocks.{i}.", $"transformer_blocks.{i}.", d, p.NumKvHeads * p.HeadDim, p.MlpHidden)) yield return layer;

        static LoraLayer[] Block(string ours, string theirs, int dim, int kv, int mlp) =>
        [
            new(ours + "attn.wq", theirs + "attn.to_q", dim, dim), new(ours + "attn.wk", theirs + "attn.to_k", kv, dim), new(ours + "attn.wv", theirs + "attn.to_v", kv, dim),
            new(ours + "attn.gate", theirs + "attn.to_gate", dim, dim), new(ours + "attn.wo", theirs + "attn.to_out.0", dim, dim),
            new(ours + "mlp.gate", theirs + "ff.gate", mlp, dim), new(ours + "mlp.up", theirs + "ff.up", mlp, dim), new(ours + "mlp.down", theirs + "ff.down", dim, mlp),
        ];
    }

    private const string Projector = "txtfusion.projector";

    public Krea2Params Params => _p;
    public bool RunsOnDevice => _device is not null;

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">Noisy latent [channels, latentHeight, latentWidth]; both sides even.</param>
    /// <param name="t">Noise level of this step, 0 to 1.</param>
    /// <param name="context">The prompt as <see cref="ProjectText"/> returns it: it is the same at every step.</param>
    /// <returns>Velocity [channels, latentHeight, latentWidth].</returns>
    public float[] Forward(float[] latent, int latentHeight, int latentWidth, float t, float[] context)
    {
        const int patch = Krea2Params.PatchSize;
        int c = _p.LatentChannels, d = _p.HiddenSize;
        if (latent.Length != c * latentHeight * latentWidth || latentHeight % patch != 0 || latentWidth % patch != 0)
            throw new ArgumentException($"Latent has {latent.Length} values, expected {c} x {latentHeight} x {latentWidth} with even sides.", nameof(latent));
        if (context.Length == 0 || context.Length % d != 0)
            throw new ArgumentException($"The context has {context.Length} values, not a multiple of {d}.", nameof(context));
        int h = latentHeight / patch, w = latentWidth / patch, nText = context.Length / d, nImg = h * w, rows = nText + nImg;

        var x = new float[rows * d];
        context.CopyTo(x, 0);
        Affine("first", Patchify(latent, c, latentHeight, latentWidth), nImg, c * patch * patch, d).CopyTo(x, nText * d);

        float[] time = TimeEmbedding(t);
        var gelu = (float[])time.Clone();
        DiffusionOps.GeluInPlace(gelu);
        float[] shared = Affine("tproj.1", gelu, 1, d, 6 * d);

        if (_device is not null)
        {
            _gpuBlocks ??= new Krea2GpuBlocks(_device, _weights, _p, _addOns);
            _gpuBlocks.Run(x, nText, h, w, layer => BlockModulation(layer, shared));
        }
        else
        {
            var rope = QwenImage21RoPE.Build(Positions(nText, h, w), _p.AxesDim, _p.RopeTheta);
            for (int layer = 0; layer < _p.NumLayers; layer++)
            {
                string block = $"blocks.{layer}.";
                var mod = BlockModulation(layer, shared);

                var input = DiffusionOps.ModulateRows(Norm(x, block + "prenorm.scale", d), rows, d, mod.AsSpan(d, d), mod.AsSpan(0, d));
                var attention = Attention(block + "attn.", input, rows, d, _p.NumHeads, _p.NumKvHeads, _p.HeadDim, rope);
                DiffusionOps.ApplyGatedResidualRows(x, attention, rows, d, mod.AsSpan(2 * d, d));

                input = DiffusionOps.ModulateRows(Norm(x, block + "postnorm.scale", d), rows, d, mod.AsSpan(4 * d, d), mod.AsSpan(3 * d, d));
                var mlp = Mlp(block + "mlp.", input, rows, d, _p.MlpHidden);
                DiffusionOps.ApplyGatedResidualRows(x, mlp, rows, d, mod.AsSpan(5 * d, d));

                BlockOutput?.Invoke(layer, x);
            }
        }

        // The last layer is modulated from the time embedding itself, not from the shared modulation.
        var final = (float[])_reader.Get("last.modulation.lin").Clone();
        TensorPrimitives.Add(final.AsSpan(0, d), time, final.AsSpan(0, d));
        TensorPrimitives.Add(final.AsSpan(d, d), time, final.AsSpan(d, d));
        var picture = x.AsSpan(nText * d).ToArray();
        picture = DiffusionOps.ModulateRows(Norm(picture, "last.norm.scale", d), nImg, d, final.AsSpan(d, d), final.AsSpan(0, d));
        return Unpatchify(Affine("last.linear", picture, nImg, d, c * patch * patch), c, latentHeight, latentWidth);
    }

    /// <summary>scale1, shift1, gate1, scale2, shift2, gate2: the shared time modulation plus this block's offset.</summary>
    private float[] BlockModulation(int layer, float[] shared)
    {
        var mod = (float[])_reader.Get($"blocks.{layer}.mod.lin").Clone();
        TensorPrimitives.Add(mod, shared, mod);
        return mod;
    }

    /// <summary>
    /// The prompt's part of the transformer, which depends on neither time nor step: text fusion and text MLP.
    /// </summary>
    /// <param name="textStates">[tokens, TextLayers, TextDim] from the text encoder.</param>
    /// <returns>[tokens, hidden].</returns>
    public float[] ProjectText(float[] textStates)
    {
        int dim = _p.TextDim, d = _p.HiddenSize;
        var x = FuseLayers(textStates);
        int tokens = x.Length / dim;
        for (int i = 0; i < 2; i++) FusionBlock($"txtfusion.refiner_blocks.{i}.", x, tokens, range: null);

        var h = Affine("txtmlp.1", Norm(x, "txtmlp.0.scale", dim), tokens, dim, d);
        DiffusionOps.GeluInPlace(h);
        return Affine("txtmlp.3", h, tokens, d, d);
    }

    /// <summary>Attention across the encoder layers of one token, then the layers joined into one: [tokens, TextDim].</summary>
    internal float[] FuseLayers(float[] textStates)
    {
        int dim = _p.TextDim, layers = _p.TextLayers;
        if (textStates.Length == 0 || textStates.Length % (layers * dim) != 0)
            throw new ArgumentException($"Text states have {textStates.Length} values, not a multiple of {layers} x {dim}.", nameof(textStates));
        int tokens = textStates.Length / (layers * dim);

        // One row per (token, layer); a row sees the rows of its own token only.
        var x = (float[])textStates.Clone();
        for (int i = 0; i < 2; i++)
            FusionBlock($"txtfusion.layerwise_blocks.{i}.", x, tokens * layers, row => (row - row % layers, row - row % layers + layers));

        var weight = _reader.Get(Projector + ".weight");
        if (_addOns?.Read(Projector) is { } change)
        {
            weight = (float[])weight.Clone();
            for (int r = 0; r < change.Rank; r++) TensorPrimitives.MultiplyAdd(change.Down.AsSpan(r * layers, layers), change.Up[r], weight, weight);
        }
        var joined = new float[tokens * dim];
        DiffusionParallel.For(0, tokens, t =>
        {
            for (int l = 0; l < layers; l++)
                TensorPrimitives.MultiplyAdd(x.AsSpan((t * layers + l) * dim, dim), weight[l], joined.AsSpan(t * dim, dim), joined.AsSpan(t * dim, dim));
        });
        return joined;
    }

    private void FusionBlock(string prefix, float[] x, int rows, Func<int, (int From, int To)>? range)
    {
        int dim = _p.TextDim;
        var attention = Attention(prefix + "attn.", Norm(x, prefix + "prenorm.scale", dim), rows, dim,
            _p.TextHeads, _p.TextKvHeads, _p.TextHeadDim, rope: null, range);
        TensorPrimitives.Add(x, attention, x);
        var mlp = Mlp(prefix + "mlp.", Norm(x, prefix + "postnorm.scale", dim), rows, dim, _p.TextMlpHidden);
        TensorPrimitives.Add(x, mlp, x);
    }

    private float[] Attention(string prefix, float[] x, int rows, int dim, int heads, int kvHeads, int headDim,
        (float[] Cos, float[] Sin)? rope, Func<int, (int From, int To)>? range = null)
    {
        var q = Linear(prefix + "wq", x, rows, dim, heads * headDim);
        var k = Linear(prefix + "wk", x, rows, dim, kvHeads * headDim);
        var v = Linear(prefix + "wv", x, rows, dim, kvHeads * headDim);
        DiffusionOps.RmsNorm(q, Scale(prefix + "qknorm.qnorm.scale"), headDim, _p.Eps);
        DiffusionOps.RmsNorm(k, Scale(prefix + "qknorm.knorm.scale"), headDim, _p.Eps);
        if (rope is var (cos, sin))
        {
            QwenImage21RoPE.Apply(q, cos, sin, rows, heads, headDim);
            QwenImage21RoPE.Apply(k, cos, sin, rows, kvHeads, headDim);
        }

        var output = new float[rows * dim];
        PackedAttention.Run(q, k, v, output, rows, rows, heads, headDim, kvHeads, parallel: DiffusionParallel.Options(), range: range);

        var gate = Linear(prefix + "gate", x, rows, dim, dim);
        DiffusionParallel.For(0, rows, row =>
        {
            var g = gate.AsSpan(row * dim, dim);
            TensorPrimitives.Sigmoid(g, g);
            TensorPrimitives.Multiply(output.AsSpan(row * dim, dim), g, output.AsSpan(row * dim, dim));
        });
        return Linear(prefix + "wo", output, rows, dim, dim);
    }

    private float[] Mlp(string prefix, float[] x, int rows, int dim, int hidden)
    {
        var gate = Linear(prefix + "gate", x, rows, dim, hidden);
        var up = Linear(prefix + "up", x, rows, dim, hidden);
        DiffusionOps.SiluInPlace(gate);
        DiffusionParallel.For(0, rows, row =>
            TensorPrimitives.Multiply(up.AsSpan(row * hidden, hidden), gate.AsSpan(row * hidden, hidden), up.AsSpan(row * hidden, hidden)));
        return Linear(prefix + "down", up, rows, hidden, dim);
    }

    /// <summary>Sinusoid (cosines first) of 1000 t through the two time layers.</summary>
    private float[] TimeEmbedding(float t)
    {
        var sinusoid = DiffusionOps.SinusoidalTimestepEmbedding(t * 1000f, _p.TimeSinusoidDim, 10000f, flipSinToCos: true);
        var h = Affine("tmlp.0", sinusoid, 1, _p.TimeSinusoidDim, _p.HiddenSize);
        DiffusionOps.GeluInPlace(h);
        return Affine("tmlp.2", h, 1, _p.HiddenSize, _p.HiddenSize);
    }

    /// <summary>RMS norm of every row of width <paramref name="dim"/>, times 1 + the stored scale.</summary>
    internal float[] Norm(float[] x, string scaleName, int dim)
    {
        var result = new float[x.Length];
        RowKernels.RmsNormRows(x, result, x.Length / dim, dim, Scale(scaleName), _p.Eps);
        return result;
    }

    // Norm weights are stored as scale - 1.
    private float[] Scale(string name)
    {
        var scale = (float[])_reader.Get(name).Clone();
        TensorPrimitives.Add(scale, 1f, scale);
        return scale;
    }

    /// <summary>[tokens * 3] positions: every text token at 0, 0, 0; picture tokens at (0, row, column).</summary>
    internal static int[] Positions(int textCount, int h, int w)
    {
        var positions = new int[(textCount + h * w) * 3];
        for (int r = 0, i = textCount * 3; r < h; r++)
            for (int c = 0; c < w; c++, i += 3)
            {
                positions[i + 1] = r;
                positions[i + 2] = c;
            }
        return positions;
    }

    /// <summary>[channels, h, w] to tokens [(h/2)(w/2), channels * 4]; inside a token the channel is outermost, then row, then column.</summary>
    internal static float[] Patchify(float[] latent, int channels, int h, int w)
    {
        const int patch = Krea2Params.PatchSize;
        int width = channels * patch * patch, count = h / patch * (w / patch);
        var planes = DiffusionOps.PixelUnshuffle(latent, 1, channels, h, w, patch);
        var tokens = new float[planes.Length];
        for (int ch = 0; ch < width; ch++)
            for (int i = 0; i < count; i++) tokens[i * width + ch] = planes[ch * count + i];
        return tokens;
    }

    /// <summary>The inverse of <see cref="Patchify"/>; <paramref name="h"/> and <paramref name="w"/> are the latent's sides.</summary>
    internal static float[] Unpatchify(float[] tokens, int channels, int h, int w)
    {
        const int patch = Krea2Params.PatchSize;
        int width = channels * patch * patch, count = h / patch * (w / patch);
        var planes = new float[tokens.Length];
        for (int ch = 0; ch < width; ch++)
            for (int i = 0; i < count; i++) planes[ch * count + i] = tokens[i * width + ch];
        return DiffusionOps.PixelShuffle(planes, 1, width, h / patch, w / patch, patch);
    }

    private float[] Linear(string layer, float[] x, int n, int inDim, int outDim) => Product(layer, x, default, n, inDim, outDim);

    private float[] Affine(string layer, float[] x, int n, int inDim, int outDim) => Product(layer, x, _reader.Get(layer + ".bias"), n, inDim, outDim);

    private float[] Product(string layer, float[] x, ReadOnlySpan<float> bias, int n, int inDim, int outDim)
    {
        // Activations stay in FP32: the int8 ones are too coarse for diffusion modulation.
        var y = _linear.Linear(layer + ".weight", x, bias, n, inDim, outDim, allowQ8: false);
        _addOns?.AddTo(y, layer, x, n);
        return y;
    }

    public void Dispose()
    {
        _gpuBlocks?.Dispose();
        _addOns?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
