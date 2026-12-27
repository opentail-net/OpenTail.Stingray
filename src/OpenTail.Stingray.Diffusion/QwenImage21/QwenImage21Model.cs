using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// A prompt as the picture's steps use it: the keys and values of its words and given pictures in every block. They see only what is before
/// them (a given picture also all of itself) and are modulated with time zero, so they depend on neither the new picture nor the step.
/// </summary>
public sealed class QwenImage21Prompt
{
    internal readonly float[][] Keys, Values;
    public int Tokens { get; }

    /// <summary>The rotary position reached, where the next word or picture goes.</summary>
    internal int Position { get; }

    internal QwenImage21Prompt(int tokens, int position, float[][] keys, float[][] values) =>
        (Tokens, Position, Keys, Values) = (tokens, position, keys, values);
}

/// <summary>A picture given with a prompt.</summary>
/// <param name="At">The first of the prompt's states that stand for it, one for each 2x2 square of the latent.</param>
/// <param name="Latent">The picture from <see cref="QwenImage21VaeEncoder"/> [channels, Height, Width].</param>
public sealed record QwenImage21Picture(int At, float[] Latent, int Height, int Width);

/// <summary>
/// Qwen-Image 2.1 transformer, on the processor or with its blocks on a graphics device. The sequence is the prompt's words and given
/// pictures followed by the new picture's tokens; all blocks share one modulation and nothing has a bias. Weights stay as the file stores them.
/// Reference: diffusers transformer_qwenimage21.py and stable-diffusion.cpp qwen_image_2_1.hpp.
/// </summary>
public sealed class QwenImage21Model : IDisposable
{
    private readonly QwenImage21Params _p;
    private readonly IWeightLoader _weights;
    private readonly IComputeBackend? _device;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly LowRankPairs? _addOns;
    private readonly bool _splitMlp;

    internal static bool UsesSplitMlp(IWeightLoader weights) =>
        !weights.Contains("transformer_blocks.0.img_mlp.gate_up.weight")
        && weights.Contains("transformer_blocks.0.img_mlp.gate_layer.weight")
        && weights.Contains("transformer_blocks.0.img_mlp.proj.weight");
    private QwenImage21GpuBlocks? _gpuBlocks;

    /// <summary>Sees the picture tokens [tokens, hidden] after each block on the processor, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    /// <param name="device">Runs the blocks of every step there when it can (see <see cref="QwenImage21GpuBlocks.FitsOn"/>).</param>
    public QwenImage21Model(IWeightLoader weights, QwenImage21Params? parameters = null, IComputeBackend? device = null,
        IReadOnlyList<LoraFile>? loras = null)
    {
        _p = parameters ?? new QwenImage21Params();
        _p.Validate();
        _weights = weights;
        _splitMlp = UsesSplitMlp(weights);
        // The device block path has no LoRA products yet. Keep all blocks on the processor
        // when adapters are supplied, so prompt and image blocks use the same weights.
        _device = loras is not [_, ..] && QwenImage21GpuBlocks.FitsOn(device, weights, _p) ? device : null;
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        if (loras is [_, ..]) _addOns = new LowRankPairs(loras, LoraLayers(_p, _splitMlp));
    }

    internal static IEnumerable<LoraLayer> LoraLayers(QwenImage21Params p, bool splitMlp = false)
    {
        int d = p.HiddenSize;
        for (int i = 0; i < p.NumLayers; i++)
        {
            string block = $"transformer_blocks.{i}.";
            foreach (string name in new[] { "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0" })
                yield return new(block + name, block + name, d, d);
            if (splitMlp)
            {
                yield return new(block + "img_mlp.gate_layer", block + "img_mlp.gate_layer", p.MlpHidden, d);
                yield return new(block + "img_mlp.proj", block + "img_mlp.proj", p.MlpHidden, d);
            }
            else yield return new(block + "img_mlp.gate_up", block + "img_mlp.gate_up", 2 * p.MlpHidden, d);
            yield return new(block + "img_mlp.out", block + "img_mlp.out", d, p.MlpHidden);
        }
    }

    public bool RunsOnDevice => _device is not null;

    /// <summary>The prompt's words and given pictures through every block.</summary>
    /// <param name="textEmbeds">Text encoder states [tokens, TextDim]. Those that stand for a picture are not read: its latent takes their place.</param>
    /// <param name="pictures">In the prompt's order.</param>
    public QwenImage21Prompt ReadPrompt(float[] textEmbeds, IReadOnlyList<QwenImage21Picture>? pictures = null)
    {
        int width = _p.TextDim;
        if (textEmbeds.Length == 0 || textEmbeds.Length % width != 0)
            throw new ArgumentException($"Text states have {textEmbeds.Length} values, not a multiple of {width}.", nameof(textEmbeds));
        int count = textEmbeds.Length / width, at = 0;
        var modulation = Modulation(TimeEmbedding(0f));
        float[][] nothing = [.. Enumerable.Repeat(Array.Empty<float>(), _p.NumLayers)];
        var prompt = new QwenImage21Prompt(0, 0, nothing, nothing);

        void ReadWords(int end)
        {
            int words = end - at;
            if (words == 0) return;
            var x = ProjectText(textEmbeds[(at * width)..(end * width)], words);
            prompt = Extend(prompt, x, modulation, Rope(QwenImage21RoPE.TextPositions(words, prompt.Position)), prompt.Position + words, null);
        }

        foreach (var picture in pictures ?? [])
        {
            var (h, w) = (picture.Height, picture.Width);
            int end = picture.At + h * w / 4;
            if (h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0 || picture.At < at || end > count)
                throw new ArgumentException($"A {h} x {w} picture at {picture.At} does not fit a prompt of {count} states read up to {at}.", nameof(pictures));
            ReadWords(picture.At);
            var x = PictureTokens(picture.Latent, h, w);
            prompt = Extend(prompt, x, modulation, Rope(QwenImage21RoPE.ImagePositions(prompt.Position, h, w)), prompt.Position + Math.Max(h, w), (h, w));
            at = end;
        }
        ReadWords(count);
        return prompt;
    }

    /// <summary>The prompt with more tokens at its end: words, or a given picture of the size <paramref name="picture"/>.</summary>
    private QwenImage21Prompt Extend(QwenImage21Prompt before, float[] x, float[][] modulation, (float[] Cos, float[] Sin) rope, int position, (int H, int W)? picture)
    {
        var (keys, values) = (new float[_p.NumLayers][], new float[_p.NumLayers][]);
        void Keep(int layer, ReadOnlySpan<float> k, ReadOnlySpan<float> v) =>
            (keys[layer], values[layer]) = ([.. before.Keys[layer], .. k], [.. before.Values[layer], .. v]);

        // To the device a given picture is like the new one. Words are few, and each sees something else, so they stay here.
        if (_device is not null && picture is { } size && before.Tokens > 0)
            BlocksOnDevice(before, size.H, size.W, rope).Run(x, modulation, Keep);
        else
            for (int layer = 0; layer < _p.NumLayers; layer++)
            {
                var (k, v) = Block(layer, x, modulation, rope, before, seesAll: picture is not null);
                Keep(layer, k, v);
            }
        return new QwenImage21Prompt(before.Tokens + x.Length / _p.HiddenSize, position, keys, values);
    }

    private QwenImage21GpuBlocks BlocksOnDevice(QwenImage21Prompt prompt, int height, int width, (float[] Cos, float[] Sin) rope)
    {
        if (_gpuBlocks?.Fits(prompt, height, width) == true) return _gpuBlocks;
        var (weights, old) = (_gpuBlocks?.TakeWeights(), _gpuBlocks);
        old?.Dispose();
        return _gpuBlocks = new QwenImage21GpuBlocks(_device!, _weights, _p, prompt, height, width, rope, weights);
    }

    private (float[] Cos, float[] Sin) Rope(int[] positions) => QwenImage21RoPE.Build(positions, _p.AxesDim, _p.RopeTheta);

    /// <summary>A latent [channels, height, width] as the blocks' tokens [height * width, hidden], row by row.</summary>
    private float[] PictureTokens(float[] latent, int height, int width)
    {
        int c = _p.LatentChannels, count = height * width;
        if (latent.Length != c * count)
            throw new ArgumentException($"Latent has {latent.Length} values, expected {c} x {height} x {width}.", nameof(latent));
        var tokens = new float[count * c];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < count; i++) tokens[i * c + ch] = latent[ch * count + i];
        return Linear("img_in.weight", tokens, count, c, _p.HiddenSize);
    }

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">Noisy latent [channels, latentHeight, latentWidth].</param>
    /// <param name="sigma">Noise level of this step, 0 to 1.</param>
    /// <returns>Velocity [channels, latentHeight, latentWidth].</returns>
    public float[] Forward(float[] latent, int latentHeight, int latentWidth, float sigma, QwenImage21Prompt prompt)
    {
        int c = _p.LatentChannels, d = _p.HiddenSize, count = latentHeight * latentWidth;
        var x = PictureTokens(latent, latentHeight, latentWidth);

        float[] temb = TimeEmbedding(sigma);
        float[][] modulation = Modulation(temb);
        var rope = Rope(QwenImage21RoPE.ImagePositions(prompt.Position, latentHeight, latentWidth));
        if (_device is not null) BlocksOnDevice(prompt, latentHeight, latentWidth, rope).Run(x, modulation);
        else
            for (int layer = 0; layer < _p.NumLayers; layer++)
            {
                Block(layer, x, modulation, rope, prompt, seesAll: true);
                BlockOutput?.Invoke(layer, x);
            }

        var scale = Linear("norm_out.linear.weight", Silu(temb), 1, d, d);
        TensorPrimitives.Add(scale, 1f, scale);
        return DiffusionOps.Transpose(Linear("proj_out.weight", NormScale(x, scale), count, d, c), count, c);
    }

    /// <summary>
    /// One block on <paramref name="x"/> in place: tokens that follow <paramref name="before"/> and see it. A picture's tokens also see all of
    /// their picture (<paramref name="seesAll"/>), a word itself and the words before it.
    /// </summary>
    /// <returns>The keys and values of these tokens.</returns>
    private (float[] Keys, float[] Values) Block(int layer, float[] x, float[][] modulation, (float[] Cos, float[] Sin) rope, QwenImage21Prompt before, bool seesAll)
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
        PackedAttention.Run(q, [.. before.Keys[layer], .. k], [.. before.Values[layer], .. v], attention, rows, before.Tokens + rows,
            _p.NumHeads, _p.HeadDim, parallel: DiffusionParallel.Options(), range: seesAll ? null : row => (0, before.Tokens + row + 1));
        DiffusionOps.ApplyGatedResidualRows(x, Linear(block + "attn.to_out.0.weight", attention, rows, d, d), rows, d, modulation[1]);

        var up = new float[rows * mlp];
        var norm = NormScale(x, modulation[2]);
        if (_splitMlp)
        {
            var gate = Linear(block + "img_mlp.gate_layer.weight", norm, rows, d, mlp);
            var projected = Linear(block + "img_mlp.proj.weight", norm, rows, d, mlp);
            DiffusionOps.SiluInPlace(gate);
            TensorPrimitives.Multiply(gate, projected, up);
        }
        else
        {
            var gateUp = Linear(block + "img_mlp.gate_up.weight", norm, rows, d, 2 * mlp);
            DiffusionParallel.For(0, rows, row =>
            {
                var gate = gateUp.AsSpan(row * 2 * mlp, mlp);
                DiffusionOps.SiluInPlace(gate);
                TensorPrimitives.Multiply(gate, gateUp.AsSpan(row * 2 * mlp + mlp, mlp), up.AsSpan(row * mlp, mlp));
            });
        }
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
    private float[] Linear(string name, float[] x, int n, int inDim, int outDim)
    {
        var y = _linear.Linear(name, x, default, n, inDim, outDim);
        if (_addOns is not null) _addOns.AddTo(y, name[..^".weight".Length], x, n);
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
