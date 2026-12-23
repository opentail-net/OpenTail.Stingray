using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// The text tokens' keys and values of every block. Text is causal and is modulated with time zero, so they are the same at every
/// step: the first call fills this and later calls compute the picture tokens only. One cache serves one prompt.
/// </summary>
public sealed class QwenImage21PrefixCache
{
    internal float[][]? Keys;
    internal float[][]? Values;
    internal int TextTokens;

    public bool Filled => Keys is not null;
}

/// <summary>
/// Qwen-Image 2.1 transformer on the processor, text to picture. The sequence is the text tokens followed by the picture tokens;
/// all blocks share one modulation and nothing has a bias. Weights stay as the file stores them.
/// Reference: diffusers transformer_qwenimage21.py and stable-diffusion.cpp qwen_image_2_1.hpp.
/// </summary>
public sealed class QwenImage21Model : IDisposable
{
    private readonly QwenImage21Params _p;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;

    /// <summary>Sees the joint hidden states [tokens, hidden] after each block, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    public QwenImage21Model(IWeightLoader weights, QwenImage21Params? parameters = null)
    {
        _p = parameters ?? new QwenImage21Params();
        _p.Validate();
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
    }

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">Noisy latent [channels, latentHeight, latentWidth].</param>
    /// <param name="sigma">Noise level of this step, 0 to 1.</param>
    /// <param name="textEmbeds">Text encoder states [tokens, TextDim]. Not read once <paramref name="cache"/> is filled.</param>
    /// <param name="cache">Null computes the text tokens every time.</param>
    /// <returns>Velocity [channels, latentHeight, latentWidth].</returns>
    public float[] Forward(float[] latent, int latentHeight, int latentWidth, float sigma, float[] textEmbeds,
        QwenImage21PrefixCache? cache = null)
    {
        int c = _p.LatentChannels, d = _p.HiddenSize, nImg = latentHeight * latentWidth;
        if (latent.Length != c * nImg)
            throw new ArgumentException($"Latent has {latent.Length} values, expected {c} x {latentHeight} x {latentWidth}.", nameof(latent));
        if (textEmbeds.Length == 0 || textEmbeds.Length % _p.TextDim != 0)
            throw new ArgumentException($"Text states have {textEmbeds.Length} values, not a multiple of {_p.TextDim}.", nameof(textEmbeds));
        int nText = textEmbeds.Length / _p.TextDim;
        bool cached = cache is { Filled: true };
        if (cached && cache!.TextTokens != nText)
            throw new ArgumentException($"The cache holds {cache.TextTokens} text tokens, the prompt has {nText}.", nameof(cache));
        float[][]? newKeys = cache is not null && !cached ? new float[_p.NumLayers][] : null;
        float[][]? newValues = newKeys is null ? null : new float[_p.NumLayers][];

        // Rows before the picture are modulated from time zero; a filled cache leaves none of them in the sequence.
        int textRows = cached ? 0 : nText;
        int rows = textRows + nImg;
        var x = new float[rows * d];
        if (!cached) ProjectText(textEmbeds, nText).CopyTo(x, 0);
        var tokens = new float[nImg * c];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < nImg; i++) tokens[i * c + ch] = latent[ch * nImg + i];
        Linear("img_in.weight", tokens, nImg, c, d).CopyTo(x, textRows * d);

        float[] temb = TimeEmbedding(sigma);
        float[][] target = Modulation(temb);
        float[][] text = cached ? target : Modulation(TimeEmbedding(0f));

        var positions = QwenImage21RoPE.ImagePositions(nText, latentHeight, latentWidth);
        if (!cached) positions = [.. QwenImage21RoPE.TextPositions(nText), .. positions];
        var (cos, sin) = QwenImage21RoPE.Build(positions, _p.AxesDim, _p.RopeTheta);

        for (int layer = 0; layer < _p.NumLayers; layer++)
        {
            string block = $"transformer_blocks.{layer}.";

            var h = NormModulate(x, textRows, text[0], target[0]);
            var q = Linear(block + "attn.to_q.weight", h, rows, d, d);
            var k = Linear(block + "attn.to_k.weight", h, rows, d, d);
            var v = Linear(block + "attn.to_v.weight", h, rows, d, d);
            DiffusionOps.RmsNorm(q, _reader.Get(block + "attn.norm_q.weight"), _p.HeadDim, _p.Eps);
            DiffusionOps.RmsNorm(k, _reader.Get(block + "attn.norm_k.weight"), _p.HeadDim, _p.Eps);
            QwenImage21RoPE.Apply(q, cos, sin, rows, _p.NumHeads, _p.HeadDim);
            QwenImage21RoPE.Apply(k, cos, sin, rows, _p.NumHeads, _p.HeadDim);

            int keyRows = rows;
            if (newKeys is not null)
            {
                newKeys[layer] = k.AsSpan(0, nText * d).ToArray();
                newValues![layer] = v.AsSpan(0, nText * d).ToArray();
            }
            else if (cached)
            {
                k = [.. cache!.Keys![layer], .. k];
                v = [.. cache.Values![layer], .. v];
                keyRows = nText + nImg;
            }

            var attention = new float[rows * d];
            int total = keyRows;
            // A text token sees itself and what is before it; a picture token sees everything.
            PackedAttention.Run(q, k, v, attention, rows, keyRows, _p.NumHeads, _p.HeadDim, parallel: DiffusionParallel.Options(),
                range: textRows == 0 ? null : row => row < textRows ? (0, row + 1) : (0, total));
            GatedAdd(x, Linear(block + "attn.to_out.0.weight", attention, rows, d, d), textRows, text[1], target[1]);

            h = NormModulate(x, textRows, text[2], target[2]);
            var gateUp = Linear(block + "img_mlp.gate_up.weight", h, rows, d, 2 * _p.MlpHidden);
            var up = new float[rows * _p.MlpHidden];
            DiffusionParallel.For(0, rows, row =>
            {
                var gate = gateUp.AsSpan(row * 2 * _p.MlpHidden, _p.MlpHidden);
                var value = gateUp.AsSpan(row * 2 * _p.MlpHidden + _p.MlpHidden, _p.MlpHidden);
                var to = up.AsSpan(row * _p.MlpHidden, _p.MlpHidden);
                for (int i = 0; i < to.Length; i++) to[i] = DiffusionOps.Silu(gate[i]) * value[i];
            });
            GatedAdd(x, Linear(block + "img_mlp.out.weight", up, rows, _p.MlpHidden, d), textRows, text[3], target[3]);

            BlockOutput?.Invoke(layer, x);
        }

        if (newKeys is not null)
        {
            cache!.Keys = newKeys;
            cache.Values = newValues;
            cache.TextTokens = nText;
        }

        var scale = Linear("norm_out.linear.weight", Silu(temb), 1, d, d);
        var last = x.AsSpan(textRows * d).ToArray();
        DiffusionOps.LayerNormNoAffine(last, d, _p.Eps);
        TensorPrimitives.Add(scale, 1f, scale);
        for (int i = 0; i < nImg; i++) TensorPrimitives.Multiply(last.AsSpan(i * d, d), scale, last.AsSpan(i * d, d));
        var projected = Linear("proj_out.weight", last, nImg, d, c);

        var velocity = new float[c * nImg];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < nImg; i++) velocity[ch * nImg + i] = projected[i * c + ch];
        return velocity;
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

    private float[] NormModulate(float[] x, int textRows, float[] textScale, float[] targetScale)
    {
        int d = _p.HiddenSize;
        var h = (float[])x.Clone();
        DiffusionOps.LayerNormNoAffine(h, d, _p.Eps);
        DiffusionParallel.For(0, h.Length / d, row =>
            TensorPrimitives.Multiply(h.AsSpan(row * d, d), row < textRows ? textScale : targetScale, h.AsSpan(row * d, d)));
        return h;
    }

    private void GatedAdd(float[] x, float[] branch, int textRows, float[] textGate, float[] targetGate)
    {
        int d = _p.HiddenSize;
        DiffusionParallel.For(0, x.Length / d, row =>
            TensorPrimitives.MultiplyAdd(branch.AsSpan(row * d, d), row < textRows ? textGate : targetGate, x.AsSpan(row * d, d), x.AsSpan(row * d, d)));
    }

    // Activations stay in FP32: the int8 ones are too coarse for diffusion modulation.
    private float[] Linear(string name, float[] x, int n, int inDim, int outDim) =>
        _linear.Linear(name, x, default, n, inDim, outDim, allowQ8: false);

    public void Dispose()
    {
        _linear.Dispose();
        _reader.Clear();
    }
}
