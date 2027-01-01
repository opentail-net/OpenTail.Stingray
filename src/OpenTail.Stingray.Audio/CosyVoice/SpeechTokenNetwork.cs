using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.CosyVoice;

/// <summary>
/// The S3 speech tokenizer, version 2 (Apache-2.0), which writes speech as 25 tokens a second out of 6561: two convolutions that make four
/// frames of spectrogram into one, six attention layers with a memory of the 31 steps around each, and eight values rounded to -1, 0 or 1 that
/// together are the token. It runs once for a voice, so each weight is read when its turn comes and nothing is kept.
/// </summary>
internal static class SpeechTokenNetwork
{
    private const int Width = 1280, Wide = 5120, Heads = 20, HeadDim = Width / Heads, Layers = 6, MemoryKernel = 31, Digits = 8;

    /// <param name="prefix">What the tensor names start with.</param>
    /// <param name="mel"><see cref="CosyVoiceSpeechTokenizer.ExtractMel"/>: [128, frames], at most 30 seconds.</param>
    public static int[] Tokens(SafetensorsLoader file, string prefix, float[] mel, int frames)
    {
        int bands = CosyVoiceSpeechTokenizer.NumMels, t = (frames - 1) / 2 + 1;
        float[] y = HifiGanKernels.Conv1dStrided(mel, bands, frames, Read("encoder.conv1.weight"), Read("encoder.conv1.bias"), Width, kernel: 3, stride: 2, dilation: 1, pad: 1, t);
        ErfGelu.InPlace(y);
        int before = t;
        t = (t - 1) / 2 + 1;
        y = HifiGanKernels.Conv1dStrided(y, Width, before, Read("encoder.conv2.weight"), Read("encoder.conv2.bias"), Width, kernel: 3, stride: 2, dilation: 1, pad: 1, t);
        ErfGelu.InPlace(y);
        var x = new float[t][];
        for (int i = 0; i < t; i++)
        {
            x[i] = new float[Width];
            for (int c = 0; c < Width; c++) x[i][c] = y[c * t + i];
        }

        for (int layer = 0; layer < Layers; layer++)
        {
            string at = $"encoder.blocks.{layer}.";
            float[][] h = DenseKernels.LayerNormRows(x, Read(at + "attn_ln.weight"), Read(at + "attn_ln.bias"));
            float[][] q = Linear(h, at + "attn.query", Width), k = Linear(h, at + "attn.key", Width, bias: false), v = Linear(h, at + "attn.value", Width);
            Turn(q);
            Turn(k);
            float[][] found = Linear(DenseKernels.AttentionRows(q, k, v, Heads), at + "attn.out", Width);
            float[][] memory = ConformerKernels.DepthwiseRows(v, Read(at + "attn.fsmn_block.weight"), null, MemoryKernel, MemoryKernel / 2);
            for (int i = 0; i < t; i++)
            {
                TensorPrimitives.Add(x[i], found[i], x[i]);
                TensorPrimitives.Add(x[i], memory[i], x[i]);
                TensorPrimitives.Add(x[i], v[i], x[i]);
            }
            h = Linear(DenseKernels.LayerNormRows(x, Read(at + "mlp_ln.weight"), Read(at + "mlp_ln.bias")), at + "mlp.0", Wide);
            Parallel.For(0, t, i => ErfGelu.InPlace(h[i]));
            h = Linear(h, at + "mlp.2", Width);
            for (int i = 0; i < t; i++) TensorPrimitives.Add(x[i], h[i], x[i]);
        }

        return [.. Linear(x, "quantizer._codebook.project_down", Digits).Select(Token)];

        float[] Read(string name) => file.ReadF32(prefix + name);

        float[][] Linear(float[][] rows, string name, int outputs, bool bias = true) =>
            DenseKernels.LinearBatchedRows(rows, Read(name + ".weight"), bias ? Read(name + ".bias") : null, rows[0].Length, outputs);
    }

    /// <summary>Eight digits to the base of three, the first one the smallest.</summary>
    private static int Token(float[] values)
    {
        int token = 0;
        for (int d = Digits - 1; d >= 0; d--) token = token * 3 + (int)MathF.Round(MathF.Tanh(values[d]) * 0.9990000128746033f) + 1;
        return token;
    }

    /// <summary>Rotary positions, value i of a head paired with value i + 32.</summary>
    private static void Turn(float[][] rows) => Parallel.For(0, rows.Length, step =>
    {
        const int half = HeadDim / 2;
        for (int i = 0; i < half; i++)
        {
            (float sin, float cos) = MathF.SinCos(step / MathF.Pow(10000, 2f * i / HeadDim));
            for (int at = i; at < Width; at += HeadDim)
            {
                (float a, float b) = (rows[step][at], rows[step][at + half]);
                rows[step][at] = a * cos - b * sin;
                rows[step][at + half] = b * cos + a * sin;
            }
        }
    });
}
