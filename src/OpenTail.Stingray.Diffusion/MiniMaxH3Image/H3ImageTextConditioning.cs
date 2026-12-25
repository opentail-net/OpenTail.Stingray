using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary>
/// The prompt for MiniMax-H3-Image, read by Qwen3-VL 4B: five of its layers side by side, which P-H3's connector turns into what the model's own 32B reader would give.
/// The prompt is read as it is, without a template.
/// Reference: stable-diffusion.cpp llm_conditioner.cpp and ph3_image_connector.hpp.
/// </summary>
public static class H3ImageTextConditioning
{
    /// <summary>
    /// The layers read, as the engine counts them: the output after layer i, counted from 0. The reference names them 13, 19, 25, 31, meaning "after that many layers", and
    /// 37, the last one after the reader's final normalisation.
    /// </summary>
    public static ReadOnlySpan<int> TapLayers => [12, 18, 24, 30, 35];

    /// <returns>[tokens, width of the connector's output].</returns>
    public static float[] Encode(string encoderPath, string connectorPath, string prompt)
    {
        float[] states;
        using (var file = GgufWeightLoader.Open(encoderPath, out var model))
        {
            var hp = ArchitectureModelResolver.ResolveHyperparams(model);
            if (hp.NumLayers != TapLayers[^1] + 1)
                throw new NotSupportedException($"MiniMax-H3-Image's connector is made for the {TapLayers[^1] + 1} layers of Qwen3-VL 4B; this reader has {hp.NumLayers}.");
            int[] tokens = [.. GgufTokenizer.FromGgufModel(model).Encode(prompt)];
            if (tokens.Length == 0) throw new ArgumentException("MiniMax-H3-Image needs a prompt.", nameof(prompt));
            using var backend = new CpuBackend();
            using var forward = new Engine.ForwardPass(model, backend, hp, maxContextLength: Math.Max(4096, tokens.Length + 1));
            if (!forward.SupportsHiddenTaps) throw new NotSupportedException("MiniMax-H3-Image needs a forward pass with hidden-state taps.");
            forward.EnableHiddenTaps(TapLayers);
            forward.Prefill(tokens);

            int width = forward.HiddenTapDim, last = width - hp.EmbeddingDim;
            var norm = file.ReadF32("output_norm.weight");
            states = new float[tokens.Length * width];
            for (int i = 0; i < tokens.Length; i++)
            {
                var row = states.AsSpan(i * width, width);
                forward.HiddenTapsAt(i).CopyTo(row);
                DiffusionOps.RmsNorm(row[last..], norm, hp.EmbeddingDim, hp.RmsNormEps);
            }
        }
        using var connector = SafetensorsLoader.Open(connectorPath);
        return Connect(connector, states);
    }

    /// <summary>The connector: a matrix between two normalisations by fixed means and spreads. The first token's result is always the same.</summary>
    internal static float[] Connect(IWeightLoader connector, float[] states)
    {
        float[] inMean = connector.ReadF32("input_mean"), inSpread = connector.ReadF32("input_std"), outMean = connector.ReadF32("output_mean"), outSpread = connector.ReadF32("output_std");
        int from = inMean.Length, to = outMean.Length, tokens = states.Length / from;
        if (states.Length != tokens * from) throw new ArgumentException($"The states have {states.Length} values, not a multiple of the connector's {from}.", nameof(states));

        var x = (float[])states.Clone();
        for (int i = 0; i < tokens; i++)
        {
            var row = x.AsSpan(i * from, from);
            TensorPrimitives.Subtract(row, inMean, row);
            TensorPrimitives.Divide(row, inSpread, row);
        }
        var result = DiffusionOps.Linear(x, connector.ReadF32("proj.weight"), null, tokens, from, to);
        for (int i = 0; i < tokens; i++)
        {
            var row = result.AsSpan(i * to, to);
            TensorPrimitives.MultiplyAdd(row, outSpread, outMean, row);
        }
        connector.ReadF32("sink_embedding").CopyTo(result, 0);
        return result;
    }
}
