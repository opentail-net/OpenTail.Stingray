// Copyright (c) OpenTail contributors.
// Q8_K activation rounding follows ggml quantize_row_q8_K_ref in llama.cpp
// ce54623002ad98e7dca6620e43af2a5ca1086a73 (MIT).
namespace OpenTail.Stingray.Vision;

/// <summary>Round activations to the Q8_K dot-product representation for K-quant weights.</summary>
internal static class MuseGlimmerQ8KActivations
{
    private const int BlockSize = 256;

    /// <summary>
    /// Returns a dequantized copy for Q4_K/Q6_K weights, or the original input for other
    /// weight types. Each contiguous block uses the signed largest-magnitude value as
    /// its scale anchor, with nearest-even integer rounding.
    /// </summary>
    internal static float[] Round(float[] input, DType weightType)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (weightType is not (DType.Q4_K or DType.Q6_K)) return input;
        if (input.Length % BlockSize != 0)
            throw new ArgumentException("Q8_K activations require complete 256-value blocks.", nameof(input));

        var result = new float[input.Length];
        for (int start = 0; start < input.Length; start += BlockSize)
        {
            float max = 0f, absMax = 0f;
            for (int j = 0; j < BlockSize; j++)
            {
                float value = input[start + j];
                float magnitude = MathF.Abs(value);
                if (magnitude > absMax)
                {
                    absMax = magnitude;
                    max = value;
                }
            }

            if (absMax == 0f) continue;
            float inverseScale = -127f / max;
            float scale = 1f / inverseScale;
            for (int j = 0; j < BlockSize; j++)
            {
                float quantized = MathF.Min(127f, MathF.Round(input[start + j] * inverseScale, MidpointRounding.ToEven));
                result[start + j] = scale * quantized;
            }
        }
        return result;
    }
}
