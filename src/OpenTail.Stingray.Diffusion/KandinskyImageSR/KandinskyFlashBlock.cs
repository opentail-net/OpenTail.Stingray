using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>F32 weights for one Kandinsky ImageSR Flash visual transformer block.</summary>
internal sealed record KandinskyFlashBlockWeights(
    int HiddenDim,
    int Heads,
    int HeadDim,
    int FeedForwardDim,
    int[] AxesDims,
    float[] QkvWeight,
    float[] QkvBias,
    float[] QueryNormWeight,
    float[] KeyNormWeight,
    float[] AttentionOutWeight,
    float[] AttentionOutBias,
    float[] FeedForwardInWeight,
    float[] FeedForwardOutWeight)
{
    public int AttentionDim => checked(Heads * HeadDim);

    public void Validate()
    {
        if (HiddenDim <= 0 || Heads <= 0 || HeadDim <= 0 || FeedForwardDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(HiddenDim), "Kandinsky block dimensions must be positive.");
        if (AxesDims.Length != 3 || AxesDims.Any(value => value <= 0 || value % 2 != 0) || AxesDims.Sum() != HeadDim)
            throw new ArgumentException("Kandinsky block axes must be three positive even dimensions summing to head dimension.", nameof(AxesDims));
        if (QkvWeight.Length != checked(3 * AttentionDim * HiddenDim) || QkvBias.Length != 3 * AttentionDim ||
            QueryNormWeight.Length != HeadDim || KeyNormWeight.Length != HeadDim ||
            AttentionOutWeight.Length != checked(HiddenDim * AttentionDim) || AttentionOutBias.Length != HiddenDim ||
            FeedForwardInWeight.Length != checked(FeedForwardDim * HiddenDim) ||
            FeedForwardOutWeight.Length != checked(HiddenDim * FeedForwardDim))
            throw new ArgumentException("Kandinsky block tensor lengths do not match the configured dimensions.");
    }
}

/// <summary>
/// One complete F32 Kandinsky Flash block. This isolated implementation is intended for numerical
/// validation and future integration. It does not load GGUF tensors or form a public image route.
/// </summary>
internal sealed class KandinskyFlashBlock
{
    private const float QkRmsEpsilon = 1.1920928955078125e-7f;
    private readonly KandinskyFlashBlockWeights _weights;

    internal KandinskyFlashBlock(KandinskyFlashBlockWeights weights)
    {
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _weights.Validate();
    }

    /// <summary>
    /// Runs one [height,width,hidden] block for a pre-baked timestep. The modulation is ordered as
    /// self-attention shift/scale/gate followed by FFN shift/scale/gate. The baked cross-attention
    /// bias is added after the gated self-attention residual and before FFN normalization.
    /// </summary>
    internal float[] Forward(ReadOnlySpan<float> input, int height, int width,
        ReadOnlySpan<float> modulation, ReadOnlySpan<float> bakedAttentionBias)
    {
        int hidden = _weights.HiddenDim;
        int tokenCount = checked(height * width);
        if (height <= 0 || width <= 0 || input.Length != checked(tokenCount * hidden))
            throw new ArgumentException("Input must contain exactly height × width × hidden F32 values.", nameof(input));
        if (modulation.Length != 6 * hidden)
            throw new ArgumentException("Baked modulation must contain six hidden-size vectors.", nameof(modulation));
        if (bakedAttentionBias.Length != hidden)
            throw new ArgumentException("Baked attention bias must contain one hidden-size vector.", nameof(bakedAttentionBias));

        float[] attentionNorm = ModulatedLayerNorm(input, modulation[..hidden], modulation.Slice(hidden, hidden));
        float[] qkv = Linear(attentionNorm, _weights.QkvWeight, _weights.QkvBias,
            tokenCount, hidden, 3 * _weights.AttentionDim);
        float[] queries = new float[tokenCount * _weights.AttentionDim];
        float[] keys = new float[queries.Length];
        float[] values = new float[queries.Length];
        SplitNormalizeAndRotate(qkv, queries, keys, values, height, width);

        float[] attended = NeighborhoodAttention(queries, keys, values, height, width);
        float[] projected = Linear(attended, _weights.AttentionOutWeight, _weights.AttentionOutBias,
            tokenCount, _weights.AttentionDim, hidden);

        float[] afterAttention = new float[input.Length];
        for (int token = 0; token < tokenCount; token++)
        {
            int offset = token * hidden;
            for (int channel = 0; channel < hidden; channel++)
                afterAttention[offset + channel] = input[offset + channel] +
                    projected[offset + channel] * modulation[2 * hidden + channel] + bakedAttentionBias[channel];
        }

        float[] feedForwardNorm = ModulatedLayerNorm(afterAttention,
            modulation.Slice(3 * hidden, hidden), modulation.Slice(4 * hidden, hidden));
        float[] feedForward = Linear(feedForwardNorm, _weights.FeedForwardInWeight, ReadOnlySpan<float>.Empty,
            tokenCount, hidden, _weights.FeedForwardDim);
        for (int i = 0; i < feedForward.Length; i++) feedForward[i] = DiffusionOps.GeluExact(feedForward[i]);
        float[] feedForwardProjected = Linear(feedForward, _weights.FeedForwardOutWeight, ReadOnlySpan<float>.Empty,
            tokenCount, _weights.FeedForwardDim, hidden);

        float[] output = new float[input.Length];
        for (int token = 0; token < tokenCount; token++)
        {
            int offset = token * hidden;
            for (int channel = 0; channel < hidden; channel++)
                output[offset + channel] = afterAttention[offset + channel] +
                    feedForwardProjected[offset + channel] * modulation[5 * hidden + channel];
        }
        return output;
    }

    private float[] ModulatedLayerNorm(ReadOnlySpan<float> input, ReadOnlySpan<float> shift,
        ReadOnlySpan<float> scale)
    {
        int hidden = _weights.HiddenDim;
        float[] output = new float[input.Length];
        int tokenCount = input.Length / hidden;
        for (int token = 0; token < tokenCount; token++)
        {
            int offset = token * hidden;
            float mean = 0f;
            for (int channel = 0; channel < hidden; channel++) mean += input[offset + channel];
            mean /= hidden;
            float variance = 0f;
            for (int channel = 0; channel < hidden; channel++)
            {
                float delta = input[offset + channel] - mean;
                variance += delta * delta;
            }
            float inverseStd = 1f / MathF.Sqrt(variance / hidden + 1e-5f);
            for (int channel = 0; channel < hidden; channel++)
                output[offset + channel] = (input[offset + channel] - mean) * inverseStd * (1f + scale[channel]) + shift[channel];
        }
        return output;
    }

    private void SplitNormalizeAndRotate(ReadOnlySpan<float> qkv, Span<float> queries, Span<float> keys,
        Span<float> values, int height, int width)
    {
        int attentionDim = _weights.AttentionDim;
        int headDim = _weights.HeadDim;
        int tokenCount = height * width;
        int queryOffset = 0;
        int keyOffset = attentionDim;
        int valueOffset = 2 * attentionDim;
        for (int token = 0; token < tokenCount; token++)
        {
            int qkvOffset = token * 3 * attentionDim;
            for (int head = 0; head < _weights.Heads; head++)
            {
                int headOffset = head * headDim;
                for (int channel = 0; channel < headDim; channel++)
                {
                    queries[token * attentionDim + headOffset + channel] = qkv[qkvOffset + queryOffset + headOffset + channel];
                    keys[token * attentionDim + headOffset + channel] = qkv[qkvOffset + keyOffset + headOffset + channel];
                    values[token * attentionDim + headOffset + channel] = qkv[qkvOffset + valueOffset + headOffset + channel];
                }
                RmsNorm(queries.Slice(token * attentionDim + headOffset, headDim), _weights.QueryNormWeight);
                RmsNorm(keys.Slice(token * attentionDim + headOffset, headDim), _weights.KeyNormWeight);
                ApplyRoPE(queries.Slice(token * attentionDim + headOffset, headDim), token / width, token % width);
                ApplyRoPE(keys.Slice(token * attentionDim + headOffset, headDim), token / width, token % width);
            }
        }
    }

    private void ApplyRoPE(Span<float> vector, int row, int column)
    {
        int start = 0;
        for (int axis = 0; axis < _weights.AxesDims.Length; axis++)
        {
            int axisDim = _weights.AxesDims[axis];
            int position = axis switch { 0 => 0, 1 => row, _ => column };
            int half = axisDim / 2;
            for (int pair = 0; pair < half; pair++)
            {
                float frequency = MathF.Exp(-MathF.Log(10000f) * pair / half);
                float angle = position * frequency;
                float cosine = MathF.Cos(angle);
                float sine = MathF.Sin(angle);
                int index = start + pair * 2;
                float first = vector[index];
                float second = vector[index + 1];
                vector[index] = first * cosine - second * sine;
                vector[index + 1] = first * sine + second * cosine;
            }
            start += axisDim;
        }
    }

    private float[] NeighborhoodAttention(ReadOnlySpan<float> queries, ReadOnlySpan<float> keys,
        ReadOnlySpan<float> values, int height, int width)
    {
        int attentionDim = _weights.AttentionDim;
        int headDim = _weights.HeadDim;
        int tokenCount = height * width;
        var output = new float[tokenCount * attentionDim];
        foreach (KandinskyNeighborhoodTile tile in KandinskyNeighborhoodAttention.QueryTiles(height, width))
        {
            bool[] mask = tile.CreateMask();
            int keyCount = tile.KeyCount;
            for (int queryRow = 0; queryRow < tile.QueryHeight; queryRow++)
            for (int queryColumn = 0; queryColumn < tile.QueryWidth; queryColumn++)
            {
                int imageRow = tile.QueryTop + queryRow;
                int imageColumn = tile.QueryLeft + queryColumn;
                int queryToken = imageRow * width + imageColumn;
                int queryLocal = queryRow * tile.QueryWidth + queryColumn;
                for (int head = 0; head < _weights.Heads; head++)
                {
                    int headOffset = head * headDim;
                    float maxScore = float.NegativeInfinity;
                    for (int keyRow = 0; keyRow < tile.KeyHeight; keyRow++)
                    for (int keyColumn = 0; keyColumn < tile.KeyWidth; keyColumn++)
                    {
                        int keyLocal = keyRow * tile.KeyWidth + keyColumn;
                        if (!mask[queryLocal * keyCount + keyLocal]) continue;
                        int keyToken = (tile.KeyTop + keyRow) * width + tile.KeyLeft + keyColumn;
                        float score = Dot(queries, queryToken * attentionDim + headOffset,
                            keys, keyToken * attentionDim + headOffset, headDim) / MathF.Sqrt(headDim);
                        if (score > maxScore) maxScore = score;
                    }
                    float denominator = 0f;
                    int outOffset = queryToken * attentionDim + headOffset;
                    for (int keyRow = 0; keyRow < tile.KeyHeight; keyRow++)
                    for (int keyColumn = 0; keyColumn < tile.KeyWidth; keyColumn++)
                    {
                        int keyLocal = keyRow * tile.KeyWidth + keyColumn;
                        if (!mask[queryLocal * keyCount + keyLocal]) continue;
                        int keyToken = (tile.KeyTop + keyRow) * width + tile.KeyLeft + keyColumn;
                        float score = Dot(queries, queryToken * attentionDim + headOffset,
                            keys, keyToken * attentionDim + headOffset, headDim) / MathF.Sqrt(headDim);
                        float probability = MathF.Exp(score - maxScore);
                        denominator += probability;
                        int valueOffset = keyToken * attentionDim + headOffset;
                        for (int channel = 0; channel < headDim; channel++)
                            output[outOffset + channel] += probability * values[valueOffset + channel];
                    }
                    for (int channel = 0; channel < headDim; channel++) output[outOffset + channel] /= denominator;
                }
            }
        }
        return output;
    }

    private static void RmsNorm(Span<float> vector, ReadOnlySpan<float> weight)
    {
        float sum = 0f;
        for (int i = 0; i < vector.Length; i++) sum += vector[i] * vector[i];
        float inverse = 1f / MathF.Sqrt(sum / vector.Length + QkRmsEpsilon);
        for (int i = 0; i < vector.Length; i++) vector[i] *= inverse * weight[i];
    }

    private static float[] Linear(ReadOnlySpan<float> input, ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias, int rows, int inputDim, int outputDim)
    {
        var result = new float[checked(rows * outputDim)];
        for (int row = 0; row < rows; row++)
        for (int output = 0; output < outputDim; output++)
        {
            float sum = bias.IsEmpty ? 0f : bias[output];
            int weightOffset = output * inputDim;
            int inputOffset = row * inputDim;
            for (int inputIndex = 0; inputIndex < inputDim; inputIndex++)
                sum += input[inputOffset + inputIndex] * weight[weightOffset + inputIndex];
            result[row * outputDim + output] = sum;
        }
        return result;
    }

    private static float Dot(ReadOnlySpan<float> left, int leftOffset, ReadOnlySpan<float> right,
        int rightOffset, int count)
    {
        float sum = 0f;
        for (int i = 0; i < count; i++) sum += left[leftOffset + i] * right[rightOffset + i];
        return sum;
    }
}
