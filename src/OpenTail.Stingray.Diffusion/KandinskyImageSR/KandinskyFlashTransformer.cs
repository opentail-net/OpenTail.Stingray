namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>Per-layer baked modulation and zero-text cross-attention bias tables.</summary>
internal sealed record KandinskyFlashLayer(KandinskyFlashBlock Block, float[] ModulationTable, float[] AttentionBiasTable);

/// <summary>Flattened channel-last output grid and the selected baked timestep row.</summary>
internal sealed record KandinskyFlashGrid(float[] Values, int Duration, int Height, int Width, int Channels, int TimestepIndex);

/// <summary>
/// F32 assembly for the 47-layer Kandinsky ImageSR Flash transformer. Input is a patchified
/// token grid. Input embedding and GGUF loading remain outside this numerical assembly helper.
/// </summary>
internal sealed class KandinskyFlashTransformer
{
    private const int BridgeLayerIndex = 35;
    private const int LayerCount = 47;
    private readonly KandinskyFlashLayer[] _layers;
    private readonly Func<int, KandinskyFlashLayer>? _layerLoader;
    private readonly int _hiddenDim;
    private readonly int _timeDim;
    private readonly double[] _bakedTimesteps;
    private readonly float[] _timeEmbeddingTable;
    private readonly float[] _bridgeWeight;
    private readonly float[] _bridgeBias;
    private readonly float[] _outputModulationWeight;
    private readonly float[] _outputModulationBias;
    private readonly float[] _outputWeight;
    private readonly float[] _outputBias;
    private readonly int _patchHeight;
    private readonly int _patchWidth;
    private readonly int _outputChannels;

    internal KandinskyFlashTransformer(IReadOnlyList<KandinskyFlashLayer> layers, int hiddenDim, int timeDim,
        double[] bakedTimesteps, float[] timeEmbeddingTable, float[] bridgeWeight, float[] bridgeBias,
        float[] outputModulationWeight, float[] outputModulationBias, float[] outputWeight, float[] outputBias,
        int patchHeight, int patchWidth, int outputChannels, Func<int, KandinskyFlashLayer>? layerLoader = null)
    {
        ArgumentNullException.ThrowIfNull(layers);
        if (layerLoader is null ? layers.Count != LayerCount : layers.Count != 0)
            throw new ArgumentException("Provide either 47 visual blocks or a layer loader.", nameof(layers));
        if (hiddenDim <= 0 || timeDim <= 0 || patchHeight <= 0 || patchWidth <= 0 || outputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenDim), "Kandinsky transformer dimensions must be positive.");
        if (bakedTimesteps.Length == 0 || bakedTimesteps.Any(value => !double.IsFinite(value) || value <= 0))
            throw new ArgumentException("Kandinsky baked timesteps must be positive finite values.", nameof(bakedTimesteps));
        if (bakedTimesteps.Distinct().Count() != bakedTimesteps.Length)
            throw new ArgumentException("Kandinsky baked timesteps must be unique.", nameof(bakedTimesteps));
        if (timeEmbeddingTable.Length != checked(bakedTimesteps.Length * timeDim) ||
            bridgeWeight.Length != checked(hiddenDim * hiddenDim) || bridgeBias.Length != hiddenDim ||
            outputModulationWeight.Length != checked(2 * hiddenDim * timeDim) || outputModulationBias.Length != 2 * hiddenDim ||
            outputWeight.Length != checked(patchHeight * patchWidth * outputChannels * hiddenDim) ||
            outputBias.Length != patchHeight * patchWidth * outputChannels)
            throw new ArgumentException("Kandinsky transformer tensor lengths do not match the configured dimensions.");

        foreach (KandinskyFlashLayer layer in layers)
            ValidateLayer(layer, bakedTimesteps.Length, hiddenDim);

        _layers = layers.ToArray();
        _layerLoader = layerLoader;
        _hiddenDim = hiddenDim;
        _timeDim = timeDim;
        _bakedTimesteps = bakedTimesteps.ToArray();
        _timeEmbeddingTable = timeEmbeddingTable;
        _bridgeWeight = bridgeWeight;
        _bridgeBias = bridgeBias;
        _outputModulationWeight = outputModulationWeight;
        _outputModulationBias = outputModulationBias;
        _outputWeight = outputWeight;
        _outputBias = outputBias;
        _patchHeight = patchHeight;
        _patchWidth = patchWidth;
        _outputChannels = outputChannels;
    }

    /// <summary>
    /// Selects the nearest baked timestep using upstream's input convention (requested values are
    /// on the 0–1000 schedule), injects the bridge immediately before block 35, and projects and
    /// unpatchifies the output into a flattened channel-last image grid.
    /// </summary>
    internal KandinskyFlashGrid Forward(ReadOnlySpan<float> embeddedTokens, int tokenHeight, int tokenWidth,
        float timestep)
    {
        int tokenCount = checked(tokenHeight * tokenWidth);
        if (tokenHeight <= 0 || tokenWidth <= 0 || embeddedTokens.Length != checked(tokenCount * _hiddenDim))
            throw new ArgumentException("Embedded token input must contain tokenHeight × tokenWidth × hidden F32 values.", nameof(embeddedTokens));
        if (!float.IsFinite(timestep)) throw new ArgumentOutOfRangeException(nameof(timestep), "Timestep must be finite.");
        int timestepIndex = SelectTimestep(timestep);
        ReadOnlySpan<float> timeEmbedding = _timeEmbeddingTable.AsSpan(timestepIndex * _timeDim, _timeDim);
        float[] output = embeddedTokens.ToArray();

        for (int blockIndex = 0; blockIndex < LayerCount; blockIndex++)
        {
            if (blockIndex == BridgeLayerIndex)
                InjectBridge(output);

            KandinskyFlashLayer layer = _layerLoader is null ? _layers[blockIndex] :
                _layerLoader(blockIndex) ?? throw new InvalidDataException($"Kandinsky layer {blockIndex} was not loaded.");
            if (_layerLoader is not null) ValidateLayer(layer, _bakedTimesteps.Length, _hiddenDim);
            ReadOnlySpan<float> modulation = layer.ModulationTable.AsSpan(timestepIndex * 6 * _hiddenDim, 6 * _hiddenDim);
            ReadOnlySpan<float> attentionBias = layer.AttentionBiasTable.AsSpan(timestepIndex * _hiddenDim, _hiddenDim);
            output = layer.Block.Forward(output, tokenHeight, tokenWidth, modulation, attentionBias);
        }

        float[] activatedTime = new float[_timeDim];
        for (int i = 0; i < _timeDim; i++)
            activatedTime[i] = timeEmbedding[i] / (1f + MathF.Exp(-timeEmbedding[i]));
        float[] finalModulation = Linear(activatedTime, _outputModulationWeight, _outputModulationBias, 2 * _hiddenDim, _timeDim);
        float[] normalized = LayerNormAndModulate(output, finalModulation.AsSpan(0, _hiddenDim), finalModulation.AsSpan(_hiddenDim, _hiddenDim));
        float[] projected = Linear(normalized, _outputWeight, _outputBias, tokenCount, _hiddenDim,
            _patchHeight * _patchWidth * _outputChannels);
        float[] unpatchified = Unpatchify(projected, tokenHeight, tokenWidth);
        return new KandinskyFlashGrid(unpatchified, 1, tokenHeight * _patchHeight, tokenWidth * _patchWidth,
            _outputChannels, timestepIndex);
    }

    private static void ValidateLayer(KandinskyFlashLayer layer, int timesteps, int hiddenDim)
    {
        if (layer is null || layer.Block is null || layer.ModulationTable.Length != checked(timesteps * 6 * hiddenDim) ||
            layer.AttentionBiasTable.Length != checked(timesteps * hiddenDim))
            throw new ArgumentException("Kandinsky layer tables do not match the baked timestep and hidden dimensions.", nameof(layer));
    }

    private int SelectTimestep(float timestep)
    {
        double requested = timestep / 1000.0;
        int closest = 0;
        double distance = Math.Abs(requested - _bakedTimesteps[0]);
        for (int i = 1; i < _bakedTimesteps.Length; i++)
        {
            double candidate = Math.Abs(requested - _bakedTimesteps[i]);
            if (candidate < distance) { closest = i; distance = candidate; }
        }
        if (distance > 1e-6)
            throw new InvalidDataException($"Kandinsky timestep {requested:R} is not baked. Available values: {string.Join(", ", _bakedTimesteps)}.");
        return closest;
    }

    private void InjectBridge(Span<float> tokens)
    {
        float[] projected = Linear(tokens, _bridgeWeight, ReadOnlySpan<float>.Empty,
            tokens.Length / _hiddenDim, _hiddenDim, _hiddenDim);
        for (int i = 0; i < tokens.Length; i++) tokens[i] += projected[i] + _bridgeBias[i % _hiddenDim];
    }

    private float[] LayerNormAndModulate(ReadOnlySpan<float> input, ReadOnlySpan<float> shift, ReadOnlySpan<float> scale)
    {
        float[] output = new float[input.Length];
        for (int token = 0; token < input.Length / _hiddenDim; token++)
        {
            int offset = token * _hiddenDim;
            float mean = 0f;
            for (int channel = 0; channel < _hiddenDim; channel++) mean += input[offset + channel];
            mean /= _hiddenDim;
            float variance = 0f;
            for (int channel = 0; channel < _hiddenDim; channel++)
            {
                float delta = input[offset + channel] - mean;
                variance += delta * delta;
            }
            float inverseStd = 1f / MathF.Sqrt(variance / _hiddenDim + 1e-5f);
            for (int channel = 0; channel < _hiddenDim; channel++)
                output[offset + channel] = (input[offset + channel] - mean) * inverseStd * (1f + scale[channel]) + shift[channel];
        }
        return output;
    }

    private float[] Unpatchify(ReadOnlySpan<float> projected, int tokenHeight, int tokenWidth)
    {
        int outputHeight = tokenHeight * _patchHeight;
        int outputWidth = tokenWidth * _patchWidth;
        float[] output = new float[checked(outputHeight * outputWidth * _outputChannels)];
        int patchValues = _patchHeight * _patchWidth * _outputChannels;
        for (int row = 0; row < tokenHeight; row++)
        for (int column = 0; column < tokenWidth; column++)
        {
            int tokenOffset = (row * tokenWidth + column) * patchValues;
            for (int patchRow = 0; patchRow < _patchHeight; patchRow++)
            for (int patchColumn = 0; patchColumn < _patchWidth; patchColumn++)
            for (int channel = 0; channel < _outputChannels; channel++)
            {
                // Upstream projects channels first, followed by the patch's spatial axes.
                int patchOffset = (channel * _patchHeight + patchRow) * _patchWidth + patchColumn;
                int outputOffset = ((row * _patchHeight + patchRow) * outputWidth + column * _patchWidth + patchColumn) * _outputChannels + channel;
                output[outputOffset] = projected[tokenOffset + patchOffset];
            }
        }
        return output;
    }

    private static float[] Linear(ReadOnlySpan<float> input, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias,
        int outputDim, int inputDim)
    {
        var output = new float[outputDim];
        for (int channel = 0; channel < outputDim; channel++)
        {
            float sum = bias.IsEmpty ? 0f : bias[channel];
            int weightOffset = channel * inputDim;
            for (int source = 0; source < inputDim; source++) sum += input[source] * weight[weightOffset + source];
            output[channel] = sum;
        }
        return output;
    }

    private static float[] Linear(ReadOnlySpan<float> input, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias,
        int rows, int inputDim, int outputDim)
    {
        var output = new float[checked(rows * outputDim)];
        for (int row = 0; row < rows; row++)
        for (int channel = 0; channel < outputDim; channel++)
        {
            float sum = bias.IsEmpty ? 0f : bias[channel];
            int weightOffset = channel * inputDim;
            int inputOffset = row * inputDim;
            for (int source = 0; source < inputDim; source++) sum += input[inputOffset + source] * weight[weightOffset + source];
            output[row * outputDim + channel] = sum;
        }
        return output;
    }
}
