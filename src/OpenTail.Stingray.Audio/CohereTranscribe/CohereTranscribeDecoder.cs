namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>
/// The Cohere Transcribe decoder, one token at a time. Its eight query heads share four key-value heads over the text so far; a second attention reads the
/// encoder's states, whose keys and values are made once per recording.
/// </summary>
internal sealed class CohereTranscribeDecoder
{
    private readonly CohereTranscribeWeights _weights;
    private readonly CohereTranscribeConfig _config;
    private readonly CodecTransformerKernels.Rope _rope;
    private readonly HeadKvCache[] _self, _cross;
    private readonly float[] _normed, _query, _key, _value, _result, _gate, _up;

    /// <param name="positions">The most tokens that it will be given, the prompt's included.</param>
    public CohereTranscribeDecoder(CohereTranscribeWeights weights, float[] encoded, int frames, int positions)
    {
        (_weights, _config) = (weights, weights.Config);
        int width = _config.DecoderWidth, headDim = _config.HeadDim, heads = _config.DecoderHeads, inner = heads * headDim;
        _rope = new CodecTransformerKernels.Rope(positions, headDim, _config.DecoderTheta, interleaved: false);
        (_normed, _result, _gate, _up) = (new float[width], new float[width], new float[_config.DecoderFfn], new float[_config.DecoderFfn]);
        (_query, _key, _value) = (new float[inner], new float[_config.DecoderKvHeads * headDim], new float[_config.DecoderKvHeads * headDim]);

        float[] memory = new float[frames * width], keys = new float[frames * inner], values = new float[frames * inner];
        weights.Bridge.Apply(encoded, memory, frames);
        (_self, _cross) = (new HeadKvCache[_config.DecoderLayers], new HeadKvCache[_config.DecoderLayers]);
        for (int i = 0; i < _config.DecoderLayers; i++)
        {
            _self[i] = new HeadKvCache(_config.DecoderKvHeads, headDim, queryHeads: heads);
            _cross[i] = new HeadKvCache(heads, headDim, capacity: Math.Max(1, frames));
            var attention = weights.DecoderLayers[i].Cross;
            attention.K.Apply(memory, keys, frames);
            attention.V.Apply(memory, values, frames);
            RowKernels.RmsNormRows(keys, keys, frames * heads, headDim, attention.KNorm, _config.DecoderEps);
            for (int t = 0; t < frames; t++) _cross[i].Append(keys.AsSpan(t * inner, inner), values.AsSpan(t * inner, inner));
        }
    }

    /// <summary>
    /// The text tokens after <paramref name="prompt"/>, the most likely one at each step (the first of equal ones), until the end token or <paramref name="maxTokens"/>.
    /// <paramref name="seen"/> gets the scores of each step.
    /// </summary>
    public List<int> Greedy(int[] prompt, int maxTokens, Action<float[]>? seen = null)
    {
        ArgumentOutOfRangeException.ThrowIfZero(prompt.Length);
        var text = new List<int>();
        for (int i = 0; i < prompt.Length - 1; i++) Step(prompt[i], i);
        int token = prompt[^1];
        while (text.Count < maxTokens)
        {
            var scores = _weights.Embedding.Apply(Step(token, prompt.Length - 1 + text.Count));
            seen?.Invoke(scores);
            token = TensorPrimitives.IndexOfMax<float>(scores);
            if (token == _config.Eos) break;
            text.Add(token);
        }
        return text;
    }

    /// <summary>The state after <paramref name="token"/> at <paramref name="position"/>, from which the scores of the next one come.</summary>
    private float[] Step(int token, int position)
    {
        int width = _config.DecoderWidth, headDim = _config.HeadDim, heads = _config.DecoderHeads, kvHeads = _config.DecoderKvHeads;
        float eps = _config.DecoderEps;
        var x = _weights.Embedding.Row(token);
        for (int i = 0; i < _config.DecoderLayers; i++)
        {
            var layer = _weights.DecoderLayers[i];
            RowKernels.RmsNormRows(x, _normed, 1, width, layer.SelfNorm, eps);
            layer.Self.Q.Apply(_normed, _query, 1);
            layer.Self.K.Apply(_normed, _key, 1);
            layer.Self.V.Apply(_normed, _value, 1);
            RowKernels.RmsNormRows(_query, _query, heads, headDim, layer.Self.QNorm, eps);
            RowKernels.RmsNormRows(_key, _key, kvHeads, headDim, layer.Self.KNorm, eps);
            _rope.Apply(_query, 1, heads, position);
            _rope.Apply(_key, 1, kvHeads, position);
            _self[i].Append(_key, _value);
            layer.Self.O.Apply(_self[i].Attend(_query), _result, 1);
            TensorPrimitives.Add(x, _result, x);

            RowKernels.RmsNormRows(x, _normed, 1, width, layer.CrossNorm, eps);
            layer.Cross.Q.Apply(_normed, _query, 1);
            RowKernels.RmsNormRows(_query, _query, heads, headDim, layer.Cross.QNorm, eps);
            layer.Cross.O.Apply(_cross[i].Attend(_query), _result, 1);
            TensorPrimitives.Add(x, _result, x);

            RowKernels.RmsNormRows(x, _normed, 1, width, layer.FfnNorm, eps);
            layer.Ffn.Apply(_normed, _result, 1, _gate, _up);
            TensorPrimitives.Add(x, _result, x);
        }
        RowKernels.RmsNormRows(x, x, 1, width, _weights.DecoderNorm, eps);
        return x;
    }
}
