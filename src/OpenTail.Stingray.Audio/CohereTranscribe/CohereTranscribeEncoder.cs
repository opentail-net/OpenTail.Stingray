namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>The states that the encoder hands on, [frames, width]: after the last norm, and after the two layers that the word-timing head reads.</summary>
internal sealed record CohereEncoderOutput(int Frames, float[] Encoded, float[] TimestampStates, float[] BoundaryStates);

/// <summary>
/// The Cohere Transcribe encoder: 8x convolutional subsampling, then Conformer layers of a gated feed-forward at half weight, attention with rotary positions and
/// normalised queries and keys, a convolution part, and another feed-forward at half weight, each after an RMS norm. It works on the recording's real length: the
/// reference fills up to 32 frames and masks what it added.
/// </summary>
internal sealed class CohereTranscribeEncoder(CohereTranscribeWeights weights)
{
    private const int SiluPiece = 4096;

    private readonly CohereTranscribeConfig _config = weights.Config;

    /// <summary>What the layers write in between, made once for all of them.</summary>
    private sealed class Room(int rows, int width, int wide)
    {
        public readonly float[] Normed = new float[rows * width], Result = new float[rows * width], Gated = new float[rows * width];
        public readonly float[] Query = new float[rows * width], Key = new float[rows * width], Value = new float[rows * width];
        public readonly float[] Gate = new float[rows * wide], Up = new float[rows * wide];
    }

    /// <summary>Encodes the spectrogram [valid, 128]. <paramref name="stage"/> sees the states after the subsampling and after the first layer.</summary>
    public CohereEncoderOutput Forward(float[] features, int valid, Action<string, float[]>? stage = null)
    {
        if (valid < 1) throw new ArgumentException("The encoder needs at least one frame.", nameof(valid));
        int width = _config.EncoderWidth, heads = _config.EncoderHeads;
        var subsampled = ConformerKernels.Subsample(features, valid, CohereTranscribeConfig.MelBins, weights.Subsampling, Silu, pad: 1, padEnd: 1, out int frames);
        float[] x = new float[frames * width], timestamp = [], boundary = [];
        weights.Projection.Apply(subsampled, x, frames);
        stage?.Invoke("subsampled", x);

        var rope = new CodecTransformerKernels.Rope(frames, width / heads, _config.EncoderTheta, interleaved: false);
        var room = new Room(frames, width, Math.Max(_config.EncoderFfn, 2 * width));
        for (int i = 0; i < weights.EncoderLayers.Count; i++)
        {
            Layer(weights.EncoderLayers[i], x, frames, rope, room);
            if (i == 0) stage?.Invoke("layer0", x);
            if (i == _config.TimestampLayer) timestamp = [.. x];
            if (i == _config.BoundaryLayer) boundary = [.. x];
        }
        RowKernels.RmsNormRows(x, x, frames, width, weights.EncoderNorm, _config.EncoderEps);
        return new CohereEncoderOutput(frames, x, timestamp, boundary);
    }

    private void Layer(CohereEncoderLayer layer, float[] x, int frames, in CodecTransformerKernels.Rope rope, Room room)
    {
        int width = _config.EncoderWidth, heads = _config.EncoderHeads, headDim = width / heads;
        float eps = _config.EncoderEps;

        RowKernels.RmsNormRows(x, room.Normed, frames, width, layer.Ffn1Norm, eps);
        layer.Ffn1.Apply(room.Normed, room.Result, frames, room.Gate, room.Up);
        TensorPrimitives.MultiplyAdd(room.Result, 0.5f, x, x);

        RowKernels.RmsNormRows(x, room.Normed, frames, width, layer.AttentionNorm, eps);
        layer.Attention.Q.Apply(room.Normed, room.Query, frames);
        layer.Attention.K.Apply(room.Normed, room.Key, frames);
        layer.Attention.V.Apply(room.Normed, room.Value, frames);
        RowKernels.RmsNormRows(room.Query, room.Query, frames * heads, headDim, layer.Attention.QNorm, eps);
        RowKernels.RmsNormRows(room.Key, room.Key, frames * heads, headDim, layer.Attention.KNorm, eps);
        rope.Apply(room.Query, frames, heads);
        rope.Apply(room.Key, frames, heads);
        PackedAttention.Run(room.Query, room.Key, room.Value, room.Gated, frames, frames, heads, headDim);
        layer.Attention.O.Apply(room.Gated, room.Result, frames);
        TensorPrimitives.Add(x, room.Result, x);

        RowKernels.RmsNormRows(x, room.Normed, frames, width, layer.ConvNorm, eps);
        layer.Conv.PointwiseIn.Apply(room.Normed, room.Gate, frames);
        ConformerKernels.Glu(room.Gate, room.Gated, frames, width);
        ConformerKernels.DepthwiseRows(room.Gated, room.Normed, frames, layer.Conv.Depthwise, layer.Conv.DepthwiseBias, _config.ConvKernel, _config.ConvKernel / 2);
        Silu(room.Normed);
        layer.Conv.PointwiseOut.Apply(room.Normed, room.Result, frames);
        TensorPrimitives.Add(x, room.Result, x);

        RowKernels.RmsNormRows(x, room.Normed, frames, width, layer.Ffn2Norm, eps);
        layer.Ffn2.Apply(room.Normed, room.Result, frames, room.Gate, room.Up);
        TensorPrimitives.MultiplyAdd(room.Result, 0.5f, x, x);
    }

    private static void Silu(float[] x) => SimdKernels.ParallelForCapped(0, (x.Length + SiluPiece - 1) / SiluPiece, i =>
    {
        var piece = x.AsSpan(i * SiluPiece, Math.Min(SiluPiece, x.Length - i * SiluPiece));
        Span<float> sigmoid = stackalloc float[SiluPiece];
        TensorPrimitives.Sigmoid(piece, sigmoid);
        TensorPrimitives.Multiply(piece, sigmoid[..piece.Length], piece);
    });
}
