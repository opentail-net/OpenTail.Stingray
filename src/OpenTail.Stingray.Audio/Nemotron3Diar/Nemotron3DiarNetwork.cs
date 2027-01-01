using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Nemotron3Diar;

/// <summary>
/// The network of Nemotron 3 Diarization: a projection of eight stacked mel frames (80 ms), a transformer of 31 layers in which every row sees all others, and the speaker head, which turns each
/// row into eight of 10 ms with a chance per speaker.
/// </summary>
/// <remarks>audio.cpp rounds the input of every product to bfloat16, because ggml does so for weights in that format. The makers' own code does not, and neither does this.</remarks>
internal sealed class Nemotron3DiarNetwork(Nemotron3DiarWeights weights)
{
    /// <summary>[rows, stacked mel bins] to [rows, hidden].</summary>
    public float[] Embed(float[] stacked, int rows) => CodecTransformerKernels.Linear(stacked, weights.PreEncode, rows);

    /// <summary>The chance that each speaker is talking: [length * upsample, speakers].</summary>
    /// <param name="embeddings">[length, hidden]; they are changed.</param>
    public float[] Probabilities(float[] embeddings, int length)
    {
        Encode(embeddings, length);
        int width = weights.Config.HeadHiddenSize, taps = weights.Config.UpsampleKernelSize, rows = length * weights.Config.UpsampleFactor;
        float[] narrow = Linear(embeddings, weights.EncoderProjection, length);

        // The convolution sees each row between its neighbours, with zeros beyond the ends.
        var neighbours = new float[length * taps * width];
        for (int row = 0; row < length; row++)
            for (int tap = 0; tap < taps; tap++)
                if (row + tap - taps / 2 is var from && from >= 0 && from < length) narrow.AsSpan(from * width, width).CopyTo(neighbours.AsSpan((row * taps + tap) * width));

        // What it writes for one row are the eight finer rows, one after the other.
        float[] fine = Linear(neighbours, weights.Subpixel, length);
        TensorPrimitives.Max(fine, 0f, fine);
        fine = Linear(fine, weights.HeadHidden, rows);
        TensorPrimitives.Max(fine, 0f, fine);
        fine = Linear(fine, weights.SpeakerHead, rows);
        TensorPrimitives.Sigmoid(fine, fine);
        return fine;
    }

    private void Encode(float[] x, int length)
    {
        var config = weights.Config;
        int hidden = config.HiddenSize, headDim = hidden / config.Heads;
        RowKernels.LayerNormRows(x, x, length, hidden, weights.EmbedNorm.Weight, weights.EmbedNorm.Bias, config.LayerNormEps);
        var rope = new CodecTransformerKernels.Rope(length, headDim, config.RopeTheta, interleaved: false);
        var room = new CodecTransformerKernels.Room(length * hidden, length * Math.Max(config.IntermediateSize, 3 * hidden));
        foreach (var layer in weights.Layers) CodecTransformerKernels.GeluLayer(x, length, layer, config.Heads, headDim, window: 0, config.LayerNormEps, rope, room);
        RowKernels.LayerNormRows(x, x, length, hidden, weights.FinalNorm.Weight, weights.FinalNorm.Bias, config.LayerNormEps);
    }

    private static float[] Linear(float[] x, Nemotron3DiarLinear layer, int rows)
    {
        float[] y = CodecTransformerKernels.Linear(x, layer.Weight, rows);
        CodecTransformerKernels.AddToRows(y, layer.Bias, rows);
        return y;
    }
}
