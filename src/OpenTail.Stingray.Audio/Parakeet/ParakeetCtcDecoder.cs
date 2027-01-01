using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>
/// Decodes acoustic encoder representations into token sequences and timestamps via CTC / TDT decoding.
/// Supports both procedural basis and real GGUF weights via <see cref="ParakeetWeights"/>.
/// </summary>
public sealed class ParakeetCtcDecoder : IDisposable
{
    private readonly ParakeetTokenizer _tokenizer;
    private readonly ParakeetWeights? _weights;

    public int BlankTokenId => _weights?.BlankTokenId ?? ParakeetTokenizer.BlankTokenId;

    public ParakeetCtcDecoder(ParakeetTokenizer? tokenizer = null, ParakeetWeights? weights = null)
    {
        _tokenizer = tokenizer ?? new ParakeetTokenizer();
        _weights = weights;
    }

    /// <summary>
    /// Performs greedy CTC decoding over real per-frame CTC logits (`ctcLogits[frame][vocab+1]`,
    /// as produced by <see cref="ParakeetConformerEncoder.Forward"/>'s CTC head -- no synthetic
    /// scoring, just argmax + collapse-repeats + drop-blank, the standard greedy CTC recipe).
    /// Returns decoded text, token list, and timestamped speech segments.
    /// </summary>
    public (string FullText, int[] Tokens, List<SpeechSegment> Segments) DecodeGreedy(
        IReadOnlyList<float[]> ctcLogits,
        int numFrames,
        TimeSpan timeOffset,
        float frameDurationSeconds = 0.08f) // 80ms per conformer frame (10ms * 8x subsampling)
    {
        if (numFrames <= 0 || ctcLogits.Count == 0)
        {
            return (string.Empty, [], []);
        }

        // The likeliest token of each frame; then repeats become one and blanks go.
        var pieces = new List<(int Token, int Frame, int Duration)>();
        int previous = -1;
        for (int f = 0; f < numFrames; f++)
        {
            int token = TensorPrimitives.IndexOfMax(ctcLogits[f]);
            if (token == previous && token != BlankTokenId) pieces[^1] = pieces[^1] with { Duration = f + 1 - pieces[^1].Frame };
            else if (token != BlankTokenId) pieces.Add((token, f, 1));
            previous = token;
        }
        int[] tokens = [.. pieces.Select(p => p.Token)];
        return (_tokenizer.Decode(tokens), tokens, ParakeetWords.Segments(_tokenizer, pieces, numFrames, timeOffset, frameDurationSeconds));
    }

    public void Dispose()
    {
        _weights?.Dispose();
    }
}
