using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

public sealed partial class InferenceEngine
{
    private int _museVideoPlaceholderId = -1;
    public bool UsesMuseVideoInput => _museVideoPlaceholderId >= 0;

    internal void EnableMuseVideoInput(int placeholder)
    {
        if (_genericVisionEmbedder is not MuseGlimmerVisionEmbedder { SupportsVideo: true } ||
            placeholder < 0 || placeholder >= _fwd.VocabSize || placeholder == _imgPlaceholderId)
            throw new InvalidOperationException("Muse-Glimmer video requires the 1.5 vision projector and a distinct video marker.");
        _museVideoPlaceholderId = placeholder;
    }

    private sealed record MuseVideoPart(int[]? Tokens, float[]? Soft);
    private sealed record PreparedMuseVideo(List<MuseVideoPart> Parts, int TokenCount);

    private PreparedMuseVideo[] PrepareMuseVideos(int[] tokens, IReadOnlyList<QwenVideoInput> videos, CancellationToken ct)
    {
        if (CountTokens(tokens, _museVideoPlaceholderId) != videos.Count)
            throw new InvalidOperationException("Muse-Glimmer video count does not match the rendered prompt.");
        var encoder = (MuseGlimmerVisionEmbedder)_genericVisionEmbedder!;
        var processor = MuseGlimmerImageProcessor.ForVideo();
        var result = new PreparedMuseVideo[videos.Count];
        int promptTokens = tokens.Length;
        for (int v = 0; v < videos.Count; v++)
        {
            ct.ThrowIfCancellationRequested();
            var data = videos[v].Muse ?? throw new ArgumentException("A Muse-Glimmer video payload is required.");
            if (data.SourceFrames <= 0 || !double.IsFinite(data.SourceFps) || data.SourceFps <= 0 ||
                data.SourceFps > 120 || data.SourceFrames / data.SourceFps > 30)
                throw new ArgumentException("Muse-Glimmer video exceeds the supported source limits.");
            var sample = MuseVideoFrames.Sample(data.SourceFrames, data.SourceFps);
            int rows = processor.TokenCount(data.Width, data.Height);
            if (rows > processor.MaxTokens || data.FramesRgb.Count != sample.FrameIndices.Length ||
                data.FramesRgb.Any(f => f.Length != checked(data.Width * data.Height * 3)))
                throw new ArgumentException("Invalid Muse-Glimmer video frame geometry.");
            // Count the expanded prompt before running the expensive vision tower.
            var pieces = MuseVideoFrames.Prompt(sample.Groups);
            var textParts = new int[pieces.Count][];
            int total = 0;
            for (int p = 0; p < pieces.Count; p++)
            {
                if (pieces[p].Kind == MuseVideoFrames.PieceKind.VisionRows)
                    total = checked(total + rows);
                else
                {
                    textParts[p] = _tokenizer.Encode(pieces[p].Text!).ToArray();
                    total = checked(total + textParts[p].Length);
                }
            }
            promptTokens = checked(promptTokens + total - 1);
            if (promptTokens > _fwd.MaxSeqLen)
                throw new ContextLimitExceededException(0, promptTokens, _fwd.MaxSeqLen);

            var groups = new float[sample.Groups.Count][];
            for (int g = 0; g < groups.Length; g++)
            {
                ct.ThrowIfCancellationRequested();
                var pair = sample.Groups[g];
                groups[g] = encoder.EmbedVideoPair(data.FramesRgb[pair.First], data.FramesRgb[pair.Second],
                    data.Width, data.Height, out int count);
                if (count != rows || groups[g].Length != checked(rows * encoder.EmbeddingDim))
                    throw new InvalidOperationException("Muse-Glimmer video projector returned an invalid shape.");
            }
            var parts = new List<MuseVideoPart>();
            for (int p = 0; p < pieces.Count; p++)
            {
                var piece = pieces[p];
                if (piece.Kind == MuseVideoFrames.PieceKind.VisionRows)
                    parts.Add(new(null, groups[piece.Group]));
                else
                    parts.Add(new(textParts[p], null));
            }
            result[v] = new(parts, total);
        }
        return result;
    }

    private ReadOnlySpan<float> SpliceMuseVideos(int[] tokens, PreparedMuseVideo[] videos, CancellationToken ct, out int endPos)
    {
        int pos = 0, video = 0, width = _genericVisionEmbedder!.EmbeddingDim;
        ReadOnlySpan<float> logits = default;
        foreach (int id in tokens)
        {
            ct.ThrowIfCancellationRequested();
            if (id != _museVideoPlaceholderId)
            {
                logits = _fwd.Forward(id, pos++);
                continue;
            }
            foreach (var part in videos[video++].Parts)
            {
                ct.ThrowIfCancellationRequested();
                if (part.Tokens is { } text)
                    foreach (int token in text) logits = _fwd.Forward(token, pos++);
                else
                    for (int offset = 0; offset < part.Soft!.Length; offset += width)
                        logits = _fwd.ForwardEmbedding(part.Soft.AsSpan(offset, width), pos++);
            }
        }
        endPos = pos;
        return logits;
    }
}
