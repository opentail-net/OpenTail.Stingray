using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

public sealed partial class InferenceEngine
{
    private int _lfm3VideoPlaceholderId = -1;

    internal void EnableLfm3VideoInput(int placeholderId)
    {
        if (_genericVisionEmbedder is not Lfm3VisionEmbedder || !SupportsAudioInput ||
            placeholderId < 0 || placeholderId >= _fwd.VocabSize ||
            placeholderId == _imgPlaceholderId || placeholderId == _audioPlaceholderId)
            throw new InvalidOperationException("LFM3 video requires its vision and audio projectors and a distinct video marker.");
        _lfm3VideoPlaceholderId = placeholderId;
    }

    public bool UsesLfm3VideoInput => _lfm3VideoPlaceholderId >= 0;

    private sealed record LfmVideoPart(int[]? Tokens, float[]? Soft, int RowStart, int RowCount);
    private sealed record PreparedLfmVideo(List<LfmVideoPart> Parts, int TokenCount);

    private PreparedLfmVideo[] PrepareLfm3Videos(int[] tokens, IReadOnlyList<QwenVideoInput> videos, CancellationToken ct)
    {
        if (CountTokens(tokens, _lfm3VideoPlaceholderId) != videos.Count)
            throw new InvalidOperationException("LFM3 video count does not match the rendered prompt.");
        var vision = (Lfm3VisionEmbedder)_genericVisionEmbedder!;
        var prepared = new PreparedLfmVideo[videos.Count];
        for (int v = 0; v < videos.Count; v++)
        {
            ct.ThrowIfCancellationRequested();
            var data = videos[v].Lfm3 ?? throw new ArgumentException("An LFM3 video payload is required.");
            if (data.SourceFrames <= 0 || !double.IsFinite(data.SourceFps) || data.SourceFps <= 0 ||
                data.SourceFrames / data.SourceFps > 30 || data.SourceWidth > 1920 || data.SourceHeight > 1080)
                throw new ArgumentException("LFM3 video exceeds the supported source limits.");
            var plan = Lfm3VideoPlan.Create(data.SourceFrames, data.SourceFps, data.SourceWidth,
                data.SourceHeight, Lfm3VideoInput.MaxFrames);
            if (data.FramesRgb.Count != plan.FrameIndices.Length ||
                data.FramesRgb.Any(f => f.Length != checked(plan.Width * plan.Height * 3)))
                throw new ArgumentException("LFM3 video frames do not match the sampling plan.");
            IReadOnlyList<Lfm3SoundtrackPiece> slices = [];
            float[]? audioRows = null;
            if (data.Soundtrack is { Length: > 0 } track)
            {
                slices = Lfm3SoundtrackLayout.Split(plan, track.Length, out long trimmed);
                if (trimmed > 0)
                {
                    var projection = _audioProject!(track.AsSpan(0, checked((int)trimmed)).ToArray());
                    audioRows = projection.Soft;
                    if (audioRows.Length != checked(projection.NTok * _audioWidth) ||
                        slices.Sum(p => p.RowCount) != projection.NTok)
                        throw new InvalidOperationException("LFM3 soundtrack row count does not match its layout.");
                }
            }
            var groups = new float[plan.Groups.Count][];
            for (int g = 0; g < groups.Length; g++)
            {
                ct.ThrowIfCancellationRequested();
                var pair = plan.Groups[g];
                groups[g] = vision.EmbedVideoPair(data.FramesRgb[pair.First], data.FramesRgb[pair.Second],
                    plan.Width, plan.Height, out int count);
                if (count != plan.RowsPerGroup || groups[g].Length != checked(count * _audioWidth))
                    throw new InvalidOperationException("LFM3 video projector returned an invalid shape.");
            }
            var parts = new List<LfmVideoPart>();
            int total = 0;
            foreach (var piece in Lfm3VideoLayout.Build(plan, slices, inner: true))
            {
                if (piece.Kind is Lfm3VideoPieceKind.Marker or Lfm3VideoPieceKind.Text)
                {
                    int[] text = piece.Kind == Lfm3VideoPieceKind.Marker
                        ? [piece.Text == Lfm3VideoLayout.VisionStart ? _audioOpenId : _audioCloseId]
                        : _tokenizer.Encode(piece.Text!).ToArray();
                    parts.Add(new(text, null, 0, 0));
                    total = checked(total + text.Length);
                }
                else
                {
                    float[] soft = piece.Kind == Lfm3VideoPieceKind.VisionRows ? groups[piece.Group] : audioRows!;
                    parts.Add(new(null, soft, piece.RowStart, piece.RowCount));
                    total = checked(total + piece.RowCount);
                }
            }
            prepared[v] = new(parts, total);
        }
        return prepared;
    }

    private ReadOnlySpan<float> SpliceLfm3Videos(int[] tokens, PreparedLfmVideo[] videos, CancellationToken ct, out int endPos)
    {
        int pos = 0, video = 0;
        ReadOnlySpan<float> logits = default;
        foreach (int id in tokens)
        {
            ct.ThrowIfCancellationRequested();
            if (id != _lfm3VideoPlaceholderId)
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
                    for (int r = 0; r < part.RowCount; r++)
                        logits = _fwd.ForwardEmbedding(part.Soft!.AsSpan((part.RowStart + r) * _audioWidth, _audioWidth), pos++);
            }
        }
        endPos = pos;
        return logits;
    }
}
