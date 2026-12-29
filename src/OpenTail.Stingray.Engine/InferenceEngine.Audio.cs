namespace OpenTail.Stingray.Engine;

public sealed partial class InferenceEngine
{
    private Func<float[], (float[] Soft, int NTok)>? _audioProject;
    private IDisposable? _audioOwner;
    private int _audioPlaceholderId, _audioOpenId, _audioCloseId, _audioWidth;

    /// <summary>Attach an audio projector. Ownership transfers to this engine on success.</summary>
    internal void EnableAudioInput(Func<float[], (float[] Soft, int NTok)> project, IDisposable owner,
        int openId, int closeId, int placeholderId, int width)
    {
        ArgumentNullException.ThrowIfNull(project);
        ArgumentNullException.ThrowIfNull(owner);
        if (_audioProject is not null || !_fwd.SupportsEmbeddingInput || width <= 0)
            throw new InvalidOperationException("Audio input requires an unconfigured embedding-capable forward pass.");
        if (openId == closeId || openId == placeholderId || closeId == placeholderId ||
            openId < 0 || closeId < 0 || placeholderId < 0)
            throw new ArgumentException("Invalid audio marker IDs.");
        _audioOpenId = openId;
        _audioCloseId = closeId;
        _audioPlaceholderId = placeholderId;
        _audioWidth = width;
        _audioOwner = owner;
        _audioProject = project;
    }

    public bool SupportsAudioInput => _audioProject is not null && _fwd.SupportsEmbeddingInput;

    public IAsyncEnumerable<GenerateChunk> GenerateAudioChunksAsync(
        string prompt, IReadOnlyList<float[]> audio, IReadOnlyList<byte[]> images,
        SamplingParams sp, CancellationToken ct = default)
    {
        if (!SupportsAudioInput) throw new NotSupportedException("This engine does not support audio input.");
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentNullException.ThrowIfNull(images);
        if (audio.Count == 0) throw new ArgumentException("At least one audio clip is required.", nameof(audio));
        if (images.Count > 0 && (!SupportsImageInput || _qwenPictures is not null))
            throw new NotSupportedException("This engine cannot combine image and audio input.");
        return GenerateCore(prompt, sp, ct, null, images.Count > 0 ? images : null, audio: audio);
    }

    private (float[] Soft, int NTok)[] ProjectPrefillAudio(IReadOnlyList<float[]> audio, CancellationToken ct)
    {
        var project = _audioProject ?? throw new NotSupportedException("Audio input is not configured.");
        var blocks = new (float[] Soft, int NTok)[audio.Count];
        for (int i = 0; i < audio.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            blocks[i] = project(audio[i]);
            if (blocks[i].NTok <= 0 || blocks[i].Soft.Length != checked(blocks[i].NTok * _audioWidth))
                throw new InvalidOperationException("Audio projector returned an invalid shape.");
        }
        return blocks;
    }

    private ReadOnlySpan<float> SplicePrefillAudio(int[] tokens, (float[] Soft, int NTok)[] audio,
        (float[] Soft, int NTok)[]? images, CancellationToken ct, out int endPos, List<int>? replay = null)
    {
        int ai = 0, ii = 0, pos = 0;
        int imageWidth = images is null ? 0 : _genericVisionEmbedder?.EmbeddingDim ?? _visionModel!.EmbeddingLength;
        ReadOnlySpan<float> logits = default;
        for (int i = 0; i < tokens.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            int id = tokens[i];
            if (id == _audioPlaceholderId)
            {
                if (ai >= audio.Length || i == 0 || i + 1 >= tokens.Length ||
                    tokens[i - 1] != _audioOpenId || tokens[i + 1] != _audioCloseId)
                    throw new InvalidOperationException("Invalid audio span in rendered prompt.");
                var (soft, count) = audio[ai++];
                for (int t = 0; t < count; t++)
                {
                    replay?.Add(_audioPlaceholderId);
                    logits = _fwd.ForwardEmbedding(soft.AsSpan(t * _audioWidth, _audioWidth), pos++);
                }
            }
            else if (images is not null && id == _imgPlaceholderId)
            {
                if (ii >= images.Length) throw new InvalidOperationException("Image count mismatch.");
                var (soft, count) = images[ii++];
                logits = _fwd.Forward(_imgOpenId, pos++);
                for (int t = 0; t < count; t++)
                    logits = _fwd.ForwardEmbedding(soft.AsSpan(t * imageWidth, imageWidth), pos++);
                logits = _fwd.Forward(_imgCloseId, pos++);
            }
            else
            {
                replay?.Add(id);
                logits = _fwd.Forward(id, pos++);
            }
        }
        if (ai != audio.Length || ii != (images?.Length ?? 0))
            throw new InvalidOperationException("Media count mismatch.");
        endPos = pos;
        return logits;
    }
}
