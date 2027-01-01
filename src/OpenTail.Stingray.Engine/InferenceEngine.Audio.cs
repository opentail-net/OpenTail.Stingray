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

    // Qwen audio uses linear positions. Bank only complete audio spans, keyed by the
    // projected values, so a changed clip cannot reuse another clip's trunk state.
    private ReadOnlySpan<float> PrefillCachedQwenAudio(int[] tokens, (float[] Soft, int NTok)[] audio,
        CancellationToken ct, out int endPos, out int reused, List<int>? replay, bool recordMtp, bool recordDSpark)
    {
        var pass = (Qwen4ExpForwardPass)_fwd;
        var bank = _bank!;
        var logical = new List<int>(tokens.Length + audio.Sum(a => a.NTok - 1));
        var spans = new List<(int Start, float[] Soft, int Count)>(audio.Length);
        int index = 0;
        foreach (int token in tokens)
        {
            if (token != _audioPlaceholderId) { logical.Add(token); continue; }
            var (soft, count) = audio[index++];
            int start = logical.Count;
            spans.Add((start, soft, count));
            using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(
                System.Security.Cryptography.HashAlgorithmName.SHA256);
            hash.AppendData("qwen4-audio-soft-v1"u8);
            hash.AppendData(BitConverter.GetBytes(count));
            hash.AppendData(BitConverter.GetBytes(_audioWidth));
            hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(soft.AsSpan()));
            int[] key = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(hash.GetHashAndReset()).ToArray();
            for (int k = 0; k < key.Length; k++) key[k] |= int.MinValue;
            for (int k = 0; k < count; k++) logical.Add(key[k % key.Length]);
        }
        int[] keys = logical.ToArray();
        // Reject malformed spans before restoring any state.
        int ai = 0;
        for (int i = 0; i < tokens.Length; i++)
            if (tokens[i] == _audioPlaceholderId)
            {
                if (i == 0 || i + 1 >= tokens.Length || tokens[i - 1] != _audioOpenId || tokens[i + 1] != _audioCloseId)
                    throw new InvalidOperationException("Invalid audio span in rendered prompt.");
                ai++;
            }
        if (ai != audio.Length) throw new InvalidOperationException("Audio count mismatch.");

        bool preserveTaps = recordDSpark || _dspark is not null;
        bool Eligible(ISavedConversation state) =>
            !spans.Any(s => state.Length > s.Start && state.Length < s.Start + s.Count)
            && (!recordMtp || pass.CanReplayMtpPrefix(state))
            && (!preserveTaps || pass.CanReplayDSparkPrefix(state));
        int at = 0;
        if (bank.TakeLongest(keys, Eligible) is { } saved)
        {
            if (preserveTaps) pass.RestoreConversationWithTaps(saved);
            else pass.RestoreConversation(saved);
            _contTokens = null;
            at = saved.Length;
        }
        reused = at;
        int next = 0;
        while (next < spans.Count && spans[next].Start < at) next++;
        ReadOnlySpan<float> logits = default;
        while (at < keys.Length)
        {
            ct.ThrowIfCancellationRequested();
            if (next < spans.Count && spans[next].Start == at)
            {
                var span = spans[next++];
                for (int t = 0; t < span.Count; t++)
                {
                    ct.ThrowIfCancellationRequested();
                    pass.AdvanceEmbedding(span.Soft.AsSpan(t * _audioWidth, _audioWidth), at++);
                }
                if (at >= ConversationBank.MinSharedTokens && at < keys.Length
                    && (preserveTaps || !bank.Holds(keys.AsSpan(0, at))))
                {
                    if (preserveTaps)
                    {
                        if (pass.SaveConversationWithTaps(bank.BudgetBytes) is { } state)
                            bank.Add(keys[..at], state, shared: true);
                    }
                    else if (pass.SaveConversationWithinBudget(bank.BudgetBytes) is { } state)
                        bank.Add(keys[..at], state, shared: true);
                }
            }
            else
            {
                int end = next < spans.Count ? spans[next].Start : keys.Length;
                int count = Math.Min(end - at, Qwen4ExpForwardPass.PrefillChunk);
                logits = pass.Prefill(new ArraySegment<int>(keys, at, count), at);
                at += count;
            }
        }
        if (replay is not null)
        {
            int spanIndex = 0;
            for (int i = 0; i < keys.Length; i++)
            {
                while (spanIndex < spans.Count && i >= spans[spanIndex].Start + spans[spanIndex].Count) spanIndex++;
                replay.Add(spanIndex < spans.Count && i >= spans[spanIndex].Start ? _audioPlaceholderId : keys[i]);
            }
        }
        endPos = keys.Length;
        return logits;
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
                    var embedding = soft.AsSpan(t * _audioWidth, _audioWidth);
                    // A validated audio span always has a closing marker after it.
                    if (_fwd is Qwen4ExpForwardPass qwen) qwen.AdvanceEmbedding(embedding, pos++);
                    else logits = _fwd.ForwardEmbedding(embedding, pos++);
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
