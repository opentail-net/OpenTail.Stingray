using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.MossTts;

/// <summary>Real, in-range 16-codebook RVQ audio frame tokens for one generated timestep.</summary>
public readonly struct MossTtsAudioCodes(int frames, int codebooks, int[] tokenIds, bool hitMaxNewFrames)
{
    public int Frames { get; } = frames;
    public int Codebooks { get; } = codebooks;
    /// <summary>Flattened `[frame * Codebooks + codebook]` token ids.</summary>
    public int[] TokenIds { get; } = tokenIds;
    public bool HitMaxNewFrames { get; } = hitMaxNewFrames;
}

/// <summary>
/// Real multi-frame autoregressive generation loop for MOSS-TTS-Nano, ported from
/// `examples/audio.cpp/src/models/moss/moss_tts_nano/generator.cpp`'s
/// `MossTTSNanoGenerator::generate` (not guessed). Real per-step algorithm: read the new row with the
/// global transformer, which keeps what it has read in a key/value cache, decode one frame via the local frame decoder, and if that frame was non-empty (the text-side
/// choice was "continue", not "end") append a new row `[audio_assistant_slot_token_id, frame...]`
/// to the sequence and repeat; an empty frame (end-of-content) or `maxNewFrames` stops the loop.
/// </summary>
public static class MossTtsGenerator
{
    public static MossTtsAudioCodes Generate(
        MossTtsGlobalTransformerWeights g,
        MossTtsLocalTransformerWeights l,
        IReadOnlyList<MossTtsGlobalRow> prompt,
        int activeCodebooks,
        int maxNewFrames,
        SamplingParams? options = null,
        Random? rng = null)
    {
        if (prompt.Count == 0) throw new ArgumentException("MOSS-TTS-Nano generator requires a non-empty prompt.", nameof(prompt));
        if (activeCodebooks <= 0 || activeCodebooks > MossTtsGlobalTransformerWeights.NumCodebooks)
            throw new ArgumentOutOfRangeException(nameof(activeCodebooks));
        if (maxNewFrames <= 0) throw new ArgumentOutOfRangeException(nameof(maxNewFrames));

        var cache = new MossTtsGlobalKvCache(prompt.Count + maxNewFrames + 16);
        var localCache = new MossTtsGlobalKvCache(maxCapacity: MossTtsGlobalTransformerWeights.NumCodebooks + 4, numLayers: l.Layers.Length);
        var generated = new List<int>(maxNewFrames * MossTtsGlobalTransformerWeights.NumCodebooks);
        bool stoppedOnEoc = false;

        float[] hidden = MossTtsGlobalTransformer.Forward(g, prompt, cache);

        int[]? prevFrame = null;
        for (int step = 0; step < maxNewFrames; step++)
        {
            if (prevFrame is not null)
            {
                var newRow = new MossTtsGlobalRow(MossTtsGlobalTransformerWeights.AudioAssistantSlotTokenId, prevFrame);
                hidden = MossTtsGlobalTransformer.Forward(g, [newRow], cache);
            }

            var frame = MossTtsLocalFrameDecoder.GenerateFrame(g, l, hidden, activeCodebooks, options, rng, localCache);
            if (frame is null)
            {
                stoppedOnEoc = true;
                break;
            }

            generated.AddRange(frame);
            prevFrame = frame;
        }

        if (generated.Count == 0)
            throw new InvalidOperationException("MOSS-TTS-Nano generation produced no audio frames.");

        int frames = generated.Count / MossTtsGlobalTransformerWeights.NumCodebooks;
        bool hitMax = !stoppedOnEoc && frames >= maxNewFrames;
        return new MossTtsAudioCodes(frames, MossTtsGlobalTransformerWeights.NumCodebooks, generated.ToArray(), hitMax);
    }
}
