using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Audio.Nemotron3Diar;

/// <summary>
/// The speaker memory of the Sortformer: a cache of earlier frame embeddings with their speaker activity, and a FIFO of the
/// newest ones. When the FIFO overflows, the oldest frames move to the cache, and an over-full cache is compressed to its
/// capacity by ranking every frame for every speaker. This follows the reference's <c>AoscState</c> line by line; the order
/// of equal scores (the lower index wins) and the sorted layout of the result are part of the contract.
/// </summary>
internal sealed class Nemotron3DiarSpeakerMemory
{
    private const float NegativeInfinity = float.NegativeInfinity;
    private const float PositiveInfinity = float.PositiveInfinity;
    private const float ActivityThreshold = 0.5F;

    private readonly Nemotron3DiarStreamingConfig _config;
    private readonly int _speakers;
    private readonly int _embeddingDim;
    private readonly float[] _silenceEmbedding;
    private readonly List<float> _cache = [];
    private readonly List<float> _cacheProbabilities = [];
    private readonly List<float> _fifo = [];

    /// <param name="config">The streaming geometry in use.</param>
    /// <param name="speakers">Speaker channels, 8 for this model.</param>
    /// <param name="embeddingDim">Width of one frame embedding, 512 for this model.</param>
    /// <param name="silenceEmbedding">The learned embedding that fills the slots that hold no frame.</param>
    public Nemotron3DiarSpeakerMemory(Nemotron3DiarStreamingConfig config, int speakers, int embeddingDim, float[] silenceEmbedding)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(silenceEmbedding);
        if (speakers <= 0 || embeddingDim <= 0 || silenceEmbedding.Length != embeddingDim)
            throw new ArgumentException("Speaker memory needs positive speaker and embedding counts and a silence embedding of the embedding width.");
        _config = config;
        _speakers = speakers;
        _embeddingDim = embeddingDim;
        _silenceEmbedding = silenceEmbedding;
    }

    /// <summary>Frames in the cache, always the capacity once the cache has been compressed.</summary>
    public int CacheFrames { get; private set; }

    /// <summary>Frames in the FIFO, which wait for the next update.</summary>
    public int FifoFrames { get; private set; }

    /// <summary>The cache embeddings, <see cref="CacheFrames"/> rows of the embedding width.</summary>
    public ReadOnlySpan<float> CacheEmbeddings => CollectionsMarshal.AsSpan(_cache);

    /// <summary>The FIFO embeddings, <see cref="FifoFrames"/> rows of the embedding width.</summary>
    public ReadOnlySpan<float> FifoEmbeddings => CollectionsMarshal.AsSpan(_fifo);

    /// <summary>
    /// Takes one window: the packed cache, FIFO and chunk rows went through the network and <paramref name="probabilities"/>
    /// holds one row per packed frame, speakers wide. Only the central frames of the chunk enter the memory; the left and
    /// right context frames only give the network their neighbours.
    /// </summary>
    /// <param name="chunkEmbeddings">The chunk embeddings, <paramref name="windowFrames"/> rows, left context first.</param>
    /// <param name="windowFrames">Rows of the chunk including both contexts.</param>
    /// <param name="probabilities">One row per packed frame (cache, then FIFO, then the chunk), speakers wide.</param>
    /// <param name="leftContext">Frames at the start of the chunk that are context only.</param>
    /// <param name="rightContext">Frames at the end of the chunk that are context only.</param>
    public void Update(ReadOnlySpan<float> chunkEmbeddings, int windowFrames, ReadOnlySpan<float> probabilities, int leftContext, int rightContext)
    {
        int validChunk = windowFrames - leftContext - rightContext;
        if (validChunk <= 0) return;
        int oldCache = CacheFrames;
        int oldFifo = FifoFrames;
        int speakers = _speakers;
        int dim = _embeddingDim;

        var fifoProbabilities = probabilities.Slice(oldCache * speakers, oldFifo * speakers);
        var chunkProbabilities = probabilities.Slice((oldCache + oldFifo + leftContext) * speakers, validChunk * speakers);
        _fifo.AddRange(chunkEmbeddings.Slice(leftContext * dim, validChunk * dim).ToArray());

        var combined = new float[(oldFifo + validChunk) * speakers];
        fifoProbabilities.CopyTo(combined);
        chunkProbabilities.CopyTo(combined.AsSpan(oldFifo * speakers));
        FifoFrames = oldFifo + validChunk;

        if (FifoFrames <= _config.FifoLen) return;

        int pop = Math.Max(_config.SpkcacheUpdatePeriod, validChunk - _config.FifoLen + oldFifo);
        pop = Math.Min(pop, FifoFrames);
        _cache.AddRange(_fifo.GetRange(0, pop * dim));
        if (_cacheProbabilities.Count > 0)
            _cacheProbabilities.AddRange(combined.AsSpan(0, pop * speakers).ToArray());
        CacheFrames += pop;
        if (CacheFrames > _config.SpkcacheLen && _cacheProbabilities.Count == 0)
        {
            // The first compression: the cache rows that were never scored get their activity from this window.
            _cacheProbabilities.AddRange(probabilities.Slice(0, oldCache * speakers).ToArray());
            _cacheProbabilities.AddRange(combined.AsSpan(0, pop * speakers).ToArray());
        }
        _fifo.RemoveRange(0, pop * dim);
        FifoFrames -= pop;
        if (CacheFrames > _config.SpkcacheLen) Compress();
    }

    /// <summary>Keeps <c>SpkcacheLen</c> frames: the frames that score highest for each speaker, in speaker-major order.</summary>
    private void Compress()
    {
        int frames = CacheFrames;
        int speakers = _speakers;
        int dim = _embeddingDim;
        int capacity = _config.SpkcacheLen;
        int perSpeaker = capacity / speakers - _config.SpkcacheSilFramesPerSpeaker;
        int strongCount = (int)MathF.Floor(perSpeaker * _config.StrongBoostRate);
        int weakCount = (int)MathF.Floor(perSpeaker * _config.WeakBoostRate);
        int minimumPositive = (int)MathF.Floor(perSpeaker * _config.MinPosScoresRate);
        float logHalf = MathF.Log(0.5F);
        float threshold = _config.PredScoreThreshold;

        var probabilities = _cacheProbabilities.ToArray();
        var scores = new float[frames * speakers];
        for (int frame = 0; frame < frames; frame++)
        {
            float inactiveSum = 0F;
            for (int speaker = 0; speaker < speakers; speaker++)
                inactiveSum += MathF.Log(MathF.Max(1F - probabilities[frame * speakers + speaker], threshold));
            for (int speaker = 0; speaker < speakers; speaker++)
            {
                int index = frame * speakers + speaker;
                float probability = probabilities[index];
                scores[index] = MathF.Log(MathF.Max(probability, threshold))
                    - MathF.Log(MathF.Max(1F - probability, threshold)) + inactiveSum - logHalf;
            }
        }

        var positives = new int[speakers];
        for (int frame = 0; frame < frames; frame++)
            for (int speaker = 0; speaker < speakers; speaker++)
            {
                int index = frame * speakers + speaker;
                if (!(probabilities[index] > ActivityThreshold)) scores[index] = NegativeInfinity;
                if (scores[index] > 0F) positives[speaker]++;
            }
        // A speaker with too few confident frames keeps the ones it has, without the unconfirmed ones.
        for (int speaker = 0; speaker < speakers; speaker++)
        {
            if (positives[speaker] < minimumPositive) continue;
            for (int frame = 0; frame < frames; frame++)
            {
                int index = frame * speakers + speaker;
                if (probabilities[index] > ActivityThreshold && !(scores[index] > 0F)) scores[index] = NegativeInfinity;
            }
        }
        if (_config.ScoresBoostLatest > 0F)
            for (int frame = capacity; frame < frames; frame++)
                for (int speaker = 0; speaker < speakers; speaker++)
                    scores[frame * speakers + speaker] += _config.ScoresBoostLatest;

        for (int speaker = 0; speaker < speakers; speaker++)
        {
            foreach (int frame in TopFrames(scores, frames, speakers, speaker, strongCount))
                scores[frame * speakers + speaker] -= 2F * logHalf;
            foreach (int frame in TopFrames(scores, frames, speakers, speaker, weakCount))
                scores[frame * speakers + speaker] -= logHalf;
        }

        // Flat index = speaker * padded + frame. The extra frame per speaker is the silence slot, always ranked first.
        long padded = frames + _config.SpkcacheSilFramesPerSpeaker;
        long total = speakers * padded;
        float FlatScore(long index)
        {
            int frame = (int)(index % padded);
            if (frame >= frames) return PositiveInfinity;
            return scores[frame * speakers + (int)(index / padded)];
        }
        int Compare(long left, long right)
        {
            float lhs = FlatScore(left), rhs = FlatScore(right);
            if (lhs != rhs) return lhs > rhs ? -1 : 1;
            return left.CompareTo(right);
        }

        var flat = new long[total];
        for (long index = 0; index < total; index++) flat[index] = index;
        Array.Sort(flat, Compare);
        var kept = new long[capacity];
        Array.Copy(flat, kept, capacity);
        for (int output = 0; output < capacity; output++)
            if (FlatScore(kept[output]) == NegativeInfinity)
                kept[output] = _config.MaxIndex * padded + _config.MaxIndex;
        Array.Sort(kept);

        var nextCache = new float[capacity * dim];
        var nextProbabilities = new float[capacity * speakers];
        var cache = _cache.ToArray();
        for (int output = 0; output < capacity; output++)
        {
            long index = kept[output];
            int frame = (int)(index % padded);
            bool disabled = index >= total || frame >= frames;
            if (disabled)
            {
                _silenceEmbedding.CopyTo(nextCache.AsSpan(output * dim));
            }
            else
            {
                Array.Copy(cache, frame * dim, nextCache, output * dim, dim);
                Array.Copy(probabilities, frame * speakers, nextProbabilities, output * speakers, speakers);
            }
        }
        _cache.Clear();
        _cache.AddRange(nextCache);
        _cacheProbabilities.Clear();
        _cacheProbabilities.AddRange(nextProbabilities);
        CacheFrames = capacity;
    }

    /// <summary>
    /// The <paramref name="count"/> frames with the highest score for one speaker; on equal scores the earlier frame comes first.
    /// </summary>
    private static int[] TopFrames(float[] scores, int frames, int speakers, int speaker, int count)
    {
        if (frames <= 0 || count <= 0) return [];
        count = Math.Min(count, frames);
        var indices = new int[frames];
        for (int frame = 0; frame < frames; frame++) indices[frame] = frame;
        Array.Sort(indices, (left, right) =>
        {
            float lhs = scores[left * speakers + speaker], rhs = scores[right * speakers + speaker];
            if (lhs != rhs) return lhs > rhs ? -1 : 1;
            return left.CompareTo(right);
        });
        return indices[..count];
    }
}
