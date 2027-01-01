using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Nemotron3Diar;

/// <summary>
/// Who spoke when, for up to eight speakers, from a Nemotron 3 Diarization GGUF. The offline run takes a whole recording,
/// computes the front end, encodes it in chunks of the default <c>very_high</c> profile, and keeps the speaker memory between
/// chunks exactly as the reference does.
/// </summary>
public sealed class Nemotron3DiarPipeline : ISpeakerDiarizer
{
    private const int SampleRate = 16000;
    private const long TicksPerFrame = TimeSpan.TicksPerMillisecond * 10;

    private readonly Nemotron3DiarWeights _weights;
    private readonly float[] _window;
    private readonly Nemotron3DiarNetwork _network;
    private readonly Nemotron3DiarStreamingConfig _streaming;
    private bool _disposed;

    private Nemotron3DiarPipeline(Nemotron3DiarWeights weights)
    {
        _weights = weights;
        var feature = weights.Feature;
        if (feature.SampleRate != SampleRate)
            throw new NotSupportedException("Nemotron 3 Diarization needs a 16 kHz front end.");
        _window = SpectralKernels.InTheMiddle(SpectralKernels.CreateSymmetricHannWindow(feature.WinLength), feature.NFft);
        _network = new Nemotron3DiarNetwork(weights);
        _streaming = weights.Config.Streaming.ForVeryHighProfile();
    }

    /// <summary>Loads the GGUF at <paramref name="ggufPath"/>, which must stay present while the pipeline is used.</summary>
    public static Nemotron3DiarPipeline Load(string ggufPath) => new(Nemotron3DiarWeights.Load(ggufPath));

    /// <summary>
    /// The speaker turns of one mono recording. Other sample rates are resampled to 16 kHz first. Audio shorter than one
    /// 10 ms frame gives no turns.
    /// </summary>
    public IReadOnlyList<SpeakerTurn> Diarize(ReadOnlySpan<float> samples, int sampleRate, CancellationToken cancellation = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate), "The sample rate must be positive.");

        float[] pcm = sampleRate == SampleRate ? samples.ToArray() : AudioResampler.Resample(samples, sampleRate, SampleRate);
        int speakers = _weights.Config.NumSpeakers;
        float[] activity = Activity(pcm, cancellation);
        var turns = new List<SpeakerTurn>();
        foreach (var turn in Nemotron3DiarTurns.Decode(activity, activity.Length / speakers, speakers))
            turns.Add(new SpeakerTurn(
                turn.Speaker,
                TimeSpan.FromTicks(turn.StartFrame * TicksPerFrame),
                TimeSpan.FromTicks(turn.EndFrame * TicksPerFrame)));
        return turns;
    }

    /// <summary>
    /// The 10 ms speaker activity of 16 kHz audio, [frames, speakers] row-major, for the whole hops of the recording. Shorter
    /// audio than one hop gives an empty timeline.
    /// </summary>
    internal float[] Activity(float[] pcm16k, CancellationToken cancellation = default)
    {
        int frames = pcm16k.Length / _weights.Feature.HopLength;
        if (frames == 0) return [];
        float[] stacked = Stacked(pcm16k), timeline = Track(_network.Embed(stacked, stacked.Length / _weights.PreEncode.InDim), stacked.Length / _weights.PreEncode.InDim, cancellation);
        return timeline[..(frames * _weights.Config.NumSpeakers)];
    }

    /// <summary>The log-mel rows of the whole hops in a recording, eight in one row of the network; the last of these is filled up with zeros.</summary>
    internal float[] Stacked(float[] pcm16k)
    {
        var feature = _weights.Feature;
        int frames = pcm16k.Length / feature.HopLength, factor = _weights.Config.SubsamplingFactor;
        var mel = new float[(frames + factor - 1) / factor * factor * feature.NumMelBins];
        SpectralKernels.LogMel(pcm16k, mel, frames, _window, _weights.MelFilterbank, feature.HopLength, feature.Preemphasis);
        return mel;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights.Dispose();
    }

    /// <summary>
    /// Per-frame speaker activity for the whole recording: [encoder frames x upsample, speakers]. Each chunk sees its left and
    /// right context, but only its central frames are kept; the speaker memory carries over from chunk to chunk.
    /// </summary>
    private float[] Track(float[] embeddings, int encoderFrames, CancellationToken cancellation)
    {
        int hidden = _weights.Config.HiddenSize;
        int speakers = _weights.Config.NumSpeakers;
        int upsample = _weights.Config.UpsampleFactor;
        var memory = new Nemotron3DiarSpeakerMemory(_streaming, speakers, hidden, _weights.SilenceEmbedding);
        var timeline = new List<float>(encoderFrames * upsample * speakers);

        for (int start = 0; start < encoderFrames; start += _streaming.ChunkLen)
        {
            cancellation.ThrowIfCancellationRequested();
            int left = Math.Min(_streaming.ChunkLeftContext, start);
            int end = Math.Min(start + _streaming.ChunkLen, encoderFrames);
            int right = Math.Min(_streaming.ChunkRightContext, encoderFrames - end);
            int chunkFrames = left + (end - start) + right;
            int oldCache = memory.CacheFrames;
            int oldFifo = memory.FifoFrames;
            int length = oldCache + oldFifo + chunkFrames;

            var packed = new float[length * hidden];
            memory.CacheEmbeddings.CopyTo(packed);
            memory.FifoEmbeddings.CopyTo(packed.AsSpan(oldCache * hidden));
            int chunkRow = oldCache + oldFifo;
            embeddings.AsSpan((start - left) * hidden, chunkFrames * hidden).CopyTo(packed.AsSpan(chunkRow * hidden));

            float[] probabilities = _network.Probabilities([.. packed], length);
            int central = end - start;
            timeline.AddRange(probabilities.AsSpan((chunkRow + left) * upsample * speakers, central * upsample * speakers));

            // The memory keeps one activity row per encoder frame: the mean of its eight 10 ms rows.
            var perEncoderFrame = new float[length * speakers];
            for (int frame = 0; frame < length; frame++)
                for (int sub = 0; sub < upsample; sub++)
                    for (int speaker = 0; speaker < speakers; speaker++)
                        perEncoderFrame[frame * speakers + speaker] +=
                            probabilities[(frame * upsample + sub) * speakers + speaker] / upsample;

            memory.Update(packed.AsSpan(chunkRow * hidden, chunkFrames * hidden), chunkFrames, perEncoderFrame, left, right);
        }
        return timeline.ToArray();
    }
}
