namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>
/// Incremental 16 kHz mono frontend. Each returned array is mel-major [mel, frame].
/// Complete windows are emitted immediately, and Finish right-pads the remaining window as in Extract.
/// </summary>
/// <remarks>
/// Buffering adapted from TensorSharp's Lfm3AudioFeatureStream, Copyright (c) 2026 Zhongkai Fu,
/// BSD-3-Clause. See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
/// </remarks>
internal sealed class Lfm3MelFeatureStream
{
    private readonly Lfm3MelExtractor _extractor = new();
    private float[] _pending = new float[Lfm3MelExtractor.Window];
    private int _count;
    private long _received;
    private long _emitted;
    private bool _finished;

    internal long SamplesReceived => _received;
    internal long FramesEmitted => _emitted;

    /// <summary>Append PCM and return newly complete frames, possibly none.</summary>
    internal float[] Push(ReadOnlySpan<float> samples, out int frames)
    {
        if (_finished) throw new InvalidOperationException("The audio stream has finished.");
        int required = checked(_count + samples.Length);
        if (required > _pending.Length) Array.Resize(ref _pending, Math.Max(required, _pending.Length * 2));
        samples.CopyTo(_pending.AsSpan(_count));
        _count = required;
        _received = checked(_received + samples.Length);
        frames = _count < Lfm3MelExtractor.Window ? 0 : 1 + (_count - Lfm3MelExtractor.Window) / Lfm3MelExtractor.Hop;
        if (frames == 0) return [];

        int length = checked((frames - 1) * Lfm3MelExtractor.Hop + Lfm3MelExtractor.Window);
        float[] result = _extractor.Extract(_pending.AsSpan(0, length), out int actual);
        if (actual != frames) throw new InvalidOperationException("Unexpected LFM3 frame count.");
        int consumed = checked(frames * Lfm3MelExtractor.Hop);
        Array.Copy(_pending, consumed, _pending, 0, _count - consumed);
        _count -= consumed;
        _emitted += frames;
        return result;
    }

    /// <summary>Finish once, emitting any right-padded final frame. Empty streams emit nothing.</summary>
    internal float[] Finish(out int frames)
    {
        if (_finished) throw new InvalidOperationException("The audio stream has finished.");
        _finished = true;
        long total = _received == 0 ? 0 : 1 + Math.Max(0, (_received - Lfm3MelExtractor.Window + Lfm3MelExtractor.Hop - 1) / Lfm3MelExtractor.Hop);
        frames = checked((int)(total - _emitted));
        if (frames == 0) return [];
        float[] result = _extractor.Extract(_pending.AsSpan(0, _count), out int actual);
        if (actual != frames) throw new InvalidOperationException("Unexpected final LFM3 frame count.");
        _emitted += frames;
        _count = 0;
        return result;
    }
}
