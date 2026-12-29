using OpenTail.Stingray.Audio;

namespace OpenTail.Stingray.Server.Voice;

/// <summary>When a turn ends and how sure the detector must be. The defaults are those of the OpenAI Realtime API's <c>server_vad</c>.</summary>
internal readonly record struct TurnSettings(float Threshold, int PrefixMs, int SilenceMs)
{
    public static readonly TurnSettings Default = new(0.5f, 300, 500);
}

/// <summary>Someone started talking (<paramref name="Audio"/> is null) or stopped (it holds what was said, with the lead-in). Times count from the first sample.</summary>
internal readonly record struct TurnEvent(int AtMs, float[]? Audio);
internal enum TurnStreamKind { Start, Audio, End }
internal readonly record struct TurnStreamEvent(TurnStreamKind Kind, int AtMs, float[]? Audio = null);

/// <summary>
/// Cuts a live 24 kHz microphone stream into turns with a voice detector that reads 32 ms of 16 kHz sound at a time (Silero). A turn starts after
/// three speech frames in a row, so a click does not start one, and ends after <see cref="TurnSettings.SilenceMs"/> without speech.
/// </summary>
internal sealed class SpeechTurnDetector(Func<float[], float> speechProbability)
{
    internal const int Rate = 24000, Frame = 768;
    private const int Context = 96, FramesToStart = 3;

    /// <summary>Someone who never pauses is cut here, so memory stays bounded.</summary>
    internal const int LongestTurnMs = 120_000;

    private readonly List<float> _waiting = []; // samples not yet judged
    private readonly List<float> _kept = [];    // the turn so far, or the lead-in before one
    private readonly float[] _window = new float[Frame + 2 * Context];
    private long _judged;
    private int _speechFrames, _silentFrames;

    public TurnSettings Settings { get; set; } = TurnSettings.Default;
    public bool Speaking { get; private set; }

    /// <summary>Adds sound and returns what it brought about, in order.</summary>
    public List<TurnEvent> Push(ReadOnlySpan<float> samples, Action<TurnStreamEvent>? stream = null)
    {
        var events = new List<TurnEvent>();
        _waiting.AddRange(samples);
        int at = 0;
        for (; _waiting.Count - at >= Frame; at += Frame)
        {
            var frame = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_waiting).Slice(at, Frame);
            _window.AsSpan(Frame).CopyTo(_window); // the end of the last frame gives the resampler both edges, 4 ms late
            frame.CopyTo(_window.AsSpan(2 * Context));
            float p = speechProbability(AudioResampler.Resample(_window, Rate, 16000).AsSpan(Context * 2 / 3, 512).ToArray());
            _kept.AddRange(frame);
            _judged += Frame;
            int now = Ms(_judged);

            if (!Speaking)
            {
                _speechFrames = p >= Settings.Threshold ? _speechFrames + 1 : 0;
                int lead = Settings.PrefixMs * (Rate / 1000) + FramesToStart * Frame;
                if (_kept.Count > lead) _kept.RemoveRange(0, _kept.Count - lead);
                if (_speechFrames < FramesToStart) continue;
                Speaking = true;
                _silentFrames = 0;
                if (stream is null) events.Add(new TurnEvent(Math.Max(0, now - Ms(_kept.Count)), null));
                if (stream is not null)
                {
                    stream(new(TurnStreamKind.Start, Math.Max(0, now - Ms(_kept.Count))));
                    stream(new(TurnStreamKind.Audio, now, [.. _kept]));
                }
                continue;
            }
            if (stream is not null) stream(new(TurnStreamKind.Audio, now, frame.ToArray()));
            // Between the two levels nothing changes, so a voice that trails off is not cut in the middle.
            if (p >= Settings.Threshold) _silentFrames = 0;
            else if (p < Settings.Threshold - 0.15f || _silentFrames > 0) _silentFrames++;
            if (Ms(_silentFrames * (long)Frame) < Settings.SilenceMs && Ms(_kept.Count) < LongestTurnMs) continue;
            if (stream is null) events.Add(new TurnEvent(now, [.. _kept]));
            stream?.Invoke(new(TurnStreamKind.End, now));
            Speaking = false;
            _speechFrames = 0;
            _kept.Clear();
        }
        _waiting.RemoveRange(0, at);
        return events;
    }

    public void Clear()
    {
        _waiting.Clear();
        _kept.Clear();
        Speaking = false;
        _speechFrames = 0;
    }

    /// <summary>Ends the current streaming turn at end-of-input, including its remaining samples.</summary>
    public void FinishStream(Action<TurnStreamEvent> stream)
    {
        if (Speaking)
        {
            if (_waiting.Count > 0) stream(new(TurnStreamKind.Audio, Ms(_judged), [.. _waiting]));
            stream(new(TurnStreamKind.End, Ms(_judged + _waiting.Count)));
        }
        Clear();
    }

    private static int Ms(long samples) => (int)(samples * 1000 / Rate);
}
