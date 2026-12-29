namespace OpenTail.Stingray.Server.Voice;

/// <summary>Trims leading and trailing quiet from a stream while preserving pauses inside speech.</summary>
internal sealed class QuietEnds(bool trimStart, bool trimEnd)
{
    private const int Keep = SpeechTurnDetector.Rate / 20;
    private const float Quiet = 0.0005f;
    private readonly Queue<float> _leading = new();
    private readonly List<float> _tail = [];
    private bool _started = !trimStart;

    public float[] Push(float[] samples)
    {
        var output = new List<float>();
        foreach (float sample in samples)
        {
            bool sound = Math.Abs(sample) > Quiet;
            if (!_started)
            {
                if (!sound)
                {
                    _leading.Enqueue(sample);
                    if (_leading.Count > Keep) _leading.Dequeue();
                    continue;
                }
                _started = true;
                output.AddRange(_leading);
                _leading.Clear();
            }
            if (trimEnd && !sound) { _tail.Add(sample); continue; }
            if (_tail.Count > 0) { output.AddRange(_tail); _tail.Clear(); }
            output.Add(sample);
        }
        return output.ToArray();
    }

    public float[] Finish() => !_started ? _leading.ToArray() : _tail.Take(Keep).ToArray();
}
