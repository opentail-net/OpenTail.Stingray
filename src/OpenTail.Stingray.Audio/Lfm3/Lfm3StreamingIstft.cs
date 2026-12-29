using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Incremental centered inverse STFT for LFM3 codec polar frames.</summary>
internal sealed class Lfm3StreamingIstft
{
    private readonly int _size, _hop, _bins, _trim;
    private readonly float[] _window, _overlap, _weight, _real, _imag, _time;
    private int _skip;
    private bool _hasFrames, _finished;

    internal Lfm3StreamingIstft(int size = 1280, int hop = 320)
    {
        if (size < 2 || size % 2 != 0 || hop <= 0 || hop > size)
            throw new ArgumentException("Invalid inverse STFT dimensions.");
        _size = size;
        _hop = hop;
        _bins = size / 2 + 1;
        _trim = (size - hop) / 2;
        _skip = _trim;
        _window = SpectralKernels.CreateHannWindow(size);
        _overlap = new float[size];
        _weight = new float[size];
        _real = new float[_bins];
        _imag = new float[_bins];
        _time = new float[size];
    }

    /// <summary>Accept log magnitudes followed by phases for a single STFT frame.</summary>
    internal float[] ProcessFrame(ReadOnlySpan<float> polar)
    {
        if (_finished) throw new InvalidOperationException("The inverse STFT has been flushed.");
        if (polar.Length != 2 * _bins) throw new ArgumentException("Invalid polar frame width.", nameof(polar));
        for (int i = 0; i < _bins; i++)
        {
            float magnitude = MathF.Exp(polar[i]);
            (float sin, float cos) = MathF.SinCos(polar[_bins + i]);
            _real[i] = magnitude * cos;
            _imag[i] = magnitude * sin;
        }
        SpectralKernels.InverseRealFft(_real, _imag, _time);
        for (int i = 0; i < _size; i++)
        {
            _overlap[i] += _time[i] * _window[i];
            _weight[i] += _window[i] * _window[i];
        }
        _hasFrames = true;
        float[] result = Extract(_hop);
        int skip = Math.Min(_skip, result.Length);
        _skip -= skip;
        return result.AsSpan(skip).ToArray();
    }

    /// <summary>Emit the remaining centered samples once, dropping the right padding.</summary>
    internal float[] Finish()
    {
        if (_finished) throw new InvalidOperationException("The inverse STFT has been flushed.");
        _finished = true;
        if (!_hasFrames) return [];
        float[] tail = Extract(_size - _hop);
        int end = Math.Max(0, tail.Length - _trim);
        int start = Math.Min(_skip, end);
        _skip -= start;
        return tail.AsSpan(start, end - start).ToArray();
    }

    private float[] Extract(int count)
    {
        var output = new float[count];
        for (int i = 0; i < count; i++)
            output[i] = _weight[i] > 1e-8f ? _overlap[i] / _weight[i] : _overlap[i];
        Array.Copy(_overlap, count, _overlap, 0, _size - count);
        Array.Copy(_weight, count, _weight, 0, _size - count);
        Array.Clear(_overlap, _size - count, count);
        Array.Clear(_weight, _size - count, count);
        return output;
    }
}
