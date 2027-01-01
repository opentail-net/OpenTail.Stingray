using System.Collections.Concurrent;
using System.Numerics;
using System.Numerics.Tensors;
using System.Threading.Tasks;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Shared low-level spectral primitives (window functions, fast Twiddle-cached DFT) used identically
/// across the ASR/TTS mel-spectrogram extractors. Each extractor still owns its own
/// framing, filterbank shape, log-compression and normalization, since those differ
/// per model.
/// </summary>
internal static unsafe class SpectralKernels
{
    private static readonly ConcurrentDictionary<int, (float[] Cos, float[] Sin)> TwiddleCache = new();

    /// <summary>Periodic Hann window: 0.5 * (1 - cos(2*pi*i/N)).</summary>
    public static float[] CreateHannWindow(int size)
    {
        var win = new float[size];
        for (int i = 0; i < size; i++)
        {
            win[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * i / size));
        }
        return win;
    }

    /// <summary>Symmetric Hann window: 0.5 * (1 - cos(2*pi*i/(N-1))).</summary>
    public static float[] CreateSymmetricHannWindow(int size)
    {
        var win = new float[size];
        for (int i = 0; i < size; i++)
        {
            win[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * i / (size - 1)));
        }
        return win;
    }

    /// <summary>
    /// Gets or creates precomputed cos/sin twiddle tables for a given FFT window length N.
    /// </summary>
    public static (float[] Cos, float[] Sin) GetTwiddleTables(int n)
    {
        return TwiddleCache.GetOrAdd(n, static nLen =>
        {
            int half = nLen / 2 + 1;
            var cosTab = new float[half * nLen];
            var sinTab = new float[half * nLen];

            for (int k = 0; k < half; k++)
            {
                float angleStep = -2.0f * MathF.PI * k / nLen;
                int row = k * nLen;
                for (int t = 0; t < nLen; t++)
                {
                    float angle = angleStep * t;
                    cosTab[row + t] = MathF.Cos(angle);
                    sinTab[row + t] = MathF.Sin(angle);
                }
            }

            return (cosTab, sinTab);
        });
    }

    /// <summary>The power |X[k]|^2 of each frequency k from 0 to n / 2, without a factor: by <see cref="PowerSpectrum"/> where the size allows it, else sample by sample.</summary>
    public static void ComputePowerSpectrum(ReadOnlySpan<float> windowed, Span<float> powerSpectrum)
    {
        int n = windowed.Length;
        if (PowerSpectrum.Of(n) is { } quick)
        {
            quick.Of(windowed, powerSpectrum);
            return;
        }
        int half = n / 2 + 1;

        var (cosTable, sinTable) = GetTwiddleTables(n);

        fixed (float* pWin = windowed)
        fixed (float* pOut = powerSpectrum)
        fixed (float* pCos = cosTable)
        fixed (float* pSin = sinTable)
        {
            for (int k = 0; k < half; k++)
            {
                float* cosRow = pCos + (long)k * n;
                float* sinRow = pSin + (long)k * n;

                SimdKernels.DotF32_2In(cosRow, sinRow, pWin, n, out float real, out float imag);

                pOut[k] = real * real + imag * imag;
            }
        }
    }

    /// <summary>
    /// The spectrogram of NVIDIA's listeners: pre-emphasis, frames around every <paramref name="hop"/>-th sample with silence beyond both ends, the power of each frequency (or its root), the sums
    /// over the bands of the model's own filterbank, and log(x + 2^-24). Fills the first <paramref name="frames"/> rows of <paramref name="mel"/> [frames, bands].
    /// </summary>
    /// <param name="window">As long as a frame.</param>
    /// <param name="filterbank">[bands, frame / 2 + 1].</param>
    public static void LogMel(ReadOnlySpan<float> pcm, float[] mel, int frames, float[] window, float[] filterbank, int hop, float preemphasis, bool root = false)
    {
        if (frames <= 0) return;
        int size = window.Length, bins = size / 2 + 1, bands = filterbank.Length / bins;
        var padded = new float[pcm.Length + size];
        pcm.CopyTo(padded.AsSpan(size / 2));
        for (int i = 1; i < pcm.Length; i++) padded[size / 2 + i] = pcm[i] - preemphasis * pcm[i - 1];
        var reach = new (int From, int To)[bands]; // most of a band's weights are 0
        for (int m = 0; m < bands; m++)
        {
            var row = filterbank.AsSpan(m * bins, bins);
            int from = row.IndexOfAnyExcept(0f);
            reach[m] = from < 0 ? (0, 0) : (from, row.LastIndexOfAnyExcept(0f) + 1);
        }
        Parallel.For(0, frames, () => (Frame: new float[size], Power: new float[bins]), (t, _, room) =>
        {
            TensorPrimitives.Multiply(padded.AsSpan(t * hop, size), window, room.Frame);
            ComputePowerSpectrum(room.Frame, room.Power);
            if (root) TensorPrimitives.Sqrt(room.Power, room.Power);
            for (int m = 0; m < bands; m++)
            {
                float energy = 0;
                for (int k = reach[m].From; k < reach[m].To; k++) energy += room.Power[k] * filterbank[m * bins + k];
                mel[t * bands + m] = MathF.Log(energy + 1f / (1 << 24));
            }
            return room;
        }, _ => { });
    }

    /// <summary>Each band of <paramref name="mel"/> [frames, bands] less its mean, over its deviation (of frames - 1) plus 1e-5, in place: NVIDIA's "per_feature".</summary>
    public static void NormalizeBands(float[] mel, int frames, int bands)
    {
        for (int m = 0; m < bands; m++)
        {
            double sum = 0, squares = 0;
            for (int t = 0; t < frames; t++) sum += mel[t * bands + m];
            double mean = sum / frames;
            for (int t = 0; t < frames; t++)
            {
                double d = mel[t * bands + m] - mean;
                squares += d * d;
            }
            float deviation = MathF.Sqrt((float)(squares / Math.Max(1, frames - 1))) + 1e-5f;
            for (int t = 0; t < frames; t++) mel[t * bands + m] = (float)((mel[t * bands + m] - mean) / deviation);
        }
    }

    /// <summary><paramref name="window"/> in the middle of a frame of <paramref name="size"/> samples, zeros around it.</summary>
    public static float[] InTheMiddle(ReadOnlySpan<float> window, int size)
    {
        var frame = new float[size];
        window.CopyTo(frame.AsSpan((size - window.Length) / 2));
        return frame;
    }

    /// <summary>
    /// Inverse real FFT: reconstructs n real time-domain samples from n/2+1 complex frequency
    /// bins (torch.fft.irfft convention, norm="backward" i.e. 1/n scaling on the inverse).
    /// y[t] = (1/n) * [Re(X[0]) + (-1)^t*Re(X[n/2]) + 2*sum_{k=1}^{n/2-1}(Re(X[k])*cos(2*pi*k*t/n) + Im(X[k])*sin(2*pi*k*t/n))]
    /// (uses the conjugate-symmetric structure of a real signal's spectrum -- X[n-k] = conj(X[k])
    /// -- so only the n/2+1 non-redundant bins are needed). Reuses <see cref="GetTwiddleTables"/>'s
    /// forward-DFT cos/sin tables: cosTab[k*n+t] = cos(2*pi*k*t/n) (cosine is even), sinTab[k*n+t]
    /// = -sin(2*pi*k*t/n) (forward DFT uses the negative-angle convention), so the inverse formula
    /// above needs `+Im(X[k])*sinTab[...]` rather than `-Im(X[k])*sin(...)`, matching the sign flip.
    /// </summary>
    public static void InverseRealFft(ReadOnlySpan<float> real, ReadOnlySpan<float> imag, Span<float> output)
    {
        int n = output.Length;
        if (n >= 4 && BitOperations.IsPow2(n))
        {
            InverseOfPowerOfTwo(real, imag, output);
            return;
        }
        int half = n / 2 + 1;
        var (cosTable, sinTable) = GetTwiddleTables(n);

        for (int t = 0; t < n; t++) output[t] = real[0] + ((t & 1) == 0 ? real[half - 1] : -real[half - 1]);
        for (int k = 1; k < half - 1; k++)
        {
            TensorPrimitives.MultiplyAdd(cosTable.AsSpan(k * n, n), 2f * real[k], output, output);
            TensorPrimitives.MultiplyAdd(sinTable.AsSpan(k * n, n), 2f * imag[k], output, output);
        }
        TensorPrimitives.Divide(output, n, output);
    }

    private static readonly ConcurrentDictionary<int, (float[] Cos, float[] Sin)> RootCache = new();

    /// <summary><see cref="InverseRealFft"/> in n log n steps: halves of halves, put together from the smallest up.</summary>
    private static void InverseOfPowerOfTwo(ReadOnlySpan<float> real, ReadOnlySpan<float> imag, Span<float> output)
    {
        int n = output.Length, half = n / 2, shift = 32 - BitOperations.Log2((uint)n);
        var (cos, sin) = RootCache.GetOrAdd(n, static size =>
        {
            float[] c = new float[size / 2], s = new float[size / 2];
            for (int i = 0; i < c.Length; i++) (s[i], c[i]) = ((float)Math.Sin(2 * Math.PI * i / size), (float)Math.Cos(2 * Math.PI * i / size));
            return (c, s);
        });
        float[] im = new float[n];
        for (int k = 0; k < n; k++)
        {
            int at = (int)(Reversed((uint)k) >> shift), mirrored = k <= half ? k : n - k;
            output[at] = real[mirrored];
            im[at] = k == 0 || k == half ? 0 : k < half ? imag[k] : -imag[mirrored];
        }
        for (int size = 2; size <= n; size *= 2)
        {
            int part = size / 2, step = n / size;
            for (int start = 0; start < n; start += size)
                for (int i = 0; i < part; i++)
                {
                    int a = start + i, b = a + part;
                    float c = cos[i * step], s = sin[i * step];
                    float re = output[b] * c - im[b] * s, turned = output[b] * s + im[b] * c;
                    (output[b], im[b]) = (output[a] - re, im[a] - turned);
                    (output[a], im[a]) = (output[a] + re, im[a] + turned);
                }
        }
        for (int t = 0; t < n; t++) output[t] /= n;
    }

    private static readonly ConcurrentDictionary<int, (DenseMatrix Cosines, DenseMatrix Sines)> HalfWaves = new();

    /// <summary>
    /// What <see cref="InverseRealFft"/> adds up, as two matrices [time, frequency] for the first half of the samples: for many columns at once their product takes a fraction of the time, and
    /// most sizes that are no power of two have no quick transform here.
    /// </summary>
    private static (DenseMatrix Cosines, DenseMatrix Sines) CreateHalfWaves(int n)
    {
        int bins = n / 2 + 1;
        float[] cosines = new float[bins * bins], sines = new float[bins * bins], cos = new float[n], sin = new float[n];
        for (int i = 0; i < n; i++) (sin[i], cos[i]) = ((float)(-2 * Math.Sin(2 * Math.PI * i / n) / n), (float)(2 * Math.Cos(2 * Math.PI * i / n) / n));
        for (int t = 0; t < bins; t++)
        {
            int row = t * bins;
            for (int k = 1, at = t; k < bins - 1; k++, at = at + t < n ? at + t : at + t - n) (cosines[row + k], sines[row + k]) = (cos[at], sin[at]);
            (cosines[row], cosines[row + bins - 1]) = (1f / n, (t % 2 == 0 ? 1f : -1f) / n); // the lowest and the highest frequency count once
        }
        return (DenseMatrix.Create(cosines, bins, bins, DensePrecision.Float32), DenseMatrix.Create(sines, bins, bins, DensePrecision.Float32));
    }

    private static uint Reversed(uint bits)
    {
        bits = (bits >> 1) & 0x55555555 | (bits & 0x55555555) << 1;
        bits = (bits >> 2) & 0x33333333 | (bits & 0x33333333) << 2;
        bits = (bits >> 4) & 0x0F0F0F0F | (bits & 0x0F0F0F0F) << 4;
        return System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(bits);
    }

    /// <summary>
    /// torch.istft with a periodic Hann window: each column's samples times the window, added up <paramref name="hop"/> apart, over the sum of the squared windows there.
    /// </summary>
    /// <param name="real">[columns, nFft / 2 + 1], as is <paramref name="imag"/>.</param>
    /// <param name="skip">Samples left out at the start: nFft / 2 for a transform whose columns are centred on their samples.</param>
    /// <param name="output">As many samples as are wanted; those that no column reaches are 0.</param>
    public static void InverseStft(float[] real, float[] imag, int columns, int nFft, int hop, int skip, Span<float> output)
    {
        bool product = !BitOperations.IsPow2(nFft) && nFft % 2 == 0;
        int together = product ? 512 : 64, bins = nFft / 2 + 1, all = (columns - 1) * hop + nFft;
        float[] window = CreateHannWindow(nFft), squares = new float[nFft], sum = new float[all], weight = new float[all], samples = new float[Math.Min(together, columns) * nFft];
        float[] even = product ? new float[Math.Min(together, columns) * bins] : [], odd = product ? new float[even.Length] : [];
        TensorPrimitives.Multiply(window, window, squares);
        for (int first = 0; first < columns; first += together)
        {
            int count = Math.Min(together, columns - first);
            if (product)
            {
                var (cosines, sines) = HalfWaves.GetOrAdd(nFft, CreateHalfWaves);
                cosines.ApplyRows(real.AsSpan(first * bins, count * bins), even, count);
                sines.ApplyRows(imag.AsSpan(first * bins, count * bins), odd, count);
            }
            Parallel.For(0, count, i =>
            {
                var column = samples.AsSpan(i * nFft, nFft);
                if (product)
                {
                    // The cosines are the same read backwards and the sines change sign, so the second half comes from the first.
                    ReadOnlySpan<float> e = even.AsSpan(i * bins, bins), o = odd.AsSpan(i * bins, bins);
                    TensorPrimitives.Add(e, o, column[..bins]);
                    TensorPrimitives.Subtract(e[1..^1], o[1..^1], column[bins..]);
                    column[bins..].Reverse();
                }
                else InverseRealFft(real.AsSpan((first + i) * bins, bins), imag.AsSpan((first + i) * bins, bins), column);
                TensorPrimitives.Multiply(column, window, column);
            });
            for (int i = 0; i < count; i++)
            {
                Span<float> at = sum.AsSpan((first + i) * hop, nFft), weights = weight.AsSpan((first + i) * hop, nFft);
                TensorPrimitives.Add(at, samples.AsSpan(i * nFft, nFft), at);
                TensorPrimitives.Add(weights, squares, weights);
            }
        }
        for (int i = 0; i < output.Length; i++)
            output[i] = skip + i < all && weight[skip + i] > 1e-11f ? sum[skip + i] / weight[skip + i] : 0f;
    }
}
