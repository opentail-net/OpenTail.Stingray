using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.StableAudio;

/// <summary>The numbers in which the SAME autoencoders of Stable Audio 3 differ.</summary>
/// <param name="Dim">Values a step has inside the transformer.</param>
/// <param name="Depth">Transformer layers on each side.</param>
/// <param name="Windowed">
/// The configuration's <c>sliding_window</c>. Without it a step sees the 34 steps of its own block, and the second half of the layers has the blocks moved by 17. With it
/// every step sees 17 steps to each side, and the positions count over the whole sound.
/// </param>
/// <param name="SineLayers">The reference's <c>sinusoidal_blocks</c>, decoder only: layer i has a sine for a gate where Depth - i is below this.</param>
/// <param name="OutputKernel">Width of the decoder's last convolution.</param>
internal sealed record SameShape(int Dim, int Depth, bool Windowed, int SineLayers, int OutputKernel);

/// <summary>
/// The SAME autoencoder (<c>SAMEEncoder</c>, <c>SAMEDecoder</c> and <c>TransformerResamplingBlock</c> of the reference): stereo sound in patches of 256 samples, 16 patches
/// to a step of the latent. Each group of 16 patches travels through a small transformer together with one step of the latent: the encoder keeps that step, the decoder the
/// patches. The two sizes are <see cref="AcousticVae"/> and <see cref="SameLargeVae"/>.
/// <para>The reference adds a very small noise (1e-3 and 1e-2) at two places. It is left out here, so the same latent always gives the same sound.</para>
/// <para>All steps go through a layer at once; which steps see each other is the attention's business (<see cref="PackedAttention"/>'s range). Block by block, as until
/// 2027-01-01, ten seconds of music took the small decoder 14 s.</para>
/// </summary>
public abstract class SameAutoencoder : IDisposable
{
    private const int PatchSize = 256, AudioChannels = 2, PatchedChannels = AudioChannels * PatchSize, LatentDim = 256;
    private const int Stride = 16, GroupSize = Stride + 1, BlockSize = 2 * GroupSize, Shift = GroupSize;
    private const int HeadDim = 64, RopeHalf = 16;
    private const float RopeTheta = 10000f;
    private const string Encoder = "pretransform.model.encoder.layers.", Decoder = "pretransform.model.decoder.layers.", Bottleneck = "pretransform.model.bottleneck.";

    private readonly IWeightLoader _file;
    private readonly CachedWeightReader _reader;
    private readonly bool _ownsFile;
    private readonly SameShape _shape;

    private protected SameAutoencoder(IWeightLoader file, bool ownsFile, SameShape shape) =>
        (_file, _reader, _ownsFile, _shape) = (file, new CachedWeightReader(file, ""), ownsFile, shape);

    /// <summary>Latent steps [latentSeqLen, 256], one step after the other, to interleaved stereo sound in [-1, 1].</summary>
    public float[] Decode(float[] latents, int latentSeqLen)
    {
        int dim = _shape.Dim, n = _shape.Windowed ? latentSeqLen : PadToMultiple(latentSeqLen, BlockSize / GroupSize);
        var x = new float[latentSeqLen * LatentDim];
        TensorPrimitives.Multiply(latents.AsSpan(0, x.Length), _reader.Get(Bottleneck + "running_std")[0], x);
        var steps = new float[n * dim];
        DiffusionOps.Linear(x, _reader.Get(Decoder + "1.weight"), _reader.Get(Decoder + "1.bias"), steps, latentSeqLen, LatentDim, dim);

        var patches = Resample(steps, n, Decoder + "3", encoder: false);
        var sound = Unpatchify(Mapping(patches, n * Stride, dim, PatchedChannels, Decoder + "3.mapping", _shape.OutputKernel), n * Stride);
        TensorPrimitives.Clamp(sound, -1f, 1f, sound);
        return sound;
    }

    /// <summary>Interleaved stereo sound to latent steps [seqLen, 256], one step after the other.</summary>
    public float[] Encode(ReadOnlySpan<float> pcmInterleaved, int numSamplesPerChannel)
    {
        int length = PadToMultiple(PadToMultiple(numSamplesPerChannel, PatchSize) / PatchSize, _shape.Windowed ? Stride : 2 * Stride), n = length / Stride;
        var patches = Mapping(Patchify(pcmInterleaved, numSamplesPerChannel, length), length, PatchedChannels, _shape.Dim, Encoder + "0.mapping", kernel: 1);
        var steps = Resample(patches, n, Encoder + "0", encoder: true);
        var latents = DiffusionOps.Linear(steps, _reader.Get(Encoder + "2.weight"), _reader.Get(Encoder + "2.bias"), n, _shape.Dim, LatentDim);

        var (scale, bias, std) = (_reader.Get(Bottleneck + "scaling_factor"), _reader.Get(Bottleneck + "bias"), _reader.Get(Bottleneck + "running_std")[0]);
        for (int t = 0; t < n; t++)
        {
            var row = latents.AsSpan(t * LatentDim, LatentDim);
            TensorPrimitives.MultiplyAdd(row, scale, bias, row);
            TensorPrimitives.Divide(row, std, row);
        }
        return latents;
    }

    private static float[] Patchify(ReadOnlySpan<float> pcm, int samples, int patches)
    {
        var x = new float[patches * PatchedChannels];
        for (int t = 0; t < samples; t++)
            for (int c = 0; c < AudioChannels; c++)
                x[t / PatchSize * PatchedChannels + c * PatchSize + t % PatchSize] = pcm[t * AudioChannels + c];
        return x;
    }

    private static float[] Unpatchify(float[] x, int patches)
    {
        var pcm = new float[patches * PatchSize * AudioChannels];
        for (int l = 0; l < patches; l++)
            for (int c = 0; c < AudioChannels; c++)
                for (int h = 0; h < PatchSize; h++)
                    pcm[(l * PatchSize + h) * AudioChannels + c] = x[l * PatchedChannels + c * PatchSize + h];
        return pcm;
    }

    /// <summary>A convolution over steps [seq, inC] whose weight is kept as a direction and a length for each output (<c>weight_norm</c>).</summary>
    private float[] Mapping(float[] x, int seq, int inC, int outC, string name, int kernel)
    {
        float[] lengths = _reader.Get(name + ".weight_g"), directions = _reader.Get(name + ".weight_v"), bias = _reader.Get(name + ".bias");
        // The file has [outC, inC, kernel]; turned to [outC, kernel, inC], a row of inputs is `kernel` whole steps one after the other.
        int width = kernel * inC;
        var weight = new float[outC * width];
        DiffusionParallel.For(0, outC, o =>
        {
            var from = directions.AsSpan(o * width, width);
            double squares = 0;
            foreach (float v in from) squares += (double)v * v;
            float norm = (float)Math.Sqrt(squares), length = lengths[o];
            for (int i = 0; i < inC; i++)
                for (int k = 0; k < kernel; k++) weight[o * width + k * inC + i] = length * from[i * kernel + k] / norm;
        });
        if (kernel == 1) return DiffusionOps.Linear(x, weight, bias, seq, inC, outC);

        var rows = new float[seq * width];
        for (int t = 0; t < seq; t++)
            for (int k = 0; k < kernel; k++)
                if (t + k - kernel / 2 is var from && from >= 0 && from < seq) x.AsSpan(from * inC, inC).CopyTo(rows.AsSpan(t * width + k * inC));
        return DiffusionOps.Linear(rows, weight, bias, seq, width, outC);
    }

    /// <summary>
    /// <c>TransformerResamplingBlock</c>. A group is 16 patches and a step of the latent: the encoder puts a learned step behind the patches, the decoder 16 learned patches
    /// behind the step. What was learned takes up what it hears from the others, and is the result.
    /// </summary>
    private float[] Resample(float[] input, int n, string name, bool encoder)
    {
        int dim = _shape.Dim, given = encoder ? Stride : 1, kept = GroupSize - given, seq = n * GroupSize;
        // Without a sliding window the second half of the layers sees everything moved by half a block, with the sound's ends repeated.
        int margin = _shape.Windowed ? 0 : Shift;
        var learned = _reader.Get(name + ".new_tokens");
        var all = new float[(seq + 2 * margin) * dim];
        for (int g = 0; g < n; g++)
        {
            var group = all.AsSpan((margin + g * GroupSize) * dim, GroupSize * dim);
            input.AsSpan(g * given * dim, given * dim).CopyTo(group);
            for (int i = given; i < GroupSize; i++) learned.AsSpan(0, dim).CopyTo(group[(i * dim)..]);
        }

        var layers = new Layers(_reader, _shape, seq + 2 * margin);
        for (int i = 0; i < _shape.Depth; i++)
        {
            bool sine = !encoder && _shape.Depth - i < _shape.SineLayers, moved = margin > 0 && i >= _shape.Depth / 2;
            if (moved && i == _shape.Depth / 2)
            {
                all.AsSpan(margin * dim, margin * dim).CopyTo(all);
                all.AsSpan(seq * dim, margin * dim).CopyTo(all.AsSpan((margin + seq) * dim));
            }
            if (moved || margin == 0) layers.Run(all, $"{name}.transformers.{i}", sine);
            else layers.Run(all.AsSpan(margin * dim, seq * dim), $"{name}.transformers.{i}", sine);
        }

        var output = new float[n * kept * dim];
        for (int g = 0; g < n; g++) all.AsSpan((margin + g * GroupSize + given) * dim, kept * dim).CopyTo(output.AsSpan(g * kept * dim));
        return output;
    }

    /// <summary>The transformer layers with the memory they share.</summary>
    private sealed class Layers(CachedWeightReader reader, SameShape shape, int mostSteps)
    {
        private readonly int _dim = shape.Dim, _inner = 3 * shape.Dim;
        private readonly (float[] Cos, float[] Sin) _rope = Rope(shape.Windowed ? mostSteps : BlockSize);
        private readonly float[] _normed = new float[mostSteps * shape.Dim], _main = new float[mostSteps * shape.Dim], _diff = new float[mostSteps * shape.Dim];
        private readonly float[] _wide = new float[mostSteps * 6 * shape.Dim], _gated = new float[mostSteps * 3 * shape.Dim];

        /// <summary>x += attention(norm(x)); x += gated(norm(x)).</summary>
        public void Run(Span<float> x, string name, bool sine)
        {
            int seq = x.Length / _dim;
            Span<float> normed = _normed.AsSpan(0, x.Length), main = _main.AsSpan(0, x.Length);
            Norm(x, normed, seq, name + ".pre_norm");
            Attention(normed, main, seq, name + ".self_attn");
            TensorPrimitives.Add(x, main, x);
            Norm(x, normed, seq, name + ".ff_norm");
            Gated(normed, main, seq, name + ".ff.ff", sine);
            TensorPrimitives.Add(x, main, x);
        }

        /// <summary><c>DynamicTanh</c>: gamma * tanh(alpha * x) + beta.</summary>
        private unsafe void Norm(ReadOnlySpan<float> x, Span<float> y, int seq, string name)
        {
            var (alpha, gamma, beta, dim) = (reader.Get(name + ".alpha")[0], reader.Get(name + ".gamma"), reader.Get(name + ".beta"), _dim);
            fixed (float* from = x, to = y)
            {
                var (f, t) = ((nint)from, (nint)to);
                DiffusionParallel.For(0, seq, s => DynamicTanh(new((float*)f + (long)s * dim, dim), new((float*)t + (long)s * dim, dim), alpha, gamma, beta));
            }
        }

        private static void DynamicTanh(ReadOnlySpan<float> x, Span<float> y, float alpha, ReadOnlySpan<float> gamma, ReadOnlySpan<float> beta)
        {
            // tanh(v) = 2 sigmoid(2v) - 1: .NET works out the sigmoid eight at a time, its tanh one at a time.
            TensorPrimitives.Multiply(x, 2f * alpha, y);
            TensorPrimitives.Sigmoid(y, y);
            TensorPrimitives.Multiply(y, 2f, y);
            TensorPrimitives.Subtract(y, 1f, y);
            for (int i = 0; i < y.Length; i += gamma.Length)
            {
                var part = y.Slice(i, gamma.Length);
                TensorPrimitives.MultiplyAdd(part, gamma, beta, part);
            }
        }

        /// <summary>
        /// Differential attention: one matrix gives q, k, v and a second q and k; the result is attention(q, k, v) - attention(q2, k2, v). Both pairs have the same norms and the same
        /// turning by position, of the first 32 of a head's 64 values.
        /// </summary>
        private void Attention(ReadOnlySpan<float> x, Span<float> y, int seq, string name)
        {
            int dim = _dim, row = 5 * dim;
            var parts = _wide.AsSpan(0, seq * row);
            DiffusionOps.Linear(x, reader.Get(name + ".to_qkv.weight"), default, parts, seq, dim, row);
            var (qAlpha, qGamma, qBeta) = (reader.Get(name + ".q_norm.alpha")[0], reader.Get(name + ".q_norm.gamma"), reader.Get(name + ".q_norm.beta"));
            var (kAlpha, kGamma, kBeta) = (reader.Get(name + ".k_norm.alpha")[0], reader.Get(name + ".k_norm.gamma"), reader.Get(name + ".k_norm.beta"));
            DiffusionParallel.For(0, seq, s =>
            {
                var all = _wide.AsSpan(s * row, row);
                var at = (shape.Windowed ? s : s % BlockSize) * RopeHalf;
                foreach (int part in (ReadOnlySpan<int>)[0, 1, 3, 4])
                {
                    var values = all.Slice(part * dim, dim);
                    if (part is 0 or 3) DynamicTanh(values, values, qAlpha, qGamma, qBeta);
                    else DynamicTanh(values, values, kAlpha, kGamma, kBeta);
                    Turn(values, _rope.Cos.AsSpan(at, RopeHalf), _rope.Sin.AsSpan(at, RopeHalf));
                }
            });

            Func<int, (int, int)> sees = shape.Windowed
                ? i => (Math.Max(0, i - GroupSize), Math.Min(seq, i + GroupSize + 1))
                : i => (i / BlockSize * BlockSize, i / BlockSize * BlockSize + BlockSize);
            var diff = _diff.AsSpan(0, y.Length);
            PackedAttention.Run(parts, parts[dim..], parts[(2 * dim)..], y, seq, seq, dim / HeadDim, HeadDim, parallel: DiffusionParallel.Options(), range: sees, stride: row);
            PackedAttention.Run(parts[(3 * dim)..], parts[(4 * dim)..], parts[(2 * dim)..], diff, seq, seq, dim / HeadDim, HeadDim, parallel: DiffusionParallel.Options(), range: sees, stride: row);
            TensorPrimitives.Subtract(y, diff, diff);
            DiffusionOps.Linear(diff, reader.Get(name + ".to_out.weight"), default, y, seq, dim, dim);
        }

        private static void Turn(Span<float> heads, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin)
        {
            for (int h = 0; h < heads.Length; h += HeadDim)
            {
                Span<float> a = heads.Slice(h, RopeHalf), b = heads.Slice(h + RopeHalf, RopeHalf);
                for (int i = 0; i < RopeHalf; i++) (a[i], b[i]) = (a[i] * cos[i] - b[i] * sin[i], a[i] * sin[i] + b[i] * cos[i]);
            }
        }

        /// <summary>The gated network: value * silu(gate), or value * sin(pi * gate) in the layers that have a sine.</summary>
        private void Gated(ReadOnlySpan<float> x, Span<float> y, int seq, string name, bool sine)
        {
            int inner = _inner;
            DiffusionOps.Linear(x, reader.Get(name + ".0.proj.weight"), reader.Get(name + ".0.proj.bias"), _wide.AsSpan(0, seq * 2 * inner), seq, _dim, 2 * inner);
            DiffusionParallel.For(0, seq, s =>
            {
                Span<float> value = _wide.AsSpan(s * 2 * inner, inner), gate = _wide.AsSpan((s * 2 + 1) * inner, inner), to = _gated.AsSpan(s * inner, inner);
                if (sine) TensorPrimitives.SinPi(gate, to);
                else
                {
                    TensorPrimitives.Sigmoid(gate, to);
                    TensorPrimitives.Multiply(to, gate, to);
                }
                TensorPrimitives.Multiply(to, value, to);
            });
            DiffusionOps.Linear(_gated.AsSpan(0, seq * inner), reader.Get(name + ".2.weight"), reader.Get(name + ".2.bias"), y, seq, inner, _dim);
        }

        private static (float[] Cos, float[] Sin) Rope(int positions)
        {
            var (cos, sin) = (new float[positions * RopeHalf], new float[positions * RopeHalf]);
            for (int i = 0; i < cos.Length; i++)
                (sin[i], cos[i]) = MathF.SinCos(i / RopeHalf * MathF.Pow(RopeTheta, -(i % RopeHalf) / (float)RopeHalf));
            return (cos, sin);
        }
    }

    private static int PadToMultiple(int value, int modulo) => (value + modulo - 1) / modulo * modulo;

    public void Dispose()
    {
        if (_ownsFile) _file.Dispose();
        GC.SuppressFinalize(this);
    }
}
