
namespace OpenTail.Stingray.Audio.Kokoro;

/// <summary>
/// istftnet.py Decoder.forward + Generator.forward, ported directly from
/// examples/kokoro-py/istftnet.py. Uses real weights from <see cref="DecoderWeights"/>
/// and <see cref="GeneratorWeights"/> (both already loaded by <see cref="KokoroWeights"/>).
///
/// Decoder.forward(asr, F0_curve, N, s_dec):
///   F0 = F0_conv(F0_curve)   [1,2T] stride-2 -> [1,T]
///   N  = N_conv(N_curve)     same
///   x  = cat([asr,F0,N])     [514,T] -> encode AdainResBlk1d(514->1024)
///   asr_res = asr_res(asr)   [512->64, T]
///   decode[0..3]: while res==True, x = cat([x, asr_res, F0, N]) -> block(x, s)
///     res flips False after the upsampling block (block 3).
///   -> generator(x, s_dec, F0_curve)  [original 2x-rate F0_curve]
///
/// Generator.forward(x, s, f0):
///   f0 nearest-upsample by prod(upsample_rates)*hop_size (=300) ->
///   SineGen cumulative-phase 9-harmonic source -> Linear(9->1)+tanh ->
///   STFT(nFft=20, hop=5) -> har [22, stftFrames]
///   for each of 2 upsample stages:
///     LeakyReLU(x,0.1) -> noise_convs[i](har) -> noise_res[i](AdaINResBlock1) ->
///     ups[i](ConvTranspose1d) -> (last stage: ReflectionPad left 1) ->
///     x += noise -> average 3 resblocks (AdaIN+Snake1D)
///   LeakyReLU(x, 0.01) -> conv_post(128->22, k=7) ->
///   spec=exp(x[:11]), phase=sin(x[11:]) -> iSTFT overlap-add
/// </summary>
public static class KokoroDecoder
{
    // -----------------------------------------------------------------------
    // Decoder.forward
    // -----------------------------------------------------------------------

    /// <summary>
    /// asr is channel-first [512, T]. f0Curve and nCurve are channel-first [1, 2T].
    /// sDec is ref_s[:128]. Returns raw waveform samples.
    /// </summary>
    public static float[] Forward(
        DecoderWeights dw,
        KokoroWeights kw,
        float[] asr,      // [512, T]
        float[] f0Curve,  // [1, 2T]  (output of F0Ntrain, 2x frame rate)
        float[] nCurve,   // [1, 2T]
        float[] sDec,     // [128]
        int t)            // T
    {
        int styleDim = kw.StyleDim; // 128

        // F0_conv / N_conv: Conv1d(1,1, k=3, stride=2, padding=1)  [1,2T] -> [1,T]
        int t2 = t * 2;
        float[] f0Down = Conv1dStride2(f0Curve, dw.F0ConvWeight, dw.F0ConvBias, inT: t2);
        float[] nDown  = Conv1dStride2(nCurve,  dw.NConvWeight,  dw.NConvBias,  inT: t2);

        // cat([asr, f0Down, nDown]) -> [514, T]
        float[] catIn = Cat3ChannelFirst(asr, 512, f0Down, 1, nDown, 1, t);

        // encode: AdainResBlk1d(514 -> 1024)
        float[] x = KokoroAdainResBlk1d.Forward(dw.Encode, catIn, dimIn: 514, dimOut: 1024, t: t, style: sDec, styleDim: styleDim);

        // asr_res: Conv1d(512->64, k=1)
        float[] asrRes = HifiGanKernels.Conv1dSamePad(asr, 512, t, dw.AsrResWeight, dw.AsrResBias, 64, kernel: 1);

        // 4 decode blocks. In the reference, res starts True and flips False after the upsample
        // block (block 3, the only one with PoolWeight). While res=True, concat [x, asrRes, F0, N].
        bool res = true;
        int curT = t;
        for (int i = 0; i < DecoderWeights.DecodeStackSize; i++)
        {
            var blk = dw.Decode[i];
            bool hasUpsample = blk.PoolWeight is not null;

            int dimIn;
            if (res)
            {
                // cat([x(1024), asrRes(64), f0Down(1), nDown(1)]) = 1090
                x = Cat4ChannelFirst(x, 1024, asrRes, 64, f0Down, 1, nDown, 1, curT);
                dimIn = 1090;
            }
            else
            {
                dimIn = 1024;
            }

            int dimOut = (i < DecoderWeights.DecodeStackSize - 1) ? 1024 : 512;
            x = KokoroAdainResBlk1d.Forward(blk, x, dimIn: dimIn, dimOut: dimOut, t: curT, style: sDec, styleDim: styleDim);

            if (hasUpsample)
            {
                curT *= 2;
                res = false;
            }
        }

        // Generator
        return GeneratorForward(dw.Generator, kw, x, sDec, f0Curve, curT, styleDim);
    }

    // -----------------------------------------------------------------------
    // Generator.forward
    // -----------------------------------------------------------------------

    private static float[] GeneratorForward(
        GeneratorWeights gw,
        KokoroWeights kw,
        float[] x,       // [512, curT]
        float[] s,       // [128]
        float[] f0Curve, // [1, 2T] original 2x-rate F0
        int curT,
        int styleDim)
    {
        int[] upsampleRates   = kw.UpsampleRates;        // [10, 6]
        int[] upsampleKernels = kw.UpsampleKernelSizes;  // [20, 12]
        int[] resblockKernels = kw.ResblockKernelSizes;  // [3, 7, 11]
        int[] resblockDils    = kw.ResblockDilations;    // [1,3,5, 1,3,5, 1,3,5]
        int genNFft  = kw.IstftNFft;  // 20
        int genHop   = kw.IstftHopSize; // 5
        int numUp    = upsampleRates.Length;   // 2
        int numKernels = resblockKernels.Length; // 3

        // One F0 value covers prod(upsampleRates)*genHop = 300 samples
        int hop = genHop;
        foreach (int r in upsampleRates) hop *= r;
        int f0UpLen = f0Curve.Length * hop;

        // SineGen: 9-harmonic cumulative-phase sine source
        float[] harSource = SineGen(f0Curve, hop, kw.SampleRate, harmonicNum: 8,
                                    sineAmp: 0.1f, noiseStd: 0.003f, voicedThreshold: 10f);

        // SourceModuleHnNSF: Linear(9->1) + Tanh
        float[] harMerged = LinearTanh9to1(harSource, f0UpLen, gw.MSourceWeight, gw.MSourceBias);

        // torch.stft(n_fft=genNFft, hop=genHop) with its defaults: centred frames, reflected edges
        int stftFrames = f0UpLen / genHop + 1;
        float[] har = ComputeHarSTFT(harMerged, f0UpLen, genNFft, genHop, stftFrames);
        // har [genNFft+2=22, stftFrames] channel-first: [:11]=mag, [11:]=phase

        int initialChannel = 512; // upsample_initial_channel

        for (int i = 0; i < numUp; i++)
        {
            int chIn  = initialChannel >> i;       // 512, 256
            int chOut = initialChannel >> (i + 1); // 256, 128

            // LeakyReLU(x, 0.1)
            HifiGanKernels.LeakyReluInPlace(x, LeakySlope01);

            // noise_convs[i](har)
            float[] xSource;
            int xSourceT;
            if (i + 1 < numUp)
            {
                int strideFf0 = 1;
                for (int k = i + 1; k < numUp; k++) strideFf0 *= upsampleRates[k]; // 6
                int noiseKernel = strideFf0 * 2; // 12
                int noisePad    = (strideFf0 + 1) / 2; // 3
                xSource  = Conv1dStrided(har, genNFft + 2, stftFrames, gw.NoiseConvWeight[i], gw.NoiseConvBias[i], chOut, noiseKernel, strideFf0, noisePad);
                xSourceT = xSource.Length / chOut;
            }
            else
            {
                xSource  = HifiGanKernels.Conv1dSamePad(har, genNFft + 2, stftFrames, gw.NoiseConvWeight[i], gw.NoiseConvBias[i], chOut, kernel: 1);
                xSourceT = stftFrames;
            }

            // noise_res[i]: AdaINResBlock1 (Snake1D activated). Reference (istftnet.py Generator.__init__):
            // kernel_size=7 for every stage except the last, which uses kernel_size=11.
            int noiseResKernel = (i + 1 < numUp) ? 7 : 11;
            xSource  = AdaINResBlock1Forward(gw.NoiseRes[i], xSource, chOut, xSourceT, s, styleDim, noiseResKernel);
            xSourceT = xSource.Length / chOut;

            // ups[i]: ConvTranspose1d(chIn, chOut, k=upsampleKernels[i], stride=upsampleRates[i], pad=(k-u)/2)
            int upK   = upsampleKernels[i];
            int upS   = upsampleRates[i];
            x    = HifiGanKernels.ConvTranspose1d(x, chIn, curT, gw.UpWeight[i], gw.UpBias[i], chOut, upK, upS);
            curT = x.Length / chOut;

            // Last stage only: ReflectionPad1d((1, 0))
            if (i == numUp - 1)
            {
                x    = ReflectionPadLeft1(x, chOut, curT);
                curT += 1;
            }

            // x += xSource
            TensorPrimitives.Add(x, xSource, x); // the same length by construction

            // Average of numKernels resblocks
            float[]? xs = null;
            for (int j = 0; j < numKernels; j++)
            {
                int rbIdx = i * numKernels + j;
                // resblockKernelSizes (reference: [3, 7, 11]) selects j's kernel size; dilations
                // are [1,3,5] for every (stage, kernel) pair per the reference's HiFi-GAN defaults.
                var rbOut = AdaINResBlock1Forward(gw.ResBlocks[rbIdx], x, chOut, curT, s, styleDim, resblockKernels[j]);
                if (xs == null) xs = rbOut;
                else TensorPrimitives.Add(xs, rbOut, xs);
            }
            TensorPrimitives.Multiply(xs, 1f / numKernels, xs);
            x = xs!;
        }

        // Final LeakyReLU (F.leaky_relu default slope = 0.01)
        HifiGanKernels.LeakyReluInPlace(x, 0.01f);

        // conv_post: Conv1d(128, genNFft+2=22, k=7, padding=3)
        x = HifiGanKernels.Conv1dSamePad(x, 128, curT, gw.ConvPostWeight, gw.ConvPostBias, genNFft + 2, kernel: 7);
        int outT = x.Length / (genNFft + 2);

        // spec = exp(x[:11]), phase = sin(x[11:22])
        int specCh  = genNFft / 2 + 1; // 11
        int phaseCh = genNFft / 2 + 1; // 11
        var spec  = new float[specCh  * outT];
        var phase = new float[phaseCh * outT];
        System.Numerics.Tensors.TensorPrimitives.Exp(x.AsSpan(0, specCh * outT), spec);
        System.Numerics.Tensors.TensorPrimitives.Sin(x.AsSpan(specCh * outT, phaseCh * outT), phase);

        return InverseSTFT(spec, phase, specCh, outT, genNFft, genHop);
    }

    // -----------------------------------------------------------------------
    // AdaINResBlock1 (istftnet.py, Snake1D activated -- used inside Generator only)
    // for (c1,c2,n1,n2,a1,a2): xt=n1(x,s); xt=Snake(xt,a1); xt=c1(xt)
    //                            xt=n2(xt,s); xt=Snake(xt,a2); xt=c2(xt); x=xt+x
    // -----------------------------------------------------------------------

    // kernel is the resblock's kernel_size (istftnet.py AdainResBlock1: 3, 7, or 11 depending on
    // which resblock/noise_res this is -- see Generator.__init__). Dilations are always [1,3,5]
    // for convs1 (per the reference's HiFi-GAN defaults) and always 1 for convs2.
    private static float[] AdaINResBlock1Forward(ResBlockWeights w, float[] x, int ch, int t, float[] s, int styleDim, int kernel)
    {
        var cur = (float[])x.Clone();
        int[] dilatDilations = [1, 3, 5];
        for (int i = 0; i < 3; i++)
        {
            int dil = dilatDilations[i];

            float[] xt = KokoroAdainResBlk1d.AdaIn1d(cur, s, w.Adain1Weight[i], w.Adain1Bias[i], ch, styleDim, t);
            Snake1DInPlace(xt, w.Alpha1[i], ch, t);
            xt = HifiGanKernels.Conv1dDilated(xt, ch, t, w.Convs1Weight[i], w.Convs1Bias[i], ch, kernel, dilation: dil);

            xt = KokoroAdainResBlk1d.AdaIn1d(xt, s, w.Adain2Weight[i], w.Adain2Bias[i], ch, styleDim, t);
            Snake1DInPlace(xt, w.Alpha2[i], ch, t);
            xt = HifiGanKernels.Conv1dDilated(xt, ch, t, w.Convs2Weight[i], w.Convs2Bias[i], ch, kernel, dilation: 1);

            System.Numerics.Tensors.TensorPrimitives.Add(cur, xt, cur);
        }
        return cur;
    }

    private static void Snake1DInPlace(float[] x, float[] alpha, int ch, int t)
    {
        // alpha shape stored as [channels] (was [1,channels,1] in PyTorch)
        Parallel.For(0, ch, c =>
        {
            float a = alpha[c];
            float invA = MathF.Abs(a) > 1e-8f ? 1f / a : 1f;
            Span<float> sin = stackalloc float[256];
            var row = x.AsSpan(c * t, t);
            for (; row.Length > 0; row = row[Math.Min(256, row.Length)..])
            {
                var part = row[..Math.Min(256, row.Length)];
                var sv = sin[..part.Length];
                TensorPrimitives.Multiply(part, a, sv);
                TensorPrimitives.Sin(sv, sv);
                TensorPrimitives.Multiply(sv, sv, sv);
                TensorPrimitives.MultiplyAdd(sv, invA, part, part);
            }
        });
    }

    // -----------------------------------------------------------------------
    // SineGen (_f02sine, non-pulse mode, fixed-seed for determinism)
    // -----------------------------------------------------------------------

    /// <summary>
    /// The harmonics of the pitch, plus noise. As in the reference, the phase advances once per F0 value and is interpolated between the middles of
    /// those steps, and all harmonics start together: the reference draws a random start for each, but adds it only to the first sample, which its
    /// own downsampling then skips. Seeded, so the same text gives the same sound.
    /// </summary>
    internal static float[] SineGen(float[] f0, int hop, int sr, int harmonicNum, float sineAmp, float noiseStd, float voicedThreshold)
    {
        int dim = harmonicNum + 1, len = f0.Length * hop;
        var harSource = new float[len * dim]; // [len, 9]
        var turns = new double[f0.Length * dim]; // phase after each F0 value, in turns
        for (int h = 0; h < dim; h++)
        {
            double sum = 0;
            for (int j = 0; j < f0.Length; j++)
            {
                double step = (double)f0[j] * (h + 1) / sr;
                turns[j * dim + h] = sum += (step - Math.Floor(step)) * hop;
            }
        }
        var rng = new Random(0);
        for (int n = 0; n < len; n++)
        {
            double at = Math.Clamp((n + 0.5) / hop - 0.5, 0, f0.Length - 1);
            int j0 = (int)at, j1 = Math.Min(j0 + 1, f0.Length - 1);
            bool voiced = f0[n / hop] > voicedThreshold;
            float noiseAmp = voiced ? noiseStd : sineAmp / 3f;
            for (int h = 0; h < dim; h++)
            {
                float u1 = MathF.Max(1e-7f, (float)rng.NextDouble());
                float u2 = (float)rng.NextDouble();
                float value = MathF.Sqrt(-2f * MathF.Log(u1)) * MathF.Cos(2f * MathF.PI * u2) * noiseAmp;
                if (voiced)
                {
                    double from = turns[j0 * dim + h], phase = from + (turns[j1 * dim + h] - from) * (at - j0);
                    value += MathF.Sin((float)((phase - Math.Floor(phase)) * 2 * Math.PI)) * sineAmp;
                }
                harSource[n * dim + h] = value;
            }
        }
        return harSource;
    }

    private static float[] LinearTanh9to1(float[] sines, int len, float[] weight, float[] bias)
    {
        // weight [1, 9] stored flat, bias [1]
        var output = new float[len];
        float b = bias[0];
        for (int n = 0; n < len; n++)
        {
            float sum = b;
            int row = n * 9;
            for (int h = 0; h < 9; h++) sum += weight[h] * sines[row + h];
            output[n] = sum;
        }
        System.Numerics.Tensors.TensorPrimitives.Tanh(output, output);
        return output;
    }

    // -----------------------------------------------------------------------
    // STFT / iSTFT
    // -----------------------------------------------------------------------

    internal static float[] ComputeHarSTFT(float[] signal, int sigLen, int nFft, int hopLen, int frames)
    {
        int specBins = nFft / 2 + 1; // 11
        int outCh    = specBins * 2;  // 22
        var har = new float[outCh * frames];

        float[] window = new float[nFft];
        for (int i = 0; i < nFft; i++)
            window[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / nFft));

        var (cos, sin) = Dft(nFft, specBins);
        Parallel.For(0, frames, f =>
        {
            int start = f * hopLen - nFft / 2;
            for (int k = 0; k < specBins; k++)
            {
                float real = 0f, imag = 0f;
                for (int n = 0; n < nFft; n++)
                {
                    int at = Math.Abs(start + n);
                    if (at >= sigLen) at = 2 * (sigLen - 1) - at;
                    float s = signal[at] * window[n];
                    real += s * cos[k * nFft + n];
                    imag -= s * sin[k * nFft + n];
                }
                har[k * frames + f]              = MathF.Sqrt(real * real + imag * imag);
                har[(specBins + k) * frames + f] = MathF.Atan2(imag, real);
            }
        });
        return har;
    }

    /// <summary>
    /// cos and sin of 2*pi*k*n/nFft as [k, n]. The sine of the first and last bin is exactly 0: with rounding noise there, the phase of a negative
    /// value would jump between +pi and -pi from frame to frame.
    /// </summary>
    private static (float[] Cos, float[] Sin) Dft(int nFft, int bins)
    {
        var cos = new float[bins * nFft];
        var sin = new float[bins * nFft];
        for (int k = 0; k < bins; k++)
            for (int n = 0; n < nFft; n++)
            {
                (sin[k * nFft + n], cos[k * nFft + n]) = MathF.SinCos(2f * MathF.PI * (k * n % nFft) / nFft);
                if (k == 0 || 2 * k == nFft) sin[k * nFft + n] = 0f;
            }
        return (cos, sin);
    }

    private static float[] InverseSTFT(float[] spec, float[] phase, int specBins, int frames, int nFft, int hopLen)
    {
        // spec[c,f] = magnitude, phase[c,f] = phase angle
        // Reconstruct X[k,f] = spec*exp(i*phase), then IDFT, overlap-add with Hann window
        int outputLen = (frames - 1) * hopLen + nFft;
        var output = new float[outputLen];
        var norm   = new float[outputLen];

        float[] window = new float[nFft];
        for (int i = 0; i < nFft; i++)
            window[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / nFft));

        var (cos, sin) = Dft(nFft, specBins);
        Span<float> frame = stackalloc float[nFft];
        for (int f = 0; f < frames; f++)
        {
            frame.Clear();
            for (int k = 0; k < specBins; k++)
            {
                var (sp, cp) = MathF.SinCos(phase[k * frames + f]);
                float mag = spec[k * frames + f] * (k > 0 && k < specBins - 1 ? 2f : 1f) / nFft; // the inner bins stand for their mirror image too
                float re = mag * cp, im = mag * sp;
                for (int n = 0; n < nFft; n++) frame[n] += re * cos[k * nFft + n] - im * sin[k * nFft + n];
            }
            for (int n = 0, start = f * hopLen; n < nFft; n++)
            {
                output[start + n] += frame[n] * window[n];
                norm[start + n]   += window[n] * window[n];
            }
        }
        for (int i = 0; i < outputLen; i++)
            if (norm[i] > 1e-8f) output[i] /= norm[i];

        return output[(nFft / 2)..^(nFft / 2)]; // the centred transform's padding
    }

    // -----------------------------------------------------------------------
    // Conv / Transpose primitives
    // -----------------------------------------------------------------------

    private const float LeakySlope01 = 0.1f;

    private static float[] Cat3ChannelFirst(float[] a, int aCh, float[] b, int bCh, float[] c, int cCh, int t)
    {
        var output = new float[(aCh + bCh + cCh) * t];
        Array.Copy(a, 0, output, 0,        aCh * t);
        Array.Copy(b, 0, output, aCh * t,  bCh * t);
        Array.Copy(c, 0, output, (aCh + bCh) * t, cCh * t);
        return output;
    }

    private static float[] Cat4ChannelFirst(float[] a, int aCh, float[] b, int bCh, float[] c, int cCh, float[] d, int dCh, int t)
    {
        int total = (aCh + bCh + cCh + dCh) * t;
        var output = new float[total];
        Array.Copy(a, 0, output, 0,                  aCh * t);
        Array.Copy(b, 0, output, aCh * t,             bCh * t);
        Array.Copy(c, 0, output, (aCh + bCh) * t,     cCh * t);
        Array.Copy(d, 0, output, (aCh+bCh+cCh) * t,  dCh * t);
        return output;
    }

    // F0_conv / N_conv: Conv1d(1,1, k=3, stride=2, padding=1)
    private static float[] Conv1dStride2(float[] input, float[] weight, float[] bias, int inT)
    {
        const int stride = 2, kernel = 3, padding = 1;
        int outT = (inT + 2 * padding - kernel) / stride + 1;
        var output = new float[outT];
        float b = bias[0];
        for (int ot = 0; ot < outT; ot++)
        {
            float sum = b;
            int center = ot * stride - padding;
            for (int k = 0; k < kernel; k++)
            {
                int src = center + k;
                if ((uint)src < (uint)inT) sum += input[src] * weight[k];
            }
            output[ot] = sum;
        }
        return output;
    }

    // Strided Conv1d (noise_convs[0])
    private static float[] Conv1dStrided(float[] input, int inCh, int inT, float[] weight, float[] bias,
                                          int outCh, int kernel, int stride, int padding)
    {
        int outT = (inT + 2 * padding - kernel) / stride + 1;
        if (outT <= 0) outT = 1;
        var output = new float[outCh * outT];
        int patch = inCh * kernel;
        var patches = new float[outT * patch]; // each output time's inputs in the weights' order
        for (int ot = 0; ot < outT; ot++)
            for (int ic = 0; ic < inCh; ic++)
                for (int k = 0; k < kernel; k++)
                {
                    int src = ot * stride - padding + k;
                    if ((uint)src < (uint)inT) patches[ot * patch + ic * kernel + k] = input[ic * inT + src];
                }
        Parallel.For(0, outCh, oc =>
        {
            var w = weight.AsSpan(oc * patch, patch);
            for (int ot = 0; ot < outT; ot++) output[oc * outT + ot] = bias[oc] + TensorPrimitives.Dot(w, patches.AsSpan(ot * patch, patch));
        });
        return output;
    }

    // ReflectionPad1d((1,0)): prepend reflected sample to each channel
    private static float[] ReflectionPadLeft1(float[] input, int ch, int t)
    {
        int newT = t + 1;
        var output = new float[ch * newT];
        for (int c = 0; c < ch; c++)
        {
            int srcBase = c * t;
            int dstBase = c * newT;
            output[dstBase] = input[srcBase + Math.Min(1, t - 1)]; // reflect index 1
            Array.Copy(input, srcBase, output, dstBase + 1, t);
        }
        return output;
    }
}
