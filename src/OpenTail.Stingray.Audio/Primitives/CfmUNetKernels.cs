using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Shared math for the S3Gen-family CFM (Conditional Flow Matching) UNet estimator used by
/// both Chatterbox (`Chatterbox/ChatterboxCfmDecoder.cs`'s `ConditionalDecoder`, real, golden-
/// verified) and CosyVoice2 (`decoder.estimator.*` in `models/cosyvoice2_flow.safetensors`) --
/// confirmed architecturally identical UNet body by real tensor shapes (down: 320-&gt;256 +Nx
/// transformer, 12x mid 256-&gt;256 +Nx transformer, up: 512-&gt;256 [concat skip] +Nx transformer,
/// final 256-&gt;80) during this session's audit. The ONE real, confirmed difference between the
/// two checkpoints is the time-embedding computation: Chatterbox's is meanflow-distilled
/// (embeds t AND r, concatenates, mixes via an extra bias-free Linear) while CosyVoice2's
/// checkpoint has no such mixer tensor (`decoder.estimator.time_mlp.linear_1/2` only) --
/// standard single-timestep flow matching. Rather than bake either convention into the shared
/// kernel, <see cref="RunEstimator"/> takes an ALREADY-COMPUTED time-embedding vector and each
/// pipeline computes its own upstream, exactly the way the DiT-family kernels take an
/// already-embedded hidden state.
/// </summary>
public static class CfmUNetKernels
{
    /// <summary>
    /// input = concat([x, mu, spks_broadcast, cond], channels) -> down/mid/up UNet -> final
    /// block+proj. x/mu/cond are channel-first [melDim, t]; spkEmbed is [melDim]. Returns the
    /// predicted velocity, channel-first [melDim, t].
    /// </summary>
    public static float[] RunEstimator(
        IUnetStageWeights down, IUnetStageWeights[] mid, IUnetStageWeights up,
        float[] finalBlockConvWeight, float[] finalBlockConvBias, float[] finalBlockLnWeight, float[] finalBlockLnBias,
        float[] finalProjWeight, float[] finalProjBias,
        float[] x, float[] mu, float[] cond, float[] spkEmbed, float[] timeEmb,
        int t, int melDim, int channels, int heads, int headDim,
        IComputeBackend? backend = null)
    {
        int inCh = melDim * 4;
        var input = new float[inCh * t];
        CopyChannels(x, input, 0, melDim, t);
        CopyChannels(mu, input, melDim, melDim, t);
        for (int c = 0; c < melDim; c++)
            for (int ti = 0; ti < t; ti++)
                input[(2 * melDim + c) * t + ti] = spkEmbed[c];
        CopyChannels(cond, input, 3 * melDim, melDim, t);

        using var scratch = new UnetScratchBuffers(t, channels, 1024, heads * headDim, Math.Max(inCh, 2 * channels), timeEmb.Length);

        var downOut = ResnetBlock(input, inCh, t, timeEmb, down.Resnet, channels, scratch);
        int chT = channels * t;
        var tbBufA = scratch.TbBufA;
        var tbBufB = scratch.TbBufB;

        Array.Copy(downOut, tbBufA, chT);
        float[] curIn = tbBufA, curOut = tbBufB;
        foreach (var tb in down.TransformerBlocks)
        {
            TransformerBlock(curIn, curOut, channels, t, tb, heads, headDim, scratch, backend);
            (curIn, curOut) = (curOut, curIn);
        }
        Array.Copy(curIn, downOut, chT);

        var skip = downOut;
        var downResample = new float[channels * t];
        CausalConv1d(downOut, channels, t, down.ResampleConvWeight!, down.ResampleConvBias!, channels, 3, downResample);
        downOut = downResample;

        var midOut = downOut;
        foreach (var stage in mid)
        {
            midOut = ResnetBlock(midOut, channels, t, timeEmb, stage.Resnet, channels, scratch);
            Array.Copy(midOut, tbBufA, chT);
            curIn = tbBufA; curOut = tbBufB;
            foreach (var tb in stage.TransformerBlocks)
            {
                TransformerBlock(curIn, curOut, channels, t, tb, heads, headDim, scratch, backend);
                (curIn, curOut) = (curOut, curIn);
            }
            Array.Copy(curIn, midOut, chT);
        }

        var upIn = scratch.UpIn;
        CopyChannels(midOut, upIn, 0, channels, t);
        CopyChannels(skip, upIn, channels, channels, t);
        var upOut = ResnetBlock(upIn, 2 * channels, t, timeEmb, up.Resnet, channels, scratch);

        Array.Copy(upOut, tbBufA, chT);
        curIn = tbBufA; curOut = tbBufB;
        foreach (var tb in up.TransformerBlocks)
        {
            TransformerBlock(curIn, curOut, channels, t, tb, heads, headDim, scratch, backend);
            (curIn, curOut) = (curOut, curIn);
        }
        Array.Copy(curIn, upOut, chT);

        var upResample = new float[channels * t];
        CausalConv1d(upOut, channels, t, up.ResampleConvWeight!, up.ResampleConvBias!, channels, 3, upResample);
        upOut = upResample;

        var finalConv = scratch.FinalConv;
        CausalConv1d(upOut, channels, t, finalBlockConvWeight, finalBlockConvBias, channels, 3, finalConv);
        var finalNormed = scratch.FinalNormed;
        LayerNormChannelFirst(finalConv, finalNormed, channels, t, finalBlockLnWeight, finalBlockLnBias);
        SimdKernels.MishInPlace(finalNormed.AsSpan(0, channels * t));

        var finalOutput = new float[melDim * t];
        Conv1dK1(finalNormed, channels, t, finalProjWeight, finalProjBias, melDim, finalOutput);
        return finalOutput;
    }

    /// <summary>SinusoidalPosEmb(dim), matcha/decoder.py convention: scale=1000.</summary>
    public static float[] SinusoidalPosEmb(float x, int dim)
    {
        int half = dim / 2;
        var emb = new float[dim];
        double logStep = Math.Log(10000.0) / (half - 1);
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Exp(-i * logStep);
            double angle = 1000.0 * x * freq;
            emb[i] = (float)Math.Sin(angle);
            emb[half + i] = (float)Math.Cos(angle);
        }
        return emb;
    }

    private static float[] ResnetBlock(float[] x, int dimIn, int t, float[] timeEmb, IResnetBlockWeights rw, int dimOut, UnetScratchBuffers scratch)
    {
        var h = scratch.ConvH;
        var h2 = scratch.ConvH2;
        var resConv = scratch.ResConv;
        var mishTime = scratch.MishTime;

        CausalConv1d(x, dimIn, t, rw.Block1ConvWeight, rw.Block1ConvBias, dimOut, 3, h);
        LayerNormChannelFirstInPlace(h, dimOut, t, rw.Block1LnWeight, rw.Block1LnBias);
        SimdKernels.MishInPlace(h.AsSpan(0, dimOut * t));

        timeEmb.CopyTo(mishTime.AsSpan());
        SimdKernels.MishInPlace(mishTime.AsSpan(0, timeEmb.Length));
        var timeProj = Linear(mishTime, rw.MlpWeight, rw.MlpBias);
        for (int c = 0; c < dimOut; c++)
        {
            float bias = timeProj[c];
            int rowBase = c * t;
            for (int ti = 0; ti < t; ti++) h[rowBase + ti] += bias;
        }

        CausalConv1d(h, dimOut, t, rw.Block2ConvWeight, rw.Block2ConvBias, dimOut, 3, h2);
        LayerNormChannelFirstInPlace(h2, dimOut, t, rw.Block2LnWeight, rw.Block2LnBias);
        SimdKernels.MishInPlace(h2.AsSpan(0, dimOut * t));

        Conv1dK1(x, dimIn, t, rw.ResConvWeight, rw.ResConvBias, dimOut, resConv);

        int len = dimOut * t;
        var res = new float[len];
        int vLen = Vector<float>.Count;
        int limit = len - (len % vLen);
        for (int i = 0; i < limit; i += vLen)
        {
            var vh = new Vector<float>(h2, i);
            var vr = new Vector<float>(resConv, i);
            (vh + vr).CopyTo(res, i);
        }
        for (int i = limit; i < len; i++)
            res[i] = h2[i] + resConv[i];

        return res;
    }

    private sealed class UnetScratchBuffers : IDisposable
    {
        public readonly float[] Normed;
        public readonly float[] AttnOut;
        public readonly float[] AfterAttn;
        public readonly float[] Normed3;
        public readonly float[] FfUp;
        public readonly float[] FfDown;
        public readonly float[] QBuf;
        public readonly float[] KBuf;
        public readonly float[] VBuf;
        public readonly float[] ContextBuf;

        public readonly float[] ConvH;
        public readonly float[] ConvH2;
        public readonly float[] ResConv;
        public readonly float[] MishTime;
        public readonly float[] TbBufA;
        public readonly float[] TbBufB;
        public readonly float[] UpIn;
        public readonly float[] FinalConv;
        public readonly float[] FinalNormed;

        public UnetScratchBuffers(int t, int dim, int maxFfDim, int qkvDim, int maxDimIn, int timeEmbLen)
        {
            int tDim = t * dim;
            int tFf = t * maxFfDim;
            int tQkv = t * qkvDim;
            int maxConvT = t * Math.Max(dim, maxDimIn);

            Normed = ArrayPool<float>.Shared.Rent(tDim);
            AttnOut = ArrayPool<float>.Shared.Rent(tDim);
            AfterAttn = ArrayPool<float>.Shared.Rent(tDim);
            Normed3 = ArrayPool<float>.Shared.Rent(tDim);
            FfUp = ArrayPool<float>.Shared.Rent(tFf);
            FfDown = ArrayPool<float>.Shared.Rent(tDim);
            QBuf = ArrayPool<float>.Shared.Rent(tQkv);
            KBuf = ArrayPool<float>.Shared.Rent(tQkv);
            VBuf = ArrayPool<float>.Shared.Rent(tQkv);
            ContextBuf = ArrayPool<float>.Shared.Rent(tQkv);

            ConvH = ArrayPool<float>.Shared.Rent(maxConvT);
            ConvH2 = ArrayPool<float>.Shared.Rent(maxConvT);
            ResConv = ArrayPool<float>.Shared.Rent(maxConvT);
            MishTime = ArrayPool<float>.Shared.Rent(timeEmbLen);
            TbBufA = ArrayPool<float>.Shared.Rent(tDim);
            TbBufB = ArrayPool<float>.Shared.Rent(tDim);
            UpIn = ArrayPool<float>.Shared.Rent(2 * tDim);
            FinalConv = ArrayPool<float>.Shared.Rent(tDim);
            FinalNormed = ArrayPool<float>.Shared.Rent(tDim);
        }

        public void Dispose()
        {
            ArrayPool<float>.Shared.Return(Normed);
            ArrayPool<float>.Shared.Return(AttnOut);
            ArrayPool<float>.Shared.Return(AfterAttn);
            ArrayPool<float>.Shared.Return(Normed3);
            ArrayPool<float>.Shared.Return(FfUp);
            ArrayPool<float>.Shared.Return(FfDown);
            ArrayPool<float>.Shared.Return(QBuf);
            ArrayPool<float>.Shared.Return(KBuf);
            ArrayPool<float>.Shared.Return(VBuf);
            ArrayPool<float>.Shared.Return(ContextBuf);

            ArrayPool<float>.Shared.Return(ConvH);
            ArrayPool<float>.Shared.Return(ConvH2);
            ArrayPool<float>.Shared.Return(ResConv);
            ArrayPool<float>.Shared.Return(MishTime);
            ArrayPool<float>.Shared.Return(TbBufA);
            ArrayPool<float>.Shared.Return(TbBufB);
            ArrayPool<float>.Shared.Return(UpIn);
            ArrayPool<float>.Shared.Return(FinalConv);
            ArrayPool<float>.Shared.Return(FinalNormed);
        }
    }

    private static unsafe void TransformerBlock(float[] x, float[] output, int dim, int t, IUnetTransformerBlockWeights tw, int heads, int headDim, UnetScratchBuffers scratch, IComputeBackend? backend = null)
    {
        int ffDim = tw.FfUpWeight.OutDim;
        int tFf = t * ffDim;

        var normed = scratch.Normed;
        var attnOut = scratch.AttnOut;
        var afterAttn = scratch.AfterAttn;
        var normed3 = scratch.Normed3;
        var ffUp = scratch.FfUp;
        var ffDown = scratch.FfDown;

        LayerNormChannelFirstToRowMajor(x, normed, dim, t, tw.Norm1Weight, tw.Norm1Bias);
        SelfAttention(normed, attnOut, t, dim, tw, heads, headDim, scratch, backend);

        AddRowMajor(x, attnOut, afterAttn, dim, t);

        LayerNormChannelFirstToRowMajor(afterAttn, normed3, dim, t, tw.Norm3Weight, tw.Norm3Bias);

        fixed (float* n3Ptr = normed3, ffUpPtr = ffUp, ffUpBiasPtr = tw.FfUpBias,
                      ffDownPtr = ffDown, ffDownBiasPtr = tw.FfDownBias)
        {
            if (backend is not null)
            {
                tw.FfUpWeight.GpuMatMul(backend, n3Ptr, t, ffUpPtr, ffUpBiasPtr);
                SimdKernels.GeluInPlace(ffUp.AsSpan(0, tFf));
                tw.FfDownWeight.GpuMatMul(backend, ffUpPtr, t, ffDownPtr, ffDownBiasPtr);
            }
            else
            {
                tw.FfUpWeight.MatMul(n3Ptr, t, ffUpPtr, ffUpBiasPtr);
                SimdKernels.GeluInPlace(ffUp.AsSpan(0, tFf));
                tw.FfDownWeight.MatMul(ffUpPtr, t, ffDownPtr, ffDownBiasPtr);
            }
        }

        AddRowMajor(afterAttn, ffDown, output, dim, t);
    }

    /// <summary>Adds a [time, channels] array to a [channels, time] one, a stretch of frames at a time so that the rows it reads stay in the cache.</summary>
    internal static void AddRowMajor(float[] x, float[] rows, float[] output, int ch, int t) =>
        Parallel.For(0, (t + Stretch - 1) / Stretch, s =>
        {
            int first = s * Stretch, n = Math.Min(Stretch, t - first);
            for (int c = 0; c < ch; c++)
            {
                var from = x.AsSpan(c * t + first, n);
                var to = output.AsSpan(c * t + first, n);
                for (int i = 0; i < to.Length; i++) to[i] = from[i] + rows[(first + i) * ch + c];
            }
        });

    /// <summary>Frames taken together when an array is read in one layout and written in the other.</summary>
    private const int Stretch = 32;

    private static unsafe void SelfAttention(float[] inputRowMajor, float[] output, int t, int dim, IUnetTransformerBlockWeights tw, int heads, int headDim, UnetScratchBuffers scratch, IComputeBackend? backend = null)
    {
        int qkvDim = heads * headDim;

        var qBuf = scratch.QBuf;
        var kBuf = scratch.KBuf;
        var vBuf = scratch.VBuf;
        var contextBuf = scratch.ContextBuf;

        fixed (float* inPtr = inputRowMajor, qPtr = qBuf, kPtr = kBuf, vPtr = vBuf, ctxPtr = contextBuf, outPtr = output, outBiasPtr = tw.OutBias)
        {
            if (backend is not null)
            {
                tw.QWeight.GpuMatMul(backend, inPtr, t, qPtr);
                tw.KWeight.GpuMatMul(backend, inPtr, t, kPtr);
                tw.VWeight.GpuMatMul(backend, inPtr, t, vPtr);
            }
            else
            {
                tw.QWeight.MatMul(inPtr, t, qPtr);
                tw.KWeight.MatMul(inPtr, t, kPtr);
                tw.VWeight.MatMul(inPtr, t, vPtr);
            }

            PackedAttention.Run(qBuf, kBuf, vBuf, contextBuf, t, t, heads, headDim);

            if (backend is not null)
                tw.OutWeight.GpuMatMul(backend, ctxPtr, t, outPtr, outBiasPtr);
            else
                tw.OutWeight.MatMul(ctxPtr, t, outPtr, outBiasPtr);
        }
    }

    private static void CopyChannels(float[] src, float[] dst, int dstChannelOffset, int channels, int t) =>
        Array.Copy(src, 0, dst, dstChannelOffset * t, channels * t);

    private static void CausalConv1d(float[] input, int inCh, int t, float[] weight, float[] bias, int outCh, int kernel, float[] output) =>
        HifiGanKernels.Conv1dPadded(input, inCh, t, weight, bias, outCh, kernel, dilation: 1, pad: kernel - 1, output);

    private static void Conv1dK1(float[] input, int inCh, int t, float[] weight, float[] bias, int outCh, float[] output) =>
        HifiGanKernels.Conv1dPadded(input, inCh, t, weight, bias, outCh, kernel: 1, dilation: 1, pad: 0, output);

    private static void LayerNormChannelFirstInPlace(float[] x, int ch, int t, float[] weight, float[] bias) =>
        LayerNormChannelFirst(x, x, ch, t, weight, bias);

    /// <summary>Layer norm over the channels of a [channels, time] array; <paramref name="output"/> may be <paramref name="x"/>.</summary>
    internal static void LayerNormChannelFirst(float[] x, float[] output, int ch, int t, float[] weight, float[] bias) =>
        LayerNormByColumns(x, ch, t, weight, bias, (c, first, values) => values.CopyTo(output.AsSpan(c * t + first)));

    /// <summary>The same with the result as [time, channels].</summary>
    internal static void LayerNormChannelFirstToRowMajor(float[] x, float[] output, int ch, int t, float[] weight, float[] bias) =>
        LayerNormByColumns(x, ch, t, weight, bias, (c, first, values) =>
        {
            for (int i = 0; i < values.Length; i++) output[(first + i) * ch + c] = values[i];
        });

    private delegate void NormedChannel(int channel, int firstFrame, ReadOnlySpan<float> values);

    /// <summary>
    /// Reads the array the way it lies in memory, a stretch of frames at a time, instead of one frame down all the channels. Every frame's
    /// mean and variance are still summed channel after channel in double, so the result is the same to the bit.
    /// </summary>
    private static void LayerNormByColumns(float[] x, int ch, int t, float[] weight, float[] bias, NormedChannel write)
    {
        const double eps = 1e-5f;
        Parallel.For(0, (t + Stretch - 1) / Stretch, s =>
        {
            int first = s * Stretch, n = Math.Min(Stretch, t - first);
            Span<double> values = stackalloc double[n], mean = stackalloc double[n], scale = stackalloc double[n];
            Span<float> normed = stackalloc float[n];
            mean.Clear();
            scale.Clear();
            for (int c = 0; c < ch; c++)
            {
                TensorPrimitives.ConvertTruncating<float, double>(x.AsSpan(c * t + first, n), values);
                TensorPrimitives.Add(mean, values, mean);
            }
            TensorPrimitives.Divide(mean, ch, mean);
            for (int c = 0; c < ch; c++)
            {
                TensorPrimitives.ConvertTruncating<float, double>(x.AsSpan(c * t + first, n), values);
                TensorPrimitives.Subtract(values, mean, values);
                TensorPrimitives.Multiply(values, values, values);
                TensorPrimitives.Add(scale, values, scale);
            }
            for (int i = 0; i < n; i++) scale[i] = (float)(1.0 / Math.Sqrt(scale[i] / ch + eps));
            for (int c = 0; c < ch; c++)
            {
                TensorPrimitives.ConvertTruncating<float, double>(x.AsSpan(c * t + first, n), values);
                TensorPrimitives.Subtract(values, mean, values);
                TensorPrimitives.Multiply(values, scale, values);
                TensorPrimitives.ConvertTruncating<double, float>(values, normed);
                TensorPrimitives.Multiply(normed, weight[c], normed);
                TensorPrimitives.Add(normed, bias[c], normed);
                write(c, first, normed);
            }
        });
    }

    /// <summary>Linear layer via a <see cref="CfmLinearWeight"/> (real hardware F16C when available, F32 fallback otherwise) plus bias.</summary>
    private static float[] Linear(float[] input, CfmLinearWeight weight, float[] bias)
    {
        var output = weight.MatVec(input);
        for (int o = 0; o < output.Length; o++) output[o] += bias[o];
        return output;
    }
}

public interface IResnetBlockWeights
{
    float[] Block1ConvWeight { get; }
    float[] Block1ConvBias { get; }
    float[] Block1LnWeight { get; }
    float[] Block1LnBias { get; }
    CfmLinearWeight MlpWeight { get; }
    float[] MlpBias { get; }
    float[] Block2ConvWeight { get; }
    float[] Block2ConvBias { get; }
    float[] Block2LnWeight { get; }
    float[] Block2LnBias { get; }
    float[] ResConvWeight { get; }
    float[] ResConvBias { get; }
}

public interface IUnetTransformerBlockWeights
{
    float[] Norm1Weight { get; }
    float[] Norm1Bias { get; }
    CfmLinearWeight QWeight { get; }
    CfmLinearWeight KWeight { get; }
    CfmLinearWeight VWeight { get; }
    CfmLinearWeight OutWeight { get; }
    float[] OutBias { get; }
    float[] Norm3Weight { get; }
    float[] Norm3Bias { get; }
    CfmLinearWeight FfUpWeight { get; }
    float[] FfUpBias { get; }
    CfmLinearWeight FfDownWeight { get; }
    float[] FfDownBias { get; }
}

/// <summary>One UNet stage: a resnet block + N transformer blocks + (for down/up stages only) a resample conv.</summary>
public interface IUnetStageWeights
{
    IResnetBlockWeights Resnet { get; }
    IUnetTransformerBlockWeights[] TransformerBlocks { get; }
    float[]? ResampleConvWeight { get; }
    float[]? ResampleConvBias { get; }
}
