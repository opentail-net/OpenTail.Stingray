using System;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Kimi Delta Attention (KDA) mixer for the recurrent layers of bailingmoe3 (llama.cpp <c>src/models/bailingmoe3.cpp</c>, revision 36d818e16).
/// One token per call (decode); prefill runs token by token because the state is updated destructively.
/// <para>
/// Per KDA layer: q, k, v = W·x (width H·D), each a causal depthwise conv over the last <c>kernel</c> projections followed by SiLU;
/// q and k are L2-normalised per head (<see cref="KdaKernels.L2NormPerHead"/>); beta = sigmoid(ssm_beta·x) per head; the per-channel
/// decay gate g = <c>kda.gate_lower_bound * sigmoid(ssm_a * (ssm_f_a·x + ssm_dt.bias))</c> (<see cref="KdaKernels.ComputeGate"/>);
/// the delta-rule recurrence (<see cref="KdaKernels.Recurrence"/>) updates the per-head D x D state; the output goes through ssm_norm (RMS,
/// per head) and a sigmoid gate (ssm_g_a·x) (<see cref="KdaKernels.OutputGate"/>), then attn_output (<c>_wo</c>).
/// </para>
/// </summary>
public sealed unsafe partial class ForwardPass
{
    private bool _kda;                         // the model has KDA layers
    private int _kdaKernel;                    // causal conv width (ssm.conv_kernel)
    private float _kdaLower;                   // decay gate lower bound (kda.gate_lower_bound, negative)
    private TensorRef[]? _kdaWq, _kdaWk, _kdaWv, _kdaWbeta, _kdaWfa, _kdaWga;
    private float*[]? _kdaConvQ, _kdaConvK, _kdaConvV;   // conv taps, transposed to [kernel, width] (tap k, channel c at k*width + c)
    private float*[]? _kdaA, _kdaDtB, _kdaNorm;          // ssm_a [H], ssm_dt.bias [width], ssm_norm [D] as float
    private float*[]? _kdaConvState;           // per layer: 3 histories (q, k, v) of (kernel-1) x width, oldest first
    private float*[]? _kdaS;                   // per layer: H x D x D state, M[j*D + i] = S[i][j] (see KdaKernels)
    private float* _kdaQp, _kdaKp, _kdaVp, _kdaConvOut, _kdaBeta, _kdaPre, _kdaG, _kdaGatePre, _kdaOut;
    private int _kdaWidth;                     // H * D

    /// <summary>True for a KDA (recurrent) layer. Reads the hyperparameters, not <c>_kda</c>, so it is valid during the loader, before InitKda.</summary>
    private bool IsKdaLayer(int layer) => _hp.IsKdaLayer is { } k && k[layer];

    /// <summary>The first layer with attention (MLA) tensors: block 0 of bailingmoe3 is a KDA block, so the tensor probes use this one.</summary>
    private int FirstAttentionLayer(int numLayers)
    {
        int i = 0;
        while (i < numLayers - 1 && IsKdaLayer(i)) i++;
        return i;
    }

    private void InitKda(int numLayers)
    {
        if (_hp.IsKdaLayer is null) return;
        _kda = true;
        _kdaKernel = _hp.KdaConvKernel;
        _kdaLower = _hp.KdaGateLowerBound;
        _kdaWidth = _numHeads * _hp.KdaHeadDim;
        int d = _hp.KdaHeadDim;
        int width = _kdaWidth;
        _kdaWq = new TensorRef[numLayers]; _kdaWk = new TensorRef[numLayers]; _kdaWv = new TensorRef[numLayers];
        _kdaWbeta = new TensorRef[numLayers]; _kdaWfa = new TensorRef[numLayers]; _kdaWga = new TensorRef[numLayers];
        _kdaConvQ = new float*[numLayers]; _kdaConvK = new float*[numLayers]; _kdaConvV = new float*[numLayers];
        _kdaA = new float*[numLayers]; _kdaDtB = new float*[numLayers]; _kdaNorm = new float*[numLayers];
        _kdaConvState = new float*[numLayers]; _kdaS = new float*[numLayers];
        int hist = (_kdaKernel - 1) * width;
        for (int i = 0; i < numLayers; i++)
        {
            if (!IsKdaLayer(i)) continue;
            _kdaWq[i] = ResolveTensor($"blk.{i}.attn_q.weight");
            _kdaWk[i] = ResolveTensor($"blk.{i}.attn_k.weight");
            _kdaWv[i] = ResolveTensor($"blk.{i}.attn_v.weight");
            _kdaWbeta[i] = ResolveTensor($"blk.{i}.ssm_beta.weight");
            _kdaWfa[i] = ResolveTensor($"blk.{i}.ssm_f_a.weight");
            _kdaWga[i] = ResolveTensor($"blk.{i}.ssm_g_a.weight");
            _kdaConvQ[i] = TransposeConvTaps(ResolveTensor($"blk.{i}.ssm_conv1d_q.weight"), width, _kdaKernel);
            _kdaConvK[i] = TransposeConvTaps(ResolveTensor($"blk.{i}.ssm_conv1d_k.weight"), width, _kdaKernel);
            _kdaConvV[i] = TransposeConvTaps(ResolveTensor($"blk.{i}.ssm_conv1d_v.weight"), width, _kdaKernel);
            _kdaA[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_a"));
            _kdaDtB[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_dt.bias"));
            _kdaNorm[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_norm.weight"));
            _kdaConvState[i] = Alloc(3 * hist);
            _kdaS[i] = Alloc(_numHeads * d * d);
        }
        _kdaQp = Alloc(width); _kdaKp = Alloc(width); _kdaVp = Alloc(width); _kdaConvOut = Alloc(width);
        _kdaBeta = Alloc(_numHeads); _kdaPre = Alloc(width); _kdaG = Alloc(width);
        _kdaGatePre = Alloc(width); _kdaOut = Alloc(width);
        ResetKdaState();
    }

    /// <summary>The ssm_conv1d weight is stored tap-fastest, [channels, 1, kernel] (ne0 = kernel); the kernel expects [kernel, channels].</summary>
    private float* TransposeConvTaps(in TensorRef tensor, int channels, int kernel)
    {
        float* src = GetNormWeight(tensor);
        float* dst = Alloc(kernel * channels);
        for (int c = 0; c < channels; c++)
            for (int k = 0; k < kernel; k++)
                dst[k * channels + c] = src[c * kernel + k];
        return dst;
    }

    /// <summary>Zeroes the KDA conv histories and recurrent states (a new sequence). The state cannot be rewound.</summary>
    private void ResetKdaState()
    {
        if (!_kda) return;
        int hist = (_kdaKernel - 1) * _kdaWidth;
        int d = _hp.KdaHeadDim;
        for (int i = 0; i < _kdaS!.Length; i++)
        {
            if (_kdaS[i] is null) continue;
            new Span<float>(_kdaConvState![i], 3 * hist).Clear();
            new Span<float>(_kdaS[i], _numHeads * d * d).Clear();
        }
    }

    /// <summary>One causal conv + SiLU on a projection, in place: the conv history (<paramref name="state"/>) advances by one token.</summary>
    private void KdaConvSilu(float* proj, float* state, float* taps)
    {
        int w = _kdaWidth;
        GdnKernels.CausalDepthwiseConv1dDecode(
            new ReadOnlySpan<float>(proj, w), new Span<float>(state, (_kdaKernel - 1) * w),
            new ReadOnlySpan<float>(taps, _kdaKernel * w), new Span<float>(_kdaConvOut, w), w, _kdaKernel);
        GdnKernels.SiLu(new Span<float>(proj, w), new ReadOnlySpan<float>(_kdaConvOut, w));
    }

    /// <summary>One token through the KDA mixer of <paramref name="layer"/>: <paramref name="input"/> is the normed hidden state
    /// [embDim]; <paramref name="output"/> receives the mixer output [embDim] (before the residual add).</summary>
    private void KdaStep(int layer, float* input, float* output)
    {
        int w = _kdaWidth;
        int d = _hp.KdaHeadDim;
        int hist = (_kdaKernel - 1) * w;
        float eps = _hp.RmsNormEps;

        FusedMatVec(_kdaQp, _kdaWq![layer], input, w, _embDim);
        FusedMatVec(_kdaKp, _kdaWk![layer], input, w, _embDim);
        FusedMatVec(_kdaVp, _kdaWv![layer], input, w, _embDim);
        float* st = _kdaConvState![layer];
        KdaConvSilu(_kdaQp, st, _kdaConvQ![layer]);
        KdaConvSilu(_kdaKp, st + hist, _kdaConvK![layer]);
        KdaConvSilu(_kdaVp, st + 2 * hist, _kdaConvV![layer]);
        KdaKernels.L2NormPerHead(new Span<float>(_kdaQp, w), _numHeads, d, eps);
        KdaKernels.L2NormPerHead(new Span<float>(_kdaKp, w), _numHeads, d, eps);

        FusedMatVec(_kdaBeta, _kdaWbeta![layer], input, _numHeads, _embDim);
        SimdKernels.SigmoidInPlace(_kdaBeta, _numHeads);

        FusedMatVec(_kdaPre, _kdaWfa![layer], input, w, _embDim);
        KdaKernels.ComputeGate(new ReadOnlySpan<float>(_kdaPre, w), new ReadOnlySpan<float>(_kdaDtB![layer], w),
            new ReadOnlySpan<float>(_kdaA![layer], _numHeads), _kdaLower, new Span<float>(_kdaG, w), 1, _numHeads, d);

        KdaKernels.Recurrence(new ReadOnlySpan<float>(_kdaQp, w), new ReadOnlySpan<float>(_kdaKp, w),
            new ReadOnlySpan<float>(_kdaVp, w), new ReadOnlySpan<float>(_kdaG, w),
            new ReadOnlySpan<float>(_kdaBeta, _numHeads), new Span<float>(_kdaS![layer], _numHeads * d * d),
            new Span<float>(_kdaOut, w), 1, _numHeads, d);

        FusedMatVec(_kdaGatePre, _kdaWga![layer], input, w, _embDim);
        KdaKernels.OutputGate(new Span<float>(_kdaOut, w), new ReadOnlySpan<float>(_kdaGatePre, w),
            new ReadOnlySpan<float>(_kdaNorm![layer], d), eps, 1, _numHeads, d);

        FusedMatVec(output, _wo[layer], _kdaOut, _embDim, w);
        StageCapture.Record("cpu", layer, StageCapture.Stages.OProj, new ReadOnlySpan<float>(output, _embDim));
    }
}
