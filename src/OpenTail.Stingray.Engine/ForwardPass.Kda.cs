using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Kimi Delta Attention (KDA) mixer for the recurrent layers of bailingmoe3 (llama.cpp <c>src/models/bailingmoe3.cpp</c>, revision 36d818e16).
/// One mixer serves a single token and a run of them: the projections are made for the whole run at once, and each head then takes its own
/// channels through the tokens in order (the state is updated destructively), with the heads in parallel.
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
    private float*[]? _kdaTaps;                // per layer: conv taps of q, k and v, [3, H, kernel, D], oldest tap first
    private float*[]? _kdaA, _kdaDtB, _kdaNorm;          // ssm_a [H], ssm_dt.bias [width], ssm_norm [D] as float
    private float*[]? _kdaPast;                // per layer: the projections of the last kernel-1 tokens, [3, H, kernel-1, D], oldest first
    private float*[]? _kdaS;                   // per layer: H x D x D state, M[j*D + i] = S[i][j] (see KdaKernels)
    private float* _kdaQkv, _kdaBeta, _kdaPre, _kdaGatePre, _kdaOut, _kdaWindow;   // one run of tokens, see EnsureKdaRun
    private int _kdaRun;                       // tokens that those buffers hold
    private int _kdaWidth;                     // H * D
    private int KdaPastSize => 3 * (_kdaKernel - 1) * _kdaWidth;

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
        _kdaA = new float*[numLayers]; _kdaDtB = new float*[numLayers]; _kdaNorm = new float*[numLayers];
        _kdaTaps = new float*[numLayers]; _kdaPast = new float*[numLayers]; _kdaS = new float*[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            if (!IsKdaLayer(i)) continue;
            _kdaWq[i] = ResolveTensor($"blk.{i}.attn_q.weight");
            _kdaWk[i] = ResolveTensor($"blk.{i}.attn_k.weight");
            _kdaWv[i] = ResolveTensor($"blk.{i}.attn_v.weight");
            _kdaWbeta[i] = ResolveTensor($"blk.{i}.ssm_beta.weight");
            _kdaWfa[i] = ResolveTensor($"blk.{i}.ssm_f_a.weight");
            _kdaWga[i] = ResolveTensor($"blk.{i}.ssm_g_a.weight");
            _kdaTaps[i] = Alloc(3 * _kdaKernel * width);
            TransposeConvTaps(ResolveTensor($"blk.{i}.ssm_conv1d_q.weight"), _kdaTaps[i]);
            TransposeConvTaps(ResolveTensor($"blk.{i}.ssm_conv1d_k.weight"), _kdaTaps[i] + _kdaKernel * width);
            TransposeConvTaps(ResolveTensor($"blk.{i}.ssm_conv1d_v.weight"), _kdaTaps[i] + 2 * _kdaKernel * width);
            _kdaA[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_a"));
            _kdaDtB[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_dt.bias"));
            _kdaNorm[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_norm.weight"));
            _kdaPast[i] = Alloc(KdaPastSize);
            _kdaS[i] = Alloc(_numHeads * d * d);
        }
        EnsureZeroKv();
        EnsureKdaRun(1);
        ResetKdaState();
    }

    /// <summary>The ssm_conv1d weight is stored tap-fastest, [channels, 1, kernel] (ne0 = kernel); the mixer reads [heads, kernel, head dim].</summary>
    private void TransposeConvTaps(in TensorRef tensor, float* taps)
    {
        float* src = GetNormWeight(tensor);
        int d = _hp.KdaHeadDim;
        for (int c = 0; c < _kdaWidth; c++)
            for (int k = 0; k < _kdaKernel; k++)
                taps[(c / d * _kdaKernel + k) * d + c % d] = src[c * _kdaKernel + k];
    }

    /// <summary>Makes the buffers of one run hold <paramref name="tokens"/> tokens. They are kept: fresh memory for every layer costs more than the mixing.</summary>
    private void EnsureKdaRun(int tokens)
    {
        if (tokens <= _kdaRun) return;
        FreeKdaRun();
        _kdaQkv = Alloc(3 * tokens * _kdaWidth);
        _kdaBeta = Alloc(tokens * _numHeads);
        _kdaPre = Alloc(tokens * _kdaWidth);
        _kdaGatePre = Alloc(tokens * _kdaWidth);
        _kdaOut = Alloc(tokens * _kdaWidth);
        _kdaWindow = Alloc((_kdaKernel - 1 + tokens) * _kdaWidth);
        _kdaRun = tokens;
    }

    private void FreeKdaRun()
    {
        NativeMemory.Free(_kdaQkv); NativeMemory.Free(_kdaBeta); NativeMemory.Free(_kdaPre);
        NativeMemory.Free(_kdaGatePre); NativeMemory.Free(_kdaOut); NativeMemory.Free(_kdaWindow);
        _kdaQkv = _kdaBeta = _kdaPre = _kdaGatePre = _kdaOut = _kdaWindow = null;
        _kdaRun = 0;
    }

    private void FreeKda()
    {
        if (!_kda) return;
        FreeKdaRun();
        for (int i = 0; i < _kdaS!.Length; i++)
        {
            NativeMemory.Free(_kdaTaps![i]); NativeMemory.Free(_kdaPast![i]); NativeMemory.Free(_kdaS[i]);
            _kdaTaps[i] = _kdaPast[i] = _kdaS[i] = null;
        }
    }

    /// <summary>Zeroes the KDA conv histories and recurrent states (a new sequence). The state cannot be rewound.</summary>
    private void ResetKdaState()
    {
        if (!_kda) return;
        int d = _hp.KdaHeadDim;
        for (int i = 0; i < _kdaS!.Length; i++)
        {
            if (_kdaS[i] is null) continue;
            new Span<float>(_kdaPast![i], KdaPastSize).Clear();
            new Span<float>(_kdaS[i], _numHeads * d * d).Clear();
        }
    }

    /// <summary><paramref name="n"/> tokens in order through the KDA mixer of <paramref name="layer"/>: <paramref name="input"/> holds their
    /// normed hidden states [n, embDim]; <paramref name="output"/> receives the mixer's output [n, embDim] (before the residual add).</summary>
    private void KdaMix(int layer, float* input, float* output, int n)
    {
        EnsureKdaRun(n);
        int w = _kdaWidth, d = _hp.KdaHeadDim, past = _kdaKernel - 1;
        float* q = _kdaQkv, k = q + (long)n * w, v = k + (long)n * w;
        float* taps = _kdaTaps![layer], seen = _kdaPast![layer], state = _kdaS![layer];
        float* a = _kdaA![layer], dtB = _kdaDtB![layer], norm = _kdaNorm![layer];
        float eps = _hp.RmsNormEps;

        void Project(float* to, in TensorRef weight, int width, float* from, int fromWidth)
        {
            if (n == 1) FusedMatVec(to, weight, from, width, fromWidth);
            else MatMulBatchedCached(to, in weight, from, n, width, fromWidth);
        }

        Project(q, _kdaWq![layer], w, input, _embDim);
        Project(k, _kdaWk![layer], w, input, _embDim);
        Project(v, _kdaWv![layer], w, input, _embDim);
        Project(_kdaBeta, _kdaWbeta![layer], _numHeads, input, _embDim);
        Project(_kdaPre, _kdaWfa![layer], w, input, _embDim);
        Project(_kdaGatePre, _kdaWga![layer], w, input, _embDim);
        SimdKernels.SigmoidInPlace(_kdaBeta, n * _numHeads);

        void Head(int h)
        {
            int at = h * d;
            float* window = _kdaWindow + (long)h * (past + n) * d;
            for (int m = 0; m < 3; m++)
                ConvSilu(_kdaQkv + (long)m * n * w + at, taps + (m * _numHeads + h) * _kdaKernel * d, seen + (m * _numHeads + h) * past * d, window);

            Span<float> gate = stackalloc float[d];
            for (int t = 0; t < n; t++)
            {
                long row = (long)t * w + at;
                Span<float> qt = new(q + row, d), kt = new(k + row, d), ot = new(_kdaOut + row, d);
                KdaKernels.L2NormPerHead(qt, 1, d, eps);
                KdaKernels.L2NormPerHead(kt, 1, d, eps);
                KdaKernels.ComputeGate(new(_kdaPre + row, d), new(dtB + at, d), new(a + h, 1), _kdaLower, gate, 1, 1, d);
                KdaKernels.Recurrence(qt, kt, new(v + row, d), gate, new(_kdaBeta + (long)t * _numHeads + h, 1),
                    new(state + (long)h * d * d, d * d), ot, 1, 1, d);
                KdaKernels.OutputGate(ot, new(_kdaGatePre + row, d), new(norm, d), eps, 1, 1, d);
            }
        }

        // One head's channels of a projection, in place: the causal conv over this token and the ones before it, then SiLU.
        void ConvSilu(float* rows, float* headTaps, float* headSeen, float* window)
        {
            Copy(window, headSeen, past * d);
            for (int t = 0; t < n; t++) Copy(window + (long)(past + t) * d, rows + (long)t * w, d);
            Copy(headSeen, window + (long)n * d, past * d);
            Span<float> gate = stackalloc float[d];
            for (int t = 0; t < n; t++)
            {
                float* row = rows + (long)t * w;
                GdnKernels.Conv1dStepFromWindow(window + (long)t * d, headTaps, row, d, _kdaKernel);
                TensorPrimitives.Sigmoid(new ReadOnlySpan<float>(row, d), gate);
                TensorPrimitives.Multiply(new ReadOnlySpan<float>(row, d), gate, new Span<float>(row, d));
            }
        }

        Parallel.For(0, _numHeads, Head);

        Project(output, _wo[layer], _embDim, _kdaOut, w);
        if (n == 1) StageCapture.Record("cpu", layer, StageCapture.Stages.OProj, new ReadOnlySpan<float>(output, _embDim));
    }
}
