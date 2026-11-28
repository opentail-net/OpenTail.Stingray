using System;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Mamba-1 mixer for the recurrent layers of Jamba (llama.cpp <c>src/models/jamba.cpp</c> and <c>mamba-base.cpp</c> <c>build_mamba_layer</c>,
/// revision 36d818e16). One token per call (decode); prefill runs token by token because the state is updated destructively.
/// <para>
/// Per layer: <c>xz = ssm_in · x</c> (x, z halves); causal depthwise conv on x (+ bias) and SiLU; <c>x_db = ssm_x · x</c> split into
/// dt, B, C; RMS norms on dt, B, C (<c>ssm_dt_norm</c>, <c>ssm_b_norm</c>, <c>ssm_c_norm</c>); <c>dt = ssm_dt · dt + ssm_dt.bias</c>;
/// the per-channel selective scan (<see cref="Mamba1Kernels.SelectiveScan"/>); <c>y += x * ssm_d</c>; <c>y = silu(z) * y</c>; <c>ssm_out · y</c>.
/// </para>
/// </summary>
public sealed unsafe partial class ForwardPass
{
    private bool _m1;                              // the model has Mamba-1 layers
    private int _m1Inner, _m1State, _m1DtRank, _m1Kernel;
    private TensorRef[]? _m1In, _m1Out, _m1X, _m1Dt;
    private float*[]? _m1ConvW, _m1ConvB, _m1DtB, _m1A, _m1D, _m1DtNorm, _m1BNorm, _m1CNorm;   // taps transposed to [kernel, inner]
    private float*[]? _m1ConvState;                // per layer: (kernel-1) x inner, oldest first
    private float*[]? _m1SsmState;                 // per layer: inner x state
    private float* _m1Xz, _m1Conv, _m1Xdb, _m1Dtraw, _m1DtBuf, _m1Bv, _m1Cv, _m1Y, _m1Gated;

    /// <summary>True for a Mamba-1 (recurrent) layer. Reads the hyperparameters, valid during the loader.</summary>
    private bool IsMamba1Layer(int layer) => _hp.IsMamba1Layer is { } m && m[layer];

    private void InitMamba1(int numLayers)
    {
        if (_hp.IsMamba1Layer is null) return;
        _m1 = true;
        _m1Inner = _hp.Mamba1InnerSize;
        _m1State = _hp.Mamba1StateSize;
        _m1DtRank = _hp.Mamba1DtRank;
        _m1Kernel = _hp.Mamba1ConvKernel;
        int inner = _m1Inner, state = _m1State, dtr = _m1DtRank, k1 = _m1Kernel - 1;
        _m1In = new TensorRef[numLayers]; _m1Out = new TensorRef[numLayers];
        _m1X = new TensorRef[numLayers]; _m1Dt = new TensorRef[numLayers];
        _m1ConvW = new float*[numLayers]; _m1ConvB = new float*[numLayers]; _m1DtB = new float*[numLayers];
        _m1A = new float*[numLayers]; _m1D = new float*[numLayers]; _m1DtNorm = new float*[numLayers];
        _m1BNorm = new float*[numLayers]; _m1CNorm = new float*[numLayers];
        _m1ConvState = new float*[numLayers]; _m1SsmState = new float*[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            if (!IsMamba1Layer(i)) continue;
            _m1In[i] = ResolveTensor($"blk.{i}.ssm_in.weight");
            _m1Out[i] = ResolveTensor($"blk.{i}.ssm_out.weight");
            _m1X[i] = ResolveTensor($"blk.{i}.ssm_x.weight");
            _m1Dt[i] = ResolveTensor($"blk.{i}.ssm_dt.weight");
            _m1ConvW[i] = TransposeConvTapsM1(ResolveTensor($"blk.{i}.ssm_conv1d.weight"), inner, _m1Kernel);
            _m1ConvB[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_conv1d.bias"));
            _m1DtB[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_dt.bias"));
            _m1A[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_a"));
            _m1D[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_d"));
            _m1DtNorm[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_dt_norm.weight"));
            _m1BNorm[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_b_norm.weight"));
            _m1CNorm[i] = GetNormWeight(ResolveTensor($"blk.{i}.ssm_c_norm.weight"));
            _m1ConvState[i] = Alloc(k1 * inner);
            _m1SsmState[i] = Alloc(inner * state);
        }
        _m1Xz = Alloc(2 * inner); _m1Conv = Alloc(inner); _m1Xdb = Alloc(dtr + 2 * state);
        _m1Dtraw = Alloc(dtr); _m1DtBuf = Alloc(inner); _m1Bv = Alloc(state); _m1Cv = Alloc(state);
        _m1Y = Alloc(inner); _m1Gated = Alloc(inner);
        ResetMamba1State();
    }

    /// <summary>The Mamba-1 conv weight is stored tap-fastest, [inner, 1, kernel]; the step expects [kernel, inner].</summary>
    private float* TransposeConvTapsM1(in TensorRef tensor, int channels, int kernel)
    {
        float* src = GetNormWeight(tensor);
        float* dst = Alloc(kernel * channels);
        for (int c = 0; c < channels; c++)
            for (int k = 0; k < kernel; k++)
                dst[k * channels + c] = src[c * kernel + k];
        return dst;
    }

    /// <summary>Zeroes the Mamba-1 conv histories and scan states (a new sequence). The state cannot be rewound.</summary>
    private void ResetMamba1State()
    {
        if (!_m1) return;
        for (int i = 0; i < _m1ConvState!.Length; i++)
        {
            if (_m1ConvState[i] is null) continue;
            new Span<float>(_m1ConvState[i], (_m1Kernel - 1) * _m1Inner).Clear();
            new Span<float>(_m1SsmState![i], _m1Inner * _m1State).Clear();
        }
    }

    /// <summary>One token through the Mamba-1 mixer: <paramref name="input"/> is the normed hidden state [embDim];
    /// <paramref name="output"/> receives the mixer output [embDim] (before the residual add).</summary>
    private void Mamba1Step(int layer, float* input, float* output)
    {
        int inner = _m1Inner, state = _m1State, dtr = _m1DtRank;
        float eps = _hp.RmsNormEps;

        FusedMatVec(_m1Xz, _m1In![layer], input, 2 * inner, _embDim);
        float* x = _m1Xz;
        float* z = _m1Xz + inner;

        // Causal depthwise conv on x (+ bias), then SiLU; the history advances by one token.
        GdnKernels.CausalDepthwiseConv1dDecode(new ReadOnlySpan<float>(x, inner),
            new Span<float>(_m1ConvState![layer], (_m1Kernel - 1) * inner),
            new ReadOnlySpan<float>(_m1ConvW![layer], _m1Kernel * inner), new Span<float>(_m1Conv, inner), inner, _m1Kernel);
        for (int c = 0; c < inner; c++)
        {
            float v = _m1Conv[c] + _m1ConvB![layer][c];
            x[c] = v / (1f + MathF.Exp(-v));
        }

        // x_db = ssm_x · x, split into dt (dtr), B (state), C (state); RMS-normed.
        FusedMatVec(_m1Xdb, _m1X![layer], x, dtr + 2 * state, inner);
        for (int r = 0; r < dtr; r++) _m1Dtraw[r] = _m1Xdb[r];
        for (int k = 0; k < state; k++) { _m1Bv[k] = _m1Xdb[dtr + k]; _m1Cv[k] = _m1Xdb[dtr + state + k]; }
        FastNorm(_m1Dtraw, _m1Dtraw, _m1DtNorm![layer], null, dtr, eps);
        FastNorm(_m1Bv, _m1Bv, _m1BNorm![layer], null, state, eps);
        FastNorm(_m1Cv, _m1Cv, _m1CNorm![layer], null, state, eps);

        // dt = ssm_dt · dt + ssm_dt.bias (raw; the scan applies softplus).
        FusedMatVec(_m1DtBuf, _m1Dt![layer], _m1Dtraw, inner, dtr);
        for (int c = 0; c < inner; c++) _m1DtBuf[c] += _m1DtB![layer][c];

        // Selective scan, D skip, SiLU(z) gate, then ssm_out.
        Mamba1Kernels.SelectiveScan(new ReadOnlySpan<float>(x, inner), new ReadOnlySpan<float>(_m1DtBuf, inner),
            new ReadOnlySpan<float>(_m1A![layer], inner * state), new ReadOnlySpan<float>(_m1Bv, state),
            new ReadOnlySpan<float>(_m1Cv, state), new Span<float>(_m1SsmState![layer], inner * state),
            new Span<float>(_m1Y, inner), 1, inner, state);
        for (int c = 0; c < inner; c++)
        {
            float y = _m1Y[c] + x[c] * _m1D![layer][c];
            float zc = z[c];
            _m1Gated[c] = (zc / (1f + MathF.Exp(-zc))) * y;
        }
        FusedMatVec(output, _m1Out![layer], _m1Gated, _embDim, inner);
        StageCapture.Record("cpu", layer, StageCapture.Stages.OProj, new ReadOnlySpan<float>(output, _embDim));
    }
}
