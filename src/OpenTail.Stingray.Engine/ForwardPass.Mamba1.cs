using System;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Mamba-1 mixer for the recurrent layers of Jamba (llama.cpp <c>src/models/jamba.cpp</c> and <c>mamba-base.cpp</c> <c>build_mamba_layer</c>,
/// revision 36d818e16). Decode is the same mixer with one token; prefill runs it over the chunk: projections batched, conv and scan in token order.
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
        int inner = _m1Inner, state = _m1State, k1 = _m1Kernel - 1;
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
            // dt, B and C RMS norms: applied only when all three tensors exist (mamba-base.cpp build_mamba_layer). Jamba has them;
            // the pure Mamba checkpoints do not.
            bool bcNorms = _model.FindTensor($"blk.{i}.ssm_dt_norm.weight") is not null
                        && _model.FindTensor($"blk.{i}.ssm_b_norm.weight") is not null
                        && _model.FindTensor($"blk.{i}.ssm_c_norm.weight") is not null;
            _m1DtNorm[i] = bcNorms ? GetNormWeight(ResolveTensor($"blk.{i}.ssm_dt_norm.weight")) : null;
            _m1BNorm[i] = bcNorms ? GetNormWeight(ResolveTensor($"blk.{i}.ssm_b_norm.weight")) : null;
            _m1CNorm[i] = bcNorms ? GetNormWeight(ResolveTensor($"blk.{i}.ssm_c_norm.weight")) : null;
            _m1ConvState[i] = Alloc(k1 * inner);
            _m1SsmState[i] = Alloc(inner * state);
        }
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
        // One token is the batched mixer with n = 1. The golden's stepwise-vs-prefill check is bitwise equal (max |diff| 0),
        // so the decode step and the prefill trunk share one implementation.
        Mamba1Prefill(layer, input, output, 1);
        StageCapture.Record("cpu", layer, StageCapture.Stages.OProj, new ReadOnlySpan<float>(output, _embDim));
    }

    /// <summary>
    /// Batched Mamba-1 mixer for the prefill trunk: <paramref name="n"/> normed tokens (<paramref name="input"/>, [n, embDim])
    /// into <paramref name="output"/> ([n, embDim]). The four projections are batched over the chunk; the causal conv, the
    /// dt/B/C norms and the scan walk the tokens in order, so every token runs the operations of a one-token call
    /// (n = 1 is <see cref="Mamba1Step"/>, and the conv history and scan state carry across tokens exactly as they do there).
    /// </summary>
    private void Mamba1Prefill(int layer, float* input, float* output, int n)
    {
        int inner = _m1Inner, state = _m1State, dtr = _m1DtRank, kernel = _m1Kernel;
        int xdbDim = dtr + 2 * state;
        float eps = _hp.RmsNormEps;
        float* xz = Alloc(n * 2 * inner);       // [n, 2*inner]: x half then z half, per token
        float* x = Alloc(n * inner);            // conv + SiLU output, per token
        float* conv = Alloc(inner);             // one token's conv output (scratch)
        float* xdb = Alloc(n * xdbDim);
        float* dtraw = Alloc(n * dtr);
        float* bv = Alloc(n * state);
        float* cv = Alloc(n * state);
        float* dtBuf = Alloc(n * inner);
        float* y = Alloc(n * inner);
        float* gated = Alloc(n * inner);
        try
        {
            MatMulBatchedCached(xz, in _m1In![layer], input, n, 2 * inner, _embDim);

            // Causal depthwise conv + bias + SiLU on the x half, token by token: the history advances by one token per row.
            for (int t = 0; t < n; t++)
            {
                float* xzRow = xz + (long)t * 2 * inner;
                GdnKernels.CausalDepthwiseConv1dDecode(new ReadOnlySpan<float>(xzRow, inner),
                    new Span<float>(_m1ConvState![layer], (kernel - 1) * inner),
                    new ReadOnlySpan<float>(_m1ConvW![layer], kernel * inner), new Span<float>(conv, inner), inner, kernel);
                float* xRow = x + (long)t * inner;
                for (int c = 0; c < inner; c++)
                {
                    float v = conv[c] + _m1ConvB![layer][c];
                    xRow[c] = v / (1f + MathF.Exp(-v));
                }
            }

            // x_db = ssm_x . x, split per token into dt (dtr), B (state), C (state); each part RMS-normed.
            MatMulBatchedCached(xdb, in _m1X![layer], x, n, xdbDim, inner);
            for (int t = 0; t < n; t++)
            {
                float* row = xdb + (long)t * xdbDim;
                float* dt = dtraw + (long)t * dtr;
                float* b = bv + (long)t * state;
                float* c = cv + (long)t * state;
                for (int r = 0; r < dtr; r++) dt[r] = row[r];
                for (int k = 0; k < state; k++) { b[k] = row[dtr + k]; c[k] = row[dtr + state + k]; }
                if (_m1DtNorm![layer] is not null)
                {
                    FastNorm(dt, dt, _m1DtNorm[layer], null, dtr, eps);
                    FastNorm(b, b, _m1BNorm![layer], null, state, eps);
                    FastNorm(c, c, _m1CNorm![layer], null, state, eps);
                }
            }

            // dt = ssm_dt . dt + ssm_dt.bias (raw; the scan applies softplus).
            MatMulBatchedCached(dtBuf, in _m1Dt![layer], dtraw, n, inner, dtr);
            for (int t = 0; t < n; t++)
                for (int c = 0; c < inner; c++) dtBuf[(long)t * inner + c] += _m1DtB![layer][c];

            // Selective scan over the chunk in token order (the kernel walks tokens itself), then D skip and SiLU(z) gate.
            Mamba1Kernels.SelectiveScan(new ReadOnlySpan<float>(x, n * inner), new ReadOnlySpan<float>(dtBuf, n * inner),
                new ReadOnlySpan<float>(_m1A![layer], inner * state), new ReadOnlySpan<float>(bv, n * state),
                new ReadOnlySpan<float>(cv, n * state), new Span<float>(_m1SsmState![layer], inner * state),
                new Span<float>(y, n * inner), n, inner, state);
            for (int t = 0; t < n; t++)
            {
                float* xRow = x + (long)t * inner;
                float* zRow = xz + (long)t * 2 * inner + inner;
                float* yRow = y + (long)t * inner;
                float* gRow = gated + (long)t * inner;
                for (int c = 0; c < inner; c++)
                {
                    float yc = yRow[c] + xRow[c] * _m1D![layer][c];
                    float zc = zRow[c];
                    gRow[c] = (zc / (1f + MathF.Exp(-zc))) * yc;
                }
            }

            MatMulBatchedCached(output, in _m1Out![layer], gated, n, _embDim, inner);
        }
        finally
        {
            NativeMemory.Free(xz);
            NativeMemory.Free(x);
            NativeMemory.Free(conv);
            NativeMemory.Free(xdb);
            NativeMemory.Free(dtraw);
            NativeMemory.Free(bv);
            NativeMemory.Free(cv);
            NativeMemory.Free(dtBuf);
            NativeMemory.Free(y);
            NativeMemory.Free(gated);
        }
    }
}
