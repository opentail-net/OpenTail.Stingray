using System.Runtime.CompilerServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

public sealed unsafe partial class ForwardPass
{
    /// <summary>
    /// Batched dense (non-MoE) FFN for <paramref name="tokens"/> tokens. It reads <paramref name="ffnIn"/> (the normed
    /// hidden states) and leaves the FFN output in <paramref name="ffnIn"/>. The prefill path (<c>PrefillCore</c>) and the
    /// embedding batch path (<c>EmbedBatch</c>) both call it, so the bias placement and the activation cannot drift apart
    /// again: the two copies had already diverged before this extraction (the embedding path dropped the
    /// gated-FFN biases; its MoE layers threw on ParallelDenseMoe models, which are now excluded from batching). Ungated xIELU, ReLU² and GELU: the up bias goes before the activation,
    /// the down bias after the down matmul. Gated FFN: gate and up biases before the activation, the down bias after.
    /// The body is the former <c>PrefillCore</c> copy moved verbatim (identifiers renamed); the output is byte-identical.
    /// </summary>
    /// <summary>
    /// The per-layer FFN of the generic decoder: MoE on the layers <see cref="IsMoeLayer"/> selects (leading dense
    /// blocks of a MoE model are dense), dense otherwise. The decode paths call this; the batched-IO sequential
    /// path still uses the model-level flag (see <c>ForwardPass.BatchedIO.cs</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void FfnBlock(int layer)
    {
        if (IsMoeLayer(layer)) MoeFfn(layer);
        else DenseFfn(layer);
    }
    private void DenseFfnBatched(int layer, float* ffnIn, float* ffnUp, float* ffnGate, int tokens)
    {
        if (_wGate[layer].DataPtr is null)
        {
            // Apertus/GPT-NeoX: no ffn_gate tensor — plain up -> activation -> down.
            MatMulBatchedCached(ffnUp, in _wUp[layer], ffnIn, tokens, _intermDim, _embDim);
            if (_xieluAlphaN is not null)
            {
                for (int n = 0; n < tokens; n++)
                    SimdKernels.XieluInPlace(ffnUp + (long)n * _intermDim, _intermDim,
                        _xieluAlphaN![layer], _xieluAlphaP![layer], _xieluBeta![layer], _xieluEps![layer]);
                MatMulBatchedCached(ffnIn, in _wDown[layer], ffnUp, tokens, _embDim, _intermDim);
            }
            else if (_usesReluSquared)
            {
                // JAIS-2: biased ReLU-squared — same bias placement as GELU below.
                for (int n = 0; n < tokens; n++)
                {
                    float* up = ffnUp + (long)n * _intermDim;
                    if (_hasFfnBias && _bFfnUp is not null)
                        SimdKernels.AddInPlace(up, _bFfnUp[layer], _intermDim);
                    SimdKernels.ReluSqrInPlace(up, _intermDim);
                }
                MatMulBatchedCached(ffnIn, in _wDown[layer], ffnUp, tokens, _embDim, _intermDim);
                if (_hasFfnBias && _bFfnDown is not null)
                {
                    for (int n = 0; n < tokens; n++)
                        SimdKernels.AddInPlace(ffnIn + (long)n * _embDim, _bFfnDown[layer], _embDim);
                }
            }
            else
            {
                // GPT-NeoX: biased GELU — up bias goes INSIDE the activation
                // (gelu(Wx + b), not gelu(Wx) + b), down bias after.
                for (int n = 0; n < tokens; n++)
                {
                    float* up = ffnUp + (long)n * _intermDim;
                    if (_hasFfnBias && _bFfnUp is not null)
                        SimdKernels.AddInPlace(up, _bFfnUp[layer], _intermDim);
                    SimdKernels.GeluInPlace(up, _intermDim);
                }
                MatMulBatchedCached(ffnIn, in _wDown[layer], ffnUp, tokens, _embDim, _intermDim);
                if (_hasFfnBias && _bFfnDown is not null)
                {
                    for (int n = 0; n < tokens; n++)
                        SimdKernels.AddInPlace(ffnIn + (long)n * _embDim, _bFfnDown[layer], _embDim);
                }
            }
        }
        else
        {
            MatMulBatchedDualCached(ffnGate, in _wGate[layer], ffnUp, in _wUp[layer], ffnIn, tokens, _intermDim, _embDim);

            // Gated FFN with biases (jais): bias goes before the activation.
            if (_hasFfnBias)
            {
                for (int n = 0; n < tokens; n++)
                {
                    if (_bFfnGate is not null && _bFfnGate[layer] != null)
                        SimdKernels.AddInPlace(ffnGate + (long)n * _intermDim, _bFfnGate[layer], _intermDim);
                    if (_bFfnUp is not null && _bFfnUp[layer] != null)
                        SimdKernels.AddInPlace(ffnUp + (long)n * _intermDim, _bFfnUp[layer], _intermDim);
                }
            }

            if (_hp.FfnActivation == FfnActivation.GeluApprox)
            {
                for (int n = 0; n < tokens; n++)
                {
                    float* g = ffnGate + (long)n * _intermDim;
                    float* u = ffnUp + (long)n * _intermDim;
                    SimdKernels.GeluTanhMul(g, u, g, _intermDim);
                }
            }
            else
            {
                // Per-token SiLU(gate) * up
                for (int n = 0; n < tokens; n++)
                    SimdKernels.SiLuMul(ffnGate + (long)n * _intermDim,
                        ffnUp + (long)n * _intermDim, _intermDim);
            }

            MatMulBatchedCached(ffnIn, in _wDown[layer], ffnGate, tokens, _embDim, _intermDim);
            if (_hasFfnBias && _bFfnDown is not null && _bFfnDown[layer] != null)
            {
                for (int n = 0; n < tokens; n++)
                    SimdKernels.AddInPlace(ffnIn + (long)n * _embDim, _bFfnDown[layer], _embDim);
            }
        }
    }
}
