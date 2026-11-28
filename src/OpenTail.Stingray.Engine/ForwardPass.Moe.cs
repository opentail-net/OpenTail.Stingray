
namespace OpenTail.Stingray.Engine;

// Part of ForwardPass (see ForwardPass.cs for the type summary). Feed-forward: DenseFfn and the
// MoE FFN family (MoeFfn, batched MoeFfnBatched, expert-slot matvec helpers, top-k routing).
public sealed unsafe partial class ForwardPass
{
    // ================================================================
    //  Dense FFN (non-MoE)
    // ================================================================

    /// <summary>
    /// The layer input (before the attention norm), kept for routers that read it (<c>ModelGraph.MoeRouterFromLayerInput</c>, SmallThinker).
    /// Null unless that flag is set for a MoE model; filled at each layer start in the decode loop.
    /// </summary>
    private float* _layerInputMoe;

    private void DenseFfn(int layer)
    {
        // Apertus/GPT-NeoX: no ffn_gate tensor — plain up -> activation -> down, no gate
        // multiply. Apertus uses xIELU (unbiased); GPT-NeoX uses biased GELU (up bias goes
        // INSIDE the activation — gelu(Wx + b), not gelu(Wx) + b — down bias after).
        if (_wGate[layer].DataPtr is null)
        {
            FusedMatVec(_ffnUp, _wUp[layer], _normBuf, _intermDim, _embDim);
            if (_xieluAlphaN is not null)
            {
                SimdKernels.XieluInPlace(_ffnUp, _intermDim,
                    _xieluAlphaN![layer], _xieluAlphaP![layer], _xieluBeta![layer], _xieluEps![layer]);
            }
            else if (_usesReluSquared)
            {
                if (_hasFfnBias && _bFfnUp is not null)
                    SimdKernels.AddInPlace(_ffnUp, _bFfnUp[layer], _intermDim);
                SimdKernels.ReluSqrInPlace(_ffnUp, _intermDim);
            }
            else
            {
                if (_hasFfnBias && _bFfnUp is not null)
                    SimdKernels.AddInPlace(_ffnUp, _bFfnUp[layer], _intermDim);
                SimdKernels.GeluInPlace(_ffnUp, _intermDim);
            }
            FusedMatVec(_hidden, _wDown[layer], _ffnUp, _embDim, _intermDim);
            if (_hasFfnBias && _bFfnDown is not null)
                SimdKernels.AddInPlace(_hidden, _bFfnDown[layer], _embDim);
            return;
        }

        bool prof = DecodeProfileTimers.Enabled;
        long fp0 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (SimdKernels.DecodeUsesGemm && SimdKernels.Q8PrefillEnabled)
            MatMulBatchedDualCached(_ffnGate, in _wGate[layer], _ffnUp, in _wUp[layer], _normBuf, 1, _intermDim, _embDim);
        else
            SimdKernels.MatVecDual(_ffnGate, _wGate[layer].DataPtr, _ffnUp, _wUp[layer].DataPtr,
                _normBuf, _intermDim, _embDim, _wGate[layer].DType, _wUp[layer].DType);
        long fp1 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        // Gated FFN with biases (jais): act(Wg x + bg) * (Wu x + bu), then Wd h + bd.
        if (_hasFfnBias)
        {
            if (_bFfnGate is not null && _bFfnGate[layer] != null) SimdKernels.AddInPlace(_ffnGate, _bFfnGate[layer], _intermDim);
            if (_bFfnUp is not null && _bFfnUp[layer] != null) SimdKernels.AddInPlace(_ffnUp, _bFfnUp[layer], _intermDim);
        }
        if (_hp.FfnActivation == FfnActivation.GeluApprox)
            SimdKernels.GeluTanhMul(_ffnGate, _ffnUp, _ffnGate, _intermDim);
        else
            SimdKernels.SiLuMul(_ffnGate, _ffnUp, _intermDim);
        long fp2 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        FusedMatVec(_hidden, _wDown[layer], _ffnGate, _embDim, _intermDim);
        if (prof)
        {
            long fp3 = System.Diagnostics.Stopwatch.GetTimestamp();
            DecodeProfileTimers.AddFfnPart(0, fp1 - fp0);
            DecodeProfileTimers.AddFfnPart(1, fp2 - fp1);
            DecodeProfileTimers.AddFfnPart(2, fp3 - fp2);
        }
        if (_hasFfnBias && _bFfnDown is not null && _bFfnDown[layer] != null)
            SimdKernels.AddInPlace(_hidden, _bFfnDown[layer], _embDim);
    }

    // ================================================================
    //  MoE FFN (Mixture of Experts)
    // ================================================================

    private void MoeFfn(int layer)
    {
        if (_hp.ParallelDenseMoe)
        {
            Gemma4ParallelFfn(layer);
            return;
        }

        int numExperts = _hp.NumExperts;
        int numActive = _hp.NumActiveExperts;
        int expertDim = _hp.ExpertIntermediateDim;

        // Step 1: Router — compute expert logits and select top-k
        long pt0 = MoePhaseTiming.Now();
        FusedMatVec(_routerLogits, _wGateInp![layer], _layerInputMoe != null ? _layerInputMoe : _normBuf, numExperts, _embDim);
        StageCapture.Record("cpu", layer, StageCapture.Stages.Router, new ReadOnlySpan<float>(_routerLogits, numExperts));

        Span<int> selectedExperts = stackalloc int[numActive];
        Span<float> expertWeights = stackalloc float[numActive];
        RouteExperts(layer, _routerLogits, numExperts, selectedExperts, expertWeights);
        long pt1 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.Router, pt1 - pt0);

        if (_traceRouters && (_traceRouterPos < 0 || _traceRouterPos == _currentPos))
        {
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            var sb = new System.Text.StringBuilder(512);
            sb.Append("[router pos=").Append(_currentPos).Append(" L").Append(layer).Append(']');
            float wsum = 0;
            for (int i = 0; i < numActive; i++)
            {
                sb.Append(' ').Append(selectedExperts[i]).Append('=')
                  .Append(expertWeights[i].ToString("F4", inv));
                wsum += expertWeights[i];
            }
            sb.Append(" sum=").Append(wsum.ToString("F4", inv));

            // docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461 entry, external-consultation follow-up):
            // top-k boundary margin -- the gap between the LEAST-confident SELECTED expert and the
            // MOST-confident NOT-selected one. _routerLogits holds post-softmax probabilities at
            // this point (softmax applied above, before SelectTopK). A tiny margin here is exactly
            // the condition under which a small upstream numerical difference can flip which expert
            // set gets selected -- the mechanism the external consultation's route-replay experiment
            // was designed to test.
            float minSelected = float.MaxValue;
            for (int i = 0; i < numActive; i++)
                if (_routerLogits[selectedExperts[i]] < minSelected) minSelected = _routerLogits[selectedExperts[i]];
            float maxUnselected = float.MinValue;
            for (int e = 0; e < numExperts; e++)
            {
                bool selected = false;
                for (int i = 0; i < numActive; i++)
                    if (selectedExperts[i] == e) { selected = true; break; }
                if (!selected && _routerLogits[e] > maxUnselected) maxUnselected = _routerLogits[e];
            }
            sb.Append(" margin=").Append((minSelected - maxUnselected).ToString("F6", inv));

            Console.Error.WriteLine(sb.ToString());
        }

        // Step 2: Shared expert (runs on every token if present)
        // Shared expert width is its own tensor's (n_shared x expert dim), not ExpertIntermediateDim.
        if (_hp.HasSharedExpert)
        {
            if (_wGateShexp![layer].DataPtr is null)
            {
                // Non-gated shared expert (Nemotron-3.5): down(relu²(up x)) on the full-width normalised input.
                FusedMatVec(_expertUp, _wUpShexp![layer], _normBuf, _sharedExpertDim, _embDim);
                SimdKernels.ReluSqrInPlace(_expertUp, _sharedExpertDim);
                FusedMatVec(_sharedOut, _wDownShexp![layer], _expertUp, _embDim, _sharedExpertDim);
            }
            else
            {
                SimdKernels.MatVecDual(_expertGate, _wGateShexp[layer].DataPtr, _expertUp, _wUpShexp![layer].DataPtr,
                    _normBuf, _sharedExpertDim, _embDim, _wGateShexp[layer].DType, _wUpShexp[layer].DType);
                SimdKernels.SiLuMul(_expertGate, _expertUp, _sharedExpertDim);
                FusedMatVec(_sharedOut, _wDownShexp![layer], _expertGate, _embDim, _sharedExpertDim);
            }
            if (_wGateInpShexp is not null)
                ScaleBySharedGate(_sharedOut, _normBuf, _wGateInpShexp[layer]);
            StageCapture.Record("cpu", layer, StageCapture.Stages.SharedExpert, new ReadOnlySpan<float>(_sharedOut, _embDim));
        }

        long pt2 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.SharedExpert, pt2 - pt1);
        // Step 3: Selected expert(s) — 2-sweep folded execution when enabled and every expert dtype
        // has a float-input row dot (DispatchDot); otherwise the per-expert sequential loop.
        // The folded path is gated-SiLU only: non-gated (Nemotron-3.5 ReLU²) and latent experts use the sequential loop below.
        bool gatedExperts = _wGateExps![layer].DataPtr is not null;
        // The folded path is gated-SiLU only, so gated-ReLU experts (SmallThinker) take the sequential loop below.
        if (MoeFoldedDecodeEnabled && gatedExperts && _latentDim == 0 && !_hp.ExpertGatedRelu
            && IsFoldedDotDType(_wGateExps[layer].DType) && IsFoldedDotDType(_wUpExps![layer].DType)
            && IsFoldedDotDType(_wDownExps![layer].DType))
        {
            MoeFfnFolded(
                _wGateExps[layer], _wUpExps[layer], _wDownExps[layer],
                selectedExperts, expertWeights, numActive, expertDim,
                _normBuf, _hidden);
        }
        else
        {
            // Latent MoE (Nemotron-3.5): experts read ffn_latent_down(normBuf) and write the latent sum; ffn_latent_up
            // projects it back to embDim after the loop. Without a latent projection the experts read normBuf directly.
            bool latent = _latentDim > 0;
            float* expertIn = latent ? _latentIn : _normBuf;
            int expertInDim = latent ? _latentDim : _embDim;
            float* expertOut = latent ? _latentOut : _hidden;
            int expertOutDim = latent ? _latentDim : _embDim;
            if (latent)
                FusedMatVec(_latentIn, _wLatentDown![layer], _normBuf, _latentDim, _embDim);
            new Span<float>(expertOut, expertOutDim).Clear();
            for (int k = 0; k < numActive; k++)
            {
                int expertIdx = selectedExperts[k];
                float weight = expertWeights[k];
                float* act;
                if (gatedExperts)
                {
                    ExpertMatVecDual(_expertGate, _wGateExps![layer], _expertUp, _wUpExps![layer],
                        expertIdx, expertDim, expertInDim, expertIn);
                    if (_hp.UseSigmoidGating)
                    {
                        // Llama-4: apply sigmoid weight before FFN (scale gate/up ≡ scaling input)
                        SimdKernels.ScaleInPlace(_expertGate, weight, expertDim);
                        SimdKernels.ScaleInPlace(_expertUp, weight, expertDim);
                        weight = 1.0f;
                    }
                    if (_hp.ExpertGatedRelu) SimdKernels.ReluMul(_expertGate, _expertUp, expertDim);
                    else SimdKernels.SiLuMul(_expertGate, _expertUp, expertDim);
                    act = _expertGate;
                }
                else
                {
                    // Non-gated experts (Nemotron-3.5): down(relu²(up x)).
                    ExpertMatVec(_expertUp, _wUpExps![layer], expertIdx, expertDim, expertInDim, expertIn);
                    if (_hp.UseSigmoidGating)
                    {
                        SimdKernels.ScaleInPlace(_expertUp, weight, expertDim);
                        weight = 1.0f;
                    }
                    SimdKernels.ReluSqrInPlace(_expertUp, expertDim);
                    act = _expertUp;
                }
                ExpertMatVecDown(expertOut, _wDownExps![layer], expertIdx, expertOutDim, expertDim, act, weight);
            }
            if (latent)
                FusedMatVec(_hidden, _wLatentUp![layer], _latentOut, _embDim, _latentDim);
        }

        long pt3 = MoePhaseTiming.Now();
        StageCapture.Record("cpu", layer, StageCapture.Stages.MoeOut, new ReadOnlySpan<float>(_hidden, _embDim));
        // Step 4: Add shared expert output
        if (_hp.HasSharedExpert)
            SimdKernels.AddInPlace(_hidden, _sharedOut, _embDim);
        if (MoePhaseTiming.Enabled)
        {
            long pt4 = MoePhaseTiming.Now();
            if (!(IsFoldedDotDType(_wGateExps![layer].DType) && IsFoldedDotDType(_wUpExps![layer].DType) && IsFoldedDotDType(_wDownExps![layer].DType)))
                MoePhaseTiming.Add(MoePhaseTiming.SequentialExperts, pt3 - pt2);
            MoePhaseTiming.Add(MoePhaseTiming.Total, pt4 - pt0);
        }
    }

    /// <summary>
    /// Gemma 4 26B-A4B feed-forward for one token: the dense FFN and the routed experts both read the post-attention residual (<c>_residual</c>),
    /// each output is normalised on its own, and the sum is left in <c>_hidden</c> for the caller's <c>post_ffw_norm</c>, residual add and layer
    /// output scale. On entry <c>_normBuf</c> holds <c>ffn_norm(residual)</c>.
    /// dense = post_ffw_norm_1(DenseFfn(ffn_norm(h)));
    /// router = softmax(W_gate_inp * (PureRmsNorm(h) / sqrt(d) * ffn_gate_inp.scale)), top-k of the probabilities, NOT renormalised (renormalising
    /// moved the per-token NLL away from llama.cpp b10306, 2026-11-03: correlation 0.976 to 0.869);
    /// moe = post_ffw_norm_2(sum_k w_k * down_scale[e_k] * Down_e(GeluTanh(gate_e) * up_e) over pre_ffw_norm_2(h)), with gate and up the two halves of
    /// the fused <c>ffn_gate_up_exps</c> row block.
    /// </summary>
    private void Gemma4ParallelFfn(int layer)
    {
        int numExperts = _hp.NumExperts;
        int numActive = _hp.NumActiveExperts;
        int expertDim = _hp.ExpertIntermediateDim;

        DenseFfn(layer);
        FastRmsNorm(_g4Dense, _hidden, GetNormWeight(_postFfwNorm1![layer]), _embDim, _postNormEps);

        SimdKernels.PureRmsNorm(_g4RouterIn, _residual, _embDim, _hp.RmsNormEps);
        float invSqrtD = 1f / MathF.Sqrt(_embDim);
        float* routerScale = _routerScale![layer];
        for (int d = 0; d < _embDim; d++) _g4RouterIn[d] *= invSqrtD * routerScale[d];
        FusedMatVec(_routerLogits, _wGateInp![layer], _g4RouterIn, numExperts, _embDim);

        Span<int> selected = stackalloc int[numActive];
        Span<float> weights = stackalloc float[numActive];
        RouteExperts(layer, _routerLogits, numExperts, selected, weights);

        FastRmsNorm(_normBuf, _residual, GetNormWeight(_preFfwNorm2![layer]), _embDim, _hp.RmsNormEps);
        new Span<float>(_hidden, _embDim).Clear();
        float* downScale = _expertDownScale![layer];
        for (int k = 0; k < numActive; k++)
        {
            int e = selected[k];
            ExpertMatVec(_g4GateUp, _wGateUpExps![layer], e, 2 * expertDim, _embDim, _normBuf);
            SimdKernels.GeluTanhMul(_g4GateUp, _g4GateUp + expertDim, _expertGate, expertDim);
            ExpertMatVecDown(_hidden, _wDownExps![layer], e, _embDim, expertDim, _expertGate, weights[k] * downScale[e]);
        }
        FastRmsNorm(_hidden, _hidden, GetNormWeight(_postFfwNorm2![layer]), _embDim, _postNormEps);
        SimdKernels.AddInPlace(_hidden, _g4Dense, _embDim);
    }

    /// <summary>
    /// Folded 2-sweep decode for routed experts: Phase A runs gate+up for all
    /// <paramref name="numActive"/> experts in a single <see cref="Parallel.For"/> sweep
    /// across (numActive × expertDim) rows; Phase B runs the weighted down accumulate
    /// across <see cref="_embDim"/> output rows with the inner k-loop inlined.
    /// Mirrors <c>HybridGdnForwardPass.MoeFfnCore</c>'s routed-expert section.
    /// </summary>
    private void MoeFfnFolded(
        in TensorRef gateExps, in TensorRef upExps, in TensorRef downExps,
        Span<int> selectedExperts, Span<float> expertWeights,
        int numActive, int expertDim,
        float* normIn, float* hiddenOut)
    {
        int bprG = RowBytes(gateExps.DType, _embDim);
        int bprU = RowBytes(upExps.DType,   _embDim);
        int bprD = RowBytes(downExps.DType,  expertDim);

        // Stash stack spans in native pointers so Parallel.For workers can read
        // them without capturing the span. The stack frame stays live for the
        // duration of both Parallel.For calls (both are synchronous).
        int* sePtr = stackalloc int[numActive];
        float* ewPtr = stackalloc float[numActive];
        for (int i = 0; i < numActive; i++)
        {
            sePtr[i] = selectedExperts[i];
            ewPtr[i] = expertWeights[i];
        }

        byte* gateP  = gateExps.DataPtr;
        byte* upP    = upExps.DataPtr;
        byte* downP  = downExps.DataPtr;
        DType gateDt = gateExps.DType;
        DType upDt   = upExps.DType;
        DType downDt = downExps.DType;
        float* gateAll   = _expertGateAll;
        float* upAll     = _expertUpAll;
        float* normBuf   = normIn;
        int embDimL    = _embDim;
        int expertDimL = expertDim;
        int numActiveL = numActive;
        int bprGL = bprG, bprUL = bprU, bprDL = bprD;
        bool sigGating = _hp.UseSigmoidGating;

        // Activations are quantized exactly as SimdKernels.MatVec quantizes them for each dtype
        // (Q4_K -> Q8_KS, Q3_K/Q6_K -> Q8_K, Q8_0 -> Q8_0; Q5_K stays F32 unless STINGRAY_Q5K_DECODE_Q8K; F32 stays F32), once per input
        // row, so folded decode is bit-identical to per-expert MatVec and to the batched MoE
        // prefill's per-token tier — and matches ggml, which quantizes activations the same way.
        // (The first version of this path dotted F32 activations, silently diverging from both.)
        byte* gateAct = stackalloc byte[Math.Max(1, ActScratchBytes(gateDt, embDimL))];
        byte* upActOwn = stackalloc byte[upDt == gateDt ? 1 : Math.Max(1, ActScratchBytes(upDt, embDimL))];
        byte* upAct = upDt == gateDt ? gateAct : upActOwn;
        long ft0 = MoePhaseTiming.Now();
        QuantizeAct(gateDt, normBuf, embDimL, gateAct);
        if (upDt != gateDt) QuantizeAct(upDt, normBuf, embDimL, upAct);
        long ft1 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.ActQuantA, ft1 - ft0);

        // Phase A: gate + up rows for all (k, r) pairs in one parallel sweep.
        // A11/A3: Q4_K rows go two at a time through the 2-row kernel, bit-identical per row to the 1-row kernel
        // (DotQ4K2RowBitIdentityTests), so every gate and up value is unchanged. Other dtypes keep one row per dot.
        // The per-row loop remains the fallback for an odd expert width.
        if ((expertDimL & 1) == 0)
        {
            int pairsA = expertDimL / 2;
            SimdKernels.ParallelForCapped(0, numActiveL * pairsA, item =>
            {
                int k = item / pairsA;
                int r = 2 * (item - k * pairsA);
                int ei = sePtr[k];
                int idx = k * expertDimL + r;
                long rowG = (long)ei * expertDimL * bprGL + (long)r * bprGL;
                long rowU = (long)ei * expertDimL * bprUL + (long)r * bprUL;
                if (gateDt == DType.Q4_K)
                {
                    SimdKernels.DotQ4K_Q8KS_2Row(gateP + rowG, gateP + rowG + bprGL, gateAct, embDimL, out float g0, out float g1);
                    gateAll[idx] = g0; gateAll[idx + 1] = g1;
                }
                else
                {
                    gateAll[idx]     = DispatchDot(gateP + rowG, normBuf, gateAct, embDimL, gateDt);
                    gateAll[idx + 1] = DispatchDot(gateP + rowG + bprGL, normBuf, gateAct, embDimL, gateDt);
                }
                if (upDt == DType.Q4_K)
                {
                    SimdKernels.DotQ4K_Q8KS_2Row(upP + rowU, upP + rowU + bprUL, upAct, embDimL, out float u0, out float u1);
                    upAll[idx] = u0; upAll[idx + 1] = u1;
                }
                else
                {
                    upAll[idx]     = DispatchDot(upP + rowU, normBuf, upAct, embDimL, upDt);
                    upAll[idx + 1] = DispatchDot(upP + rowU + bprUL, normBuf, upAct, embDimL, upDt);
                }
            });
        }
        else
        {
            SimdKernels.ParallelForCapped(0, numActiveL * expertDimL, idx =>
            {
                int k = idx / expertDimL;
                int r = idx % expertDimL;
                int ei = sePtr[k];
                long offG = (long)ei * expertDimL * bprGL + (long)r * bprGL;
                long offU = (long)ei * expertDimL * bprUL + (long)r * bprUL;
                gateAll[idx] = DispatchDot(gateP + offG, normBuf, gateAct, embDimL, gateDt);
                upAll[idx]   = DispatchDot(upP   + offU, normBuf, upAct, embDimL, upDt);
            });
        }

        long ft2 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.SweepA, ft2 - ft1);
        if (MoePhaseTiming.Enabled)
        {
            long e0 = MoePhaseTiming.Now();
            SimdKernels.ParallelForCapped(0, numActiveL * expertDimL, idx => { });
            MoePhaseTiming.Add(MoePhaseTiming.EmptyA, MoePhaseTiming.Now() - e0);
        }
        long ft3 = MoePhaseTiming.Now();

        // Llama-4 sigmoid weighting scales gate/up BEFORE SiLuMul (scales input),
        // weight baked in; the down phase then uses weight = 1.
        if (sigGating)
        {
            for (int k = 0; k < numActiveL; k++)
            {
                float w = ewPtr[k];
                SimdKernels.ScaleInPlace(gateAll + (long)k * expertDimL, w, expertDimL);
                SimdKernels.ScaleInPlace(upAll   + (long)k * expertDimL, w, expertDimL);
            }
        }

        // Fused SiLuMul over all (numActive × expertDim) floats in one pass.
        SimdKernels.SiLuMul(gateAll, upAll, numActiveL * expertDimL);
        long ft4 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.SiLuMul, ft4 - ft3);

        // Phase B: down × weight, accumulated across all k experts into hiddenOut.
        // Reduction is in TOP-K SLOT ORDER (k=0, 1, …) matching MoeFfn's sequential
        // loop, so the result is bit-identical to the per-expert sequential path
        // when Q8 quantisation is off — same invariant as MoeFfnBatched phase 4.
        new Span<float>(hiddenOut, embDimL).Clear();
        // Each expert's down input (its SiLU(gate)*up row) is quantized once, like MatVec would.
        bool fma = System.Runtime.Intrinsics.X86.Fma.IsSupported && embDimL >= 8;
        int downActBytes = ActScratchBytes(downDt, expertDimL);
        byte* downAct = stackalloc byte[Math.Max(1, downActBytes * numActiveL)];
        for (int k = 0; k < numActiveL; k++)
            QuantizeAct(downDt, gateAll + (long)k * expertDimL, expertDimL, downAct + (long)k * downActBytes);
        long ft5 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.ActQuantB, ft5 - ft4);
        // The per-row loop is kept as the fallback for shapes the dots buffer does not cover (more active experts than the
        // model declares, or an odd output width, which the row-pair split cannot take).
        if (numActiveL > _hp.NumActiveExperts || (embDimL & 1) != 0)
        {
            SimdKernels.ParallelForCapped(0, embDimL, r =>
            {
                float sum = 0f;
                for (int k = 0; k < numActiveL; k++)
                {
                    int ei = sePtr[k];
                    float w = sigGating ? 1f : ewPtr[k];
                    long offD = (long)ei * embDimL * bprDL + (long)r * bprDL;
                    float d = DispatchDot(downP + offD, gateAll + (long)k * expertDimL,
                                          downAct + (long)k * downActBytes, expertDimL, downDt);
                    // Same rounding as WeightedAddInPlace (the per-expert and batched paths): fused
                    // multiply-add where FMA exists, so the three MoE paths stay bit-identical.
                    sum = fma ? MathF.FusedMultiplyAdd(w, d, sum) : sum + w * d;
                }
                hiddenOut[r] = sum;
            });
        }
        else
        {
            // A3: the per-row dots first, as one parallel region over (expert, row pair), then the reduction over k in
            // top-k slot order. Each row sees the same dot values and the same FMA order as the loop above; Q4_K takes the
            // 2-row kernel, which is bit-identical per row (DotQ4K2RowBitIdentityTests). Reading each expert's down rows in
            // one contiguous stream is the point: the old loop touched all eight experts for every row.
            float* dots = _moeDownDots;
            int pairs = embDimL / 2;
            SimdKernels.ParallelForCapped(0, numActiveL * pairs, item =>
            {
                int k = item / pairs;
                int r = 2 * (item - k * pairs);
                byte* expertDown = downP + (long)sePtr[k] * embDimL * bprDL;
                byte* act = downAct + (long)k * downActBytes;
                float* outK = dots + (long)k * embDimL;
                if (downDt == DType.Q4_K)
                {
                    SimdKernels.DotQ4K_Q8KS_2Row(expertDown + (long)r * bprDL, expertDown + (long)(r + 1) * bprDL, act, expertDimL,
                                     out float d0, out float d1);
                    outK[r] = d0; outK[r + 1] = d1;
                }
                else
                {
                    float* input = gateAll + (long)k * expertDimL;
                    outK[r] = DispatchDot(expertDown + (long)r * bprDL, input, act, expertDimL, downDt);
                    outK[r + 1] = DispatchDot(expertDown + (long)(r + 1) * bprDL, input, act, expertDimL, downDt);
                }
            });
            for (int r = 0; r < embDimL; r++)
            {
                float sum = 0f;
                for (int k = 0; k < numActiveL; k++)
                {
                    float w = sigGating ? 1f : ewPtr[k];
                    float d = dots[(long)k * embDimL + r];
                    sum = fma ? MathF.FusedMultiplyAdd(w, d, sum) : sum + w * d;
                }
                hiddenOut[r] = sum;
            }
        }
        long ft6 = MoePhaseTiming.Now();
        MoePhaseTiming.Add(MoePhaseTiming.SweepB, ft6 - ft5);
        if (MoePhaseTiming.Enabled)
        {
            long e1 = MoePhaseTiming.Now();
            SimdKernels.ParallelForCapped(0, embDimL, r => { });
            MoePhaseTiming.Add(MoePhaseTiming.EmptyB, MoePhaseTiming.Now() - e1);
        }
    }

    // ParallelOptions for the routed-MoE sweeps. Pinning to the kernels' thread cap avoids
    // the ThreadPool oversubscription that would otherwise add workers when these
    // short-but-heavy parallel loops fire back-to-back per layer.
    private static readonly ParallelOptions s_moeParallelOpts = new()
    {
        MaxDegreeOfParallelism = SimdKernels.CpuThreads
    };

    private static bool IsFoldedDotDType(DType dtype) =>
        dtype is DType.IQ4_NL or DType.Q2_K or DType.Q3_K or DType.Q4_K or DType.Q5_0 or DType.Q5_K or DType.Q6_K or DType.Q8_0 or DType.Float32;

    // Activation quantization per weight dtype, mirroring what SimdKernels.MatVec does internally
    // (MatVecQ4K -> Q8_KS, MatVecQ3K/MatVecQ6K -> Q8_K, MatVecQ8_0/MatVecIq4Nl -> Q8_0; Q5_K/F32 use F32).
    private static int ActScratchBytes(DType dtype, int cols) => dtype switch
    {
        DType.Q4_K => SimdKernels.Q8KSScratchBytes(cols),
        DType.Q2_K or DType.Q3_K or DType.Q6_K => SimdKernels.Q8KScratchBytes(cols),
        DType.Q5_0 or DType.Q8_0 or DType.IQ4_NL => SimdKernels.Q8_0ScratchBytes(cols),
        DType.Q5_K when SimdKernels.Q5KDecodeQ8KActivations => SimdKernels.Q8KScratchBytes(cols),
        _ => 0,
    };

    private static void QuantizeAct(DType dtype, float* input, int cols, byte* scratch)
    {
        switch (dtype)
        {
            case DType.Q4_K: SimdKernels.QuantizeRowToQ8KS(input, cols, scratch); break;
            case DType.Q2_K or DType.Q3_K or DType.Q6_K: SimdKernels.QuantizeRowToQ8K(input, cols, scratch); break;
            case DType.Q5_0 or DType.Q8_0 or DType.IQ4_NL: SimdKernels.QuantizeRowToQ8_0(input, cols, scratch); break;
            case DType.Q5_K when SimdKernels.Q5KDecodeQ8KActivations: SimdKernels.QuantizeRowToQ8K(input, cols, scratch); break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DispatchDot(byte* row, float* input, byte* act, int cols, DType dtype) =>
        dtype switch
        {
            DType.Q2_K    => SimdKernels.DotQ2K_Q8K(row, act, cols),
            DType.Q3_K    => SimdKernels.DotQ3K_Q8K(row, act, cols),
            DType.Q5_0    => SimdKernels.DotQ5_0_Q8_0(row, act, cols),
            DType.Q4_K    => SimdKernels.DotQ4K_Q8KS(row, act, cols),
            DType.Q5_K    => SimdKernels.Q5KDecodeQ8KActivations
                ? SimdKernels.DotQ5K_Q8K(row, act, cols)
                : SimdKernels.DotQ5K(row, input, cols),
            DType.Q6_K    => SimdKernels.DotQ6K_Q8K(row, act, cols),
            DType.Q8_0    => SimdKernels.DotQ8_0_Q8_0(row, act, cols),
            DType.IQ4_NL  => SimdKernels.DotIq4Nl_Q8_0(row, act, cols),
            DType.Float32 => SimdKernels.DotF32((float*)row, input, cols),
            _ => throw new NotSupportedException($"Routed expert dtype {dtype} not supported in folded decode path"),
        };

    /// <summary>
    /// Master switch for the folded MoE decode path (2-sweep fused gate/up and inlined down accumulate).
    /// Default is true. When false, routed experts fall back to sequential per-expert MatVec.
    /// Settable so parity and equivalence tests can compare folded and sequential decode within one process.
    /// </summary>
    public static bool MoeFoldedDecodeEnabled { get; set; } = true;    /// <summary>
    /// Master switch for the batched MoE prefill FFN. Set <c>STINGRAY_MOE_BATCHED_PREFILL=0</c>
    /// to force MoE prompts back onto the per-token sequential trunk. Settable so parity tests can
    /// run both arms in one process (the sequential arm is the oracle, and re-launching to get it
    /// would make the comparison depend on process state rather than on this one flag).
    /// </summary>
    /// <summary>
    /// Force batched prefill for per-layer-head-dim models (Gemma 4). Default OFF, and it must
    /// stay off until the batched core grows sliding-window attention, per-layer KV head counts
    /// and KV-layer sharing — see the gate in <c>PrefillWithPerPositionLogits</c>. Exists so the
    /// remaining work can be exercised and measured, not as a supported configuration.
    /// </summary>
    private static readonly bool s_perLayerHeadDimPrefillForced =
        Environment.GetEnvironmentVariable("STINGRAY_PER_LAYER_HD_PREFILL") == "1";

    /// <summary>
    /// Whether prefill flash-64 uses <see cref="SimdKernels.GemmF32_6x2"/> (strided) instead of
    /// <see cref="SimdKernels.GemmF32_64x64_6x2"/> (shape-hardcoded). The two are bit-identical at
    /// this shape, so this is a pure speed switch with no numerics question attached — it exists
    /// only so both arms can be interleaved in one binary rather than compared across rebuilds.
    /// <c>STINGRAY_FLASH64_STRIDED_GEMM=0</c> restores the hardcoded kernel.
    /// </summary>
    /// <summary>
    /// KV-outer prefill-attention reorder. <b>On by default</b>; <c>STINGRAY_PREFILL_ATTN_KV_OUTER=0</c>
    /// restores the per-query-tile schedule. Measured at +1.6% alone and +4.0% combined with the
    /// SIMD K-pack transpose — see the 2×2 table on
    /// <see cref="ComputePrefillFlashAttention64KvOuterHead"/>. It is bit-exact with the old
    /// schedule (<c>Flash64KvOuterTests</c>), so the default carries no numerical risk; the cost is
    /// scratch, ~256 KB per thread instead of ~16 KB, because a group of query tiles stays live
    /// while a KV tile is resident.
    ///
    /// <para>Settable rather than a readonly env snapshot so a test can flip it inside one process
    /// and diff the two schedules against each other. Reading it only from the environment would
    /// have made the natural gate useless: the reorder short-circuits before the tile-jobs branch,
    /// so an env-configured run of the existing schedule-comparison test would put BOTH arms on
    /// this path and compare it with itself — a confident pass proving nothing.</para>
    /// </summary>
    /// <summary>
    /// Admits head dimensions 128/256 to the Flash-64 prefill path. <b>Off by default</b> — the
    /// widths are implemented but held back pending the parity decision documented at the gate.
    /// Settable rather than env-only so the decision can be measured at all: the comparison needs
    /// flash-on and flash-off logits from within one process, which an env snapshot read once at
    /// type-init cannot provide.
    /// </summary>
    internal static bool Flash64WideHeadDimsEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_PREFILL_ATTN_WIDE_HEADS") == "1";

    internal static bool Flash64KvOuterEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_PREFILL_ATTN_KV_OUTER") != "0";

    /// <summary>
    /// Query tiles held live per KV pack in the reordered path. Trades scratch footprint for
    /// K-pack amortisation: 8 tiles is 512 queries, ~256 KB of accumulator+Q at headDim 64.
    /// </summary>
    private static readonly int s_flash64KvOuterGroupTiles =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_PREFILL_ATTN_KV_OUTER_TILES"),
            System.Globalization.NumberStyles.Integer,
            System.Globalization.CultureInfo.InvariantCulture, out int g) && g > 0 ? g : 8;

    private static readonly bool s_flash64StridedGemm =
        Environment.GetEnvironmentVariable("STINGRAY_FLASH64_STRIDED_GEMM") != "0";

    /// <summary>
    /// Called by the batched MoE prefill once per MoE layer with the number of (token, slot) pairs routed to each expert.
    /// Null (the default) costs nothing. Not called on the sequential paths.
    /// </summary>
    internal Action<int, int[]>? MoeRoutingObserver { get; set; }

    public static bool MoeBatchedPrefillEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_MOE_BATCHED_PREFILL") != "0";

    /// <summary>
    /// Whether this model may take the batched MoE prefill path instead of falling back to the
    /// per-token sequential trunk.
    ///
    /// <para>The excluded cases are all things the batched cores do not model at all, for dense
    /// models either — post-attention/post-FFW norms, per-layer output scale and PLE are applied
    /// only on <c>RunTrunk</c>. Admitting a MoE model that has them would produce a silent
    /// numerics divergence between chunked and unchunked prefill of the same prompt, so they stay
    /// on the sequential path. The router trace is excluded because it prints
    /// <c>_currentPos</c>, which the batched path does not advance per token; a trace that lied
    /// about position would be worse than no batching.</para>
    /// </summary>
    private bool MoeBatchedPrefillSupported =>
        MoeBatchedPrefillEnabled
        && _hp.IsMoE
        // KDA layers keep destructive recurrent state: prefill runs token by token (see ForwardPass.Kda.cs).
        && !_kda && !_m1
        // Gated-ReLU experts and a pre-norm router are only in the decode path; those models prefill one token at a time (correct, slower).
        && !_hp.ExpertGatedRelu && !_hp.MoeRouterFromLayerInput && !_hp.GroupLimitedMoeRouting
        && _wGateInp is not null
        && (_hp.ParallelDenseMoe ? _wGateUpExps is not null && _wDownExps is not null
            : _wGateExps is not null && _wUpExps is not null && _wDownExps is not null)
        && _tqKvCache is null
        && !_traceRouters && !_traceNorms
        && (_hp.ParallelDenseMoe   // Gemma 4 26B-A4B: PrefillCore applies its post norms and layer scale, see Gemma4MoeBatched
            || (_postAttnNorm is null && _postFfwNorm is null
                && _layerOutputScale is null && !_hp.HasPerLayerTokenEmbd));

    /// <summary>
    /// Grow the batched-MoE scratch to hold <paramref name="n"/> token rows. Buffers are kept
    /// across layers and chunks (the reuse distance is one layer) and released in
    /// <see cref="Dispose"/>.
    /// </summary>
    private void EnsureMoeBatchScratch(int n)
    {
        if (n <= _moeBatchCap) return;
        FreeMoeBatchScratch();

        int numExperts = _hp.NumExperts;
        int na = _hp.NumActiveExperts;
        // Gate/up scratch also serves the shared expert, which can be wider than one routed expert.
        int expertDim = Math.Max(_hp.ExpertIntermediateDim, _sharedExpertDim);
        long pairs = (long)n * na;

        _moeBatchRouter   = (float*)NativeMemory.Alloc((nuint)((long)n * numExperts * sizeof(float)));
        _moeBatchSel      = (int*)  NativeMemory.Alloc((nuint)(pairs * sizeof(int)));
        _moeBatchWts      = (float*)NativeMemory.Alloc((nuint)(pairs * sizeof(float)));
        _moeExpStart      = (int*)  NativeMemory.Alloc((nuint)((numExperts + 1) * sizeof(int)));
        _moeExpCursor     = (int*)  NativeMemory.Alloc((nuint)(numExperts * sizeof(int)));
        _moeExpTokI       = (int*)  NativeMemory.Alloc((nuint)(pairs * sizeof(int)));
        _moeExpTokK       = (int*)  NativeMemory.Alloc((nuint)(pairs * sizeof(int)));
        _moeBatchGathered = (float*)NativeMemory.Alloc((nuint)((long)n * _embDim * sizeof(float)));
        _moeBatchGate     = (float*)NativeMemory.Alloc((nuint)((long)n * expertDim * sizeof(float)));
        _moeBatchUp       = (float*)NativeMemory.Alloc((nuint)((long)n * expertDim * sizeof(float)));
        _moeBatchDown     = (float*)NativeMemory.Alloc((nuint)(pairs * _embDim * sizeof(float)));
        _moeBatchCap = n;
    }

    private void FreeMoeBatchScratch()
    {
        if (_moeBatchCap == 0) return;
        NativeMemory.Free(_moeBatchRouter);   _moeBatchRouter = null;
        NativeMemory.Free(_moeBatchSel);      _moeBatchSel = null;
        NativeMemory.Free(_moeBatchWts);      _moeBatchWts = null;
        NativeMemory.Free(_moeExpStart);      _moeExpStart = null;
        NativeMemory.Free(_moeExpCursor);     _moeExpCursor = null;
        NativeMemory.Free(_moeExpTokI);       _moeExpTokI = null;
        NativeMemory.Free(_moeExpTokK);       _moeExpTokK = null;
        NativeMemory.Free(_moeBatchGathered); _moeBatchGathered = null;
        NativeMemory.Free(_moeBatchGate);     _moeBatchGate = null;
        NativeMemory.Free(_moeBatchUp);       _moeBatchUp = null;
        NativeMemory.Free(_moeBatchDown);     _moeBatchDown = null;
        _moeBatchCap = 0;
    }

    /// <summary>
    /// Buckets the (token, slot) pairs routed in <c>_moeBatchSel</c> by expert in CSR order: <c>_moeExpStart</c> holds the offsets and
    /// <c>_moeExpTokI</c> / <c>_moeExpTokK</c> the token and slot of each bucket entry.
    /// </summary>
    private void BucketRoutedPairs(int n, int na, int numExperts)
    {
        int* expStart = _moeExpStart;
        int* cursor = _moeExpCursor;
        long pairs = (long)n * na;
        for (int e = 0; e <= numExperts; e++) expStart[e] = 0;
        for (long s = 0; s < pairs; s++) expStart[_moeBatchSel[s] + 1]++;
        for (int e = 0; e < numExperts; e++) expStart[e + 1] += expStart[e];
        for (int e = 0; e < numExperts; e++) cursor[e] = expStart[e];
        for (int t = 0; t < n; t++)
            for (int k = 0; k < na; k++)
            {
                long s = (long)t * na + k;
                int p = cursor[_moeBatchSel[s]]++;
                _moeExpTokI[p] = t;
                _moeExpTokK[p] = k;
            }
    }

    /// <summary>
    /// Batched MoE FFN for one prefill layer: the MoE twin of the dense
    /// gate/up GEMM → SiLU → down GEMM sequence in <see cref="PrefillCore"/>.
    ///
    /// <para><paramref name="batchNorm"/> holds the <paramref name="n"/> pre-FFN-normed rows and
    /// <paramref name="batchOut"/> receives the FFN output (fully overwritten; the caller adds the
    /// residual). The two must not alias — unlike the dense path, which writes the down projection
    /// straight back over its normed input, every expert re-reads <paramref name="batchNorm"/>.</para>
    ///
    /// <para>Structure, and why it is not just "widen the GEMMs": routing is per token, so the
    /// tokens sharing an expert are an arbitrary subset. This (1) routes every token — the router
    /// itself is dense and stays per token in F32, deliberately, see below; (2) buckets the
    /// (token, slot) pairs by selected expert into CSR order; (3) gathers each expert's tokens
    /// into one contiguous batch and runs three ordinary batched GEMMs over it, so the expert's
    /// weight rows are streamed once for the whole bucket rather than once per token; (4) reduces
    /// the unweighted down partials per token in top-k slot order. Step 2 is the part with no
    /// analogue in the dense path; step 4's ordering is load-bearing, see its comment.</para>
    ///
    /// <para>The router stays on the exact per-token F32 <see cref="FusedMatVec"/> the sequential
    /// path uses. Batching it would be nearly free in cost terms, but top-k selection is discrete:
    /// int8 activation quantisation could flip a marginal expert choice, and then the batched and
    /// sequential paths would not merely round differently, they would run different experts.
    /// The router is ~0.3% of this FFN's MACs, so there is nothing to win by risking that.</para>
    ///
    /// <para>The expert GEMMs use the exact F32 batched path by default. The Q8 approximation can
    /// be explicitly enabled with <c>STINGRAY_MOE_PREFILL_Q8=1</c> (and the global
    /// <c>STINGRAY_CPU_PREFILL_Q8</c> gate on) for a measured speed/quality comparison. Granite
    /// 4 H Small demonstrated that Q8 changes the MoE output and corpus NLL, so its parity impact
    /// is tracked separately in bugstofix item 13 part 2.</para>
    /// </summary>
    private void MoeFfnBatched(int layer, float* batchNorm, float* batchOut, int n)
    {
        if (_hp.ParallelDenseMoe)
            throw new InvalidOperationException("Gemma 4 parallel dense+MoE layers go through Gemma4MoeBatched, which also needs the raw residual rows.");
        int numExperts = _hp.NumExperts;
        int na = _hp.NumActiveExperts;
        int expertDim = _hp.ExpertIntermediateDim;

        EnsureMoeBatchScratch(n);

        // ── 1. Route every token (per-token F32, identical to the sequential path) ──────────
        // Tokens in parallel: each writes only its own router row and sel/wts slice.
        float* routerRows = _moeBatchRouter, normRows = batchNorm, wtsAll = _moeBatchWts;
        int* selAll = _moeBatchSel;
        SimdKernels.ParallelForUncapped(0, n, t =>
        {
            float* logits = routerRows + (long)t * numExperts;
            FusedMatVec(logits, _wGateInp![layer], normRows + (long)t * _embDim, numExperts, _embDim);
            RouteExperts(layer, logits, numExperts, new Span<int>(selAll + (long)t * na, na),
                new Span<float>(wtsAll + (long)t * na, na));
        });
        if (s_mlaTrace)
        {
            var sel = new Span<int>(_moeBatchSel, na);
            var wts = new Span<float>(_moeBatchWts, na);
            Console.Error.WriteLine($"[MLA-TRACE] L{layer} tok0 experts=[{string.Join(",", sel.ToArray())}] weights=[{string.Join(",", wts.ToArray().Select(w => w.ToString("F4")))}]");
        }

        // ── 2. Bucket the (token, slot) pairs by expert, CSR-style ─────────────────────────
        BucketRoutedPairs(n, na, numExperts);
        int* expStart = _moeExpStart;
        long pairs = (long)n * na;

        // Optional routing statistics for callers that want to know which experts a prefill used (the hybrid's
        // post-handoff expert-cache warm-up); one small array per layer, and only when an observer is set.
        if (MoeRoutingObserver is { } routingObserver)
        {
            var counts = new int[numExperts];
            for (int e = 0; e < numExperts; e++) counts[e] = expStart[e + 1] - expStart[e];
            routingObserver(layer, counts);
        }

        // ── 3. One batch of GEMMs per used expert ──────────────────────────────────────────
        ref readonly TensorRef gateExps = ref _wGateExps![layer];
        ref readonly TensorRef upExps = ref _wUpExps![layer];
        ref readonly TensorRef downExps = ref _wDownExps![layer];
        int bprGate = RowBytes(gateExps.DType, _embDim);
        int bprUp = RowBytes(upExps.DType, _embDim);
        int bprDown = RowBytes(downExps.DType, expertDim);

        var pairOf = new int[pairs];
        for (long p = 0; p < pairs; p++) pairOf[p] = _moeExpTokI[p] * na + _moeExpTokK[p];
        fixed (int* pairP = pairOf)
            MoeBatchedExperts.Run(numExperts, expStart, pairP, na, batchNorm, _embDim, expertDim,
                gateExps.DataPtr, gateExps.DType, bprGate, upExps.DataPtr, upExps.DType, bprUp,
                downExps.DataPtr, downExps.DType, bprDown,
                inputScale: _hp.UseSigmoidGating ? _moeBatchWts : null, _moeBatchDown, nonGated: gateExps.DataPtr is null);

        // ── 4. Reduce per token, in TOP-K SLOT ORDER ──────────────────────────────────────
        // Not expert order, which is what the CSR loop above naturally produces. FP32 addition
        // is not associative, and reducing 8 expert contributions in a different order than
        // MoeFfn's `for k in 0..numActive` loop is not a last-bit difference: measured on OLMoE
        // it moved the final logits by up to 0.20 with every kernel otherwise identical, enough
        // to change the sampled token. Storing unweighted partials per (token, slot) and
        // reducing them here costs one extra pass over N*k*embDim floats and buys back exact
        // agreement with the sequential trunk. (This is also what the CUDA hybrid's
        // BatchedRoutedExpertsCpu does, for the same reason.)
        for (int t = 0; t < n; t++)
        {
            float* dst = batchOut + (long)t * _embDim;
            new Span<float>(dst, _embDim).Clear();
            for (int k = 0; k < na; k++)
                SimdKernels.WeightedAddInPlace(dst,
                    _moeBatchDown + ((long)t * na + k) * _embDim,
                    _hp.UseSigmoidGating ? 1f : _moeBatchWts[(long)t * na + k], _embDim);
        }

        // ── 5. Shared expert: dense over every token, so an ordinary batched FFN ───────────
        if (_hp.HasSharedExpert)
        {
            int sd = _sharedExpertDim;
            if (_wGateShexp![layer].DataPtr is null)
            {
                // Non-gated shared expert (Nemotron-3.5): down(relu²(up x)), as the per-token MoeFfn does.
                MatMulBatchedCached(_moeBatchUp, in _wUpShexp![layer], batchNorm, n, sd, _embDim);
                SimdKernels.ReluSqrInPlace(_moeBatchUp, n * sd);
                MatMulBatchedCached(_moeBatchDown, in _wDownShexp![layer], _moeBatchUp, n, _embDim, sd);
            }
            else
            {
                MatMulBatchedCached(_moeBatchGate, in _wGateShexp[layer], batchNorm, n, sd, _embDim);
                MatMulBatchedCached(_moeBatchUp, in _wUpShexp![layer], batchNorm, n, sd, _embDim);
                SimdKernels.SiLuMul(_moeBatchGate, _moeBatchUp, n * sd);
                MatMulBatchedCached(_moeBatchDown, in _wDownShexp![layer], _moeBatchGate, n, _embDim, sd);
            }
            for (int t = 0; t < n; t++)
            {
                if (_wGateInpShexp is not null)
                    ScaleBySharedGate(_moeBatchDown + (long)t * _embDim, batchNorm + (long)t * _embDim, _wGateInpShexp[layer]);
                SimdKernels.AddInPlace(batchOut + (long)t * _embDim,
                    _moeBatchDown + (long)t * _embDim, _embDim);
            }
        }
    }

    /// <summary>
    /// Batched twin of <see cref="Gemma4ParallelFfn"/> for one prefill layer. On entry <paramref name="denseOut"/> holds the dense FFN output rows
    /// (the dense FFN run batched by the caller) and <paramref name="rawRows"/> the post-attention residual rows; <paramref name="batchOut"/> receives
    /// <c>post_ffw_norm_1(dense) + post_ffw_norm_2(experts)</c> (the caller applies <c>post_ffw_norm</c>, the residual add and the layer scale). Same order of
    /// operations per token as the single-token path: router in F32 per token, experts bucketed per expert and reduced in top-k slot order.
    /// </summary>
    private void Gemma4MoeBatched(int layer, float* rawRows, float* denseOut, float* batchOut, int n)
    {
        int numExperts = _hp.NumExperts;
        int na = _hp.NumActiveExperts;
        int expertDim = _hp.ExpertIntermediateDim;
        EnsureMoeBatchScratch(n);

        float* routerIn = (float*)NativeMemory.Alloc((nuint)((long)n * _embDim * sizeof(float)));
        float* moeIn = (float*)NativeMemory.Alloc((nuint)((long)n * _embDim * sizeof(float)));
        try
        {
            float* postNorm1 = GetNormWeight(_postFfwNorm1![layer]);
            float* preNorm2 = GetNormWeight(_preFfwNorm2![layer]);
            float* routerScale = _routerScale![layer];
            float invSqrtD = 1f / MathF.Sqrt(_embDim);
            float* routerRows = _moeBatchRouter;
            float* wtsAll = _moeBatchWts;
            int* selAll = _moeBatchSel;
            TensorRef gateInp = _wGateInp![layer];

            SimdKernels.ParallelForUncapped(0, n, t =>
            {
                float* raw = rawRows + (long)t * _embDim;
                float* rin = routerIn + (long)t * _embDim;
                SimdKernels.PureRmsNorm(rin, raw, _embDim, _hp.RmsNormEps);
                for (int d = 0; d < _embDim; d++) rin[d] *= invSqrtD * routerScale[d];
                float* logits = routerRows + (long)t * numExperts;
                FusedMatVec(logits, gateInp, rin, numExperts, _embDim);
                RouteExperts(layer, logits, numExperts, new Span<int>(selAll + (long)t * na, na), new Span<float>(wtsAll + (long)t * na, na));
                FastRmsNorm(moeIn + (long)t * _embDim, raw, preNorm2, _embDim, _hp.RmsNormEps);
                FastRmsNorm(denseOut + (long)t * _embDim, denseOut + (long)t * _embDim, postNorm1, _embDim, _postNormEps);
            });

            BucketRoutedPairs(n, na, numExperts);
            long pairs = (long)n * na;
            var pairOf = new int[pairs];
            for (long p = 0; p < pairs; p++) pairOf[p] = _moeExpTokI[p] * na + _moeExpTokK[p];

            ref readonly TensorRef fused = ref _wGateUpExps![layer];
            ref readonly TensorRef downExps = ref _wDownExps![layer];
            int bprFused = RowBytes(fused.DType, _embDim);
            int bprDown = RowBytes(downExps.DType, expertDim);
            fixed (int* pairP = pairOf)
                MoeBatchedExperts.Run(numExperts, _moeExpStart, pairP, na, moeIn, _embDim, expertDim,
                    fused.DataPtr, fused.DType, bprFused,
                    fused.DataPtr + (long)expertDim * bprFused, fused.DType, bprFused,
                    downExps.DataPtr, downExps.DType, bprDown,
                    inputScale: null, _moeBatchDown, gateUpExpertRows: 2 * expertDim, gelu: true);

            float* postNorm2 = GetNormWeight(_postFfwNorm2![layer]);
            float* downScale = _expertDownScale![layer];
            for (int t = 0; t < n; t++)
            {
                float* dst = batchOut + (long)t * _embDim;
                new Span<float>(dst, _embDim).Clear();
                for (int k = 0; k < na; k++)
                {
                    long slot = (long)t * na + k;
                    SimdKernels.WeightedAddInPlace(dst, _moeBatchDown + slot * _embDim, wtsAll[slot] * downScale[selAll[slot]], _embDim);
                }
                FastRmsNorm(dst, dst, postNorm2, _embDim, _postNormEps);
                SimdKernels.AddInPlace(dst, denseOut + (long)t * _embDim, _embDim);
            }
        }
        finally
        {
            NativeMemory.Free(routerIn);
            NativeMemory.Free(moeIn);
        }
    }

    /// <summary>
    /// Qwen2-MoE shared-expert gate: <c>out *= sigmoid(dot(x, w))</c> with <c>w</c> the F32 <c>ffn_gate_inp_shexp</c> vector
    /// (llama.cpp <c>build_moe_ffn</c> caller, qwen2moe.cpp: <c>ffn_shexp_gate = sigmoid(mul_mat(ffn_gate_inp_shexp, cur))</c>).
    /// </summary>
    private void ScaleBySharedGate(float* sharedOut, float* x, in TensorRef gateInp)
    {
        float* w = (float*)gateInp.DataPtr;
        float dot = 0f;
        for (int i = 0; i < _embDim; i++) dot += w[i] * x[i];
        float g = 1f / (1f + MathF.Exp(-dot));
        for (int i = 0; i < _embDim; i++) sharedOut[i] *= g;
    }

    /// <summary>Bytes one weight row of <paramref name="cols"/> elements occupies in this dtype.</summary>
    private static int RowBytes(DType dtype, int cols) =>
        (cols / DTypeInfo.BlockSize(dtype)) * DTypeInfo.BytesPerBlock(dtype);

    /// <summary>
    /// Dual MatVec for a single expert slice from packed gate/up expert tensors.
    /// Runs both projections in a single parallel dispatch, sharing the input vector.
    /// </summary>
    private void ExpertMatVecDual(
        float* output1, in TensorRef packedTensor1,
        float* output2, in TensorRef packedTensor2,
        int expertIdx, int rows, int cols, float* input)
    {
        int bytesPerRow1 = RowBytes(packedTensor1.DType, cols);
        int bytesPerRow2 = RowBytes(packedTensor2.DType, cols);
        long expertOffset1 = (long)expertIdx * rows * bytesPerRow1;
        long expertOffset2 = (long)expertIdx * rows * bytesPerRow2;
        byte* expertData1 = packedTensor1.DataPtr + expertOffset1;
        byte* expertData2 = packedTensor2.DataPtr + expertOffset2;

        SimdKernels.MatVecDual(output1, expertData1, output2, expertData2, input, rows, cols,
            packedTensor1.DType, packedTensor2.DType);
    }

    /// <summary>
    /// MatVec for a single expert slice from a packed expert tensor.
    /// The packed tensor has shape [numExperts * rows, cols]. Expert i's slice
    /// starts at row offset (i * rows).
    /// </summary>
    private void ExpertMatVec(float* output, in TensorRef packedTensor,
        int expertIdx, int rows, int cols, float* input)
    {
        int bytesPerRow = (cols / DTypeInfo.BlockSize(packedTensor.DType))
                        * DTypeInfo.BytesPerBlock(packedTensor.DType);
        long expertOffset = (long)expertIdx * rows * bytesPerRow;
        byte* expertData = packedTensor.DataPtr + expertOffset;
        SimdKernels.MatVec(output, expertData, input, rows, cols, packedTensor.DType);
    }

    /// <summary>
    /// MatVec for expert down projection, with weighted accumulation into output.
    /// output += weight * (expertDown[expertIdx] × input)
    /// </summary>
    private void ExpertMatVecDown(float* output, in TensorRef packedTensor,
        int expertIdx, int rows, int cols, float* input, float weight)
    {
        int bytesPerRow = (cols / DTypeInfo.BlockSize(packedTensor.DType))
                        * DTypeInfo.BytesPerBlock(packedTensor.DType);
        long expertOffset = (long)expertIdx * rows * bytesPerRow;
        byte* expertData = packedTensor.DataPtr + expertOffset;

        SimdKernels.MatVec(_moeDownTemp, expertData, input, rows, cols, packedTensor.DType);

        SimdKernels.WeightedAddInPlace(output, _moeDownTemp, weight, rows);
    }

    /// <summary>
    /// Router gating + top-k, shared by decode and batched prefill. <c>expert_gating_func = 2</c>
    /// (DeepSeek-V3 style, llama.cpp build_moe_ffn SIGMOID): probs = sigmoid(logits); experts are
    /// SELECTED by probs + exp_probs_b but WEIGHTED by the unbiased probs, then optionally
    /// renormalized and scaled. Otherwise sigmoid (Llama-4) or softmax, then top-k.
    /// Overwrites <paramref name="logits"/> with the gate probabilities.
    /// </summary>
    private void RouteExperts(int layer, float* logits, int numExperts, Span<int> selected, Span<float> weights)
    {
        int k = selected.Length;
        if (_hp.ExpertGatingFunc == 2 && !_hp.UseSigmoidGating)
        {
            SimdKernels.SigmoidInPlace(logits, numExperts);
            bool grouped = _hp.GroupLimitedMoeRouting && _hp.ExpertGroupCount > 1;
            SigmoidTopKRoute(logits, _expProbsB?[layer], numExperts, grouped ? _hp.ExpertGroupCount : 0, _hp.ExpertGroupUsedCount,
                selected, weights, normalize: _hp.NormalizeMoeTopKWeights && k > 1);
        }
        else
        {
            if (_hp.UseSigmoidGating)
                SimdKernels.SigmoidInPlace(logits, numExperts);
            else
                SimdKernels.SoftmaxInPlace(logits, numExperts);
            float* selBias = _hp.MoeSelectionBiasOnSoftmax && !_hp.UseSigmoidGating ? _expProbsB?[layer] : null;
            if (selBias != null)
                SelectTopKBiased(logits, selBias, numExperts, k, selected, weights, normalize: _hp.NormalizeMoeTopKWeights);
            else
                SelectTopK(logits, numExperts, k, selected, weights, normalize: _hp.NormalizeMoeTopKWeights);
        }
        if (_hp.ExpertWeightsScale != 1f)
            for (int i = 0; i < k; i++) weights[i] *= _hp.ExpertWeightsScale;
    }

    /// <summary>
    /// Sigmoid router choice (llama.cpp <c>build_moe_ffn</c>, <c>LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID</c>). <paramref name="probs"/> are
    /// already <c>sigmoid(logits)</c>. Experts are chosen by <c>probs + bias</c> (the bias is optional and only chooses), and the weights are
    /// the unbiased probs of the chosen experts. Group-limited masking runs first when <paramref name="groupCount"/> is above 1. When
    /// <paramref name="normalize"/>, the weights are divided by their sum, floored at llama's 6.103515625e-5 (<c>ggml_clamp</c> in build_moe_ffn).
    /// </summary>
    internal static void SigmoidTopKRoute(float* probs, float* bias, int numExperts, int groupCount, int groupsUsed,
        Span<int> selected, Span<float> weights, bool normalize)
    {
        int k = selected.Length;
        Span<float> score = stackalloc float[numExperts];
        for (int i = 0; i < numExperts; i++) score[i] = probs[i] + (bias != null ? bias[i] : 0f);
        if (groupCount > 1) MaskUnselectedExpertGroups(score, numExperts, groupCount, groupsUsed);
        for (int ki = 0; ki < k; ki++)
        {
            int best = 0; float bestVal = float.NegativeInfinity;
            for (int i = 0; i < numExperts; i++)
            {
                bool taken = false;
                for (int j = 0; j < ki; j++) if (selected[j] == i) { taken = true; break; }
                if (!taken && score[i] > bestVal) { bestVal = score[i]; best = i; }
            }
            selected[ki] = best;
            weights[ki] = probs[best];
        }
        if (normalize)
        {
            float sum = 0;
            for (int i = 0; i < k; i++) sum += weights[i];
            float divisor = MathF.Max(sum, 6.103515625e-5f);
            for (int i = 0; i < k; i++) weights[i] /= divisor;
        }
    }

    /// <summary>
    /// Group-limited routing step (llama.cpp <c>build_moe_ffn</c>, DeepSeek-V3 style): each group of <paramref name="numExperts"/> /
    /// <paramref name="groupCount"/> experts is scored by the sum of its two best <paramref name="score"/> values, the best
    /// <paramref name="groupsUsed"/> groups are kept, and every expert in the other groups is set to -infinity so top-k cannot pick it.
    /// Ties keep the lower group index.
    /// </summary>
    internal static void MaskUnselectedExpertGroups(Span<float> score, int numExperts, int groupCount, int groupsUsed)
    {
        int perGroup = numExperts / groupCount;
        Span<float> groupScore = stackalloc float[groupCount];
        for (int g = 0; g < groupCount; g++)
        {
            float best1 = float.NegativeInfinity, best2 = float.NegativeInfinity;
            for (int e = g * perGroup; e < (g + 1) * perGroup; e++)
            {
                float v = score[e];
                if (v > best1) { best2 = best1; best1 = v; }
                else if (v > best2) best2 = v;
            }
            if (float.IsNegativeInfinity(best2)) best2 = 0f; // a one-expert group contributes only its own score
            groupScore[g] = best1 + best2;
        }

        Span<bool> keep = stackalloc bool[groupCount];
        for (int pick = 0; pick < groupsUsed && pick < groupCount; pick++)
        {
            int best = -1;
            float bestVal = float.NegativeInfinity;
            for (int g = 0; g < groupCount; g++)
                if (!keep[g] && (best < 0 || groupScore[g] > bestVal)) { bestVal = groupScore[g]; best = g; }
            keep[best] = true;
        }
        for (int g = 0; g < groupCount; g++)
            if (!keep[g])
                for (int e = g * perGroup; e < (g + 1) * perGroup; e++)
                    score[e] = float.NegativeInfinity;
    }

    /// <summary>
    /// Top-k over <c>probs[i] + bias[i]</c> for the choice only; the weights are the unbiased <c>probs</c> of the chosen experts
    /// (llama.cpp build_moe_ffn: "leave probs unbiased as it's later used to get expert weights"). Normalised like <see cref="SelectTopK"/>.
    /// </summary>
    private static void SelectTopKBiased(float* probs, float* bias, int n, int k,
        Span<int> indices, Span<float> weights, bool normalize)
    {
        for (int ki = 0; ki < k; ki++)
        {
            int bestIdx = 0;
            float bestScore = float.MinValue;
            for (int i = 0; i < n; i++)
            {
                bool alreadySelected = false;
                for (int j = 0; j < ki; j++)
                    if (indices[j] == i) { alreadySelected = true; break; }
                if (alreadySelected) continue;
                float score = probs[i] + bias[i];
                if (score > bestScore) { bestScore = score; bestIdx = i; }
            }
            indices[ki] = bestIdx;
            weights[ki] = probs[bestIdx];
        }
        if (normalize && k > 1)
        {
            float sum = 0;
            for (int i = 0; i < k; i++) sum += weights[i];
            if (sum > 0)
                for (int i = 0; i < k; i++) weights[i] /= sum;
        }
    }

    private static void SelectTopK(float* logits, int n, int k,
        Span<int> indices, Span<float> weights, bool normalize)
    {
        // Simple selection for small k (typically 1 or 2)
        for (int ki = 0; ki < k; ki++)
        {
            int bestIdx = 0;
            float bestVal = float.MinValue;
            for (int i = 0; i < n; i++)
            {
                bool alreadySelected = false;
                for (int j = 0; j < ki; j++)
                    if (indices[j] == i) { alreadySelected = true; break; }
                if (!alreadySelected && logits[i] > bestVal)
                { bestVal = logits[i]; bestIdx = i; }
            }
            indices[ki] = bestIdx;
            weights[ki] = bestVal;
        }

        // Renormalize selected weights to sum to 1 (Qwen3-MoE / Mixtral convention).
        // OLMoE skips this — its router uses raw post-softmax probabilities, so
        // unused mass on non-selected experts intentionally shrinks the MoE block's
        // contribution to the residual.
        if (normalize && k > 1)
        {
            float sum = 0;
            for (int i = 0; i < k; i++) sum += weights[i];
            if (sum > 0)
                for (int i = 0; i < k; i++) weights[i] /= sum;
        }
    }

}

