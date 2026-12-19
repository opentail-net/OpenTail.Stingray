namespace OpenTail.Stingray.Engine;

public sealed unsafe partial class Qwen4ExpForwardPass
{
    // Independent sequences share only projection weights. All recurrent, attention and PLE
    // state is updated with the owning sequence bound to _seq.
    internal bool CanShareGdn => CanPrefillLayerMajor(2) && CanBatchHead &&
        _tensors.Layers.Take(_numLayers).Any(l => l.IsRecurrent && l.AttnQkv?.DType == Core.DType.Q8_0);
    private static readonly bool ShareMoeAcrossSequences =
        Environment.GetEnvironmentVariable("STINGRAY_Q4E_SHARE_GDN") is not ("0" or "1");

    internal float[][] ForwardSharedGdn(int[] tokens, int[] positions, Qwen4ExpSequenceState[] states)
    {
        int n = tokens.Length, e = _embedDim, h = _hcDim;
        if (!CanShareGdn || n < 2 || n > 4 || positions.Length != n || states.Length != n ||
            states.Distinct().Count() != n) throw new ArgumentException("Invalid shared GDN batch.");
        foreach (var state in states) state.ThrowIfDisposed();

        var residual = new float[n * h];
        var embeddings = new float[n * e];
        var mixed = new float[n * e];
        var inject = new float[n * _hc];
        var head = new float[n * e];
        var previous = _seq;
        try
        {
            for (int s = 0; s < n; s++)
            {
                states[s].TokensProcessed++;
                EmbedToken(tokens[s], embeddings.AsSpan(s * e, e));
                for (int c = 0; c < _hc; c++)
                    embeddings.AsSpan(s * e, e).CopyTo(residual.AsSpan(s * h + c * e, e));
            }
            for (int il = 0; il < _numLayers; il++)
            {
                var layer = _tensors.Layers[il];
                for (int s = 0; s < n; s++)
                {
                    _seq = states[s];
                    residual.AsSpan(s * h, h).CopyTo(_resHc);
                    if (layer.IsPle && layer.PleKey != null && layer.PleValue != null)
                        ExecutePle(il, positions[s], layer, embeddings.AsSpan(s * e, e), tokens[s]);
                    HcMix(_resHc, layer.HcAttnNorm, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject, _mixed, _inject);
                        _resHc.AsSpan(0, h).CopyTo(residual.AsSpan(s * h, h));
                    _mixed.AsSpan(0, e).CopyTo(mixed.AsSpan(s * e, e));
                    _inject.AsSpan(0, _hc).CopyTo(inject.AsSpan(s * _hc, _hc));
                }

                Dictionary<nint, float[]>? projections = null;
                if (layer.IsRecurrent && layer.AttnQkv?.DType == Core.DType.Q8_0)
                {
                    projections = new();
                    void Project(Qwen4ExpTensorRef? tensor)
                    {
                        if (tensor is not { } w || projections.ContainsKey((nint)w.DataPtr)) return;
                        var values = new float[checked(n * Rows(w))];
                        DenseMulti(w.DataPtr, w.DType, mixed, values, n, Rows(w), Cols(w));
                        projections[(nint)w.DataPtr] = values;
                    }
                    Project(layer.AttnQkv); Project(layer.AttnGate); Project(layer.SsmAlpha); Project(layer.SsmBeta);
                }

                for (int s = 0; s < n; s++)
                {
                    _seq = states[s];
                    residual.AsSpan(s * h, h).CopyTo(_resHc);
                    mixed.AsSpan(s * e, e).CopyTo(_mixed);
                    inject.AsSpan(s * _hc, _hc).CopyTo(_inject);
                    if (layer.IsRecurrent)
                    {
                        _preProj = projections;
                        _preT = s;
                        _deferUsed = new bool[n];
                        try { ExecuteGdnMixer(il, layer, _mixed, _blockOut, positions[s]); }
                        finally { _preProj = null; _deferUsed = null; }
                    }
                    else ExecuteQsaMixer(il, layer, _mixed, positions[s], _blockOut);
                    Qwen4ExpGatedResidual.Combine(_resHc, _blockOut, _inject, _hc, e);
                    HcMix(_resHc, layer.HcFfnNorm, layer.HcFfnDown, layer.HcFfnUp, layer.HcFfnInject, _mixed, _inject);
                    if (ShareMoeAcrossSequences)
                    {
                        _resHc.AsSpan(0, h).CopyTo(residual.AsSpan(s * h, h));
                        _mixed.AsSpan(0, e).CopyTo(mixed.AsSpan(s * e, e));
                        _inject.AsSpan(0, _hc).CopyTo(inject.AsSpan(s * _hc, _hc));
                    }
                    else
                    {
                        ExecuteMoe(layer, _mixed, _blockOut);
                        Qwen4ExpGatedResidual.Combine(_resHc, _blockOut, _inject, _hc, e);
                        _resHc.AsSpan(0, h).CopyTo(residual.AsSpan(s * h, h));
                    }
                }
                if (ShareMoeAcrossSequences)
                {
                    var moe = new float[n * e];
                    ExecuteMoeMulti(layer, mixed, moe, n);
                    for (int s = 0; s < n; s++)
                    {
                        residual.AsSpan(s * h, h).CopyTo(_resHc);
                        inject.AsSpan(s * _hc, _hc).CopyTo(_inject);
                        moe.AsSpan(s * e, e).CopyTo(_blockOut);
                        Qwen4ExpGatedResidual.Combine(_resHc, _blockOut, _inject, _hc, e);
                        _resHc.AsSpan(0, h).CopyTo(residual.AsSpan(s * h, h));
                    }
                }
            }
            for (int s = 0; s < n; s++)
            {
                _seq = states[s];
                residual.AsSpan(s * h, h).CopyTo(_resHc);
                HcMix(_resHc, _tensors.HcHeadNorm, _tensors.HcHeadDown, _tensors.HcHeadUp, null, _mixed, Span<float>.Empty);
                if (_mtpHead != null) RecordMtpHistory(positions[s]);
                _mixed.AsSpan(0, e).CopyTo(head.AsSpan(s * e, e));
            }
            return ProjectHeadInputs(head, n);
        }
        finally { _seq = previous; _preProj = null; _deferUsed = null; }
    }
}
