namespace OpenTail.Stingray.Engine;

public sealed unsafe partial class Qwen4ExpForwardPass
{
    /// <summary>One request's tokens in a block shared with other requests (<see cref="RunTogether"/>).</summary>
    internal sealed class SharedPart
    {
        public required Qwen4ExpSequenceState State;
        public required int[] Tokens;
        public required int Position;
        public bool Rollback;                           // the caller may keep only some of the tokens
        public bool KeepHidden;                         // the caller needs the trunk hidden of every token
        public bool WantLogits, WantWinners;            // after every token
        public bool WantLast;                           // logits after the last token only
        public float[][]? Logits;
        public (int Index, float Value)[]? Winners;
        public float[]? Last;
        internal float[][] Hidden = [];
        internal object? Copies;
    }

    // Tokens of all requests in one shared verify block, and the largest block of one request that joins one. Each kept position
    // holds about 35 MB of recurrent state, so long copies run by themselves.
    internal const int SharedBlockTokens = 24;
    private readonly List<VerifyCapture> _sharedCaps = [];

    internal bool CanRunTogether => ChunkVerify && CanPrefillLayerMajor(2);

    /// <summary>
    /// Runs every part's tokens through the trunk as one block, so weights are read once for all requests. Each sequence ends
    /// exactly as if its tokens had run alone. Call <see cref="BindPart"/> before continuing one of them.
    /// </summary>
    internal void RunTogether(SharedPart[] parts)
    {
        int total = 0;
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            p.State.ThrowIfDisposed();
            if (p.Tokens.Length == 0) throw new ArgumentException("A shared part needs at least one token.");
            if (p.State.TokensProcessed != p.Position)
                throw new InvalidOperationException($"Shared block at {p.Position}, but the sequence holds {p.State.TokensProcessed} tokens.");
            for (int j = 0; j < i; j++)
                if (ReferenceEquals(parts[j].State, p.State)) throw new ArgumentException("A sequence can appear once in a shared block.");
            total += p.Tokens.Length;
        }
        var tokens = new int[total];
        var segments = new ChunkSegment[parts.Length];
        for (int i = 0, row = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            int n = p.Tokens.Length;
            VerifyCapture? cap = null;
            if (p.Rollback)
            {
                while (_sharedCaps.Count <= i) _sharedCaps.Add(new VerifyCapture(_numLayers));
                cap = _sharedCaps[i];
                cap.Begin(n - 1);
            }
            p.Copies = cap;
            if (p.WantWinners) p.Winners = new (int, float)[n];
            else if (p.WantLogits) p.Logits = new float[n][];
            p.Tokens.CopyTo(tokens, row);
            segments[i] = new ChunkSegment { State = p.State, Row = row, Position = p.Position, Count = n, Cap = cap, Logits = p.Logits, Winners = p.Winners };
            row += n;
        }
        RunChunk(tokens, 0, total, segments);
        for (int i = 0; i < parts.Length; i++)
        {
            var (p, s) = (parts[i], segments[i]);
            if (p.KeepHidden)
            {
                p.Hidden = new float[s.Count][];
                for (int t = 0; t < s.Count; t++) p.Hidden[t] = _lmRes.AsSpan((s.Row + t) * _hcDim, _hcDim).ToArray();
            }
            if (!p.WantLast) continue;
            _lmRes.AsSpan((s.Row + s.Count - 1) * _hcDim, _hcDim).CopyTo(_resHc);
            p.Last = LogitsFromResidual();
        }
    }

    /// <summary>
    /// Makes a part of the last shared block the current one: its hiddens enter the draft history and
    /// <see cref="RestoreBatchSnapshot"/> rolls it back. Call inside <see cref="WithDraftWindow"/> of its sequence, opened at the
    /// part's first position.
    /// </summary>
    internal void BindPart(SharedPart part)
    {
        if (!ReferenceEquals(_seq, part.State)) throw new InvalidOperationException("The part's sequence is not bound.");
        _batchSnapshot?.Dispose();
        _batchSnapshot = null;
        _batchStart = part.Position;
        _batchTokens = part.Tokens;
        _batchFromChunk = true;
        _verifyCapLast = (VerifyCapture?)part.Copies;
        for (int t = 0; t < part.Hidden.Length; t++)
        {
            part.Hidden[t].CopyTo(_resHc, 0);
            RecordMtpHistory(part.Position + t);
        }
    }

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
