namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>Cross-attention projections depend on the transformer weights as well as the prompt.</summary>
internal sealed class WanCrossAttentionCaches(float[] text, float[] negative, Func<WanModel, float[], WanWorkspace> prepare)
{
    private readonly Dictionary<(WanModel Model, bool Negative), WanWorkspace> _caches = new();

    public WanCrossAttentionCaches(int tokens, float[] text, float[] negative) : this(text, negative, (model, context) =>
    {
        var workspace = new WanWorkspace(tokens, model.Dim, model.FfnDim, model.NumLayers);
        model.PrecomputeCrossKvCache(context, workspace);
        return workspace;
    }) { }

    public WanWorkspace For(WanModel model, bool unconditional)
    {
        var key = (model, unconditional);
        if (!_caches.TryGetValue(key, out var workspace))
            _caches.Add(key, workspace = prepare(model, unconditional ? negative : text));
        return workspace;
    }
}
