using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanCrossAttentionCacheTests
{
    private sealed class EmptyWeights : IWeightLoader
    {
        public bool Contains(string name) => false;
        public float[] ReadF32(string name) => throw new KeyNotFoundException(name);
        public bool TryGetRaw(string name, out nint ptr, out long length, out DType dtype, out int rows, out int cols)
        {
            (ptr, length, dtype, rows, cols) = (0, 0, DType.Float32, 0, 0);
            return false;
        }
        public void Dispose() { }
    }

    [Fact]
    public void ProjectionsAreReusedOnlyForTheSameModelAndPromptBranch()
    {
        using var weights = new EmptyWeights();
        using var low = new WanModel(weights);
        using var high = new WanModel(weights);
        float[] text = [1], negative = [2];
        var calls = new List<(WanModel, float[])>();
        var caches = new WanCrossAttentionCaches(text, negative, (model, context) =>
        {
            calls.Add((model, context));
            return new WanWorkspace(1, 1, 1, 1);
        });

        var lowText = caches.For(low, false);
        var highText = caches.For(high, false);
        var highNegative = caches.For(high, true);
        Assert.Same(lowText, caches.For(low, false));
        Assert.Same(highText, caches.For(high, false));
        Assert.Same(highNegative, caches.For(high, true));
        Assert.NotSame(lowText, highText);
        Assert.NotSame(highText, highNegative);
        Assert.Equal(3, calls.Count);
        Assert.Same(low, calls[0].Item1);
        Assert.Same(text, calls[0].Item2);
        Assert.Same(high, calls[2].Item1);
        Assert.Same(negative, calls[2].Item2);
    }
}
