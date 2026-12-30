using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4ExpertCachePolicyTests
{
    [Theory]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(3, true)]
    [InlineData(16, true)]
    [InlineData(384, false)]
    [InlineData(384, true)]
    public void IndexedPolicyMatchesGlobalScan(int capacity, bool layerAware)
    {
        var policy = new Qwen4ExpertCachePolicy();
        var reference = new LinkedList<(int Layer, int Expert)>();
        var random = new Random(417);
        for (int step = 0; step < 5000; step++)
        {
            int layer = random.Next(40);
            int[] routed = Enumerable.Range(0, 8).Select(_ => random.Next(24)).Distinct().ToArray();
            foreach (int expert in routed)
            {
                var key = (Layer: layer, Expert: expert);
                if (reference.Remove(key))
                {
                    reference.AddFirst(key);
                    policy.Touch(key);
                    continue;
                }
                if (reference.Count == capacity)
                {
                    var oldest = reference.Last!;
                    var fallback = oldest;
                    if (layerAware)
                    {
                        LinkedListNode<(int Layer, int Expert)>? firstAllowed = null;
                        for (var node = oldest; node is not null; node = node.Previous)
                        {
                            if (node.Value.Layer == layer && routed.Contains(node.Value.Expert)) continue;
                            firstAllowed ??= node;
                            if (node.Value.Layer == layer) { firstAllowed = node; break; }
                        }
                        fallback = firstAllowed ?? oldest;
                    }
                    var actual = policy.SelectVictim(layer, routed, layerAware);
                    Assert.Equal(fallback.Value, actual);
                    reference.Remove(fallback);
                    policy.Remove(actual);
                }
                reference.AddFirst(key);
                policy.Add(key);
            }
        }
        policy.Clear();
        Assert.Throws<InvalidOperationException>(() => policy.SelectVictim(0, [], layerAware));
    }
}
