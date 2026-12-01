namespace OpenTail.Stingray.Tests.ForwardPass;

/// <summary>
/// The external-cache embedding prefill (<c>ForwardPass.PrefillEmbeddingsWithCache</c>, the CPU half of the Vulkan image
/// handoff) must write the same K/V rows and return the same logits as the in-pass batched prefill for the same rows.
/// Both run one <c>PrefillCore</c> pass on the same weights and inputs, so the comparison is exact. Heavy-gated: it loads a
/// real checkpoint (Qwen2.5-0.5B Q4_K_M), and is skipped with a visible reason when it is absent.
/// </summary>
public sealed class PrefillEmbeddingsWithCacheTests : HeavyTestBase
{
    private const string ModelFile = "qwen2.5-0.5b-instruct-q4_k_m.gguf";

    [Fact]
    public void WithCache_MatchesInPassBatchedPrefill_KvAndLogitsExact()
    {
        var path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(ModelFile);
        Assert.SkipWhen(path is null, $"{ModelFile} not present");
        using var handle = SharedModelCacheFixture.Instance.Acquire(path!);
        var model = handle.Model;
        var hp = OpenTail.Stingray.Engine.ArchitectureModelResolver.ResolveHyperparams(model);
        const int n = 12;
        float[] rows = Rows(n, hp.EmbeddingDim, seed: 7);
        using var backend = new OpenTail.Stingray.Cpu.CpuBackend();
        using var pass = new OpenTail.Stingray.Engine.ForwardPass(model, backend, hp, maxContextLength: 256);

        float[] logitsRef = pass.PrefillEmbeddings(rows, n, 0).ToArray();
        var kvRef = ReadKv(pass.KvCacheForHandoff, hp, n);
        pass.ResetCache();

        using var external = new OpenTail.Stingray.Engine.PagedKvCache(hp.NumLayers, hp.NumKvHeads, hp.HeadDim);
        float[] logitsExt = pass.PrefillEmbeddingsWithCache(rows, n, external, 0).ToArray();
        var kvExt = ReadKv(external, hp, n);

        Assert.Equal(logitsRef, logitsExt);
        for (int layer = 0; layer < hp.NumLayers; layer++)
        {
            Assert.Equal(kvRef.K[layer], kvExt.K[layer]);
            Assert.Equal(kvRef.V[layer], kvExt.V[layer]);
        }
    }

    [Fact]
    public void WithCache_RefusesASingleRow_WithoutWriting()
    {
        var path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(ModelFile);
        Assert.SkipWhen(path is null, $"{ModelFile} not present");
        using var handle = SharedModelCacheFixture.Instance.Acquire(path!);
        var model = handle.Model;
        var hp = OpenTail.Stingray.Engine.ArchitectureModelResolver.ResolveHyperparams(model);
        using var backend = new OpenTail.Stingray.Cpu.CpuBackend();
        using var pass = new OpenTail.Stingray.Engine.ForwardPass(model, backend, hp, maxContextLength: 256);
        using var external = new OpenTail.Stingray.Engine.PagedKvCache(hp.NumLayers, hp.NumKvHeads, hp.HeadDim);
        float[] row = Rows(1, hp.EmbeddingDim, seed: 3);

        Assert.False(pass.CanPrefillEmbeddingsWithCache(1));
        Assert.Throws<InvalidOperationException>(() => { pass.PrefillEmbeddingsWithCache(row, 1, external, 0); });
    }

    private static float[] Rows(int n, int width, int seed)
    {
        var rng = new Random(seed);
        var rows = new float[n * width];
        for (int i = 0; i < rows.Length; i++) rows[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        return rows;
    }

    private static (float[][] K, float[][] V) ReadKv(OpenTail.Stingray.Engine.PagedKvCache cache, OpenTail.Stingray.Core.ModelHyperparams hp, int n)
    {
        int kvDim = hp.NumKvHeads * hp.HeadDim;
        var k = new float[hp.NumLayers][];
        var v = new float[hp.NumLayers][];
        for (int layer = 0; layer < hp.NumLayers; layer++)
        {
            k[layer] = new float[n * kvDim];
            v[layer] = new float[n * kvDim];
            OpenTail.Stingray.Engine.KvHandoff.ExtractRows(cache, layer, n, hp.NumKvHeads, hp.HeadDim, k[layer], v[layer]);
        }
        return (k, v);
    }
}
