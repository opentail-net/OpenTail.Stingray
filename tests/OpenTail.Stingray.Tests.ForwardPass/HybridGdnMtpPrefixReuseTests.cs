using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using System.Runtime.InteropServices;
using Xunit;

namespace OpenTail.Stingray.Tests.ForwardPass;

public sealed class HybridGdnMtpPrefixReuseTests : HeavyTestBase
{
    [Fact]
    public void ReusedSnapshotKeepsActualHeadLengthAndCanCatchUp()
    {
        string? path = ModelLocator.FindDeep("Qwen3.5-4B-MTP-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen3.5 4B MTP checkpoint is absent");
        using var model = GgufModel.Open(path);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new CpuBackend();
        using var pass = new HybridGdnForwardPass(model, backend, ArchitectureModelResolver.ResolveHyperparams(model));
        int[] prefix = tokenizer.Encode("The quick brown fox jumps over the lazy dog.").ToArray();
        int[] suffix = tokenizer.Encode(" The next sentence begins here.").ToArray();
        int[] all = prefix.Concat(suffix).ToArray();
        Assert.True(prefix.Length > 3);

        pass.Prefill(prefix);
        pass.Prefill(suffix, prefix.Length);
        pass.PrefillMtp(all, 0);
        float[] expected = pass.MtpForward(all[0], all.Length, pass.HiddenAt(all.Length - 1)).ToArray();

        foreach (int headLength in new[] { 0, 3 })
        {
            pass.ResetCache();
            pass.Prefill(prefix);
            if (headLength > 0) pass.PrefillMtp(prefix.Take(headLength).ToArray(), 0);
            pass.CaptureSnapshot();
            pass.TruncateTo(prefix.Length);
            Assert.Equal(headLength, pass.MtpCacheLength);
            pass.Prefill(suffix, prefix.Length);
            pass.PrefillMtp(all.Skip(pass.MtpCacheLength).ToArray(), pass.MtpCacheLength);
            float[] actual = pass.MtpForward(all[0], all.Length, pass.HiddenAt(all.Length - 1)).ToArray();
            Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
        }

        pass.ResetCache();
        pass.Prefill(prefix);
        pass.CaptureSnapshot();
        pass.Prefill(suffix, prefix.Length);
        pass.PrefillMtp(all, 0);
        Assert.Equal(all.Length, pass.MtpCacheLength);
        pass.TruncateTo(prefix.Length);
        Assert.Equal(prefix.Length, pass.MtpCacheLength);

        pass.ResetCache();
        pass.Prefill(prefix);
        Assert.True(pass.SupportsBatchVerify);
        pass.BatchVerify(suffix.Take(2).ToArray(), prefix.Length);
        pass.RestoreBatchSnapshot(prefix.Length + 1);
        Assert.Equal(0, pass.MtpCacheLength);
    }
}
