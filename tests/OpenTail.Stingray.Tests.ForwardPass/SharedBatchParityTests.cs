using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass;

/// <summary>
/// Two requests answered in one batch get what each gets alone. The shared trunk is the plain Llama one; families with post norms, parallel blocks,
/// scales, windows or latent attention were sent through it all the same until 2027-01-01, without an error. The check of draft words had the same fault.
/// </summary>
public sealed class SharedBatchParityTests : HeavyTestBase
{
    public static TheoryData<string> Files =>
    [
        "Qwen3-0.6B-Q8_0.gguf",                                 // norms on Q and K
        "SmolLM3-Q4_K_M.gguf",                                  // layers without rotary positions
        "ibm-granite_granite-3.3-2b-instruct-Q4_K_M.gguf",      // scales on embeddings, residuals and logits
        "c4ai-command-r7b-12-2024-Q4_K_M.gguf",                 // attention and feed-forward side by side, sliding windows
        "THUDM_GLM-4-9B-0414-Q4_K_M.gguf",                      // norms after the blocks
        "smallcloudai-Refact-1_6B-fim-Q8_0.gguf",               // positions as a bias on the scores
        "minicpm3-4b-q4_k_m.gguf",                              // latent attention
    ];

    [Theory]
    [MemberData(nameof(Files))]
    public void TwoRequestsInABatch_GetWhatEachGetsAlone(string file)
    {
        var path = Engine.Verification.ModelLocator.FindDeep(file);
        Assert.SkipUnless(path is not null, $"{file} is not on this machine");
        using var handle = SharedModelCacheFixture.Instance.Acquire(path);
        var hp = Engine.ArchitectureModelResolver.ResolveHyperparams(handle.Model.Metadata);
        using var backend = new CpuBackend();
        using var pass = new Engine.ForwardPass(handle.Model, backend, hp);

        int[][] prompts = [[.. Enumerable.Range(0, 24).Select(i => 1000 + 37 * i)], [.. Enumerable.Range(0, 9).Select(i => 2000 + 53 * i)]];
        int[] next = [1500, 2500];
        int[] at = [prompts[0].Length, prompts[1].Length];

        var read = new float[2][];
        var told = new float[2][];
        for (int i = 0; i < 2; i++)
        {
            using var alone = pass.CreateCache();
            read[i] = pass.PrefillWithCache(prompts[i], alone).ToArray();
            told[i] = pass.ForwardWithCache(next[i], at[i], alone).ToArray();
        }

        using var first = pass.CreateCache();
        using var second = pass.CreateCache();
        var together = pass.PrefillPackedMulti([prompts[0], prompts[1]], [0, 0], [first, second], [true, true]);
        for (int i = 0; i < 2; i++) AssertSame(read[i], together[i]!, $"reading, request {i}");
        var batch = pass.BatchForwardMulti(next, at, [first, second]);
        for (int i = 0; i < 2; i++) AssertSame(told[i], batch[i], $"answering, request {i}");
    }

    [Theory]
    [MemberData(nameof(Files))]
    public void DraftWordsCheckedTogether_GetWhatEachGetsInTurn(string file)
    {
        var path = Engine.Verification.ModelLocator.FindDeep(file);
        Assert.SkipUnless(path is not null, $"{file} is not on this machine");
        using var handle = SharedModelCacheFixture.Instance.Acquire(path);
        var hp = Engine.ArchitectureModelResolver.ResolveHyperparams(handle.Model.Metadata);
        using var backend = new CpuBackend();
        using var pass = new Engine.ForwardPass(handle.Model, backend, hp);

        int[] prompt = [.. Enumerable.Range(0, 24).Select(i => 1000 + 37 * i)];
        int[] drafts = [1500, 1611, 1722, 1833, 1944];
        pass.Prefill(prompt);
        var inTurn = drafts.Select((token, i) => pass.Forward(token, prompt.Length + i).ToArray()).ToArray();
        pass.TruncateTo(prompt.Length);
        var together = pass.BatchVerify(drafts, prompt.Length);
        for (int i = 0; i < drafts.Length; i++) AssertSame(inTurn[i], together[i], $"draft word {i}");
    }

    private static void AssertSame(float[] expected, float[] actual, string what)
    {
        float worst = 0;
        for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        Assert.True(worst < 0.05f, $"{what}: a logit is {worst} off; best token {Array.IndexOf(actual, actual.Max())}, alone {Array.IndexOf(expected, expected.Max())}");
    }
}
