using System.Diagnostics;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Sessions;

/// <summary>
/// The restart proof of <see cref="HotSessionGreedyReplayTests"/> for qwen4exp, whose state is recurrent (nothing can be rebuilt
/// from KV pages): one process runs two turns and saves the session, a second process restores it and runs a third, and the whole
/// conversation must equal a replay that never stopped. Two child processes, since static state is shared within one.
/// Real checkpoint, greedy.
/// </summary>
public sealed class Qwen4ExpColdRestartTests : HeavyTestBase
{
    private const string TrunkFileName = "Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf";
    private const string PhaseVariable = "OPENTAIL_TEST_QWEN4_RESTART_PHASE";
    private const string StorageVariable = "OPENTAIL_TEST_QWEN4_RESTART_STORAGE";
    private const int NewTokens = 6;

    [Fact]
    public void Session_RestoredInAnotherProcess_ContinuesAsIfItNeverStopped()
    {
        Assert.SkipUnless(ModelLocator.FindDeep(TrunkFileName) is not null, $"{TrunkFileName} is required (paged, 72.5 GB).");
        string storage = Path.Combine(Path.GetTempPath(), $"opentail_qwen4_restart_{Guid.NewGuid():N}");
        try
        {
            RunChild("persist", storage);
            RunChild("restore", storage);
        }
        finally
        {
            if (Directory.Exists(storage)) Directory.Delete(storage, recursive: true);
        }
    }

    /// <summary>Child entry point; does nothing when the suite runs it directly.</summary>
    [Fact]
    public async Task Child()
    {
        string? phase = Environment.GetEnvironmentVariable(PhaseVariable);
        if (string.IsNullOrEmpty(phase)) return;
        string storage = Environment.GetEnvironmentVariable(StorageVariable) ?? throw new InvalidOperationException("No storage directory.");

        using var model = GgufModel.Open(ModelLocator.FindDeep(TrunkFileName)!);
        int totalLayers = (int)Convert.ToInt64(model.Metadata["qwen4exp.block_count"]);
        var hp = Engine.Qwen4ExpHyperparams.FromMetadata(model.Metadata, totalLayers);
        using var pass = new Engine.Qwen4ExpForwardPass(model, hp, Engine.Qwen4ExpTensorSet.Load(model, hp, totalLayers));
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var engine = new ContinuousBatchingEngine(new Engine.Qwen4ExpBatchedForwardPass(pass, hp, totalLayers), tokenizer, "qwen4-restart", maxBatchSize: 1);
        var hot = new HotSessionRuntime(engine, tokenizer);
        var cold = new ColdSessionRuntime(hot, engine, storage);
        var address = new SessionAddress("qwen4-restart", "qwen4exp", "thread", TrunkFileName);
        var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = NewTokens };

        if (phase == "persist")
        {
            using var session = cold.Create(address);
            var first = await session.RunTurnAsync("The capital of France is", sp, SessionRevision.Initial, SessionOperationId.New(),
                SessionRequestDigest.FromCanonicalValue("turn-1"));
            Assert.Equal(SessionOperationState.Completed, first.Operation.State);
            var second = await session.RunTurnAsync(" The capital of Germany is", sp, first.Operation.CommittedRevision!.Value,
                SessionOperationId.New(), SessionRequestDigest.FromCanonicalValue("turn-2"));
            Assert.Equal(SessionOperationState.Completed, second.Operation.State);
            cold.EvictToDisk(session, address.ModelFingerprint);
            Assert.True(File.Exists(Path.Combine(storage, $"{address.ToSessionId().Value:N}.manifest")), "no session manifest was written");
            return;
        }

        Assert.Equal("restore", phase);
        using var restored = cold.OpenOrCreate(address);
        var third = await restored.RunTurnAsync(" and the capital of Spain is", sp, hot.GetSessionSnapshot(restored.SessionId).CommittedRevision,
            SessionOperationId.New(), SessionRequestDigest.FromCanonicalValue("turn-3"));
        Assert.Equal(SessionOperationState.Completed, third.Operation.State);

        // The log holds the exact tokens of every turn, prompt and reply alternating: replay them on a fresh state.
        var log = restored.Cursor.ExecutionLog;
        Assert.Equal(6, log.Length);
        var replay = new Engine.Qwen4ExpBatchedForwardPass(pass, hp, totalLayers);
        using var cache = replay.CreateCache();
        int pos = 0;
        for (int i = 0; i < log.Length; i += 2)
        {
            var prompt = Assert.IsType<TokenSegment>(log[i]);
            var generated = Assert.IsType<TokenSegment>(log[i + 1]);
            float[] logits = replay.PrefillWithCache(prompt.TokenIds, cache, pos).ToArray();
            pos += prompt.TokenIds.Length;
            var replayed = new List<int>();
            for (int t = 0; t < generated.TokenIds.Length; t++)
            {
                replayed.Add(Sampler.Greedy(logits));
                logits = replay.BatchForwardMulti([replayed[^1]], [pos], [cache])[0];
                pos++;
            }
            Assert.Equal(generated.TokenIds, replayed);
        }
    }

    private static void RunChild(string phase, string storage)
    {
        var start = new ProcessStartInfo(Environment.ProcessPath ?? throw new InvalidOperationException("No test executable path."))
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        start.ArgumentList.Add("-method");
        start.ArgumentList.Add($"{typeof(Qwen4ExpColdRestartTests).FullName}.{nameof(Child)}");
        start.Environment[GateHeldByParentVariable] = "1";   // this test holds the heavy-test gate; the child must not wait for it
        start.Environment[PhaseVariable] = phase;
        start.Environment[StorageVariable] = storage;
        using var child = Process.Start(start) ?? throw new InvalidOperationException($"Could not start the '{phase}' child.");
        // Both pipes are drained while waiting: a child that fills one would otherwise never exit.
        Task<string> output = child.StandardOutput.ReadToEndAsync(), error = child.StandardError.ReadToEndAsync();
        if (!child.WaitForExit((int)TimeSpan.FromMinutes(15).TotalMilliseconds))
        {
            child.Kill(entireProcessTree: true);
            throw new TimeoutException($"The '{phase}' child did not exit within 15 minutes.");
        }
        Assert.True(child.ExitCode == 0, $"The '{phase}' child exited {child.ExitCode}.{Environment.NewLine}{output.Result}{Environment.NewLine}{error.Result}");
        Assert.Contains("Total: 1", output.Result);   // a renamed method would run nothing and still exit 0
    }
}
