using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using static OpenTail.Stingray.Tests.Core.ContinuousBatchingCancellationMemoryTests;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// What an error does to the batching engine (review 2026-12-22, R1). An error in the shared forward pass stops the engine:
/// running requests get it, and later requests are refused at once instead of waiting for a loop that no longer runs. An
/// error that belongs to one request ends that request only. Synthetic.
/// </summary>
public sealed class ContinuousBatchingFailureTests
{
    private static readonly SamplingParams Greedy = new() { Temperature = 0f, MaxNewTokens = 8 };

    [Fact]
    public async Task ForwardPassError_StopsTheEngine_AndLaterRequestsAreRefusedAtOnce()
    {
        var fwd = new CountingForwardPass(failAtStep: 3);
        using var engine = new ContinuousBatchingEngine(fwd, new ByteTokenizer(), "fails", maxBatchSize: 2);
        Assert.False(engine.HasFailed);

        var first = await Assert.ThrowsAsync<IOException>(() => Run(engine, Greedy));
        Assert.Equal(CountingForwardPass.FailureMessage, first.Message);

        // On the old code this request waited for ever; the timeout turns that into a failure of the test.
        var later = await Assert.ThrowsAsync<EngineFailedException>(() => Run(engine, Greedy));
        Assert.IsType<IOException>(later.InnerException);
        Assert.True(engine.HasFailed);
        Assert.Equal(0, engine.QueueDepth);
        Assert.Equal(0, engine.ActiveRequests);
        Assert.Equal(fwd.Created, fwd.Disposed);
    }

    [Fact]
    public async Task ErrorOnTheFirstToken_EndsThatRequestOnly()
    {
        var fwd = new CountingForwardPass();
        using var engine = new ContinuousBatchingEngine(fwd, new ByteTokenizer(), "first-token", maxBatchSize: 2);

        // A choice list with nothing in it allows no token at all.
        await Assert.ThrowsAsync<InvalidOperationException>(() => Run(engine, Greedy with { AllowedChoices = [""] }));

        await AssertStillServes(engine, fwd);
    }

    [Fact]
    public async Task ErrorWhileDecoding_EndsThatRequestOnly_AndItsNeighbourFinishes()
    {
        var fwd = new CountingForwardPass(stepDelay: TimeSpan.FromMilliseconds(2));
        using var engine = new ContinuousBatchingEngine(fwd, new ByteTokenizer(), "decode", maxBatchSize: 2);

        var neighbour = Run(engine, Greedy with { MaxNewTokens = 200 });
        await Assert.ThrowsAsync<FormatException>(() => Run(engine, Greedy with { Constraint = new FailingConstraint(failAt: 4) }));

        Assert.Equal(new string('a', 200), await neighbour);
        await AssertStillServes(engine, fwd);
    }

    private static async Task AssertStillServes(ContinuousBatchingEngine engine, CountingForwardPass fwd)
    {
        Assert.Equal("aaaaaaaa", await Run(engine, Greedy));
        Assert.False(engine.HasFailed);
        // The output ends just before the engine releases its counters on some paths, so allow a moment.
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
        while ((engine.ActiveRequests != 0 || engine.CommittedKvTokens != 0 || fwd.Created != fwd.Disposed) && DateTime.UtcNow < deadline)
            await Task.Delay(5);
        Assert.Equal(0, engine.ActiveRequests);
        Assert.Equal(0, engine.CommittedKvTokens);
        Assert.Equal(fwd.Created, fwd.Disposed);
    }

    private static async Task<string> Run(ContinuousBatchingEngine engine, SamplingParams sp)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        string text = "";
        await foreach (var chunk in engine.GenerateChunksAsync("Q", sp, timeout.Token))
            if (chunk.Kind == GenerateChunkKind.Text) text += chunk.Text;
        return text;
    }

    private sealed class FailingConstraint(int failAt) : ITokenConstraint
    {
        private int _accepted;
        public bool IsConstraining => false;
        public ReadOnlySpan<float> Filter(ReadOnlySpan<float> logits) => logits;
        public void Accept(int token)
        {
            if (++_accepted == failAt) throw new FormatException("constraint failed");
        }
        public void Reset() => _accepted = 0;
    }
}
