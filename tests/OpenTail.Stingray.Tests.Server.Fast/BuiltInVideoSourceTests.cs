using System.Text.Json;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class BuiltInVideoSourceTests
{
    [Fact]
    public async Task GeneratesOnlyForValidRequestsAndCollectsTheClip()
    {
        int calls = 0;
        var source = new BuiltInVideoSource((prompt, seed, _) =>
        {
            Assert.Equal("waves", prompt);
            Assert.Equal(42, seed);
            calls++;
            return [4, 5, 6];
        });
        Assert.Equal("generate_video", Assert.Single(await source.ListAsync(default)).Name);
        using var valid = JsonDocument.Parse("""{"prompt":"waves","seed":42}""");
        using var invalid = JsonDocument.Parse("""{"prompt":"waves","seed":"bad"}""");
        Assert.StartsWith("Error:", await source.CallAsync("generate_video", valid.RootElement, default));
        using var scope = VideoAttachments.Begin();
        Assert.StartsWith("Error:", await source.CallAsync("generate_video", invalid.RootElement, default));
        Assert.StartsWith("Video 1", await source.CallAsync("generate_video", valid.RootElement, default));
        Assert.Equal(new byte[] { 4, 5, 6 }, Assert.Single(VideoAttachments.Current!));
        Assert.Equal(1, calls);
    }

    [Fact]
    public async Task CanceledRequestsDoNotGenerate()
    {
        var source = new BuiltInVideoSource((_, _, _) => throw new Exception("must not generate"));
        using var args = JsonDocument.Parse("""{"prompt":"waves"}""");
        using var scope = VideoAttachments.Begin();
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            source.CallAsync("generate_video", args.RootElement, canceled.Token));
    }
    [Fact]
    public async Task CancellationAfterGenerationStartsReleasesTheRequest()
    {
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int calls = 0;
        var source = new BuiltInVideoSource((_, _, ct) =>
        {
            if (Interlocked.Increment(ref calls) == 1)
            {
                started.SetResult();
                ct.WaitHandle.WaitOne();
                ct.ThrowIfCancellationRequested();
            }
            return [4, 5, 6];
        });
        using var args = JsonDocument.Parse("""{"prompt":"waves"}""");
        using var scope = VideoAttachments.Begin();
        using var canceled = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        var request = source.CallAsync("generate_video", args.RootElement, canceled.Token);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        canceled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => request);
        Assert.Empty(VideoAttachments.Current!);
        Assert.StartsWith("Video 1", await source.CallAsync("generate_video", args.RootElement, default));
    }
}
