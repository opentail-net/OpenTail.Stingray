using System.Text.Json;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class BuiltInAudioSourceTests
{
    [Fact]
    public async Task ListsOnlyConfiguredToolsAndValidatesArguments()
    {
        int calls = 0;
        var source = new BuiltInAudioSource((_, _, _, _, _) => { calls++; return [1, 2, 3]; }, music: true, sound: false);
        var tools = await source.ListAsync(default);
        Assert.Equal(BuiltInAudioSource.MusicTool, Assert.Single(tools).Name);
        using var valid = JsonDocument.Parse("""{"prompt":"soft piano","seconds":2,"seed":7}""");
        using var invalid = JsonDocument.Parse("""{"prompt":"soft piano","seconds":"bad"}""");
        using var scope = AudioAttachments.Begin();
        Assert.StartsWith("Error:", await source.CallAsync(BuiltInAudioSource.SoundTool, valid.RootElement, default));
        Assert.StartsWith("Error:", await source.CallAsync(BuiltInAudioSource.MusicTool, invalid.RootElement, default));
        Assert.StartsWith("Audio 1", await source.CallAsync(BuiltInAudioSource.MusicTool, valid.RootElement, default));
        Assert.Equal(1, calls);
        Assert.Equal(new byte[] { 1, 2, 3 }, Assert.Single(AudioAttachments.Current!));
    }

    [Fact]
    public async Task RequiresAnActiveCollectorAndHonorsCancellation()
    {
        var source = new BuiltInAudioSource((_, _, _, _, _) => throw new Exception("must not generate"), true, true);
        using var args = JsonDocument.Parse("""{"prompt":"rain"}""");
        Assert.StartsWith("Error:", await source.CallAsync(BuiltInAudioSource.SoundTool, args.RootElement, default));
        using var scope = AudioAttachments.Begin();
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => source.CallAsync(BuiltInAudioSource.SoundTool, args.RootElement, canceled.Token));
    }
    [Fact]
    public async Task CancellationAfterGenerationStartsReleasesTheRequest()
    {
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int calls = 0;
        var source = new BuiltInAudioSource((_, _, _, _, ct) =>
        {
            if (Interlocked.Increment(ref calls) == 1)
            {
                started.SetResult();
                ct.WaitHandle.WaitOne();
                ct.ThrowIfCancellationRequested();
            }
            return [1, 2, 3];
        }, true, false);
        using var args = JsonDocument.Parse("""{"prompt":"rain"}""");
        using var scope = AudioAttachments.Begin();
        using var canceled = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        var request = source.CallAsync(BuiltInAudioSource.MusicTool, args.RootElement, canceled.Token);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        canceled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => request);
        Assert.Empty(AudioAttachments.Current!);
        Assert.StartsWith("Audio 1", await source.CallAsync(BuiltInAudioSource.MusicTool, args.RootElement, default));
    }
}
