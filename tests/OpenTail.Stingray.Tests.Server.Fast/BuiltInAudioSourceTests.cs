using System.Text.Json;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class BuiltInAudioSourceTests
{
    [Fact]
    public async Task ListsOnlyConfiguredToolsAndValidatesArguments()
    {
        int calls = 0;
        var source = new BuiltInAudioSource((_, _, _, _) => { calls++; return [1, 2, 3]; }, music: true, sound: false);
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
        var source = new BuiltInAudioSource((_, _, _, _) => throw new Exception("must not generate"), true, true);
        using var args = JsonDocument.Parse("""{"prompt":"rain"}""");
        Assert.StartsWith("Error:", await source.CallAsync(BuiltInAudioSource.SoundTool, args.RootElement, default));
        using var scope = AudioAttachments.Begin();
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => source.CallAsync(BuiltInAudioSource.SoundTool, args.RootElement, canceled.Token));
    }
}
