namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Stopping an image that is being drawn (review 2026-12-22, R4 and R8): a cancelled request ends at the next denoising step,
/// the next image can start, and disposing the generator waits for the drawing to stop. The drawing itself is a stand-in.
/// </summary>
public sealed class ServerImageGeneratorCancellationTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("stingray-image-test-").FullName;
    private readonly string _model;

    public ServerImageGeneratorCancellationTests()
    {
        _model = Path.Combine(_dir, "sdxl-turbo.safetensors");
        File.WriteAllBytes(_model, [0]);
        File.WriteAllText(Path.Combine(_dir, "clip_tokenizer.json"), "{}");
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Cancelling_StopsAtTheNextStep_AndTheNextImageIsMade(bool edit)
    {
        var pipeline = new FakePipeline();
        var drawing = new SteppedDrawing(pipeline);
        using var generator = Create(pipeline, drawing);
        using var cancel = new CancellationTokenSource();

        Task first = edit
            ? generator.EditAsync("p", new byte[8 * 8 * 3], 8, 8, 0.5f, 1, -1, -1f, cancel.Token)
            : Make(generator, cancel.Token);
        Assert.True(drawing.Started.Wait(TimeSpan.FromSeconds(10)));
        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => first.WaitAsync(TimeSpan.FromSeconds(10)));
        Assert.True(drawing.StoppedEarly);

        drawing.Steps = 1;
        Assert.Equal([7], Assert.Single(await Make(generator, CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(10))));
    }

    [Fact]
    public async Task Dispose_StopsTheImage_AndFreesThePipelineOnlyAfterwards()
    {
        var pipeline = new FakePipeline();
        var drawing = new SteppedDrawing(pipeline);
        var generator = Create(pipeline, drawing);

        var image = Make(generator, CancellationToken.None);
        Assert.True(drawing.Started.Wait(TimeSpan.FromSeconds(10)));
        generator.Dispose();

        Assert.True(pipeline.Disposed);
        Assert.False(drawing.SawDisposedPipeline);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => image);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => Make(generator, CancellationToken.None));
        generator.Dispose(); // a second call does nothing
    }

    [Fact]
    public async Task Dispose_LeavesThePipelineAlone_WhenTheImageDoesNotStopInTime()
    {
        var pipeline = new FakePipeline();
        using var release = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        var generator = new ServerImageGenerator(_model)
        {
            LoadOverride = () => pipeline,
            DrainTimeout = TimeSpan.FromMilliseconds(50),
            DrawOverride = (_, progress) => { started.Set(); release.Wait(); progress(1, 1); },
        };

        var image = Make(generator, CancellationToken.None);
        Assert.True(started.Wait(TimeSpan.FromSeconds(10)));
        generator.Dispose();
        Assert.False(pipeline.Disposed);

        release.Set();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => image);
    }

    private ServerImageGenerator Create(FakePipeline pipeline, SteppedDrawing drawing) =>
        new(_model) { LoadOverride = () => pipeline, DrawOverride = drawing.Draw };

    private static Task<List<byte[]>> Make(ServerImageGenerator g, CancellationToken ct) =>
        g.GenerateAsync("p", null, 8, 8, 1, seed: 1, steps: -1, guidance: -1f, ct);

    private sealed class FakePipeline : IDisposable
    {
        public volatile bool Disposed;
        public void Dispose() => Disposed = true;
    }

    /// <summary>Draws in short steps, up to 30 s unless it is stopped.</summary>
    private sealed class SteppedDrawing(FakePipeline pipeline)
    {
        public readonly ManualResetEventSlim Started = new();
        public volatile bool StoppedEarly, SawDisposedPipeline;
        public volatile int Steps = 3000;

        public void Draw(string file, Action<int, int> progress)
        {
            int steps = Steps;
            for (int i = 0; i < steps; i++)
            {
                Thread.Sleep(10);
                if (pipeline.Disposed) SawDisposedPipeline = true;
                Started.Set();
                try { progress(i + 1, steps); }
                catch (OperationCanceledException) { StoppedEarly = true; throw; }
            }
            File.WriteAllBytes(file, [7]);
        }
    }
}
