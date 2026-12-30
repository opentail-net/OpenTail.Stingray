using System.Diagnostics;
using OpenTail.Stingray;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4SafeTensorsApiTests
{
    [Fact]
    public async Task NativeCheckpointRunsThroughPublicApi()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_API") == "1",
            "Native checkpoint API check requires explicit opt-in.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_SAFETENSORS"));
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var process = Process.GetCurrentProcess();
        var timer = Stopwatch.StartNew();
        using var model = Model.Load(new ModelParams(directory!) { Backend = "cpu", GpuLayerCount = 0 });
        double loadSeconds = timer.Elapsed.TotalSeconds;
        Assert.False(model.IsGguf);
        Assert.Equal("qwen4exp", model.Architecture);
        using var context = (ModelContext)model.CreateContext(new ContextParams
        {
            ContextSize = 512, MaxConcurrentSequences = 1, ThreadCount = 12
        });
        double contextSeconds = timer.Elapsed.TotalSeconds - loadSeconds;
        const string prompt = "The sum of two and two is";
        int tokenCount = context.Tokenizer.Encode(prompt).Count;
        Assert.True(tokenCount > 0);
        var chunks = new List<GenerateChunk>();
        var generationTimer = Stopwatch.StartNew();
        await foreach (var chunk in context.Engine.GenerateChunksAsync(prompt, new SamplingParams
        {
            Temperature = 0, MaxNewTokens = 2, SpecType = SpecType.None
        })) chunks.Add(chunk);
        double generationSeconds = generationTimer.Elapsed.TotalSeconds;
        var usage = Assert.Single(chunks, c => c.Kind == GenerateChunkKind.Usage);
        Assert.Equal(tokenCount, usage.PromptTokens);
        Assert.Single(chunks, c => c.Kind == GenerateChunkKind.Stop);
        Assert.Contains(chunks, c => (c.Kind is GenerateChunkKind.Text or GenerateChunkKind.Thinking) && !string.IsNullOrEmpty(c.Text));
        process.Refresh();
        Console.WriteLine($"Native CPU API: load {loadSeconds:F2}s, context {contextSeconds:F2}s, " +
            $"generation {generationSeconds:F2}s, " +
            $"process peak working set {process.PeakWorkingSet64 / 1048576} MiB.");
    }
}
