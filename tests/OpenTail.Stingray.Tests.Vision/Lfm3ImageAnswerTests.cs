using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

/// <summary>
/// End-to-end CPU image answer through the engine's generic image splice. The fixture is also
/// queried with the pinned llama.cpp mtmd runner recorded in the LFM3 coverage plan.
/// </summary>
public sealed class Lfm3ImageAnswerTests
{
    private const string TextModelFileName = "LFM3-Omni-2B-Q4_K_M.gguf";
    private const string MmprojFileName = "mmproj-LFM3-Omni-2B-Q8_0.gguf";

    [Fact(Timeout = 180_000)]
    public async Task EngineImageAnswer_NamesBothColours()
    {
        string? modelPath = VisionTestPaths.FindAnywhere(TextModelFileName);
        Assert.SkipWhen(modelPath is null, $"{TextModelFileName} not present");
        string? mmprojPath = VisionTestPaths.FindAnywhere(MmprojFileName);
        Assert.SkipWhen(mmprojPath is null, $"{MmprojFileName} not present");

        string imagePath = Path.Combine(AppContext.BaseDirectory, "TestData", "lfm3-red-blue.png");
        Assert.True(File.Exists(imagePath), $"Image fixture not found at {imagePath}.");

        using var model = GgufModel.Open(modelPath!);
        using var source = new GoldenForwardPassSource(model, maxContextLength: 512);
        IForwardPass pass = source.Create();
        GgufTokenizer tokenizer = GgufTokenizer.FromGgufModel(model);

        int open = Assert.Single(tokenizer.Encode("<|vision_start|>"));
        int close = Assert.Single(tokenizer.Encode("<|vision_end|>"));
        int placeholder = Assert.Single(tokenizer.Encode("<|image|>"));

        using var engine = new InferenceEngine(pass, tokenizer, "LFM3-Omni-2B", -1, -1);
        engine.EnableImageInput(new Lfm3VisionEmbedder(mmprojPath!), open, close, placeholder);
        Assert.True(engine.SupportsImageInput);

        const string prompt = "<|startoftext|><|im_start|>system\nYou are a helpful assistant<|im_end|>\n" +
            "<|im_start|>user\n<|image|>What colors are visible? Answer in one short sentence." +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>";
        byte[] image = await File.ReadAllBytesAsync(imagePath, TestContext.Current.CancellationToken);
        var sampling = new SamplingParams { Temperature = 0f, MaxNewTokens = 48 };
        var answer = new StringBuilder();
        await foreach (GenerateChunk chunk in engine.GenerateImageChunksAsync(prompt, [image], sampling)
                           .WithCancellation(TestContext.Current.CancellationToken))
        {
            if (chunk.Kind == GenerateChunkKind.Text)
                answer.Append(chunk.Text);
        }

        string text = answer.ToString();
        Console.WriteLine($"LFM3_ENGINE_IMAGE_ANSWER {text}");
        Assert.Contains("red", text, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("blue", text, StringComparison.OrdinalIgnoreCase);

        Lfm3RgbImage sourceImage = Lfm3ImageProcessor.LoadImage(imagePath);
        (int resizedWidth, int resizedHeight) = Lfm3ImageProcessor.SmartResize(sourceImage.Width, sourceImage.Height);
        int addedImageTokens = Lfm3ImageProcessor.TokenCount(resizedWidth, resizedHeight) + 1;
        string overContextPrompt = prompt;
        while (tokenizer.Encode(overContextPrompt).Count + addedImageTokens <= pass.MaxSeqLen)
            overContextPrompt = overContextPrompt.Replace(
                "Answer in one short sentence.", "Answer in one short sentence. extra", StringComparison.Ordinal);
        int plainTokenCount = tokenizer.Encode(overContextPrompt).Count;
        Assert.InRange(plainTokenCount, 1, pass.MaxSeqLen);
        Assert.True(plainTokenCount + addedImageTokens > pass.MaxSeqLen);

        var emittedChunks = new List<GenerateChunk>();
        async Task ConsumeOverContextRequest()
        {
            await foreach (GenerateChunk chunk in engine.GenerateImageChunksAsync(overContextPrompt, [image], sampling)
                               .WithCancellation(TestContext.Current.CancellationToken))
                emittedChunks.Add(chunk);
        }

        await Assert.ThrowsAsync<ContextLimitExceededException>(ConsumeOverContextRequest);
        Assert.DoesNotContain(emittedChunks, chunk => chunk.Kind == GenerateChunkKind.Usage);
    }
}
