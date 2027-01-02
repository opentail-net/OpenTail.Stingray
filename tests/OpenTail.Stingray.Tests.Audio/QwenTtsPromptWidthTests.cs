using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsPromptWidthTests
{
    [Fact]
    public void CodecRowsUseTheProjectionOutputWidth()
    {
        var weights = new QwenTtsTalkerPromptBuilder.Weights
        {
            TextEmbd = [], Fc1Weight = [], Fc1Bias = [], Fc2Weight = [],
            Fc2Bias = new float[2048],
            CodecEmbd = Enumerable.Range(0, 4096).Select(i => (float)i).ToArray(),
            Specials = new(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };
        var row = QwenTtsTalkerPromptBuilder.CodecEmbedRow(weights, 1);
        Assert.Equal(2048, row.Length);
        Assert.Equal(2048f, row[0]);
        Assert.Equal(4095f, row[^1]);
    }

    [Fact]
    public void TextProjectionUsesTheOutputWidth()
    {
        const int input = QwenTtsTalkerPromptBuilder.TextEmbedDim;
        var weights = new QwenTtsTalkerPromptBuilder.Weights
        {
            TextEmbd = new float[input], Fc1Weight = new float[input * input],
            Fc1Bias = new float[input], Fc2Weight = new float[2 * input],
            Fc2Bias = [3f, 7f], CodecEmbd = [],
            Specials = new(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };
        Assert.Equal([3f, 7f, 3f, 7f], QwenTtsTalkerPromptBuilder.ProjectTextIds(weights, [0, 0]));
    }

    [Fact]
    public void RealSeventeenBPromptUsesItsFullWidth()
    {
        string? path = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_17B");
        Assert.SkipUnless(path is not null && File.Exists(path), "Set STINGRAY_TEST_QWEN_TTS_17B to a 1.7B talker GGUF.");
        using var model = GgufModel.Open(path!);
        var weights = QwenTtsTalkerPromptBuilder.Weights.Load(model);
        Assert.Equal(2048, weights.HiddenDim);
        var tokenizer = QwenTtsTalkerPromptBuilder.Tokenizer(model);
        var (embedding, rows) = QwenTtsTalkerPromptBuilder.BuildBasePrompt(weights, tokenizer, "Hello there.");
        Assert.Equal(rows * weights.HiddenDim, embedding.Length);
        Assert.All(embedding, value => Assert.True(float.IsFinite(value)));
    }}
