using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3ChatTemplateTests
{
    [Fact]
    public void RealLfm3Template_RendersBOSPlaceholderAndNoThinkingPrefix()
    {
        string? modelPath = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        Assert.SkipWhen(modelPath is null, "LFM3-Omni-2B-Q4_K_M.gguf not present");

        using var model = GgufModel.Open(modelPath!);
        GgufTokenizer tokenizer = GgufTokenizer.FromGgufModel(model);
        Assert.False(tokenizer.AddBosToken);
        Assert.Equal("<|startoftext|>", tokenizer.ChatTemplate?.BosToken);

        var renderer = new ChatTemplateRenderer("lfm3", tokenizer.ChatTemplate);
        Assert.True(renderer.ModelDefaultsThinkingOff);
        string prompt = renderer.Format(
            [("system", "You are a helpful assistant"),
             ("user", "<|image|>What colors are visible? Answer in one short sentence.")],
            enableThinking: !renderer.ModelDefaultsThinkingOff);

        Assert.Equal(
            "<|startoftext|><|im_start|>system\nYou are a helpful assistant<|im_end|>\n" +
            "<|im_start|>user\n<|image|>What colors are visible? Answer in one short sentence." +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>",
            prompt);
        Assert.Equal(1, prompt.Split("<|image|>", StringSplitOptions.None).Length - 1);
        Assert.DoesNotContain("<|vision_start|>", prompt);
        Assert.DoesNotContain("<|vision_end|>", prompt);
    }
}
