using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The prompt with the released checkpoint's own tokenizer.</summary>
public sealed class VibeVoiceTtsPromptBuilderRealWeightsTests : HeavyTestBase
{
    internal static GgufTokenizer Tokenizer(GgufModel model) => GgufTokenizer.FromSource(HuggingFaceTokenizerSource.FromJson(AudioCppEmbeddedFiles.Get(model, "tokenizer.json")).Source!);

    internal static int[] Prompt(GgufModel model, string script)
    {
        var tokenizer = Tokenizer(model);
        return VibeVoiceTtsPromptBuilder.BuildPrompt(text => tokenizer.Encode(text), VibeVoiceTtsPromptBuilder.ParseScript(script));
    }

    [Fact]
    public void ThePrompt_IsTheTemplate_WithTheStartTokenAtItsEnd()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/vibevoice-tts/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf");
        Assert.SkipUnless(path != null, "vibevoice-1.5b-q8_0.gguf not found");
        using var model = GgufModel.Open(path!);
        int[] prompt = Prompt(model, "Speaker 1: Hello there.");
        Assert.Equal(15226, prompt[0]); // " Transform", as in the reference
        Assert.Equal(VibeVoiceTtsWeights.SpeechStart, prompt[^1]);
        Assert.Equal(" Transform the text provided by various speakers into speech output, utilizing the distinct voice of each respective speaker.\n Text input:\n Speaker 0: Hello there.\n Speech output:\n",
            Tokenizer(model).Decode(prompt[..^1]));
    }
}
