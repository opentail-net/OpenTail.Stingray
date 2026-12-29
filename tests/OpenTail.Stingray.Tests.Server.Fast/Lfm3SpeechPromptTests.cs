using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3SpeechPromptTests
{
    [Fact]
    public void Render_MatchesTtsTemplateDefaultsAndControls()
    {
        Assert.Equal("<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n" +
            "<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n<think></think><|audio_start|>",
            Lfm3SpeechPrompt.Render("Hello."));
        Assert.Contains("Perform TTS in British English using a male voice.", Lfm3SpeechPrompt.Render("Hello.", "EN-GB", "MALE"));
        Assert.Contains("Perform TTS in French using a female voice.", Lfm3SpeechPrompt.Render("Bonjour.", "French", "other"));
        Assert.Contains("Perform TTS in French using a female voice.", Lfm3SpeechPrompt.Render("Bonjour.", "FR", ""));
    }

    private sealed class Tokenizer(IReadOnlyDictionary<string, int> tokens) : ITokenizer
    {
        public IReadOnlyDictionary<string, int> SpecialTokens => tokens;
        public IReadOnlyList<int> Encode(string text) => [];
        public string Decode(IEnumerable<int> tokens) => "";
        public byte[] DecodeBytes(int token) => [];
        public int VocabSize => 10;
        public int BosTokenId => 0;
        public int EosTokenId => 4;
        public int UnknownTokenId => 0;
        public int PadTokenId => 0;
        public bool AddBosToken => false;
    }

    [Fact]
    public void Resolve_RequiresEveryControlToken()
    {
        var tokens = new Dictionary<string, int>
        {
            [Lfm3SpeechPrompt.Bos] = 0, [Lfm3SpeechPrompt.AudioStart] = 1,
            [Lfm3SpeechPrompt.MixedStart] = 2, [Lfm3SpeechPrompt.TextEnd] = 3, [Lfm3SpeechPrompt.ImEnd] = 4,
        };
        Assert.Equal(new Lfm3SpeechPrompt.Controls(0, 1, 2, 3, 4), Lfm3SpeechPrompt.Resolve(new Tokenizer(tokens)));
        tokens.Remove(Lfm3SpeechPrompt.AudioStart);
        Assert.Throws<NotSupportedException>(() => Lfm3SpeechPrompt.Resolve(new Tokenizer(tokens)));
    }

    [Fact]
    public void RealTokenizer_ResolvesSpeechControls()
    {
        string? path = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q4 checkpoint required.");
        using var model = GgufModel.Open(path!);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        var controls = Lfm3SpeechPrompt.Resolve(tokenizer);
        Assert.Equal(new[] { controls.AudioStart }, tokenizer.Encode(Lfm3SpeechPrompt.AudioStart));
        Assert.Equal(controls.AudioStart, tokenizer.Encode(Lfm3SpeechPrompt.Render("Hello."))[^1]);
    }
}
