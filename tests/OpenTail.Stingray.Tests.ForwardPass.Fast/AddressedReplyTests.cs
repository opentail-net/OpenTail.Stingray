namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>A reply made of addressed messages (Muse Glimmer) through the engine: the thought and the answer apart, the addresses nowhere.</summary>
public sealed class AddressedReplyTests
{
    private static readonly string[] Words =
        ["", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "assistant", " to", "=self", "=user", "hmm", "Paris", ".", " to=self", "user", " to=commentary", "=selfish"];

    private static int[] Ids(params string[] words) => [.. words.Select(w => Array.IndexOf(Words, w))];

    private static readonly int[] Prompt = Ids("<|start|>", "user", "<|message|>", "hmm", "<|eot|>", "<|start|>", "assistant");
    private static readonly int[] Reply =
        Ids(" to", "=self", "<|message|>", "hmm", "hmm", "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>", "Paris", ".", "<|eot|>");

    [Fact]
    public async Task ThoughtAndAnswerComeApart()
    {
        var (thought, answer) = await Run(Reply, new SamplingParams { Temperature = 0f, MaxNewTokens = 30 });
        Assert.Equal("hmmhmm", thought);
        Assert.Equal("Paris.", answer);
    }

    [Fact]
    public async Task AThoughtOverItsBudgetIsClosed_AndTheAnswerFollows()
    {
        // The second "hmm" is over the budget of one: the engine writes the end marker in its place.
        var (thought, answer) = await Run([.. Reply[..5], .. Reply[6..]], new SamplingParams { Temperature = 0f, MaxNewTokens = 30, MaxThinkingTokens = 1 });
        Assert.Equal("hmm", thought);
        Assert.Equal("Paris.", answer);
    }

    [Fact]
    public async Task WithThoughtsOff_TheAnswerIsStillAllowedItsMarker()
    {
        var (thought, answer) = await Run([.. Reply[..3], Reply[5], .. Reply[6..]], new SamplingParams { Temperature = 0f, MaxNewTokens = 30, ThinkingDisabled = true });
        Assert.Equal("", thought);
        Assert.Equal("Paris.", answer);
    }

    [Theory]
    [InlineData(" to=self", true)]
    [InlineData(" to=commentary", false)]
    [InlineData("=selfish", false)]
    public void OnlyAMessageToSelfIsAThought(string address, bool thought)
    {
        var reply = AddressedReply.For(new WordTokenizer(), Prompt)!;
        Assert.True(reply.Hides(Ids(address)[0]));
        Assert.Equal(!thought, reply.Hides(2));
        Assert.Equal(thought, reply.InThought);
        Assert.False(reply.Hides(Ids("hmm")[0]));
        Assert.Equal(!thought, reply.Hides(3));
        Assert.False(reply.InThought);
    }

    [Fact]
    public void APlainPromptStartsInTheText()
    {
        var reply = AddressedReply.For(new WordTokenizer(), Ids("hmm"))!;
        Assert.False(reply.Hides(Ids("Paris")[0]));
    }

    private static async Task<(string Thought, string Answer)> Run(int[] script, SamplingParams sp)
    {
        var tokenizer = new WordTokenizer();
        using var engine = new InferenceEngine(new ScriptedPass(script), tokenizer, "mock", thinkTokenId: 2, endThinkTokenId: 3);
        string thought = "", answer = "";
        await foreach (var c in engine.GenerateChunksAsync("prompt", sp, TestContext.Current.CancellationToken))
            if (c.Kind == GenerateChunkKind.Thinking) thought += c.Text;
            else if (c.Kind == GenerateChunkKind.Text) answer += c.Text;
        return (thought, answer);
    }

    private sealed class WordTokenizer : ITokenizer
    {
        public int VocabSize => Words.Length;
        public int EosTokenId => 4;
        public int BosTokenId => -1;
        public int UnknownTokenId => -1;
        public int PadTokenId => -1;
        public bool AddBosToken => false;
        public IReadOnlyDictionary<string, int> SpecialTokens { get; } = Enumerable.Range(1, 4).ToDictionary(i => Words[i]);
        public IReadOnlyList<int> Encode(string text) => Prompt;
        public string Decode(IEnumerable<int> tokens) => string.Concat(tokens.Select(t => Words[t]));
        public byte[] DecodeBytes(int token) => Encoding.UTF8.GetBytes(Words[token]);
    }

    /// <summary>Gives the script's next word as the only choice, whatever it is fed.</summary>
    private sealed class ScriptedPass(int[] script) : IForwardPass
    {
        private readonly float[] _logits = new float[Words.Length];
        private int _next;
        public int VocabSize => Words.Length;
        public int MaxSeqLen => 256;
        public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0) => Step();
        public ReadOnlySpan<float> Forward(int token, int position) => Step();
        public void ResetCache() { }
        public void TruncateTo(int length) { }
        public void Dispose() { }

        private float[] Step()
        {
            Array.Fill(_logits, -10f);
            _logits[_next < script.Length ? script[_next] : 4] = 10f;
            _next++;
            return _logits;
        }
    }
}
