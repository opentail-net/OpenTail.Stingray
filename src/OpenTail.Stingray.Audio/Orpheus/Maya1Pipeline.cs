namespace OpenTail.Stingray.Audio.Orpheus;

/// <summary>
/// Maya Research's Maya1 (3B): an English voice made from a description of it, with sounds such as &lt;laugh&gt; and &lt;sigh&gt; in the text. The network, its sound tokens and the SNAC decoder are
/// Orpheus's. The prompt and the way a token is drawn are its own, ported from audio.cpp's <c>src/models/maya1</c>.
/// </summary>
public sealed class Maya1Pipeline : OrpheusPipeline
{
    /// <summary>Who speaks when nobody is described: the example of Maya1's makers.</summary>
    public const string DefaultVoice = "Realistic male voice in the 30s age with american accent. Normal pitch, warm timbre, conversational pacing.";

    private const int End = 128258, FirstCode = 128266, Codes = 4096, Slots = 7, LeastTokens = 28, MostTokens = 2048, LongestPiece = 300;

    public override string Architecture => "Maya1";

    private Maya1Pipeline(string talker, string snac, int context, bool allowGpu, bool allowIntegratedGpu) : base(talker, snac, context, allowGpu, allowIntegratedGpu) { }

    /// <summary>Loads the talker, a Llama .gguf file, and unless a path is given the SNAC decoder beside it. For the device see <see cref="OrpheusPipeline"/>.</summary>
    public static new Maya1Pipeline Load(string modelPath, string? snacGgufPath = null, int ctxSize = 4096, bool allowGpu = true, bool allowIntegratedGpu = false) =>
        new(modelPath, snacGgufPath ?? SnacBeside(modelPath), ctxSize, allowGpu, allowIntegratedGpu);

    public override AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        string voice = string.IsNullOrWhiteSpace(request.Instructions) ? DefaultVoice : request.Instructions.Trim();
        int seed = request.Seed ?? 42;
        var pcm = new List<float>();
        foreach (string piece in TtsStreamingHelper.SplitToFit(request.Text, static text => text.Length <= LongestPiece))
            foreach (float[] speech in TtsStreamingHelper.SayWhole(piece, 40, text =>
            {
                var codes = GenerateCodes(text, voice, MostTokens, seed: seed++);
                return (Speak(codes), codes[0].Length * Slots < MostTokens - Slots);
            })) pcm.AddRange(speech);
        var result = new AudioGenerationResult([.. pcm], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    public override List<int> BuildPrompt(string text, string voice) =>
        [128000, 128259, 128000, .. Tokenizer.Encode($"<description=\"{voice}\"> {text}"), 128009, 128260, 128261, 128257];

    public override int[][] GenerateCodes(string text, string voice = DefaultVoice, int maxTokens = MostTokens, float temperature = 0.4f, float topP = 0.9f, float repetitionPenalty = 1.1f, int seed = 42)
    {
        var prompt = BuildPrompt(text, voice);
        Talker.ResetCache();
        var logits = Talker.Prefill(prompt);
        var rng = new Random(seed);
        var said = new List<int>(); // places in scores
        var heard = new HashSet<int>();
        var scores = new float[1 + Slots * Codes]; // the end, then the codes: nothing else may be said
        for (int most = Math.Min(maxTokens, ContextSize - prompt.Count - 1); said.Count < most;)
        {
            logits.Slice(FirstCode, Slots * Codes).CopyTo(scores.AsSpan(1));
            scores[0] = said.Count < LeastTokens ? float.NegativeInfinity : logits[End];
            foreach (int at in heard) scores[at] = scores[at] > 0 ? scores[at] / repetitionPenalty : scores[at] * repetitionPenalty;
            int next = TopKSampler.SampleNucleus(scores, temperature, topP, rng);
            if (next == 0) break;
            said.Add(next);
            heard.Add(next);
            if (said.Count < most) logits = Talker.Forward(FirstCode + next - 1, prompt.Count + said.Count - 1);
        }

        int groups = said.Count / Slots;
        int[][] codes = [new int[groups], new int[2 * groups], new int[4 * groups]];
        for (int g = 0; g < groups; g++)
        {
            codes[0][g] = Code(0);
            (codes[1][2 * g], codes[1][2 * g + 1]) = (Code(1), Code(4));
            (codes[2][4 * g], codes[2][4 * g + 1], codes[2][4 * g + 2], codes[2][4 * g + 3]) = (Code(2), Code(3), Code(5), Code(6));
            int Code(int slot) => (said[g * Slots + slot] - 1) % Codes;
        }
        return codes;
    }
}
