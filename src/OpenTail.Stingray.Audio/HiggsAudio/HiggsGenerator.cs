using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.HiggsAudio;

/// <summary>A voice to go on in: its speech as codes, [frame][codebook], and its words, or "" when they are not known.</summary>
public sealed record HiggsVoice(int[][] Frames, string Text);

/// <summary>
/// The loop of Higgs Audio TTS, ported from audio.cpp's <c>generator.cpp</c>: read the prompt, draw the codes of the first frame from its last position, then go on frame by frame until
/// the model ends (<see cref="HiggsCodebookSampler"/>), and undo the delay between the codebooks. Reserved codes become 0, as in the reference.
/// </summary>
public static class HiggsGenerator
{
    public readonly struct Result(float[] audioSamples, int[][] rawCodes)
    {
        public float[] AudioSamples { get; } = audioSamples;
        public int[][] RawCodes { get; } = rawCodes;
    }

    public static Result Generate(
        IForwardPass fwd, HiggsLlmTensorSource llm, HiggsTtsTextTokenizer tokenizer,
        HiggsCodecDecoderWeights codecWeights,
        string text, int numCodebooks, int audioVocabSize,
        int maxTokens, SamplingParams? options = null, Random? rng = null)
    {
        var prompt = tokenizer.EncodePrompt(text, referenceText: "", delayedReferenceTokens: 0);
        var (frames, _) = Decode(fwd, llm, fwd.Prefill(prompt.TokenIds), prompt.TokenIds.Length, numCodebooks, audioVocabSize, maxTokens, options, rng);
        return new Result(HiggsCodecDecoder.Decode(codecWeights, frames), frames);
    }

    /// <summary>
    /// The same in the voice of a clip. A prompt position is either a text token or a frame of the clip, whose embedding is the sum of its codes' embeddings.
    /// </summary>
    public static Result GenerateWithReferenceAudio(
        ForwardPass fwd, HiggsLlmTensorSource llm, HiggsTtsTextTokenizer tokenizer, HiggsCodecDecoderWeights codecWeights,
        string text, HiggsVoice voice, int maxTokens, SamplingParams? options = null, Random? rng = null)
    {
        var (frames, _) = Speak(fwd, llm, tokenizer, text, voice, inMemory: null, maxTokens, options, rng);
        return new Result(HiggsCodecDecoder.Decode(codecWeights, frames), frames);
    }

    /// <summary>The speech of a text as codes, [frame][codebook], and whether the model ended by itself.</summary>
    /// <param name="inMemory">The voice of the call before with this model, which is then not read again.</param>
    public static (int[][] Frames, bool Ended) Speak(ForwardPass fwd, HiggsLlmTensorSource llm, HiggsTtsTextTokenizer tokenizer, string text, HiggsVoice? voice, HiggsVoice? inMemory,
        int maxFrames, SamplingParams? options, Random? rng)
    {
        const int codebooks = HiggsLlmTensorSource.NumCodebooks;
        int[] delayed = voice is null ? [] : HiggsCodebooks.ApplyDelayPattern([.. voice.Frames.SelectMany(f => f)], voice.Frames.Length, codebooks);
        int[] prompt = tokenizer.EncodePrompt(text, voice?.Text ?? "", delayed.Length / codebooks).TokenIds;
        int start = Array.LastIndexOf(prompt, HiggsTtsTextTokenizer.AudioPlaceholder) + 1; // the clip and its words come first
        if (start > 0 && ReferenceEquals(voice, inMemory)) fwd.TruncateTo(start);
        else
        {
            fwd.ResetCache();
            if (start > 0) fwd.PrefillEmbeddings(Embed(llm, prompt.AsSpan(0, start), delayed), start, 0);
        }
        return Decode(fwd, llm, fwd.Prefill(prompt[start..], start), prompt.Length, codebooks, HiggsLlmTensorSource.AudioVocabSize, maxFrames, options, rng);
    }

    private static float[] Embed(HiggsLlmTensorSource llm, ReadOnlySpan<int> prompt, ReadOnlySpan<int> delayed)
    {
        const int codebooks = HiggsLlmTensorSource.NumCodebooks;
        var rows = new float[prompt.Length * llm.HiddenDim];
        for (int i = 0, frame = 0; i < prompt.Length; i++)
        {
            var row = rows.AsSpan(i * llm.HiddenDim, llm.HiddenDim);
            if (prompt[i] == HiggsTtsTextTokenizer.AudioPlaceholder) llm.EmbedCodes(delayed.Slice(frame++ * codebooks, codebooks), row);
            else llm.EmbedText(prompt[i], row);
        }
        return rows;
    }

    private static (int[][] Frames, bool Ended) Decode(IForwardPass fwd, HiggsLlmTensorSource llm, ReadOnlySpan<float> scores, int position, int numCodebooks, int audioVocabSize,
        int maxTokens, SamplingParams? options, Random? rng)
    {
        var sampler = new HiggsCodebookSampler(numCodebooks);
        var first = llm.ScoresCodes ? HiggsArStepper.SampleScores(scores, numCodebooks, audioVocabSize, options, rng) : HiggsArStepper.SampleFromHidden(fwd.LastHidden, llm, numCodebooks, audioVocabSize, options, rng);
        var delayed = new List<int[]> { sampler.Step(first) };
        while (!sampler.GenerationDone && delayed.Count < maxTokens)
            delayed.Add(sampler.Step(HiggsArStepper.Step(fwd, llm, sampler.LastCodes, position++, numCodebooks, audioVocabSize, options, rng)));
        if (delayed.Count < numCodebooks)
            throw new InvalidOperationException($"Higgs TTS did not generate enough frames (got {delayed.Count}, needed {numCodebooks}).");

        int[] raw = HiggsCodebooks.ReverseDelayPattern([.. delayed.SelectMany(f => f)], delayed.Count, numCodebooks);
        return ([.. raw.Select(code => code < HiggsCodecDecoderWeights.CodebookSize ? code : 0).Chunk(numCodebooks)], sampler.GenerationDone);
    }
}
