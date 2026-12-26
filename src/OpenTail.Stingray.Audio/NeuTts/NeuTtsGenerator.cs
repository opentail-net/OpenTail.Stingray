using System.Buffers;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.NeuTts;

/// <summary>Real generation options for NeuTTS's AR speech-token loop.</summary>
public sealed class NeuTtsGenerationOptions
{
    public int MaxNewTokens { get; init; } = 2000;
    public int MinTokens { get; init; } = 50;
    public SamplingParams? Sampling { get; init; }
    public Random? Rng { get; init; }
}

/// <summary>
/// Real autoregressive speech-token generation loop for NeuTTS, driven by the standard
/// `IForwardPass` prefill/decode contract (this checkpoint needs no bespoke per-step wiring --
/// see `NeuTtsPromptBuilder`'s doc comment for why: speech tokens are plain vocabulary ids here).
/// Prefills the full prompt, then greedily (or, with real sampling params, via the shared
/// `Sampler`) decodes one token at a time until `SpeechGenerationEnd` or `maxNewTokens`. Returns
/// the codec codes (each speech token minus `SpeechTokenStart`) for <see cref="NeuTtsAudioDecoder"/>,
/// and whether the model ended by itself. As in the reference, any other token is read on but makes no sound.
/// </summary>
public static class NeuTtsGenerator
{
    public static (int[] Codes, bool Ended) GenerateSpeechCodes(IForwardPass fwd, NeuTtsPrompt prompt, NeuTtsGenerationOptions options)
    {
        var codes = new List<int>();
        bool ended = false;
        var logits = fwd.Prefill(prompt.TokenIds, startPos: 0);
        int pos = prompt.TokenIds.Length;
        int first = NeuTtsBackboneTensorSource.VocabSize - logits.Length, end = prompt.SpeechGenerationEnd - first; // the scores may leave out the tokens before the speech

        float[]? rentedLogits = null;
        try
        {
            for (int step = 0; step < options.MaxNewTokens; step++)
            {
                int next;
                if (options.Sampling is null)
                {
                    int maskedIndex = step < options.MinTokens ? end : -1;
                    next = Argmax(logits, maskedIndex);
                }
                else
                {
                    ReadOnlySpan<float> activeLogits = logits;
                    if (step < options.MinTokens)
                    {
                        rentedLogits ??= ArrayPool<float>.Shared.Rent(logits.Length);
                        logits.CopyTo(rentedLogits.AsSpan(0, logits.Length));
                        rentedLogits[end] = float.NegativeInfinity;
                        activeLogits = rentedLogits.AsSpan(0, logits.Length);
                    }
                    next = Sampler.Sample(activeLogits, options.Sampling, options.Rng);
                }

                next += first;
                if (next == prompt.SpeechGenerationEnd && step >= options.MinTokens) { ended = true; break; }
                if (next >= prompt.SpeechTokenStart && next <= prompt.SpeechTokenEnd) codes.Add(next - prompt.SpeechTokenStart);
                logits = fwd.Forward(next, pos);
                pos++;
            }
        }
        finally
        {
            if (rentedLogits is not null)
                ArrayPool<float>.Shared.Return(rentedLogits);
        }

        return ([.. codes], ended);
    }

    private static int Argmax(ReadOnlySpan<float> logits, int maskedIndex = -1)
    {
        int best = (maskedIndex == 0 && logits.Length > 1) ? 1 : 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (i == maskedIndex) continue;
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }
}
