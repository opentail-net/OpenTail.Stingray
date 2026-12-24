using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage;

namespace OpenTail.Stingray.Diffusion.Krea2;

/// <summary>
/// Text conditioning of Krea-2 from Qwen3-VL 4B without images: twelve layers' outputs before the final norm, side by side for each
/// token, with the system turn's tokens dropped. The template and the dropped count are the older Qwen-Image's.
/// Reference: stable-diffusion.cpp llm_conditioner.cpp (Krea-2) and llm.hpp (out_layers).
/// </summary>
public static class Krea2TextConditioning
{
    /// <summary>
    /// The layers read, as the engine counts them. The reference lists 2, 5, ... 35 meaning "after that many layers"; the engine's
    /// tap on layer id i is the output after layer i counted from 0, so each id is one less.
    /// </summary>
    public static ReadOnlySpan<int> TapLayers => [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34];

    /// <summary>What precedes the prompt in the template: the system turn and the user turn's opening.</summary>
    public static readonly string Prefix = QwenImageTextConditioning.PromptTemplate[..QwenImageTextConditioning.PromptTemplate.IndexOf("{0}", StringComparison.Ordinal)];

    public static string Render(string prompt) => string.Format(QwenImageTextConditioning.PromptTemplate, prompt);

    /// <summary>The prompt's token ids and how many leading ones are dropped.</summary>
    public static (int[] Tokens, int Dropped) Tokenize(Func<string, int[]> encode, string prompt)
    {
        var tokens = encode(Render(prompt));
        var prefix = encode(Prefix);
        if (prefix.Length != QwenImageTextConditioning.DropIdx || !tokens.AsSpan().StartsWith(prefix))
            throw new InvalidOperationException(
                $"Krea-2: the system turn is {prefix.Length} tokens here, not {QwenImageTextConditioning.DropIdx}, or does not start the prompt. Is the text encoder a Qwen3-VL?");
        return (tokens, prefix.Length);
    }

    /// <summary>Loads the encoder GGUF once, encodes each prompt, and releases it again.</summary>
    /// <returns>For each prompt its states [tokens, 12, width].</returns>
    public static float[][] Encode(string encoderPath, params string[] prompts)
    {
        using var model = GgufModel.Open(encoderPath);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        if (hp.NumLayers <= TapLayers[^1])
            throw new NotSupportedException($"Krea-2 reads layer {TapLayers[^1] + 1} of its text encoder; this one has {hp.NumLayers}.");
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new Cpu.CpuBackend();
        // A new forward pass for each prompt: a pass keeps its cache from the prompt before.
        return [.. prompts.Select(prompt =>
        {
            using var forward = new Engine.ForwardPass(model, backend, hp, maxContextLength: 4096);
            if (!forward.SupportsHiddenTaps)
                throw new NotSupportedException("Krea-2 needs a forward pass with hidden-state taps.");
            var (tokens, dropped) = Tokenize(text => [.. tokenizer.Encode(text)], prompt);
            forward.EnableHiddenTaps(TapLayers);
            forward.Prefill(tokens);
            // One row per token, the tapped layers one after another in it.
            int width = forward.HiddenTapDim, count = tokens.Length - dropped;
            var states = new float[count * width];
            for (int i = 0; i < count; i++)
                forward.HiddenTapsAt(dropped + i).CopyTo(states.AsSpan(i * width, width));
            return states;
        })];
    }
}
