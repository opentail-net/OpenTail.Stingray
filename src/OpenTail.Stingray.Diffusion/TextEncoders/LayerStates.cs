using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>Reads prompts with a language model and keeps what several of its layers give for every token: what some picture models take as the prompt.</summary>
internal static class LayerStates
{
    /// <summary>Loads the reader once, reads each prompt, and releases it again.</summary>
    /// <param name="model">The picture model, for messages.</param>
    /// <param name="layers">The layers read, counted from 0; a layer's state is what it gives, before any final norm.</param>
    /// <param name="tokenize">Given the reader's tokenizer: each prompt's tokens, and how many leading ones are left out of the result.</param>
    /// <returns>For each prompt its states [tokens, layers * width], the layers one after another in each row.</returns>
    public static float[][] Read(string readerPath, string model, int[] layers, Func<Func<string, int[]>, (int[] Tokens, int Dropped)[]> tokenize)
    {
        using var file = GgufModel.Open(readerPath);
        var sizes = ArchitectureModelResolver.ResolveHyperparams(file);
        if (sizes.NumLayers <= layers[^1])
            throw new NotSupportedException($"{model} reads layer {layers[^1] + 1} of its text encoder; {Path.GetFileName(readerPath)} has {sizes.NumLayers}.");
        var tokenizer = GgufTokenizer.FromGgufModel(file);
        using var processor = new Cpu.CpuBackend();
        // A new forward pass for each prompt: a pass keeps its cache from the prompt before.
        return Array.ConvertAll(tokenize(text => [.. tokenizer.Encode(text)]), prompt =>
        {
            var (tokens, dropped) = prompt;
            // Only intermediate states are used for image conditioning, never vocabulary logits.
            using var reader = new Engine.ForwardPass(file, processor, sizes, maxContextLength: Math.Max(4096, tokens.Length + 1), prefault: false)
                { SkipOutputProjection = true };
            if (!reader.SupportsHiddenTaps) throw new NotSupportedException($"{model} needs a forward pass with hidden-state taps.");
            reader.EnableHiddenTaps(layers);
            reader.Prefill(tokens);
            int width = reader.HiddenTapDim, count = tokens.Length - dropped;
            var states = new float[count * width];
            for (int i = 0; i < count; i++) reader.HiddenTapsAt(dropped + i).CopyTo(states.AsSpan(i * width, width));
            return states;
        });
    }
}
