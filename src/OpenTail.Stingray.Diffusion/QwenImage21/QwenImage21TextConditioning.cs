using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// Text conditioning of Qwen-Image 2.1 from Qwen3-VL 8B without images: the last layer's output before the final norm, with the
/// system turn's tokens dropped. Reference: diffusers pipeline_qwenimage21.py and stable-diffusion.cpp llm_conditioner.cpp.
/// </summary>
public static class QwenImage21TextConditioning
{
    public const string SystemTurn = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

    public static string Render(string prompt) =>
        SystemTurn + "<|im_start|>user\n" + (prompt.Length == 0 ? " " : prompt) + "<|im_end|>\n<|im_start|>assistant\n";

    /// <summary>The prompt's token ids and how many leading ones are the system turn.</summary>
    public static (int[] Tokens, int Dropped) Tokenize(Func<string, int[]> encode, string prompt)
    {
        var tokens = encode(Render(prompt));
        var system = encode(SystemTurn);
        if (system.Length >= tokens.Length || !tokens.AsSpan().StartsWith(system))
            throw new InvalidOperationException("Qwen-Image 2.1: the system turn's tokens are not the start of the prompt's tokens.");
        return (tokens, system.Length);
    }

    /// <summary>States [tokens, width] of the prompt after the system turn.</summary>
    /// <param name="layers">The encoder's layer count; its last layer is tapped.</param>
    public static (float[] Embeds, int Tokens) Encode(IForwardPass forward, GgufTokenizer tokenizer, int layers, string prompt)
    {
        if (!forward.SupportsHiddenTaps)
            throw new NotSupportedException("Qwen-Image 2.1 needs a forward pass with hidden-state taps.");
        var (tokens, dropped) = Tokenize(text => [.. tokenizer.Encode(text)], prompt);
        // ExtractHiddenStates would give the states after the final norm.
        forward.EnableHiddenTaps([layers - 1]);
        forward.Prefill(tokens);
        int width = forward.HiddenTapDim, count = tokens.Length - dropped;
        var embeds = new float[count * width];
        for (int i = 0; i < count; i++)
            forward.HiddenTapsAt(dropped + i).CopyTo(embeds.AsSpan(i * width, width));
        return (embeds, count);
    }

    /// <summary>Loads the encoder GGUF, encodes each prompt, and releases it again.</summary>
    /// <returns>For each prompt its states [tokens, width].</returns>
    public static float[][] Encode(string encoderPath, params string[] prompts)
    {
        using var model = GgufModel.Open(encoderPath);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new Cpu.CpuBackend();
        return [.. prompts.Select(prompt =>
        {
            using var forward = new Engine.ForwardPass(model, backend, hp, maxContextLength: 4096);
            return Encode(forward, tokenizer, hp.NumLayers, prompt).Embeds;
        })];
    }
}
