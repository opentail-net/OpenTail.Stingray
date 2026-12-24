using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>The text states of one prompt: <see cref="Rows"/> rows of <see cref="Width"/> values, row-major.</summary>
/// <param name="States">[Rows, Width]. Each row's first Width / 8 values are the state after layer 4, then after layer 8, and so on.</param>
/// <param name="Rows">The prompt's tokens, then the filling rows, to a multiple of 80.</param>
/// <param name="Width">Eight layers' states side by side.</param>
public sealed record Flux3KleinText(float[] States, int Rows, int Width);

/// <summary>
/// Text conditioning of FLUX.3 Klein from Qwen3-VL 4B without images: the chat template for one user turn, at most 4096 tokens, then
/// filled at the end with the end-of-text token to a multiple of 80. The states after layers 4, 8, ... 32 are side by side for each row.
/// A filling row sees the prompt but neither itself nor the other filling rows, and stands at position 1, so all filling rows are the
/// same: one is computed and repeated.
/// Reference: Black Forest Labs' flux3/text_encoder.py (Apache-2.0).
/// </summary>
public static class Flux3KleinTextConditioning
{
    public const int MaxTokens = 4096;
    public const int Multiple = 80;
    public const int FillingToken = 151643; // <|endoftext|>
    public const float RopeTheta = 5_000_000f;

    /// <summary>The layers read, each as the state after that many layers.</summary>
    public static ReadOnlySpan<int> TapLayers => [4, 8, 12, 16, 20, 24, 28, 32];

    /// <summary>The chat template for one user turn, without a system turn.</summary>
    public static string Render(string prompt) => "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";

    /// <summary>Loads the encoder GGUF once, encodes each prompt, and releases it again.</summary>
    /// <returns>For each prompt its states, in the order of <paramref name="prompts"/>.</returns>
    public static Flux3KleinText[] Encode(string encoderPath, params string[] prompts)
    {
        var model = GgufModel.Open(encoderPath);
        using var file = new GgufWeightLoader(model);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var layers = new Qwen3HiddenStates(file, RopeTheta);
        if (layers.Layers < TapLayers[^1])
            throw new NotSupportedException($"FLUX.3 Klein reads layer {TapLayers[^1]} of its text encoder; {Path.GetFileName(encoderPath)} has {layers.Layers}.");

        var texts = prompts.Select(prompt => EncodeOne(layers, tokenizer, prompt)).ToArray();
        file.ReleasePages();   // gigabytes that nothing reads while the picture is drawn
        return texts;
    }

    private static Flux3KleinText EncodeOne(Qwen3HiddenStates layers, GgufTokenizer tokenizer, string prompt) =>
        Fill(layers, tokenizer.Encode(Render(prompt)).ToArray(), FillingToken);

    /// <summary>The token ids cut to <see cref="MaxTokens"/>, run through the layers, and filled to a multiple of <see cref="Multiple"/>.</summary>
    internal static Flux3KleinText Fill(Qwen3HiddenStates layers, int[] tokens, int fillingToken)
    {
        int[] ids = tokens.Length > MaxTokens ? tokens[..MaxTokens] : tokens;
        int real = ids.Length, rows = (real + Multiple - 1) / Multiple * Multiple, filling = rows - real;
        int hidden = layers.Hidden, width = TapLayers.Length * hidden;

        // One filling row stands at position 1; its states are the ones every filling row has.
        var states = layers.Run(ids, filling > 0 ? 1 : 0, fillingToken, padPosition: 1, TapLayers, out _);
        var result = new float[rows * width];
        for (int t = 0; t < rows; t++)
        {
            int source = t < real ? t : real;
            for (int j = 0; j < states.Length; j++)
                Array.Copy(states[j], source * hidden, result, t * width + j * hidden, hidden);
        }
        return new Flux3KleinText(result, rows, width);
    }
}
