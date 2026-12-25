using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Diffusion.Ideogram;

/// <summary>
/// Text conditioning of Ideogram 4.6 from Qwen3-VL 8B: thirteen layers' states for every token of one user turn. The model was trained on descriptions in JSON and also takes
/// plain words. Reference: ComfyUI text_encoders/ideogram4.py and stable-diffusion.cpp llm_conditioner.cpp.
/// </summary>
public static class IdeogramTextConditioning
{
    /// <summary>The most tokens a prompt may have.</summary>
    public const int MaxTokens = 2048;

    /// <summary>The layers read, counted from 0.</summary>
    private static readonly int[] Layers = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

    /// <param name="withPictures">Given pictures continue the user's turn, so the answer is not opened then.</param>
    public static string Render(string prompt, bool withPictures = false) => "<|im_start|>user\n" + prompt + "<|im_end|>\n" + (withPictures ? "" : "<|im_start|>assistant\n");

    /// <summary>Loads the reader, reads the prompt, and releases it again.</summary>
    /// <returns>[tokens, 13 * width], the layers one after another in each row.</returns>
    public static float[] Encode(string readerPath, string prompt, bool withPictures = false) =>
        LayerStates.Read(readerPath, "Ideogram 4.6", Layers, encode =>
        {
            var tokens = encode(Render(prompt, withPictures));
            if (tokens.Length > MaxTokens) throw new ArgumentException($"The prompt has {tokens.Length} tokens; Ideogram 4.6 takes {MaxTokens}.");
            return [(tokens, 0)];
        })[0];
}
