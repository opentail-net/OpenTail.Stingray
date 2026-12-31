using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Krea2;
using OpenTail.Stingray.Diffusion.QwenImage;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.MageFlow;

/// <summary>
/// The prompt of Mage-Flow, with or without given pictures, as Qwen3-VL 4B understands it: its last layer's states after the final norm, without the system turn.
/// References: ComfyUI text_encoders/mage_flow.py and comfy_extras/nodes_mage.py, and stable-diffusion.cpp conditioner.hpp.
/// </summary>
public static class MageFlowTextConditioning
{
    /// <summary>What precedes the words when pictures are given; without them it is Qwen-Image's.</summary>
    public const string EditPrefix = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n";

    private const int EditPrefixTokens = 64, LongestSeenSide = 384, SeenCell = 32;

    /// <param name="pictureTokens">For each given picture, the places it takes in the prompt.</param>
    public static string RenderEdit(string prompt, params int[] pictureTokens)
    {
        var pictures = pictureTokens.Select((tokens, i) =>
            $"Image {i + 1}: <|vision_start|>{string.Concat(Enumerable.Repeat(QwenImage21TextConditioning.PicturePlace, tokens))}<|vision_end|>");
        return EditPrefix + string.Concat(pictures) + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    }

    /// <summary>The prompt's token ids and how many leading ones are dropped.</summary>
    public static (int[] Tokens, int Dropped) Tokenize(Func<string, int[]> encode, string prompt, params int[] pictureTokens)
    {
        if (pictureTokens.Length == 0) return Krea2TextConditioning.Tokenize(encode, prompt);
        int[] tokens = encode(RenderEdit(prompt, pictureTokens)), prefix = encode(EditPrefix);
        if (prefix.Length != EditPrefixTokens || !tokens.AsSpan().StartsWith(prefix))
            throw new InvalidOperationException($"Mage-Flow: the system turn is {prefix.Length} tokens here, not {EditPrefixTokens}, or does not start the prompt. Is the text encoder a Qwen3-VL?");
        return (tokens, prefix.Length);
    }

    /// <summary>The size at which the prompt encoder looks at a picture: its longer side at most 384, in cells of 32.</summary>
    public static (int Width, int Height) SeenSize(int width, int height)
    {
        int longest = Math.Max(width, height);
        int Side(int side) => Math.Max(SeenCell, (longest > LongestSeenSide
            ? (int)((long)side * LongestSeenSide / longest / SeenCell)
            : (int)Math.Round((double)side / SeenCell, MidpointRounding.AwayFromZero)) * SeenCell);
        return (Side(width), Side(height));
    }

    /// <summary>The pictures through the eye that belongs to the encoder (its mmproj file).</summary>
    /// <param name="pictures">Red, green, blue in 0..1 [3, height, width], all of one size.</param>
    public static QwenImage21Sight[] Look(string eyePath, IReadOnlyList<float[]> pictures, int width, int height)
    {
        var (seenWidth, seenHeight) = SeenSize(width, height);
        return QwenImage21TextConditioning.Look(eyePath, [.. pictures.Select(p => DiffusionOps.ShrinkRgb(p, width, height, seenWidth, seenHeight))], seenWidth, seenHeight);
    }

    /// <summary>Loads the encoder GGUF, reads the prompt, and releases it again.</summary>
    /// <returns>[tokens, 2560].</returns>
    public static float[] Encode(string encoderPath, string prompt, IReadOnlyList<QwenImage21Sight> pictures)
    {
        using var model = GgufModel.Open(encoderPath);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        int width = QwenImageParams.MageFlow.ContextDim;
        if (hp.EmbeddingDim != width) throw new NotSupportedException($"Mage-Flow reads its prompt with Qwen3-VL 4B, whose states are {width} wide; this encoder's are {hp.EmbeddingDim}.");
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new Cpu.CpuBackend();
        using var forward = new Engine.ForwardPass(model, backend, hp, maxContextLength: 4096 + pictures.Sum(p => p.Tokens), prefault: false);
        int[] places = [.. pictures.Select(p => p.Tokens)];
        var (tokens, dropped) = Tokenize(text => [.. tokenizer.Encode(text)], prompt, places);
        var states = QwenImage21TextConditioning.LastLayer(forward, hp.NumLayers, tokens, dropped, QwenImage21TextConditioning.PictureStarts(tokenizer, tokens, places), pictures);

        using var weights = GgufWeightLoader.Open(encoderPath);
        DiffusionOps.RmsNorm(states, weights.ReadF32("output_norm.weight"), width, hp.RmsNormEps);
        return states;
    }
}
