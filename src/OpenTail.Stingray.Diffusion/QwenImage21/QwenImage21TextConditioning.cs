using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>What the eye saw in a picture: <paramref name="Rows"/> holds one row for each 32x32 pixels, row by row.</summary>
public sealed record QwenImage21Sight(float[] Rows, int Width, int Height)
{
    public int Tokens => Width * Height;
}

/// <summary>
/// Conditioning of Qwen-Image 2.1 from Qwen3-VL 8B, with or without given pictures: the last layer's output before the final norm, with the
/// system turn's tokens dropped. Reference: diffusers pipeline_qwenimage21.py and, without pictures, stable-diffusion.cpp llm_conditioner.cpp.
/// </summary>
public static class QwenImage21TextConditioning
{
    public const string SystemTurn = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
    internal const string PicturePlace = "<|image_pad|>";

    /// <param name="pictureTokens">For each given picture, the places it takes in the prompt.</param>
    public static string Render(string prompt, params int[] pictureTokens)
    {
        var pictures = pictureTokens.Select((tokens, i) =>
            $"{(i == 0 ? "" : " ")}<image{i + 1}><|vision_start|>{string.Concat(Enumerable.Repeat(PicturePlace, tokens))}<|vision_end|>");
        return SystemTurn + "<|im_start|>user\n" + string.Concat(pictures) + (prompt.Length == 0 ? " " : prompt) + "<|im_end|>\n<|im_start|>assistant\n";
    }

    /// <summary>The prompt's token ids and how many leading ones are the system turn.</summary>
    public static (int[] Tokens, int Dropped) Tokenize(Func<string, int[]> encode, string prompt, params int[] pictureTokens)
    {
        var tokens = encode(Render(prompt, pictureTokens));
        var system = encode(SystemTurn);
        if (system.Length >= tokens.Length || !tokens.AsSpan().StartsWith(system))
            throw new InvalidOperationException("Qwen-Image 2.1: the system turn's tokens are not the start of the prompt's tokens.");
        return (tokens, system.Length);
    }

    /// <summary>Where each picture's places start among <paramref name="tokens"/>.</summary>
    internal static int[] PictureStarts(GgufTokenizer tokenizer, int[] tokens, int[] pictureTokens) =>
        pictureTokens.Length == 0 ? [] : PictureStarts(tokens, tokenizer.Encode(PicturePlace)[0], pictureTokens);

    /// <inheritdoc cref="PictureStarts(GgufTokenizer, int[], int[])"/>
    internal static int[] PictureStarts(int[] tokens, int place, int[] pictureTokens)
    {
        var starts = new int[pictureTokens.Length];
        for (int i = 0, from = 0; i < starts.Length; i++)
        {
            starts[i] = Array.IndexOf(tokens, place, from);
            from = starts[i] + pictureTokens[i];
            if (starts[i] < 0 || from > tokens.Length || tokens.AsSpan(starts[i], pictureTokens[i]).ContainsAnyExcept(place))
                throw new InvalidOperationException($"Picture {i + 1} does not have its {pictureTokens[i]} places in the prompt.");
        }
        return starts;
    }

    /// <summary>The pictures through the eye that belongs to the encoder (its mmproj file).</summary>
    /// <param name="pictures">Red, green, blue in 0..1 [3, height, width], all of one size with sides divisible by 32.</param>
    public static QwenImage21Sight[] Look(string eyePath, IReadOnlyList<float[]> pictures, int width, int height)
    {
        using var eye = Vision.QwenVlVisionModel.Open(eyePath);
        if (!eye.IsQwen3Vl) throw new InvalidOperationException($"This model needs the eye of its Qwen3-VL prompt encoder, not {eye.ProjectorType} ({eyePath}).");
        var encoder = new Vision.QwenVlVisionEncoder(eye);
        int area = width * height, cell = eye.PatchSize * eye.SpatialMergeFactor;
        return [.. pictures.Select(picture =>
        {
            var scaled = new float[3 * area];
            for (int i = 0; i < scaled.Length; i++) scaled[i] = (picture[i] - eye.ImageMean[i / area]) / eye.ImageStd[i / area];
            return new QwenImage21Sight(encoder.Forward(scaled, width, height, out _), width / cell, height / cell);
        })];
    }

    /// <summary>States [tokens, width] of the prompt after the system turn, and where in them each picture's places start.</summary>
    /// <param name="layers">The encoder's layer count; its last layer is tapped.</param>
    public static (float[] Embeds, int[] PictureStarts) Encode(Engine.ForwardPass forward, GgufTokenizer tokenizer, int layers, string prompt,
        IReadOnlyList<QwenImage21Sight> pictures)
    {
        int[] places = [.. pictures.Select(p => p.Tokens)];
        var (tokens, dropped) = Tokenize(text => [.. tokenizer.Encode(text)], prompt, places);
        int[] starts = PictureStarts(tokenizer, tokens, places);
        return (LastLayer(forward, layers, tokens, dropped, starts, pictures), [.. starts.Select(start => start - dropped)]);
    }

    /// <summary>The last layer's output for tokens and pictures, before the final norm: [tokens after the dropped ones, width].</summary>
    /// <param name="starts">Where each picture's places start among <paramref name="tokens"/>.</param>
    internal static float[] LastLayer(Engine.ForwardPass forward, int layers, int[] tokens, int dropped, int[] starts, IReadOnlyList<QwenImage21Sight> pictures)
    {
        if (!forward.SupportsHiddenTaps)
            throw new NotSupportedException("This prompt encoder needs a forward pass with hidden-state taps.");
        // ExtractHiddenStates would give the states after the final norm.
        forward.EnableHiddenTaps([layers - 1]);
        Read(forward, tokens, starts, pictures);

        int width = forward.HiddenTapDim, count = tokens.Length - dropped;
        var embeds = new float[count * width];
        for (int i = 0; i < count; i++)
            forward.HiddenTapsAt(dropped + i).CopyTo(embeds.AsSpan(i * width, width));
        return embeds;
    }

    /// <summary>Runs the encoder over the tokens, with what the eye saw in the places of the pictures.</summary>
    /// <param name="starts">Where each picture's places start among <paramref name="tokens"/>.</param>
    internal static void Read(Engine.ForwardPass forward, int[] tokens, int[] starts, IReadOnlyList<QwenImage21Sight> pictures)
    {
        int at = 0;
        for (int i = 0; i < starts.Length; i++)
        {
            forward.Prefill(tokens[at..starts[i]], at);
            forward.AddMRopeImage(starts[i], pictures[i].Width, pictures[i].Height);
            forward.PrefillEmbeddings(pictures[i].Rows, pictures[i].Tokens, starts[i]);
            at = starts[i] + pictures[i].Tokens;
        }
        forward.Prefill(tokens[at..], at);
    }

    /// <summary>Loads the encoder GGUF, encodes each prompt with the same pictures, and releases it again.</summary>
    public static (float[] Embeds, int[] PictureStarts)[] Encode(string encoderPath, IReadOnlyList<QwenImage21Sight> pictures, params string[] prompts)
    {
        using var model = GgufModel.Open(encoderPath);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new Cpu.CpuBackend();
        return [.. prompts.Select(prompt =>
        {
            using var forward = new Engine.ForwardPass(model, backend, hp, maxContextLength: 4096 + pictures.Sum(p => p.Tokens), prefault: false);
            return Encode(forward, tokenizer, hp.NumLayers, prompt, pictures);
        })];
    }
}
