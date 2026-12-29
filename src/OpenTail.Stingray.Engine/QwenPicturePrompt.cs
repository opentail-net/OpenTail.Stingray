using System.Runtime.InteropServices;
using System.Security.Cryptography;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine;

/// <summary>A picture after the vision encoder: <paramref name="Nx"/> by <paramref name="Ny"/> soft tokens, row by row.</summary>
internal readonly record struct EncodedPicture(float[] Soft, int Nx, int Ny)
{
    public int Count => Nx * Ny;

    /// <summary>
    /// Stands for the picture's content in a prompt's token list: negative numbers, which no tokenizer gives. With it, prompts are alike up
    /// to and through a picture only when it is the same picture. Null when the content is not known.
    /// </summary>
    public int[]? Key { get; init; }
}

/// <summary>An encoded picture and the index of its first token in the expanded prompt.</summary>
internal readonly record struct PromptPicture(int Start, EncodedPicture Picture);

/// <summary>A batched pass that can read a picture into a sequence.</summary>
internal interface IPicturePrefillPass
{
    /// <summary>Reads <paramref name="picture"/> as one step. The sequence must stand at token index <paramref name="start"/>.</summary>
    void PrefillPicture(ISequenceKvCache cache, int start, EncodedPicture picture, int padId);
}

/// <summary>
/// Encodes pictures and keeps the last few by content, because a conversation sends all its pictures again with every
/// question. One call at a time (the callers read pictures one after another).
/// </summary>
internal sealed class PictureReader(Func<byte[], EncodedPicture> encode)
{
    /// <summary>A picture of 256 tokens takes 2 to 8 MB, by the projector's width.</summary>
    public const int Kept = 8;

    private readonly List<EncodedPicture> _kept = []; // the most recently used last

    public EncodedPicture Read(byte[] imageBytes)
    {
        int[] key = MemoryMarshal.Cast<byte, int>(SHA256.HashData(imageBytes)).ToArray();
        for (int i = 0; i < key.Length; i++) key[i] |= int.MinValue;
        int at = _kept.FindIndex(p => p.Key.AsSpan().SequenceEqual(key));
        var picture = at >= 0 ? _kept[at] : encode(imageBytes) with { Key = key };
        if (at >= 0) _kept.RemoveAt(at);
        else if (_kept.Count == Kept) _kept.RemoveAt(0);
        _kept.Add(picture);
        return picture;
    }
}

/// <summary>How a Qwen prompt carries pictures, shared by the single-request and the batching engine.</summary>
internal static class QwenPicturePrompt
{
    /// <summary>The image marker the server writes into a prompt (the Gemma token text).</summary>
    public const string GenericMarker = "<|image|>";
    /// <summary>What a Qwen projector gets in its place: the image pad between the vision markers.</summary>
    public const string Markers = "<|vision_start|><|image_pad|><|vision_end|>";

    /// <summary>Decodes, resizes and encodes one picture file.</summary>
    public static EncodedPicture Encode(QwenVlVisionEncoder encoder, byte[] imageBytes)
    {
        byte[] rgb;
        int w, h;
        using (var ms = new MemoryStream(imageBytes, writable: false))
            rgb = ImageIO.LoadRgb(ms, out w, out h);
        var pre = QwenImagePreprocessor.Preprocess(rgb, w, h);
        float[] soft = encoder.Forward(pre.Chw, pre.Width, pre.Height, out int nTok);
        int nx = pre.Width / QwenImagePreprocessor.Align, ny = pre.Height / QwenImagePreprocessor.Align;
        if (nx * ny != nTok)
            throw new InvalidOperationException($"Qwen image grid {nx}x{ny} does not match {nTok} soft tokens.");
        return new EncodedPicture(soft, nx, ny);
    }

    public static void CheckCount(IReadOnlyList<int> tokens, int padId, int pictures)
    {
        int placeholders = tokens.Count(t => t == padId);
        if (placeholders != pictures)
            throw new InvalidOperationException(
                $"Image count mismatch: the rendered prompt has {placeholders} <|image_pad|> placeholder(s) " +
                $"but {pictures} image(s) were supplied.");
        if (tokens.Count > 0 && tokens[^1] == padId)
            throw new InvalidOperationException("The prompt must have text after the last image.");
    }

    /// <summary>
    /// The prompt with each pad repeated once per soft token of its picture, so that a token's index is its place in the cache.
    /// The repeats are the picture's <see cref="EncodedPicture.Key"/> over and over, or the pad when it has none.
    /// </summary>
    public static (int[] Tokens, PromptPicture[] Pictures) Expand(IReadOnlyList<int> tokens, int padId, IReadOnlyList<EncodedPicture> pictures)
    {
        CheckCount(tokens, padId, pictures.Count);
        var expanded = new List<int>(tokens.Count + pictures.Sum(p => p.Count));
        var placed = new PromptPicture[pictures.Count];
        int next = 0;
        foreach (int id in tokens)
        {
            if (id != padId) { expanded.Add(id); continue; }
            var picture = pictures[next];
            placed[next++] = new PromptPicture(expanded.Count, picture);
            for (int i = 0; i < picture.Count; i++) expanded.Add(picture.Key is { } key ? key[i % key.Length] : padId);
        }
        return (expanded.ToArray(), placed);
    }

    /// <summary>How far a picture moves the text position on.</summary>
    public static int PositionStep(EncodedPicture picture) => Math.Max(picture.Nx, picture.Ny);

    /// <summary>
    /// One media chunk (a picture, or a video frame pair): M-RoPE positions for its tokens (time = the start position, rows and columns from
    /// the grid) and one <see cref="Qwen4ExpForwardPass.ForwardImageChunk"/> call. Returns the text position after it, max(nx, ny) further on.
    /// </summary>
    public static int Forward(Qwen4ExpForwardPass pass, EncodedPicture picture, int position, int padId, Qwen4ExpSequenceState sequence, bool recordMtp = false)
    {
        int n = picture.Count;
        var placeholderIds = new int[n];
        var posT = new int[n];
        var posY = new int[n];
        var posX = new int[n];
        for (int k = 0; k < n; k++)
        {
            placeholderIds[k] = padId;
            posT[k] = position;
            posY[k] = position + k / picture.Nx;
            posX[k] = position + k % picture.Nx;
        }
        pass.ForwardImageChunk(picture.Soft, placeholderIds, posT, posY, posX, sequence, recordMtp);
        return position + PositionStep(picture);
    }
}
