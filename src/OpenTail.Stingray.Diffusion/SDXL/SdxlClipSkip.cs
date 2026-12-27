namespace OpenTail.Stingray.Diffusion.SDXL;

/// <summary>Maps the user-facing number of skipped final transformer blocks to the hidden state SDXL conditions on.</summary>
internal static class SdxlClipSkip
{
    /// <summary>
    /// Clip skip 1 is SDXL's existing penultimate-block output. Higher values select an earlier
    /// block. At least one transformer block must remain, so the largest accepted skip is layers - 1.
    /// </summary>
    internal static int LayerIndex(int layers, int clipSkip)
    {
        if (layers < 2)
            throw new ArgumentOutOfRangeException(nameof(layers), "At least two text-encoder layers are required.");
        if (clipSkip < 1 || clipSkip >= layers)
            throw new ArgumentOutOfRangeException(nameof(clipSkip), clipSkip,
                $"SDXL clip skip must be from 1 to {layers - 1} for this text encoder.");
        return layers - clipSkip - 1;
    }

    internal static void Validate(int clipSkip, string? paramName = null)
    {
        // The two SDXL encoders have 12 and 32 layers. Validate against the smaller tower so a
        // setting accepted by the pipeline is valid for both encoders.
        if (clipSkip < 1 || clipSkip >= 12)
            throw new ArgumentOutOfRangeException(paramName ?? nameof(clipSkip), clipSkip,
                "SDXL clip skip must be from 1 to 11.");
    }
}
