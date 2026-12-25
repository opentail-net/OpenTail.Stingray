namespace OpenTail.Stingray.Diffusion.Ideogram;

/// <summary>
/// Ideogram 4.6 draws in FLUX.2's latent, but in an order and with a scaling of its own: a token holds its 2x2 cells one after another (FLUX.2's holds the 32 channels one after
/// another), and each value is FLUX.2's times <see cref="Scale"/> plus <see cref="Shift"/>. Reference: ComfyUI latent_formats.py (Ideogram46) and ldm/ideogram4/model.py.
/// </summary>
public static class IdeogramLatent
{
    /// <summary>Values in one token of the picture: 2x2 cells of 32 channels.</summary>
    public const int Channels = 128;

    /// <summary>Values in one token of a given picture: 2x2 of its tokens.</summary>
    public const int GivenChannels = 4 * Channels;

    private const int Cells = 4, Depth = Channels / Cells, CellsAcross = 2;

    // Both tables are in FLUX.2's order: a channel's four cells, then the next channel's.
    private static ReadOnlySpan<float> Scale =>
    [
        1.0997508f, 1.0879266f, 1.0847897f, 1.0787898f, 1.0409388f, 1.0377033f, 1.0472225f, 1.0432754f,
        0.99835718f, 1.0045767f, 0.99656679f, 1.0007486f, 0.98026808f, 0.96844267f, 0.96630165f, 0.95786013f,
        1.0550235f, 1.0492188f, 1.0486571f, 1.0472407f, 1.0270466f, 1.009937f, 1.0367877f, 1.019348f,
        1.1056394f, 1.1004371f, 1.1049393f, 1.0999753f, 1.081318f, 1.081477f, 1.0825678f, 1.0799729f,
        0.97559607f, 0.97834218f, 0.98870259f, 0.9904078f, 1.1537695f, 1.1352384f, 1.1456165f, 1.1485253f,
        1.122196f, 1.1210519f, 1.1239154f, 1.1280181f, 1.1047489f, 1.0984595f, 1.1084591f, 1.104556f,
        1.0763669f, 1.0714101f, 1.0719786f, 1.0670734f, 1.1507925f, 1.1533179f, 1.1513295f, 1.1529035f,
        1.0252348f, 1.021846f, 1.0239482f, 1.0230915f, 0.97807492f, 0.98259656f, 0.97734866f, 0.9770959f,
        1.0835666f, 1.0822635f, 1.0819719f, 1.0816311f, 1.0888263f, 1.0826917f, 1.0861879f, 1.0855199f,
        1.0928028f, 1.0865344f, 1.0921121f, 1.0917141f, 1.0035196f, 0.99953866f, 1.0064265f, 1.0049836f,
        1.0825116f, 1.0762028f, 1.0824502f, 1.0755976f, 1.0889732f, 1.0940681f, 1.0951063f, 1.0896253f,
        1.0891044f, 1.0902681f, 1.0881051f, 1.089138f, 1.1103998f, 1.1063806f, 1.1098268f, 1.1069829f,
        1.0523278f, 1.0400512f, 1.0566604f, 1.0425203f, 1.1457594f, 1.1407889f, 1.1401787f, 1.1402621f,
        1.0420462f, 1.0378742f, 1.0586632f, 1.0498628f, 1.0459853f, 1.0473909f, 1.0437312f, 1.0449666f,
        0.97833349f, 0.98377942f, 0.97795346f, 0.97828927f, 1.0354514f, 1.0283534f, 1.0330073f, 1.0278732f,
        1.0664949f, 1.0651445f, 1.0693036f, 1.0663133f, 1.0517942f, 1.0504279f, 1.0431164f, 1.0401514f,
    ];

    private static ReadOnlySpan<float> Shift =>
    [
        -0.053351695f, -0.059552484f, -0.057423481f, -0.060648232f, -0.046543153f, -0.049497806f, -0.037066585f, -0.036752428f,
        -0.17101665f, -0.16785292f, -0.17228185f, -0.16708816f, -0.15741125f, -0.1555729f, -0.15066089f, -0.14913243f,
        0.082497359f, 0.089308536f, 0.077610366f, 0.080634617f, 0.10447923f, 0.11294711f, 0.080680553f, 0.091880745f,
        -0.026689291f, -0.026830258f, -0.030837626f, -0.028528073f, 0.065895903f, 0.066805032f, 0.059788671f, 0.060079861f,
        0.075806277f, 0.075101855f, 0.081409349f, 0.083540813f, 0.10769732f, 0.101431f, 0.11835852f, 0.11781283f,
        -0.010074688f, -0.01605848f, -0.0045449824f, -0.0073686456f, -0.017110593f, -0.013883664f, -0.01333995f, -0.012520937f,
        -0.06087967f, -0.062934176f, -0.058534095f, -0.061045847f, 0.051044211f, 0.049115312f, 0.046481986f, 0.049958938f,
        -0.17744182f, -0.18066527f, -0.17395891f, -0.1791737f, 0.10463463f, 0.1099917f, 0.09726692f, 0.096549375f,
        -0.24653694f, -0.24722817f, -0.23661023f, -0.24279735f, -0.0034748322f, -0.00060156072f, -0.0017669601f, 0.0057117311f,
        0.048732481f, 0.046371067f, 0.055231514f, 0.049718989f, 0.038282741f, 0.038031581f, 0.033510955f, 0.037498385f,
        0.085083714f, 0.0814165f, 0.084093512f, 0.082934199f, -0.015988886f, -0.017991053f, -0.011538958f, -0.013104155f,
        0.14944306f, 0.14553683f, 0.15419636f, 0.15207424f, -0.13986795f, -0.13735646f, -0.15575202f, -0.15023613f,
        0.059424614f, 0.070419997f, 0.055270466f, 0.066260378f, -0.082859313f, -0.08483998f, -0.090503809f, -0.092090036f,
        -0.0048727634f, 0.0028873363f, -0.027038762f, -0.015874432f, -0.15406139f, -0.15027591f, -0.15512416f, -0.14999216f,
        0.067705546f, 0.063620461f, 0.073422595f, 0.071244098f, 0.098291568f, 0.097612492f, 0.10337166f, 0.10057332f,
        0.17491868f, 0.17682759f, 0.17716946f, 0.17831903f, 0.028496772f, 0.027506596f, 0.017347699f, 0.01660836f,
    ];

    /// <summary>FLUX.2 tokens [n, 128] as this model's.</summary>
    public static float[] FromFlux2(ReadOnlySpan<float> tokens)
    {
        var result = new float[tokens.Length];
        for (int start = 0; start < tokens.Length; start += Channels)
            for (int i = 0; i < Channels; i++) result[start + Place(i)] = tokens[start + i] * Scale[i] + Shift[i];
        return result;
    }

    /// <summary>This model's tokens [n, 128] as FLUX.2's.</summary>
    public static float[] ToFlux2(ReadOnlySpan<float> tokens)
    {
        var result = new float[tokens.Length];
        for (int start = 0; start < tokens.Length; start += Channels)
            for (int i = 0; i < Channels; i++) result[start + i] = (tokens[start + Place(i)] - Shift[i]) / Scale[i];
        return result;
    }

    /// <summary>
    /// A given picture's tokens [height * width, 128] as the coarser ones the model takes, each of 2x2 of them: [height / 2 * width / 2, 512]. Its 4x4 cells go row by row
    /// across the four tokens.
    /// </summary>
    public static float[] Grouped(ReadOnlySpan<float> tokens, int height, int width)
    {
        if (height % 2 != 0 || width % 2 != 0 || tokens.Length != height * width * Channels)
            throw new ArgumentException($"{tokens.Length} values are not {height}x{width} tokens of {Channels} with even sides.", nameof(tokens));
        var result = new float[tokens.Length];
        int at = 0;
        for (int row = 0; row < height; row += 2)
            for (int column = 0; column < width; column += 2)
                for (int y = 0; y < 2 * CellsAcross; y++)
                    for (int x = 0; x < 2 * CellsAcross; x++, at += Depth)
                    {
                        int token = (row + y / CellsAcross) * width + column + x / CellsAcross, cell = y % CellsAcross * CellsAcross + x % CellsAcross;
                        tokens.Slice(token * Channels + cell * Depth, Depth).CopyTo(result.AsSpan(at));
                    }
        return result;
    }

    /// <summary>Where a value of a FLUX.2 token stands in this model's.</summary>
    internal static int Place(int i) => i % Cells * Depth + i / Cells;
}
