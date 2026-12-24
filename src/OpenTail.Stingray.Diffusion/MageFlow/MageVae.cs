using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.MageFlow;

/// <summary>
/// The Mage converter: a picture to 128 numbers for each 16x16 pixels, and back. Both ways are one pass of a small network, trained as a diffusion model that needs a
/// single step from no noise at all, so nothing in it is random.
/// </summary>
/// <remarks>Reference: ComfyUI ldm/mage_flow/vae.py. The file also holds an encoder from FLUX.2 that neither direction reads.</remarks>
internal sealed class MageVae(IWeightLoader file)
{
    public const int Channels = 128, PixelsPerCell = 16;

    private const int Width = 384, WideWidth = 768, Blocks = 21, Groups = 32, Window = 32;

    /// <summary>Pixels in a cell, and the width of the small network that paints them.</summary>
    private const int Pixels = PixelsPerCell * PixelsPerCell, PixelWidth = 32;

    // ── Latent to picture ─────────────────────────────────────────────────

    /// <param name="latent">[128, h, w].</param>
    /// <returns>[3, 16h, 16w], from 0 to 1.</returns>
    public float[] Decode(float[] latent, int h, int w)
    {
        const string root = "pipeline.";
        var context = Rows(Context(latent, h, w), h * w);
        // Its first 128 inputs are the noisy picture, which is all zeros here.
        var enter = Linear(root + "s_embedder.proj2", Channels + Width, Width).Columns(Channels, Width);
        var x = enter.Apply(context, h * w);
        var time = TimeZero(root + "t_embedder.mlp");
        for (int n = 0; n < Blocks; n++) new DiCoBlock(file, $"{root}blocks.{n}", Width, time).Apply(x, h, w);
        return Paint(context, x, h, w);
    }

    /// <summary>What the latent says about each cell: [384, h, w].</summary>
    private float[] Context(float[] latent, int h, int w)
    {
        const string root = "pipeline.y_embedder.decoder.";
        var x = Conv3(latent, root + "conv_in", Channels, h, w);
        for (int n = 0; n < 5; n++) x = n % 2 == 0 ? Residual(x, $"{root}block.{n}", h, w) : AttendInWindows(x, $"{root}block.{n}", h, w);
        return Conv3(NormAndActivate(x, root + "norm_out", h, w), root + "conv_out", Width, h, w);
    }

    private float[] Residual(float[] x, string prefix, int h, int w)
    {
        var y = Conv3(NormAndActivate(x, prefix + ".norm1", h, w), prefix + ".conv1", Width, h, w);
        y = Conv3(NormAndActivate(y, prefix + ".norm2", h, w), prefix + ".conv2", Width, h, w);
        TensorPrimitives.Add(y, x, y);
        return y;
    }

    /// <summary>One-head attention inside squares of 32x32 cells. Squares that reach over the edge repeat the last row and column.</summary>
    private float[] AttendInWindows(float[] x, string prefix, int h, int w)
    {
        var rows = Rows(Norm(x, prefix + ".norm", h, w), h * w);
        float[] q = Linear(prefix + ".q").Apply(rows, h * w), k = Linear(prefix + ".k").Apply(rows, h * w), v = Linear(prefix + ".v").Apply(rows, h * w);
        var result = new float[rows.Length];
        for (int top = 0; top < h; top += Window)
            for (int left = 0; left < w; left += Window)
            {
                int Cell(int n) => Math.Min(top + n / Window, h - 1) * w + Math.Min(left + n % Window, w - 1);
                float[] Take(float[] from)
                {
                    var part = new float[Window * Window * Width];
                    for (int n = 0; n < Window * Window; n++) from.AsSpan(Cell(n) * Width, Width).CopyTo(part.AsSpan(n * Width));
                    return part;
                }
                var seen = DiffusionOps.MultiHeadAttention(Take(q), Take(k), Take(v), Window * Window, Window * Window, 1, Width);
                for (int row = 0; row < Math.Min(Window, h - top); row++)
                {
                    int length = Math.Min(Window, w - left) * Width;
                    seen.AsSpan(row * Window * Width, length).CopyTo(result.AsSpan(((top + row) * w + left) * Width));
                }
            }
        var y = Planes(Linear(prefix + ".proj_out").Apply(result, h * w), h * w);
        TensorPrimitives.Add(y, x, y);
        return y;
    }

    /// <summary>The last part: a small network that makes each pixel from its cell's numbers and its place in the cell.</summary>
    private float[] Paint(float[] context, float[] x, int h, int w)
    {
        const string root = "pipeline.";
        // The file orders these outputs by feature, then pixel. The rows here are pixels.
        var features = Linear(root + "y_embedder_x", Width, PixelWidth * Pixels);
        features = features.Outputs(row => row % PixelWidth * Pixels + row / PixelWidth);
        // Inputs: the noisy pixel (zeros), its 32 features, 64 waves of its place.
        var embed = Linear(root + "x_embedder.embedder.0", 3 + PixelWidth + Waves * Waves, PixelWidth);
        var place = embed.Columns(3 + PixelWidth, Waves * Waves).Apply(PlaceWaves(), Pixels);
        embed = embed.Columns(3, PixelWidth) with { Bias = null };
        Layer enter = Linear(root + "dec_net.input_proj"), perPixel = Linear(root + "dec_net.cond_embed", Width, PixelWidth * Pixels);
        var blocks = Enumerable.Range(0, 3).Select(n => $"{root}dec_net.res_blocks.{n}.")
            .Select(p => (Norm: Linear(p + "in_ln", 1, PixelWidth), Change: Linear(p + "adaLN_modulation.1", PixelWidth, 3 * PixelWidth), Up: Linear(p + "mlp.0"), Down: Linear(p + "mlp.2"))).ToArray();
        var lastNorm = file.ReadF32(root + "final_layer.norm.weight");
        var last = Linear(root + "final_layer.linear", PixelWidth, 3);

        var picture = new float[3 * h * w * Pixels];
        const int together = 64;
        for (int first = 0; first < h * w; first += together)
        {
            int cells = Math.Min(together, h * w - first), rows = cells * Pixels, start = first;
            var y = embed.Apply(features.Apply(Cells(context), cells), rows);
            for (int cell = 0; cell < cells; cell++)
            {
                var part = y.AsSpan(cell * place.Length, place.Length);
                TensorPrimitives.Add(part, place, part);
            }
            y = enter.Apply(y, rows);
            var own = perPixel.Apply(Cells(x), cells);
            DiffusionOps.SiluInPlace(own);
            foreach (var block in blocks) Change(y, own, block.Norm, block.Change, block.Up, block.Down, rows);
            DiffusionOps.RmsNorm(y, lastNorm, PixelWidth, 1e-6f);
            var colours = last.Apply(y, rows);
            DiffusionParallel.For(0, cells, cell =>
            {
                int row = (start + cell) / w * PixelsPerCell, col = (start + cell) % w * PixelsPerCell;
                for (int p = 0; p < Pixels; p++)
                    for (int c = 0; c < 3; c++)
                        picture[(c * h * PixelsPerCell + row + p / PixelsPerCell) * w * PixelsPerCell + col + p % PixelsPerCell] =
                            Math.Clamp(colours[(cell * Pixels + p) * 3 + c] * 0.5f + 0.5f, 0f, 1f);
            });

            ReadOnlySpan<float> Cells(float[] all) => all.AsSpan(start * Width, cells * Width);
        }
        return picture;
    }

    private static void Change(float[] y, float[] own, Layer norm, Layer change, Layer up, Layer down, int rows)
    {
        var by = change.Apply(own, rows);
        var z = new float[y.Length];
        DiffusionOps.LayerNorm(y, z, norm.Weight, norm.Bias, PixelWidth, 1e-6f);
        DiffusionParallel.For(0, rows / Pixels, cell =>
        {
            for (int row = cell * Pixels; row < (cell + 1) * Pixels; row++)
            {
                var part = z.AsSpan(row * PixelWidth, PixelWidth);
                ReadOnlySpan<float> shift = by.AsSpan(row * 3 * PixelWidth, PixelWidth), scale = by.AsSpan((row * 3 + 1) * PixelWidth, PixelWidth);
                TensorPrimitives.MultiplyAdd(part, scale, part, part);
                TensorPrimitives.Add(part, shift, part);
            }
        });
        z = up.Apply(z, rows);
        DiffusionOps.SiluInPlace(z);
        z = down.Apply(z, rows);
        DiffusionParallel.For(0, rows / Pixels, cell =>
        {
            for (int row = cell * Pixels; row < (cell + 1) * Pixels; row++)
            {
                var part = y.AsSpan(row * PixelWidth, PixelWidth);
                TensorPrimitives.MultiplyAdd(z.AsSpan(row * PixelWidth, PixelWidth), by.AsSpan((row * 3 + 2) * PixelWidth, PixelWidth), part, part);
            }
        });
    }

    private const int Waves = 8;

    /// <summary>For each pixel of a cell 64 products of a wave across and a wave down, the quick ones weaker.</summary>
    private static float[] PlaceWaves()
    {
        var table = new float[Pixels * Waves * Waves];
        for (int p = 0; p < Pixels; p++)
            for (int a = 0; a < Waves; a++)
                for (int b = 0; b < Waves; b++)
                {
                    float across = a * (Waves / (Waves - 1f)), down = b * (Waves / (Waves - 1f));
                    float x = p % PixelsPerCell / (PixelsPerCell - 1f), y = p / PixelsPerCell / (PixelsPerCell - 1f);
                    table[(p * Waves + a) * Waves + b] = MathF.Cos(x * across * MathF.PI) * MathF.Cos(y * down * MathF.PI) / (1f + across * down);
                }
        return table;
    }

    // ── Picture to latent ─────────────────────────────────────────────────

    /// <param name="picture">[3, 16h, 16w], from 0 to 1.</param>
    /// <returns>[128, h, w].</returns>
    public float[] Encode(float[] picture, int h, int w)
    {
        const string root = "student.dconv_encoder.";
        int cells = h * w;
        var pixels = new float[picture.Length];
        TensorPrimitives.Multiply(picture, 2f, pixels);
        TensorPrimitives.Subtract(pixels, 1f, pixels);
        var x = Linear(root + "patch_cond_embed", 3 * Pixels, WideWidth).Apply(EulerFlowScheduler.PackLatent(pixels, 3, h * PixelsPerCell, w * PixelsPerCell, PixelsPerCell), cells);
        for (int n = 0; n < 2; n++) new DiCoBlock(file, $"{root}head_blocks.{n}", WideWidth, null).Apply(x, h, w);
        x = Linear(root + "proj_down", WideWidth, Width).Apply(x, cells);

        // The other half of this layer's inputs is the noisy latent after a layer of its own: of all zeros, that is the layer's bias.
        var join = Linear(root + "fuse_proj", 2 * Width, Width);
        var none = join.Columns(Width, Width).Apply(file.ReadF32(root + "z_proj.bias"), 1);
        x = (join.Columns(0, Width) with { Bias = none }).Apply(x, cells);

        var time = TimeZero(root + "t_embedder.mlp");
        for (int n = 0; n < Blocks; n++) new DiCoBlock(file, $"{root}blocks.{n}", Width, time).Apply(x, h, w);
        DiffusionOps.LayerNorm(x, file.ReadF32(root + "norm_out.weight"), file.ReadF32(root + "norm_out.bias"), Width, 1e-6f);
        // The second 128 outputs say how sure it is, for training.
        return Planes(Linear(root + "proj_out", Width, 2 * Channels).Outputs(row => row, Channels).Apply(x, cells), cells);
    }

    // ── Shared layers ─────────────────────────────────────────────────────

    /// <summary>Time 0 as the blocks read it, activation included.</summary>
    private float[] TimeZero(string prefix)
    {
        var waves = new float[256];
        waves.AsSpan(0, 128).Fill(1f); // the cosines of 0, then the sines
        var x = Linear(prefix + ".0", 256, Width).Apply(waves, 1);
        DiffusionOps.SiluInPlace(x);
        x = Linear(prefix + ".2").Apply(x, 1);
        DiffusionOps.SiluInPlace(x);
        return x;
    }

    private float[] Norm(float[] x, string prefix, int h, int w)
    {
        var y = (float[])x.Clone();
        DiffusionOps.GroupNorm(y, file.ReadF32(prefix + ".weight"), file.ReadF32(prefix + ".bias"), 1, Width, h, w, Groups, 1e-6f);
        return y;
    }

    private float[] NormAndActivate(float[] x, string prefix, int h, int w)
    {
        var y = Norm(x, prefix, h, w);
        DiffusionOps.SiluInPlace(y);
        return y;
    }

    private float[] Conv3(float[] x, string prefix, int from, int h, int w) =>
        DiffusionOps.Conv2D(x, file.ReadF32(prefix + ".weight"), file.ReadF32(prefix + ".bias"), 1, from, h, w, Width, 3, 3);

    /// <summary>[channels, cells] to [cells, channels].</summary>
    private static float[] Rows(float[] planes, int cells) => Turn(planes, planes.Length / cells, cells);

    private static float[] Planes(float[] rows, int cells) => Turn(rows, cells, rows.Length / cells);

    private static float[] Turn(float[] x, int rows, int cols)
    {
        var y = new float[x.Length];
        DiffusionParallel.For(0, cols, col =>
        {
            for (int row = 0; row < rows; row++) y[col * rows + row] = x[row * cols + col];
        });
        return y;
    }

    /// <summary>A layer as wide as it is high.</summary>
    private Layer Linear(string prefix)
    {
        var bias = file.ReadF32(prefix + ".bias");
        return new Layer(file.ReadF32(prefix + ".weight"), bias, bias.Length, bias.Length);
    }

    private Layer Linear(string prefix, int inputs, int outputs)
    {
        var weight = file.ReadF32(prefix + ".weight");
        if (weight.Length != inputs * outputs) throw new InvalidDataException($"Mage converter: {prefix}.weight has {weight.Length} numbers, not {inputs} x {outputs}.");
        return new Layer(weight, file.ReadF32(prefix + ".bias"), inputs, outputs);
    }

    /// <summary>A matrix [outputs, inputs] and what is added to its product.</summary>
    private sealed record Layer(float[] Weight, float[]? Bias, int Inputs, int OutputCount)
    {
        public float[] Apply(ReadOnlySpan<float> x, int rows)
        {
            var y = new float[rows * OutputCount];
            DiffusionOps.Linear(x[..(rows * Inputs)], Weight, Bias, y, rows, Inputs, OutputCount);
            return y;
        }

        /// <summary>Only some of its inputs, for when the others are zero.</summary>
        public Layer Columns(int first, int count)
        {
            var part = new float[OutputCount * count];
            for (int row = 0; row < OutputCount; row++) Weight.AsSpan(row * Inputs + first, count).CopyTo(part.AsSpan(row * count));
            return this with { Weight = part, Inputs = count };
        }

        /// <summary>Its outputs in another order: <paramref name="from"/> gives the old place of each new one.</summary>
        public Layer Outputs(Func<int, int> from, int? count = null)
        {
            int outputs = count ?? OutputCount;
            var (weight, bias) = (new float[outputs * Inputs], new float[outputs]);
            for (int row = 0; row < outputs; row++)
            {
                Weight.AsSpan(from(row) * Inputs, Inputs).CopyTo(weight.AsSpan(row * Inputs));
                bias[row] = Bias![from(row)];
            }
            return new Layer(weight, bias, Inputs, outputs);
        }
    }
}
