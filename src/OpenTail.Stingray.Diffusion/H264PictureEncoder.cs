namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// H.264 (ITU-T H.264, constrained baseline profile) for <see cref="Mp4Writer"/>. Every picture is coded on its own, so there is no motion search and a player can start anywhere; the price is
/// a larger file. Each 16x16 square is predicted as a whole from its neighbours, and what is left is coded with a fixed quantizer.
/// </summary>
internal sealed class H264PictureEncoder
{
    // The scan from the lowest to the highest frequency, as x + 4 y.
    private static ReadOnlySpan<byte> Scan => [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

    // By quantizer % 6 and place: both numbers even, both odd, others.
    private static ReadOnlySpan<int> Divide => [13107, 5243, 8066, 11916, 4660, 7490, 10082, 4194, 6554, 9362, 3647, 5825, 8192, 3355, 5243, 7282, 2893, 4559];
    private static ReadOnlySpan<int> Multiply => [10, 16, 13, 11, 18, 14, 13, 20, 16, 14, 23, 18, 16, 25, 20, 18, 29, 23];
    private static ReadOnlySpan<byte> ColourQuantizer => [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39];

    private const int Up = 0, Across = 1, Mean = 2, Slope = 3; // the four predictions of brightness, numbered as in the standard

    /// <summary>One of a picture's three parts: as given, as the decoder will have it, and how many numbers each 4x4 block needed.</summary>
    private sealed class Plane(int stride, int rows)
    {
        public readonly byte[] Given = new byte[stride * rows], Decoded = new byte[stride * rows], Counts = new byte[stride / 4 * (rows / 4)];
        public readonly int Stride = stride, Rows = rows;
    }

    private readonly int _width, _height, _squaresAcross, _squaresDown, _quantizer, _colourQuantizer;
    private readonly Plane _brightness, _blue, _red;
    private readonly H264Bits _bits = new();

    public byte[] SequenceParameters { get; }
    public byte[] PictureParameters { get; }

    /// <param name="quantizer">12 to 40; six more doubles the step and roughly halves the file.</param>
    public H264PictureEncoder(int width, int height, int picturesPerSecond, int quantizer)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 2);
        ArgumentOutOfRangeException.ThrowIfLessThan(height, 2);
        ArgumentOutOfRangeException.ThrowIfLessThan(quantizer, 12); // below it a number can be too large for this profile
        ArgumentOutOfRangeException.ThrowIfGreaterThan(quantizer, 40);
        (_width, _height, _quantizer) = (width & ~1, height & ~1, quantizer); // colour is stored for 2x2 points, so an odd last row or column is left out
        (_squaresAcross, _squaresDown) = ((_width + 15) / 16, (_height + 15) / 16);
        _colourQuantizer = quantizer < 30 ? quantizer : ColourQuantizer[quantizer - 30];
        _brightness = new Plane(_squaresAcross * 16, _squaresDown * 16);
        _blue = new Plane(_squaresAcross * 8, _squaresDown * 8);
        _red = new Plane(_squaresAcross * 8, _squaresDown * 8);
        (SequenceParameters, PictureParameters) = (WriteSequenceParameters(picturesPerSecond), WritePictureParameters());
    }

    /// <summary>The picture as the decoder has it before it smooths the edges of the squares, for tests: brightness, blue, red.</summary>
    internal (byte[] Brightness, byte[] Blue, byte[] Red) Decoded => (_brightness.Decoded, _blue.Decoded, _red.Decoded);

    /// <summary>A picture [3, height, width] in 0..1 as one unit of the stream, without a start code or length.</summary>
    /// <param name="rowLength">The given picture's width, which may be one more than the coded one.</param>
    public byte[] Encode(ReadOnlySpan<float> rgb, int rowLength, int number)
    {
        ToPlanes(rgb, rowLength);
        _bits.Clear();
        _bits.Unsigned(0);          // first square
        _bits.Unsigned(7);          // all parts are coded without other pictures
        _bits.Unsigned(0);          // picture parameters
        _bits.Write(0, 4);          // frame number
        _bits.Unsigned(number & 1); // two pictures in a row must differ here
        _bits.Write(0, 2);          // earlier pictures may be shown; no long-term use
        _bits.Signed(0);            // quantizer as in the picture parameters
        for (int y = 0; y < _squaresDown; y++)
            for (int x = 0; x < _squaresAcross; x++) Square(x, y);
        return _bits.ToUnit(0x65);
    }

    private byte[] WriteSequenceParameters(int picturesPerSecond)
    {
        int squares = _squaresAcross * _squaresDown;
        int level = squares <= 8192 && squares * picturesPerSecond <= 245760 ? 41 : squares * (long)picturesPerSecond <= 983040 ? 51 : 52;
        var bits = new H264Bits();
        bits.Write(66, 8);
        bits.Write(0xC0, 8);
        bits.Write(level, 8);
        bits.Unsigned(0); // number of this set
        bits.Unsigned(0); // four bits for the frame number
        bits.Unsigned(2); // pictures are shown in the order of the stream
        bits.Unsigned(1); // pictures to keep
        bits.Write(0, 1);
        bits.Unsigned(_squaresAcross - 1);
        bits.Unsigned(_squaresDown - 1);
        bits.Write(0b11, 2); // whole frames
        int right = (_squaresAcross * 16 - _width) / 2, bottom = (_squaresDown * 16 - _height) / 2;
        bits.Write(right + bottom > 0 ? 1 : 0, 1);
        if (right + bottom > 0)
        {
            bits.Unsigned(0);
            bits.Unsigned(right);
            bits.Unsigned(0);
            bits.Unsigned(bottom);
        }
        bits.Write(1, 1);         // more about showing it:
        bits.Write(0b00, 2);      // nothing on the shape of points or on overscan
        bits.Write(0b1_101_0_1, 6); // colours follow, brightness in 16..235
        bits.Write(1, 8);         // BT.709, three times
        bits.Write(1, 8);
        bits.Write(1, 8);
        bits.Write(0b01, 2);      // nothing on the place of colours; times follow
        bits.Write(1, 32);
        bits.Write(2 * picturesPerSecond, 32);
        bits.Write(1, 1);         // evenly spaced
        bits.Write(0b000, 3);
        bits.Write(1, 1);         // limits follow
        bits.Write(1, 1);
        bits.Unsigned(0);
        bits.Unsigned(0);
        bits.Unsigned(10);
        bits.Unsigned(10);
        bits.Unsigned(0);         // no picture waits for a later one
        bits.Unsigned(1);
        return bits.ToUnit(0x67);
    }

    private byte[] WritePictureParameters()
    {
        var bits = new H264Bits();
        bits.Unsigned(0);
        bits.Unsigned(0);
        bits.Write(0b00, 2);
        bits.Unsigned(0);
        bits.Unsigned(0);
        bits.Unsigned(0);
        bits.Write(0b000, 3);
        bits.Signed(_quantizer - 26);
        bits.Signed(0);
        bits.Signed(0);
        bits.Write(0b000, 3);
        return bits.ToUnit(0x68);
    }

    /// <summary>BT.709 in 16..235, colour for 2x2 points at the place of their left column, where players expect it.</summary>
    private void ToPlanes(ReadOnlySpan<float> rgb, int rowLength)
    {
        int points = rgb.Length / 3;
        ReadOnlySpan<float> red = rgb[..points], green = rgb.Slice(points, points), blue = rgb.Slice(2 * points, points);
        for (int y = 0; y < _height; y++)
        {
            var row = _brightness.Given.AsSpan(y * _brightness.Stride, _brightness.Stride);
            for (int x = 0, at = y * rowLength; x < _width; x++, at++)
                row[x] = ToByte(16f + 219f * (0.2126f * Clamp(red[at]) + 0.7152f * Clamp(green[at]) + 0.0722f * Clamp(blue[at])));
            row[_width..].Fill(row[_width - 1]);
        }
        for (int y = 0; y < _height / 2; y++)
        {
            Span<byte> blueRow = _blue.Given.AsSpan(y * _blue.Stride, _blue.Stride), redRow = _red.Given.AsSpan(y * _red.Stride, _red.Stride);
            for (int x = 0; x < _width / 2; x++)
            {
                int middle = 2 * y * rowLength + 2 * x, left = x == 0 ? middle : middle - 1;
                float Around(ReadOnlySpan<float> part) =>
                    (Clamp(part[left]) + 2f * Clamp(part[middle]) + Clamp(part[middle + 1]) + Clamp(part[left + rowLength]) + 2f * Clamp(part[middle + rowLength]) + Clamp(part[middle + rowLength + 1])) / 8f;
                float r = Around(red), g = Around(green), b = Around(blue), bright = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                blueRow[x] = ToByte(128f + 224f * (b - bright) / 1.8556f);
                redRow[x] = ToByte(128f + 224f * (r - bright) / 1.5748f);
            }
            blueRow[(_width / 2)..].Fill(blueRow[_width / 2 - 1]);
            redRow[(_width / 2)..].Fill(redRow[_width / 2 - 1]);
        }
        FillBelow(_brightness, _height);
        FillBelow(_blue, _height / 2);
        FillBelow(_red, _height / 2);

        static float Clamp(float value) => value > 0f ? MathF.Min(value, 1f) : 0f; // not a number becomes black
        static byte ToByte(float value) => (byte)(value + 0.5f);
        static void FillBelow(Plane plane, int from)
        {
            for (int y = from; y < plane.Rows; y++) plane.Given.AsSpan((from - 1) * plane.Stride, plane.Stride).CopyTo(plane.Given.AsSpan(y * plane.Stride));
        }
    }

    private void Square(int squareX, int squareY)
    {
        Span<byte> predicted = stackalloc byte[256], tried = stackalloc byte[256];
        Span<int> mean = stackalloc int[16], detail = stackalloc int[256];
        int kind = Choose(_brightness, null, squareX * 16, squareY * 16, 16, predicted, tried, default, default);
        bool hasDetail = Code(_brightness, squareX * 16, squareY * 16, 16, predicted, _quantizer, mean, detail);

        Span<byte> blue = stackalloc byte[64], red = stackalloc byte[64], triedBlue = stackalloc byte[64], triedRed = stackalloc byte[64];
        Span<int> blueMean = stackalloc int[4], redMean = stackalloc int[4], blueDetail = stackalloc int[64], redDetail = stackalloc int[64];
        int colourKind = Choose(_blue, _red, squareX * 8, squareY * 8, 8, blue, triedBlue, red, triedRed);
        bool colourDetail = Code(_blue, squareX * 8, squareY * 8, 8, blue, _colourQuantizer, blueMean, blueDetail) | Code(_red, squareX * 8, squareY * 8, 8, red, _colourQuantizer, redMean, redDetail);
        int colour = colourDetail ? 2 : blueMean.ContainsAnyExcept(0) || redMean.ContainsAnyExcept(0) ? 1 : 0;

        _bits.Unsigned(1 + kind + 4 * colour + (hasDetail ? 12 : 0));
        _bits.Unsigned(colourKind switch { Mean => 0, Across => 1, Up => 2, _ => 3 });
        _bits.Signed(0); // same quantizer

        _bits.Numbers(mean, Expected(_brightness, squareX * 4, squareY * 4));
        for (int block = 0; block < 16; block++)
        {
            int x = squareX * 4 + (block & 1) + (block >> 1 & 2), y = squareY * 4 + (block >> 1 & 1) + (block >> 2 & 2);
            WriteDetail(_brightness, x, y, detail.Slice((y & 3) * 64 + (x & 3) * 16, 16), hasDetail);
        }
        if (colour > 0)
        {
            _bits.Numbers(blueMean, H264Bits.ColourMean);
            _bits.Numbers(redMean, H264Bits.ColourMean);
        }
        for (int block = 0; block < 4; block++) WriteDetail(_blue, squareX * 2 + (block & 1), squareY * 2 + (block >> 1), blueDetail.Slice(block * 16, 16), colour == 2);
        for (int block = 0; block < 4; block++) WriteDetail(_red, squareX * 2 + (block & 1), squareY * 2 + (block >> 1), redDetail.Slice(block * 16, 16), colour == 2);
    }

    private void WriteDetail(Plane plane, int blockX, int blockY, ReadOnlySpan<int> levels, bool written) =>
        plane.Counts[blockY * (plane.Stride / 4) + blockX] = written ? (byte)_bits.Numbers(levels[1..], Expected(plane, blockX, blockY)) : (byte)0;

    /// <summary>How many numbers a block probably needs, from the blocks to its left and above.</summary>
    private static int Expected(Plane plane, int blockX, int blockY)
    {
        int at = blockY * (plane.Stride / 4) + blockX;
        if (blockX == 0) return blockY == 0 ? 0 : plane.Counts[at - plane.Stride / 4];
        return blockY == 0 ? plane.Counts[at - 1] : (plane.Counts[at - 1] + plane.Counts[at - plane.Stride / 4] + 1) >> 1;
    }

    /// <summary>The prediction that comes nearest; both colours share one.</summary>
    private static int Choose(Plane first, Plane? second, int x, int y, int size, Span<byte> predicted, Span<byte> tried, Span<byte> predictedSecond, Span<byte> triedSecond)
    {
        int best = int.MaxValue, chosen = Mean;
        for (int kind = 0; kind < 4; kind++)
        {
            if ((kind is Up or Slope && y == 0) || (kind is Across or Slope && x == 0)) continue;
            Predict(first, x, y, size, kind, tried);
            int off = Difference(first, x, y, size, tried);
            if (second is not null)
            {
                Predict(second, x, y, size, kind, triedSecond);
                off += Difference(second, x, y, size, triedSecond);
            }
            if (off >= best) continue;
            (best, chosen) = (off, kind);
            tried.CopyTo(predicted);
            triedSecond.CopyTo(predictedSecond);
        }
        return chosen;
    }

    private static int Difference(Plane plane, int x, int y, int size, ReadOnlySpan<byte> predicted)
    {
        int off = 0;
        for (int row = 0; row < size; row++)
        {
            var given = plane.Given.AsSpan((y + row) * plane.Stride + x, size);
            for (int i = 0; i < given.Length; i++) off += Math.Abs(given[i] - predicted[row * size + i]);
        }
        return off;
    }

    private static void Predict(Plane plane, int x, int y, int size, int kind, Span<byte> to)
    {
        byte[] from = plane.Decoded;
        int stride = plane.Stride, at = y * stride + x;
        switch (kind)
        {
            case Up:
                for (int row = 0; row < size; row++) from.AsSpan(at - stride, size).CopyTo(to[(row * size)..]);
                break;
            case Across:
                for (int row = 0; row < size; row++) to.Slice(row * size, size).Fill(from[at + row * stride - 1]);
                break;
            case Slope:
            {
                int half = size / 2, across = 0, down = 0;
                for (int i = 1; i <= half; i++)
                {
                    across += i * (from[at - stride + half - 1 + i] - from[at - stride + half - 1 - i]);
                    down += i * (from[at + (half - 1 + i) * stride - 1] - from[at + (half - 1 - i) * stride - 1]);
                }
                int factor = size == 16 ? 5 : 34, start = 16 * (from[at + (size - 1) * stride - 1] + from[at - stride + size - 1]);
                (across, down) = ((factor * across + 32) >> 6, (factor * down + 32) >> 6);
                for (int row = 0; row < size; row++)
                    for (int i = 0; i < size; i++) to[row * size + i] = (byte)Math.Clamp((start + across * (i - half + 1) + down * (row - half + 1) + 16) >> 5, 0, 255);
                break;
            }
            default:
                // Brightness has one mean for the square, a colour one for each 4x4 block.
                int part = size == 16 ? 16 : 4;
                for (int blockY = 0; blockY < size; blockY += part)
                {
                    for (int blockX = 0; blockX < size; blockX += part)
                    {
                        bool above = y > 0, left = x > 0;
                        if (above && left && blockX != blockY) (above, left) = (blockX > 0, blockY > 0); // these two blocks look at their nearer edge only
                        int sum = 0;
                        for (int i = 0; i < part; i++) sum += (above ? from[at - stride + blockX + i] : 0) + (left ? from[at + (blockY + i) * stride - 1] : 0);
                        int count = (above ? part : 0) + (left ? part : 0);
                        byte value = count == 0 ? (byte)128 : (byte)((sum + count / 2) / count);
                        for (int row = 0; row < part; row++) to.Slice((blockY + row) * size + blockX, part).Fill(value);
                    }
                }
                break;
        }
    }

    /// <summary>What the prediction leaves, as numbers to write: the blocks' means transformed once more among themselves, and their detail. Also builds the square as the decoder will.</summary>
    /// <returns>Whether any detail is left.</returns>
    private static bool Code(Plane plane, int x, int y, int size, ReadOnlySpan<byte> predicted, int quantizer, Span<int> mean, Span<int> detail)
    {
        int blocks = size / 4, shift = 15 + quantizer / 6, round = (1 << shift) / 3;
        var divide = Divide.Slice(quantizer % 6 * 3, 3);
        var multiply = Multiply.Slice(quantizer % 6 * 3, 3);
        Span<int> means = stackalloc int[blocks * blocks], values = stackalloc int[16];
        bool any = false;
        for (int block = 0; block < means.Length; block++)
        {
            int left = block % blocks * 4, top = block / blocks * 4;
            for (int i = 0; i < 16; i++) values[i] = plane.Given[(y + top + i / 4) * plane.Stride + x + left + i % 4] - predicted[(top + i / 4) * size + left + i % 4];
            Forward(values);
            means[block] = values[0];
            for (int i = 1; i < 16; i++)
            {
                int place = Scan[i], level = Quantize(values[place], divide[Class(place)], round, shift);
                detail[block * 16 + i] = level;
                any |= level != 0;
            }
        }

        MixMeans(means);
        for (int i = 0; i < means.Length; i++)
        {
            int place = size == 16 ? Scan[i] : i;
            mean[i] = Quantize(size == 16 ? means[place] >> 1 : means[place], divide[0], 2 * round, shift + 1);
        }
        for (int i = 0; i < means.Length; i++) means[size == 16 ? Scan[i] : i] = mean[i];
        MixMeans(means);

        int sixes = quantizer / 6, scale = 16 * multiply[0];
        for (int block = 0; block < means.Length; block++)
        {
            values[0] = size == 8 ? (means[block] * scale << sixes) >> 5 : sixes >= 6 ? means[block] * scale << (sixes - 6) : (means[block] * scale + (1 << (5 - sixes))) >> (6 - sixes);
            for (int i = 1; i < 16; i++) values[Scan[i]] = detail[block * 16 + i] * multiply[Class(Scan[i])] << sixes;
            Back(values);
            int left = block % blocks * 4, top = block / blocks * 4;
            for (int i = 0; i < 16; i++)
                plane.Decoded[(y + top + i / 4) * plane.Stride + x + left + i % 4] = (byte)Math.Clamp(predicted[(top + i / 4) * size + left + i % 4] + ((values[i] + 32) >> 6), 0, 255);
        }
        return any;

        static int Class(int place) => ((place | place >> 2) & 1) == 0 ? 0 : (place & place >> 2 & 1) == 1 ? 1 : 2;
        static int Quantize(int value, int by, int round, int shift)
        {
            int size = (Math.Abs(value) * by + round) >> shift;
            return value < 0 ? -size : size;
        }
    }

    private static void Forward(Span<int> v)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            int step = pass == 0 ? 1 : 4, next = pass == 0 ? 4 : 1;
            for (int line = 0; line < 4; line++)
            {
                int a = line * next, b = a + step, c = b + step, d = c + step;
                int outer = v[a] + v[d], inner = v[b] + v[c], outerOff = v[a] - v[d], innerOff = v[b] - v[c];
                (v[a], v[b], v[c], v[d]) = (outer + inner, 2 * outerOff + innerOff, outer - inner, outerOff - 2 * innerOff);
            }
        }
    }

    private static void Back(Span<int> v)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            int step = pass == 0 ? 1 : 4, next = pass == 0 ? 4 : 1;
            for (int line = 0; line < 4; line++)
            {
                int a = line * next, b = a + step, c = b + step, d = c + step;
                int sum = v[a] + v[c], off = v[a] - v[c], first = (v[b] >> 1) - v[d], second = v[b] + (v[d] >> 1);
                (v[a], v[b], v[c], v[d]) = (sum + second, off + first, off - first, sum - second);
            }
        }
    }

    /// <summary>The transform among the blocks' means, 4x4 or 2x2, which is its own way back.</summary>
    private static void MixMeans(Span<int> v)
    {
        if (v.Length == 4)
        {
            (v[0], v[1], v[2], v[3]) = (v[0] + v[1] + v[2] + v[3], v[0] - v[1] + v[2] - v[3], v[0] + v[1] - v[2] - v[3], v[0] - v[1] - v[2] + v[3]);
            return;
        }
        for (int pass = 0; pass < 2; pass++)
        {
            int step = pass == 0 ? 1 : 4, next = pass == 0 ? 4 : 1;
            for (int line = 0; line < 4; line++)
            {
                int a = line * next, b = a + step, c = b + step, d = c + step;
                int outer = v[a] + v[d], inner = v[b] + v[c], outerOff = v[a] - v[d], innerOff = v[b] - v[c];
                (v[a], v[b], v[c], v[d]) = (outer + inner, outerOff + innerOff, outer - inner, outerOff - innerOff);
            }
        }
    }
}
