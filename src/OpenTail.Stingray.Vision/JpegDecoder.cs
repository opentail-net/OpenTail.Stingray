using System.Buffers.Binary;

namespace OpenTail.Stingray.Vision;

/// <summary>
/// JPEG reader for <see cref="ImageIO"/>, without an imaging library: baseline and progressive files with 8 bits a sample, grey or colour, any whole-number
/// chroma subsampling, restart markers, turned upright by the EXIF orientation. CMYK, 12-bit, lossless and arithmetic-coded files are refused by name.
/// The inverse transform, the chroma interpolation and the colour conversion are libjpeg's defaults (jidctint, "fancy" upsampling, 16-bit fixed point), so the
/// pixels are the same as libjpeg-turbo's, byte for byte.
/// </summary>
internal sealed class JpegDecoder
{
    /// <summary>The same limit as for a PNG.</summary>
    private const int MaxPixels = 64_000_000;

    /// <summary>Samples over all components, padded to whole blocks: a thin picture with much subsampling pads to many times its size.</summary>
    private const long MaxSamples = 256_000_000;

    /// <summary>Real progressive files have about ten. A small file can ask for any number of passes over a large picture.</summary>
    private const int MaxScans = 100;

    private static readonly byte[] ZigZag =
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    private sealed class Component
    {
        public int Id, H, V, QuantIndex;
        /// <summary>The size in samples, without padding.</summary>
        public int Width, Height;
        /// <summary>The size in blocks, padded to whole MCUs.</summary>
        public int BlocksWide, BlocksHigh;
        /// <summary>The table in force at the component's first scan, in zigzag order.</summary>
        public int[]? Quant;
        public byte[] Samples = [];
        /// <summary>Progressive files only: the coefficients, collected over the scans.</summary>
        public short[] Coefficients = [];
        public int Prediction;
        public Huffman? Dc, Ac;
        public int Stride => BlocksWide * 8;
    }

    private readonly byte[] _data;
    private readonly int _end;
    private int _pos;

    private readonly int[]?[] _quant = new int[4][];
    private readonly Huffman?[] _dc = new Huffman[4], _ac = new Huffman[4];
    private Component[] _components = [];
    private int _width, _height, _maxH, _maxV, _mcusWide, _mcusHigh;
    private int _restartInterval, _scans, _orientation = 1, _adobeTransform = -1;
    private bool _progressive, _jfif;

    // The bit reader: the next bit is the highest one of _bits.
    private uint _bits;
    private int _bitCount, _padding, _endOfBandRun;
    private bool _atMarker;

    private JpegDecoder(byte[] data, int length) => (_data, _end) = (data, length);

    public static bool IsJpeg(ReadOnlySpan<byte> data) => data.Length >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;

    /// <summary>Decodes the first <paramref name="length"/> bytes to interleaved 8-bit RGB (HWC).</summary>
    public static byte[] Decode(byte[] data, int length, out int width, out int height)
    {
        var decoder = new JpegDecoder(data, length);
        decoder.ReadSegments();
        byte[] rgb = decoder.ToRgb();
        return Upright(rgb, decoder._width, decoder._height, decoder._orientation, out width, out height);
    }

    // ---- The file's segments ----

    private void ReadSegments()
    {
        _pos = 2;
        while (NextMarker() is var marker && marker != 0xD9)
        {
            if (marker < 0)
            {
                // Some cameras leave out the end marker. A progressive file without one may lack its later, sharpening passes.
                if (_progressive || _scans == 0) throw CutShort();
                break;
            }
            if (marker is 0x01 or (>= 0xD0 and <= 0xD8)) continue; // no content
            if (_pos + 2 > _end) throw CutShort();
            int length = BinaryPrimitives.ReadUInt16BigEndian(_data.AsSpan(_pos));
            if (length < 2 || _pos + length > _end) throw CutShort();
            var body = _data.AsSpan(_pos + 2, length - 2);
            _pos += length;
            switch (marker)
            {
                case 0xC0 or 0xC1 or 0xC2: ReadFrame(body, marker == 0xC2); break;
                case 0xC4: ReadHuffmanTables(body); break;
                case 0xDB: ReadQuantTables(body); break;
                case 0xDD: _restartInterval = body.Length >= 2 ? BinaryPrimitives.ReadUInt16BigEndian(body) : throw Corrupt("restart interval"); break;
                case 0xDA: ReadScan(body); break;
                case 0xE0: _jfif |= body.StartsWith("JFIF\0"u8); break;
                case 0xE1: ReadOrientation(body); break;
                case 0xEE: if (body.Length >= 12 && body.StartsWith("Adobe"u8)) _adobeTransform = body[11]; break;
                case 0xC3 or 0xC5 or 0xC6 or 0xC7 or (>= 0xC9 and <= 0xCF and not 0xCC):
                    throw new NotSupportedException("Lossless, hierarchical and arithmetic-coded JPEGs are not supported.");
            }
        }
        if (_components.Length == 0) throw Corrupt("no picture");
        if (_components.Any(c => c.Quant is null)) throw CutShort();
    }

    /// <summary>The next marker's code with the position behind it, or -1 at the end of the file.</summary>
    private int NextMarker()
    {
        for (; _pos + 1 < _end; _pos++)
            if (_data[_pos] == 0xFF && _data[_pos + 1] is not (0 or 0xFF))
            {
                _pos += 2;
                return _data[_pos - 1];
            }
        return -1;
    }

    private void ReadFrame(ReadOnlySpan<byte> body, bool progressive)
    {
        if (_components.Length > 0) throw Corrupt("two pictures in one");
        if (body.Length < 6) throw Corrupt("header");
        if (body[0] != 8) throw new NotSupportedException($"Only 8-bit JPEGs are supported (got {body[0]}-bit).");
        _progressive = progressive;
        _height = BinaryPrimitives.ReadUInt16BigEndian(body[1..]);
        _width = BinaryPrimitives.ReadUInt16BigEndian(body[3..]);
        if (_width == 0 || _height == 0 || (long)_width * _height > MaxPixels) throw new InvalidDataException($"JPEG dimensions out of range: {_width}x{_height}.");
        int count = body[5];
        if (count == 4) throw new NotSupportedException("CMYK JPEGs are not supported. Save the picture as RGB.");
        if (count is not (1 or 3)) throw new NotSupportedException($"JPEGs with {count} colour components are not supported.");
        if (body.Length < 6 + count * 3) throw Corrupt("header");

        var components = new Component[count];
        for (int i = 0; i < count; i++)
        {
            var c = components[i] = new Component { Id = body[6 + i * 3], H = body[7 + i * 3] >> 4, V = body[7 + i * 3] & 15, QuantIndex = body[8 + i * 3] };
            if (c.H is 0 or > 4 || c.V is 0 or > 4 || c.QuantIndex > 3) throw Corrupt("header");
            // The factors only say how the components relate, so a lone one has none.
            if (count == 1) c.H = c.V = 1;
            (_maxH, _maxV) = (Math.Max(_maxH, c.H), Math.Max(_maxV, c.V));
        }
        _mcusWide = DivideUp(_width, 8 * _maxH);
        _mcusHigh = DivideUp(_height, 8 * _maxV);
        long samples = 0;
        foreach (var c in components)
        {
            if (_maxH % c.H != 0 || _maxV % c.V != 0) throw new NotSupportedException("JPEGs with fractional chroma subsampling are not supported.");
            (c.Width, c.Height) = (DivideUp(_width * c.H, _maxH), DivideUp(_height * c.V, _maxV));
            (c.BlocksWide, c.BlocksHigh) = (_mcusWide * c.H, _mcusHigh * c.V);
            samples += 64L * c.BlocksWide * c.BlocksHigh;
        }
        if (samples > MaxSamples) throw new InvalidDataException($"JPEG dimensions out of range: {_width}x{_height} with this subsampling.");
        foreach (var c in components)
        {
            c.Samples = new byte[64 * c.BlocksWide * c.BlocksHigh];
            if (progressive) c.Coefficients = new short[c.Samples.Length];
        }
        _components = components;
    }

    private void ReadQuantTables(ReadOnlySpan<byte> body)
    {
        while (body.Length > 0)
        {
            int bytes = body[0] >> 4 == 0 ? 1 : 2, index = body[0] & 15;
            if (index > 3 || body.Length < 1 + 64 * bytes) throw Corrupt("quantisation table");
            var table = new int[64];
            for (int i = 0; i < 64; i++) table[i] = bytes == 1 ? body[1 + i] : BinaryPrimitives.ReadUInt16BigEndian(body[(1 + 2 * i)..]);
            _quant[index] = table;
            body = body[(1 + 64 * bytes)..];
        }
    }

    private void ReadHuffmanTables(ReadOnlySpan<byte> body)
    {
        while (body.Length > 0)
        {
            int kind = body[0] >> 4, index = body[0] & 15;
            if (kind > 1 || index > 3 || body.Length < 17) throw Corrupt("Huffman table");
            int count = 0;
            foreach (byte n in body.Slice(1, 16)) count += n;
            if (count > 256 || body.Length < 17 + count) throw Corrupt("Huffman table");
            (kind == 0 ? _dc : _ac)[index] = new Huffman(body.Slice(1, 16), body.Slice(17, count));
            body = body[(17 + count)..];
        }
    }

    /// <summary>Tag 0x0112 of the first directory. A damaged EXIF block does not make the picture unreadable.</summary>
    private void ReadOrientation(ReadOnlySpan<byte> body)
    {
        if (!body.StartsWith("Exif\0\0"u8) || body.Length < 14) return;
        var tiff = body[6..];
        bool little = tiff[0] == 'I';
        uint offset = little ? BinaryPrimitives.ReadUInt32LittleEndian(tiff[4..]) : BinaryPrimitives.ReadUInt32BigEndian(tiff[4..]);
        if (offset + 2L > tiff.Length) return;
        var directory = tiff[(int)offset..];
        int entries = Short(directory, little);
        for (int i = 0; i < entries && 2 + (i + 1) * 12 <= directory.Length; i++)
        {
            var entry = directory.Slice(2 + i * 12, 12);
            if (Short(entry, little) != 0x0112) continue;
            if (Short(entry[8..], little) is var value and >= 1 and <= 8) _orientation = value;
            return;
        }

        static int Short(ReadOnlySpan<byte> at, bool little) =>
            little ? BinaryPrimitives.ReadUInt16LittleEndian(at) : BinaryPrimitives.ReadUInt16BigEndian(at);
    }

    // ---- Scans ----

    private void ReadScan(ReadOnlySpan<byte> body)
    {
        if (_components.Length == 0) throw Corrupt("picture data before the header");
        if (++_scans > MaxScans) throw new InvalidDataException($"JPEG has more than {MaxScans} scans.");
        int count = body.Length > 0 ? body[0] : 0;
        if (count == 0 || count > _components.Length || body.Length < 4 + 2 * count) throw Corrupt("scan header");
        int first = body[1 + 2 * count], last = body[2 + 2 * count], high = body[3 + 2 * count] >> 4, low = body[3 + 2 * count] & 15;
        if (!_progressive) (first, last, high, low) = (0, 63, 0, 0);
        else if (last > 63 || first > last || low > 13 || (first == 0 ? last != 0 : count != 1)) throw Corrupt("scan header");

        var scan = new Component[count];
        for (int i = 0; i < count; i++)
        {
            int id = body[1 + 2 * i], tables = body[2 + 2 * i];
            var c = Array.Find(_components, c => c.Id == id) ?? throw Corrupt("scan header");
            if (Array.IndexOf(scan, c) >= 0 || tables >> 4 > 3 || (tables & 15) > 3) throw Corrupt("scan header");
            (c.Dc, c.Ac) = (_dc[tables >> 4], _ac[tables & 15]);
            if ((first == 0 && high == 0 && c.Dc is null) || (last > 0 && c.Ac is null)) throw Corrupt("no Huffman table");
            c.Quant ??= _quant[c.QuantIndex] ?? throw Corrupt("no quantisation table");
            scan[i] = c;
        }

        StartInterval();
        // One component alone is stored without the padding to whole MCUs.
        bool alone = count == 1;
        int wide = alone ? DivideUp(scan[0].Width, 8) : _mcusWide, total = wide * (alone ? DivideUp(scan[0].Height, 8) : _mcusHigh);
        Span<int> block = stackalloc int[64];
        for (int mcu = 0; mcu < total; mcu++)
        {
            if (_restartInterval > 0 && mcu > 0 && mcu % _restartInterval == 0)
            {
                if (NextMarker() is not (>= 0xD0 and <= 0xD7)) throw Corrupt("no restart marker");
                StartInterval();
            }
            int x = mcu % wide, y = mcu / wide;
            foreach (var c in scan)
                for (int v = 0; v < (alone ? 1 : c.V); v++)
                    for (int h = 0; h < (alone ? 1 : c.H); h++)
                    {
                        int column = alone ? x : x * c.H + h, row = alone ? y : y * c.V + v;
                        if (!_progressive)
                        {
                            ReadBlock(c, block);
                            Inverse(block, c.Samples, row * 8 * c.Stride + column * 8, c.Stride);
                            continue;
                        }
                        var coefficients = c.Coefficients.AsSpan(64 * (row * c.BlocksWide + column), 64);
                        if (first == 0) ReadDcPass(c, coefficients, high, low);
                        else if (high == 0) ReadAcFirstPass(c.Ac!, coefficients, first, last, low);
                        else ReadAcRefinement(c.Ac!, coefficients, first, last, low);
                    }
            if (_padding > _bitCount) throw CutShort();
        }
    }

    private void StartInterval()
    {
        (_bits, _bitCount, _padding, _endOfBandRun, _atMarker) = (0, 0, 0, 0, false);
        foreach (var c in _components) c.Prediction = 0;
    }

    /// <summary>One block of a baseline file: read and dequantised.</summary>
    private void ReadBlock(Component c, Span<int> block)
    {
        block.Clear();
        int[] quant = c.Quant!;
        var ac = c.Ac!;
        block[0] = NextDc(c) * quant[0];
        for (int k = 1; k < 64; k++)
        {
            int symbol = NextSymbol(ac), size = symbol & 15;
            k += symbol >> 4;
            if (size == 0)
            {
                if (symbol != 0xF0) return;
                continue;
            }
            if (k > 63) throw Corrupt("picture data");
            block[ZigZag[k]] = NextValue(size) * quant[k];
        }
    }

    private int NextDc(Component c)
    {
        int size = NextSymbol(c.Dc!);
        if (size > 15) throw Corrupt("picture data");
        return c.Prediction = (short)(c.Prediction + (size == 0 ? 0 : NextValue(size)));
    }

    private void ReadDcPass(Component c, Span<short> block, int high, int low)
    {
        if (high == 0) block[0] = (short)(NextDc(c) << low);
        else if (NextBits(1) != 0) block[0] |= (short)(1 << low);
    }

    private void ReadAcFirstPass(Huffman table, Span<short> block, int first, int last, int low)
    {
        if (_endOfBandRun > 0) { _endOfBandRun--; return; }
        for (int k = first; k <= last; k++)
        {
            int symbol = NextSymbol(table), run = symbol >> 4, size = symbol & 15;
            if (size == 0 && run < 15)
            {
                _endOfBandRun = (1 << run) - 1 + (run == 0 ? 0 : NextBits(run));
                return;
            }
            k += run;
            if (size == 0) continue;
            if (k > last) throw Corrupt("picture data");
            block[ZigZag[k]] = (short)(NextValue(size) << low);
        }
    }

    /// <summary>One more bit for the coefficients that have a value already, and the first bit of some that have none.</summary>
    private void ReadAcRefinement(Huffman table, Span<short> block, int first, int last, int low)
    {
        int k = first;
        if (_endOfBandRun == 0)
        {
            for (; k <= last; k++)
            {
                int symbol = NextSymbol(table), run = symbol >> 4, size = symbol & 15, value = 0;
                if (size > 1) throw Corrupt("picture data");
                if (size == 1) value = NextBits(1) != 0 ? 1 << low : -(1 << low);
                else if (run < 15)
                {
                    _endOfBandRun = (1 << run) + (run == 0 ? 0 : NextBits(run));
                    break;
                }
                // Passes over "run" empty coefficients, refining the filled ones on the way.
                for (; k <= last; k++)
                {
                    ref short at = ref block[ZigZag[k]];
                    if (at != 0) Refine(ref at, low);
                    else if (run-- == 0)
                    {
                        at = (short)value;
                        break;
                    }
                }
            }
        }
        if (_endOfBandRun == 0) return;
        for (; k <= last; k++)
        {
            ref short at = ref block[ZigZag[k]];
            if (at != 0) Refine(ref at, low);
        }
        _endOfBandRun--;
    }

    private void Refine(ref short value, int low)
    {
        if (NextBits(1) != 0 && (value & (1 << low)) == 0) value += (short)(value > 0 ? 1 << low : -(1 << low));
    }

    // ---- Bits ----

    private void Fill()
    {
        while (_bitCount <= 24)
        {
            uint next = 0;
            if (!_atMarker && _pos < _end) next = _data[_pos++];
            else _atMarker = true;
            if (next == 0xFF)
            {
                // FF 00 is the byte FF. Anything else is a marker, where the data ends.
                int after = _pos;
                while (after < _end && _data[after] == 0xFF) after++;
                if (after < _end && _data[after] == 0) _pos = after + 1;
                else (_pos, _atMarker, next) = (after - 1, true, 0);
            }
            if (_atMarker) _padding += 8;
            _bits |= next << (24 - _bitCount);
            _bitCount += 8;
        }
    }

    private int NextBits(int count)
    {
        if (_bitCount < count) Fill();
        int value = (int)(_bits >> (32 - count));
        _bits <<= count;
        _bitCount -= count;
        return value;
    }

    /// <summary>A number of <paramref name="size"/> bits whose lower half stands for the negative values.</summary>
    private int NextValue(int size)
    {
        int value = NextBits(size);
        return value < 1 << (size - 1) ? value - (1 << size) + 1 : value;
    }

    private int NextSymbol(Huffman table)
    {
        if (_bitCount < 16) Fill();
        int entry = table.Find(_bits >> 16);
        if (entry == 0) throw Corrupt("picture data");
        _bits <<= entry >> 8;
        _bitCount -= entry >> 8;
        return entry & 0xFF;
    }

    private sealed class Huffman
    {
        private const int FastBits = 9;
        private readonly ushort[] _fast = new ushort[1 << FastBits];
        /// <summary>For each length, the first 16-bit window value beyond its codes, and what turns a code into the place of its symbol.</summary>
        private readonly uint[] _limit = new uint[17];
        private readonly int[] _offset = new int[17];
        private readonly byte[] _symbols;

        public Huffman(ReadOnlySpan<byte> counts, ReadOnlySpan<byte> symbols)
        {
            _symbols = symbols.ToArray();
            int code = 0, place = 0;
            for (int length = 1; length <= 16; length++, code <<= 1)
            {
                int count = counts[length - 1];
                _offset[length] = place - code;
                if (code + count > 1 << length) throw Corrupt("Huffman table");
                if (length <= FastBits)
                    for (int i = 0; i < count; i++)
                        _fast.AsSpan((code + i) << (FastBits - length), 1 << (FastBits - length)).Fill((ushort)(length << 8 | _symbols[place + i]));
                code += count;
                place += count;
                _limit[length] = (uint)code << (16 - length);
            }
        }

        /// <summary>The length (above the low byte) and symbol of the code that starts this 16-bit window, or 0 when there is none.</summary>
        public int Find(uint window)
        {
            int entry = _fast[window >> (16 - FastBits)];
            if (entry != 0) return entry;
            for (int length = FastBits + 1; length <= 16; length++)
                if (window < _limit[length])
                    return length << 8 | _symbols[(int)(window >> (16 - length)) + _offset[length]];
            return 0;
        }
    }

    // ---- From coefficients to pixels ----

    /// <summary>The inverse transform of one dequantised block (libjpeg's jidctint), which is overwritten.</summary>
    private static void Inverse(Span<int> block, byte[] samples, int at, int stride)
    {
        for (int i = 0; i < 8; i++) Inverse(block, i, 8, 11);
        for (int i = 0; i < 64; i += 8, at += stride)
        {
            Inverse(block, i, 1, 18);
            var row = samples.AsSpan(at, 8);
            for (int x = 0; x < 8; x++) row[x] = Clamp(block[i + x] + 128);
        }
    }

    private static void Inverse(Span<int> b, int start, int step, int shift)
    {
        ref int b0 = ref b[start], b1 = ref b[start + step], b2 = ref b[start + 2 * step], b3 = ref b[start + 3 * step];
        ref int b4 = ref b[start + 4 * step], b5 = ref b[start + 5 * step], b6 = ref b[start + 6 * step], b7 = ref b[start + 7 * step];
        int round = 1 << (shift - 1);
        if ((b1 | b2 | b3 | b4 | b5 | b6 | b7) == 0)
        {
            b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = ((b0 << 13) + round) >> shift;
            return;
        }

        int z = (b2 + b6) * 4433, even2 = z - b6 * 15137, even3 = z + b2 * 6270, even0 = (b0 + b4) << 13, even1 = (b0 - b4) << 13;
        int e0 = even0 + even3 + round, e3 = even0 - even3 + round, e1 = even1 + even2 + round, e2 = even1 - even2 + round;

        int z5 = (b7 + b3 + b5 + b1) * 9633, z1 = (b7 + b1) * -7373, z2 = (b5 + b3) * -20995, z3 = (b7 + b3) * -16069 + z5, z4 = (b5 + b1) * -3196 + z5;
        int o0 = b7 * 2446 + z1 + z3, o1 = b5 * 16819 + z2 + z4, o2 = b3 * 25172 + z2 + z3, o3 = b1 * 12299 + z1 + z4;

        (b0, b7) = ((e0 + o3) >> shift, (e0 - o3) >> shift);
        (b1, b6) = ((e1 + o2) >> shift, (e1 - o2) >> shift);
        (b2, b5) = ((e2 + o1) >> shift, (e2 - o1) >> shift);
        (b3, b4) = ((e3 + o0) >> shift, (e3 - o0) >> shift);
    }

    private byte[] ToRgb()
    {
        if (_progressive)
        {
            Span<int> block = stackalloc int[64];
            foreach (var c in _components)
            {
                for (int i = 0; i < c.BlocksWide * c.BlocksHigh; i++)
                {
                    var coefficients = c.Coefficients.AsSpan(64 * i, 64);
                    for (int k = 0; k < 64; k++) block[ZigZag[k]] = coefficients[ZigZag[k]] * c.Quant![k];
                    Inverse(block, c.Samples, i / c.BlocksWide * 8 * c.Stride + i % c.BlocksWide * 8, c.Stride);
                }
                c.Coefficients = [];
            }
        }

        var rgb = new byte[_width * _height * 3];
        if (_components.Length == 1)
        {
            var grey = _components[0];
            for (int y = 0, to = 0; y < _height; y++)
                foreach (byte value in grey.Samples.AsSpan(y * grey.Stride, _width))
                {
                    rgb[to] = rgb[to + 1] = rgb[to + 2] = value;
                    to += 3;
                }
            return rgb;
        }

        bool isRgb = !_jfif && (_adobeTransform == 0 || (_adobeTransform < 0 && _components[0].Id == 'R' && _components[1].Id == 'G' && _components[2].Id == 'B'));
        var buffers = Array.ConvertAll(_components, c => new byte[c.Width * (_maxH / c.H)]);
        for (int y = 0, to = 0; y < _height; y++)
        {
            ReadOnlySpan<byte> first = Row(_components[0], y, buffers[0]), second = Row(_components[1], y, buffers[1]), third = Row(_components[2], y, buffers[2]);
            for (int x = 0; x < _width; x++, to += 3)
            {
                if (isRgb)
                {
                    (rgb[to], rgb[to + 1], rgb[to + 2]) = (first[x], second[x], third[x]);
                    continue;
                }
                int luma = first[x], cb = second[x] - 128, cr = third[x] - 128;
                rgb[to] = Clamp(luma + ((91881 * cr + 32768) >> 16));
                rgb[to + 1] = Clamp(luma + ((-22554 * cb - 46802 * cr + 32768) >> 16));
                rgb[to + 2] = Clamp(luma + ((116130 * cb + 32768) >> 16));
            }
        }
        return rgb;
    }

    /// <summary>Row <paramref name="y"/> of the picture for one component, at full width: interpolated where there are half as many samples, else repeated.</summary>
    private ReadOnlySpan<byte> Row(Component c, int y, byte[] buffer)
    {
        int across = _maxH / c.H, down = _maxV / c.V, n = c.Width;
        var near = Samples(y / down);
        if (across == 1 && down == 1) return near;
        // The row on the other side of the output row; at the edges, the row itself.
        var far = Samples(Math.Clamp(y / 2 + (y % 2 == 0 ? -1 : 1), 0, c.Height - 1));
        if (across == 1 && down == 2)
        {
            for (int x = 0; x < n; x++) buffer[x] = (byte)((near[x] * 3 + far[x] + 1 + y % 2) >> 2);
        }
        else if (across == 2 && down == 1 && n > 2)
        {
            for (int x = 0; x < n; x++)
            {
                buffer[2 * x] = x == 0 ? near[0] : (byte)((near[x] * 3 + near[x - 1] + 1) >> 2);
                buffer[2 * x + 1] = x == n - 1 ? near[x] : (byte)((near[x] * 3 + near[x + 1] + 2) >> 2);
            }
        }
        else if (across == 2 && down == 2 && n > 2)
        {
            int here = near[0] * 3 + far[0], before = here;
            for (int x = 0; x < n; x++)
            {
                int next = x == n - 1 ? here : near[x + 1] * 3 + far[x + 1];
                buffer[2 * x] = (byte)((here * 3 + before + 8) >> 4);
                buffer[2 * x + 1] = (byte)((here * 3 + next + 7) >> 4);
                (before, here) = (here, next);
            }
        }
        else
        {
            for (int x = 0; x < buffer.Length; x++) buffer[x] = near[x / across];
        }
        return buffer;

        ReadOnlySpan<byte> Samples(int row) => c.Samples.AsSpan(row * c.Stride, c.Stride);
    }

    /// <summary>The picture turned and mirrored as EXIF orientations 2 to 8 ask.</summary>
    private static byte[] Upright(byte[] rgb, int width, int height, int orientation, out int newWidth, out int newHeight)
    {
        bool swapped = orientation >= 5;
        (newWidth, newHeight) = swapped ? (height, width) : (width, height);
        if (orientation == 1) return rgb;
        // Where the first pixel goes, and the step for each pixel to the right and each row down.
        bool fromRight = orientation is 2 or 3 or 7 or 8, fromBottom = orientation is 3 or 4 or 6 or 7;
        var turned = new byte[rgb.Length];
        for (int y = 0, to = 0; y < newHeight; y++)
            for (int x = 0; x < newWidth; x++, to += 3)
            {
                (int column, int row) = swapped ? (y, x) : (x, y);
                if (fromRight) column = width - 1 - column;
                if (fromBottom) row = height - 1 - row;
                rgb.AsSpan((row * width + column) * 3, 3).CopyTo(turned.AsSpan(to));
            }
        return turned;
    }

    private static int DivideUp(int value, int by) => (value + by - 1) / by;

    private static byte Clamp(int value) => (byte)Math.Clamp(value, 0, 255);

    private static InvalidDataException CutShort() => new("The JPEG file is cut short.");

    private static InvalidDataException Corrupt(string what) => new($"The JPEG file is damaged: {what}.");
}
