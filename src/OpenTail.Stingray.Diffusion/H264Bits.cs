namespace OpenTail.Stingray.Diffusion;

/// <summary>The bits of an H.264 stream, with the standard's codes of varying length (ITU-T H.264, 9.1 and 9.2).</summary>
internal sealed class H264Bits
{
    /// <summary>In place of an expected count: the four means of a colour, which have their own table.</summary>
    public const int ColourMean = -1;

    // For each table and count of numbers four entries: with none, one, two and three ones at the end.
    internal static ReadOnlySpan<byte> CountLengths =>
    [
        1, 0, 0, 0, 6, 2, 0, 0, 8, 6, 3, 0, 9, 8, 7, 5, 10, 9, 8, 6, 11, 10, 9, 7, 13, 11, 10, 8, 13, 13, 11, 9, 13, 13, 13, 10,
        14, 14, 13, 11, 14, 14, 14, 13, 15, 15, 14, 14, 15, 15, 15, 14, 16, 15, 15, 15, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 16,
        2, 0, 0, 0, 6, 2, 0, 0, 6, 5, 3, 0, 7, 6, 6, 4, 8, 6, 6, 4, 8, 7, 7, 5, 9, 8, 8, 6, 11, 9, 9, 6, 11, 11, 11, 7,
        12, 11, 11, 9, 12, 12, 12, 11, 12, 12, 12, 11, 13, 13, 13, 12, 13, 13, 13, 13, 13, 14, 13, 13, 14, 14, 14, 13, 14, 14, 14, 14,
        4, 0, 0, 0, 6, 4, 0, 0, 6, 5, 4, 0, 6, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 6, 6, 4, 7, 6, 6, 4, 8, 7, 7, 5,
        8, 8, 7, 6, 9, 8, 8, 7, 9, 9, 8, 8, 9, 9, 9, 8, 10, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    ];
    internal static ReadOnlySpan<byte> CountCodes =>
    [
        1, 0, 0, 0, 5, 1, 0, 0, 7, 4, 1, 0, 7, 6, 5, 3, 7, 6, 5, 3, 7, 6, 5, 4, 15, 6, 5, 4, 11, 14, 5, 4, 8, 10, 13, 4,
        15, 14, 9, 4, 11, 10, 13, 12, 15, 14, 9, 12, 11, 10, 13, 8, 15, 1, 9, 12, 11, 14, 13, 8, 7, 10, 9, 12, 4, 6, 5, 8,
        3, 0, 0, 0, 11, 2, 0, 0, 7, 7, 3, 0, 7, 10, 9, 5, 7, 6, 5, 4, 4, 6, 5, 6, 7, 6, 5, 8, 15, 6, 5, 4, 11, 14, 13, 4,
        15, 10, 9, 4, 11, 14, 13, 12, 8, 10, 9, 8, 15, 14, 13, 12, 11, 10, 9, 12, 7, 11, 6, 8, 9, 8, 10, 1, 7, 6, 5, 4,
        15, 0, 0, 0, 15, 14, 0, 0, 11, 15, 13, 0, 8, 12, 14, 12, 15, 10, 11, 11, 11, 8, 9, 10, 9, 14, 13, 9, 8, 10, 9, 8, 15, 14, 13, 13,
        11, 14, 10, 12, 15, 10, 13, 12, 11, 14, 9, 12, 8, 10, 13, 8, 13, 7, 9, 12, 9, 12, 11, 10, 5, 8, 7, 6, 1, 4, 3, 2,
    ];
    internal static ReadOnlySpan<byte> ColourCountLengths => [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7];
    internal static ReadOnlySpan<byte> ColourCountCodes => [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0];

    // By count of numbers from one: how many zeros lie between and before them.
    internal static readonly byte[][] ZerosLengths =
    [
        [1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9], [3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6], [4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6], [5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5],
        [4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5], [6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6], [6, 5, 3, 3, 3, 2, 3, 4, 3, 6], [6, 4, 5, 3, 2, 2, 3, 3, 6], [6, 6, 4, 2, 2, 3, 2, 5], [5, 5, 3, 2, 2, 2, 4],
        [4, 4, 3, 3, 1, 3], [4, 4, 2, 1, 3], [3, 3, 1, 2], [2, 2, 1], [1, 1],
    ];
    internal static readonly byte[][] ZerosCodes =
    [
        [1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1], [7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0], [5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0], [3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0],
        [5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0], [1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0], [1, 1, 5, 4, 3, 3, 2, 1, 1, 0], [1, 1, 1, 3, 3, 2, 2, 1, 0], [1, 0, 1, 3, 2, 1, 1, 1], [1, 0, 1, 3, 2, 1, 1],
        [0, 1, 1, 2, 1, 3], [0, 1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1], [0, 1],
    ];
    internal static readonly byte[][] ColourZerosLengths = [[1, 2, 3, 3], [1, 2, 2], [1, 1]];
    internal static readonly byte[][] ColourZerosCodes = [[1, 1, 1, 0], [1, 1, 0], [1, 0]];

    // By the zeros still to place, from one to seven and more: how many of them lie before a number.
    internal static readonly byte[][] RunLengths = [[1, 1], [1, 2, 2], [2, 2, 2, 2], [2, 2, 2, 3, 3], [2, 2, 3, 3, 3, 3], [2, 3, 3, 3, 3, 3, 3], [3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11]];
    internal static readonly byte[][] RunCodes = [[1, 0], [1, 1, 0], [3, 2, 1, 0], [3, 2, 1, 1, 0], [3, 2, 3, 2, 1, 0], [3, 0, 1, 3, 2, 5, 4], [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]];

    private byte[] _bytes = new byte[1 << 16];
    private int _count, _waiting;
    private ulong _hold;

    public void Clear() => (_count, _waiting, _hold) = (0, 0, 0);

    public void Write(int value, int bits)
    {
        _hold = _hold << bits | (uint)value;
        _waiting += bits;
        while (_waiting >= 8)
        {
            _waiting -= 8;
            if (_count == _bytes.Length) Array.Resize(ref _bytes, 2 * _count);
            _bytes[_count++] = (byte)(_hold >> _waiting);
        }
    }

    /// <summary>A number from 0, the smaller the shorter.</summary>
    public void Unsigned(int value)
    {
        int length = 32 - int.LeadingZeroCount(value + 1);
        Write(0, length - 1);
        Write(value + 1, length);
    }

    public void Signed(int value) => Unsigned(value > 0 ? 2 * value - 1 : -2 * value);

    /// <summary>Closes the stream's unit and returns it with its first byte. A 3 goes between two zeros and a small byte, so that no unit holds what marks the start of one.</summary>
    public byte[] ToUnit(byte first)
    {
        Write(1, 1);
        if (_waiting > 0) Write(0, 8 - _waiting);
        var unit = new List<byte>(_count + _count / 64 + 1) { first };
        int zeros = 0;
        foreach (byte value in _bytes.AsSpan(0, _count))
        {
            if (zeros == 2 && value <= 3)
            {
                unit.Add(3);
                zeros = 0;
            }
            unit.Add(value);
            zeros = value == 0 ? zeros + 1 : 0;
        }
        return [.. unit];
    }

    /// <summary>A block's numbers from the lowest to the highest frequency.</summary>
    /// <param name="expected">How many the blocks beside it had, or <see cref="ColourMean"/>.</param>
    /// <returns>How many are not zero.</returns>
    public int Numbers(ReadOnlySpan<int> levels, int expected)
    {
        Span<int> found = stackalloc int[16], runs = stackalloc int[16]; // from the highest frequency down
        int count = 0, zeros = 0;
        for (int i = levels.Length - 1; i >= 0; i--)
        {
            if (levels[i] != 0) found[count++] = levels[i];
            else if (count > 0)
            {
                runs[count - 1]++;
                zeros++;
            }
        }
        int ones = 0;
        while (ones < Math.Min(count, 3) && Math.Abs(found[ones]) == 1) ones++;

        int entry = 4 * count + ones;
        if (expected == ColourMean) Write(ColourCountCodes[entry], ColourCountLengths[entry]);
        else if (expected >= 8) Write(count == 0 ? 3 : (count - 1) << 2 | ones, 6);
        else
        {
            entry += expected < 2 ? 0 : expected < 4 ? 68 : 136;
            Write(CountCodes[entry], CountLengths[entry]);
        }
        if (count == 0) return 0;

        for (int i = 0; i < ones; i++) Write(found[i] < 0 ? 1 : 0, 1);
        int tail = count > 10 && ones < 3 ? 1 : 0;
        for (int i = ones; i < count; i++)
        {
            int size = Math.Abs(found[i]), code = 2 * size - (found[i] > 0 ? 2 : 1);
            if (i == ones && ones < 3) code -= 2; // it cannot be a one, or it would have been counted there
            WriteLevel(code, tail);
            if (tail == 0) tail = 1;
            if (size > 3 << (tail - 1) && tail < 6) tail++;
        }

        if (count < levels.Length)
        {
            bool colour = levels.Length == 4;
            Write((colour ? ColourZerosCodes : ZerosCodes)[count - 1][zeros], (colour ? ColourZerosLengths : ZerosLengths)[count - 1][zeros]);
        }
        for (int i = 0; i < count - 1 && zeros > 0; i++)
        {
            int table = Math.Min(zeros, 7) - 1;
            Write(RunCodes[table][runs[i]], RunLengths[table][runs[i]]);
            zeros -= runs[i];
        }
        return count;
    }

    private void WriteLevel(int code, int tail)
    {
        if (tail == 0 && code is >= 14 and < 30)
        {
            Write(1, 15);
            Write(code - 14, 4);
            return;
        }
        int limit = tail == 0 ? 14 : 15 << tail;
        if (code < limit)
        {
            Write(1, (code >> tail) + 1);
            Write(code & ((1 << tail) - 1), tail);
            return;
        }
        int rest = code - (tail == 0 ? 30 : 15 << tail);
        if (rest >= 4096) throw new InvalidOperationException("A number is too large for H.264's baseline profile; use a larger quantizer.");
        Write(1, 16);
        Write(rest, 12);
    }
}
