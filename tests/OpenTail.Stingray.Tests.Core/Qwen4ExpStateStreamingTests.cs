using System.Buffers.Binary;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The streamed save and load of a qwen4exp sequence state (features plan 2.5). These use synthetic state with the real
/// layout (GDN arrays, PLE history, four QSA lists per layer), so they run without a checkpoint.
/// </summary>
public sealed class Qwen4ExpStateStreamingTests
{
    private const int Layers = 4;
    private const int GdnConv = 8;
    private const int GdnState = 16;
    private const int PleHistory = 6;

    [Fact]
    public void ExportTo_WritesTheSameBytesAsExport()
    {
        using var s = Filled(seed: 1, tokens: 5, rows: 6, rowLength: 32);
        byte[] bytes = s.Export();

        using var ms = new MemoryStream();
        s.ExportTo(ms);

        Assert.Equal(bytes.Length, s.ExportedLength);
        Assert.True(bytes.AsSpan().SequenceEqual(ms.ToArray()), "the streamed export differs from the byte export");
    }

    [Fact]
    public void ImportFrom_RestoresTheStateBitIdentically()
    {
        using var s = Filled(seed: 2, tokens: 9, rows: 4, rowLength: 24);
        byte[] bytes = s.Export();

        using var target = Empty();
        using var ms = new MemoryStream(bytes, writable: false);
        target.ImportFrom(ms, bytes.Length);

        Assert.Equal(9, target.TokensProcessed);
        Assert.Equal(3, target.PleTokensSeen);
        Assert.True(bytes.AsSpan().SequenceEqual(target.Export()), "the restored state does not re-export to the same bytes");
    }

    [Fact]
    public void ImportFrom_ReadsOnlyTheDeclaredLength()
    {
        using var s = Filled(seed: 3, tokens: 4, rows: 3, rowLength: 16);
        byte[] bytes = s.Export();
        byte[] withTrailer = [.. bytes, 0xAA, 0xAA, 0xAA, 0xAA];

        using var target = Empty();
        using var ms = new MemoryStream(withTrailer, writable: false);
        target.ImportFrom(ms, bytes.Length);

        Assert.Equal(bytes.Length, ms.Position); // the four trailing bytes were left in the stream, not consumed
        Assert.True(bytes.AsSpan().SequenceEqual(target.Export()));
    }

    [Fact]
    public void ImportFrom_LengthShorterThanTheLayout_IsRefusedAndResetsTheState()
    {
        using var s = Filled(seed: 4, tokens: 7, rows: 3, rowLength: 16);
        byte[] bytes = s.Export();

        using var target = Empty();
        using var ms = new MemoryStream(bytes, writable: false);
        Assert.Throws<InvalidDataException>(() => target.ImportFrom(ms, bytes.Length - 8));

        Assert.Equal(0, target.TokensProcessed);
        Assert.All(target.QsaKeyCache, list => Assert.Empty(list));
    }

    [Fact]
    public void ImportFrom_TruncatedStream_IsRefusedAndResetsTheState()
    {
        using var s = Filled(seed: 5, tokens: 7, rows: 3, rowLength: 16);
        byte[] bytes = s.Export();

        using var target = Empty();
        using var ms = new MemoryStream(bytes, 0, bytes.Length - 20, writable: false);
        Assert.Throws<InvalidDataException>(() => target.ImportFrom(ms, bytes.Length));

        Assert.Equal(0, target.TokensProcessed);
        Assert.All(target.QsaValCache, list => Assert.Empty(list));
    }

    [Fact]
    public void ImportFrom_WrongLayerCount_IsRefused()
    {
        using var s = Filled(seed: 6, tokens: 3, rows: 2, rowLength: 16);
        byte[] bytes = s.Export();

        using var other = new Qwen4ExpSequenceState(Layers + 2, l => l % 2 == 0, GdnConv, GdnState, PleHistory, null);
        using var ms = new MemoryStream(bytes, writable: false);
        Assert.Throws<InvalidDataException>(() => other.ImportFrom(ms, bytes.Length));
    }

    [Theory]
    [InlineData(int.MaxValue, 0)]
    [InlineData(int.MaxValue, int.MaxValue)]
    [InlineData(0, 1)]
    public void ImportFrom_InvalidRowDimensions_AreRefusedAndReset(int count, int length)
    {
        using var source = Empty();
        byte[] bytes = source.Export();
        // The last list is empty and consists of its count and row length.
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(bytes.Length - 8), count);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(bytes.Length - 4), length);
        using var target = Filled(seed: 8, tokens: 9, rows: 2, rowLength: 4);
        using var stream = new MemoryStream(bytes, writable: false);
        Assert.Throws<InvalidDataException>(() => target.ImportFrom(stream, bytes.Length));
        Assert.Equal(0, target.TokensProcessed);
        Assert.All(target.QsaKeyCache, rows => Assert.Empty(rows));
    }

    [Theory]
    [InlineData(12)] // token count
    [InlineData(16)] // PLE token count
    public void ImportFrom_NegativeTokenCount_IsRefused(int offset)
    {
        using var source = Empty();
        byte[] bytes = source.Export();
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(offset), -1);
        using var target = Empty();
        Assert.Throws<InvalidDataException>(() => target.Import(bytes));
        Assert.Equal(0, target.TokensProcessed);
    }

    [Fact]
    public void ImportFrom_InvalidMissingHasherMarker_IsRefused()
    {
        using var source = Empty();
        byte[] bytes = source.Export();
        int historyOffset = bytes.Length - Layers * 4 * 8 - 4;
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(historyOffset), -2);
        using var target = Empty();
        Assert.Throws<InvalidDataException>(() => target.Import(bytes));
    }

    [Fact]
    public void ExportTo_DoesNotBuildAStateSizedBuffer()
    {
        // About 16 MB of rows: a whole-state buffer would allocate at least that much; streaming allocates kilobytes.
        using var s = Filled(seed: 7, tokens: 1000, rows: 1000, rowLength: 256);
        long size = s.ExportedLength;

        long before = GC.GetAllocatedBytesForCurrentThread();
        s.ExportTo(Stream.Null);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.True(size > 15_000_000, $"test state is only {size} bytes; it must be large enough to prove the point.");
        Assert.True(allocated < size / 100, $"export allocated {allocated} bytes for a {size}-byte state.");
    }

    private static Qwen4ExpSequenceState Empty() =>
        new(Layers, l => l % 2 == 0, GdnConv, GdnState, PleHistory, null);

    /// <summary>A state with deterministic contents in every array and list, at the given token count and row shape.</summary>
    private static Qwen4ExpSequenceState Filled(int seed, int tokens, int rows, int rowLength)
    {
        var rnd = new Random(seed);
        var s = Empty();
        for (int l = 0; l < Layers; l++)
        {
            Fill(rnd, s.GdnConvState[l]);
            Fill(rnd, s.GdnState[l]);
            foreach (var list in new[] { s.QsaKeyCache[l], s.QsaValCache[l], s.QsaRawIndexKCache[l], s.QsaPooledKeys[l] })
                for (int r = 0; r < rows; r++)
                {
                    var row = new float[rowLength];
                    Fill(rnd, row);
                    list.Add(row);
                }
        }
        Fill(rnd, s.PleConvHistory);
        s.TokensProcessed = tokens;
        s.PleTokensSeen = 3;
        return s;
    }

    private static void Fill(Random rnd, float[] values)
    {
        for (int i = 0; i < values.Length; i++) values[i] = rnd.NextSingle() * 2f - 1f;
    }
}
