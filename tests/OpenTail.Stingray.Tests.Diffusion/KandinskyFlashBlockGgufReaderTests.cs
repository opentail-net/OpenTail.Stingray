using System.Buffers.Binary;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashBlockGgufReaderTests
{
    [Fact]
    public void Decoder_ExpandsQ8_0BlockToF32()
    {
        byte[] bytes = new byte[34];
        BinaryPrimitives.WriteUInt16LittleEndian(bytes, BitConverter.HalfToUInt16Bits((Half)0.5f));
        bytes[2] = 2;
        bytes[3] = 0xFE;

        float[] actual = KandinskyFlashTensorDecoder.DecodeToF32(Tensor("q8", DType.Q8_0, 32), bytes);

        Assert.Equal(1f, actual[0]);
        Assert.Equal(-1f, actual[1]);
        Assert.All(actual.Skip(2), value => Assert.Equal(0f, value));
    }

    [Fact]
    public void Decoder_ExpandsF16AndCopiesF32Vectors()
    {
        byte[] halves = new byte[6];
        BinaryPrimitives.WriteUInt16LittleEndian(halves.AsSpan(0, 2), BitConverter.HalfToUInt16Bits((Half)1.5f));
        BinaryPrimitives.WriteUInt16LittleEndian(halves.AsSpan(2, 2), BitConverter.HalfToUInt16Bits((Half)(-2f)));
        BinaryPrimitives.WriteUInt16LittleEndian(halves.AsSpan(4, 2), BitConverter.HalfToUInt16Bits((Half)0.25f));
        float[] halfActual = KandinskyFlashTensorDecoder.DecodeToF32(Tensor("f16", DType.Float16, 3), halves);

        byte[] singles = new byte[8];
        BinaryPrimitives.WriteInt32LittleEndian(singles.AsSpan(0, 4), BitConverter.SingleToInt32Bits(3.25f));
        BinaryPrimitives.WriteInt32LittleEndian(singles.AsSpan(4, 4), BitConverter.SingleToInt32Bits(-8f));
        float[] singleActual = KandinskyFlashTensorDecoder.DecodeToF32(Tensor("f32", DType.Float32, 2), singles);

        Assert.Equal([1.5f, -2f, 0.25f], halfActual);
        Assert.Equal([3.25f, -8f], singleActual);
    }

    [Fact]
    public void Decoder_RejectsBadShapesByteLengthsAndUnsupportedDtypes()
    {
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTensorDecoder.DecodeToF32(
            Tensor("bad-shape", DType.Float32, 0), []));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTensorDecoder.DecodeToF32(
            Tensor("rank-mismatch", DType.Float32, 1) with { NDimensions = 2 }, new byte[4]));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTensorDecoder.DecodeToF32(
            Tensor("short-q8", DType.Q8_0, 32), new byte[33]));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTensorDecoder.DecodeToF32(
            Tensor("partial-q8", DType.Q8_0, 31), new byte[34]));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTensorDecoder.DecodeToF32(
            Tensor("short-f16", DType.Float16, 3), new byte[5]));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTensorDecoder.DecodeToF32(
            Tensor("wrong-dtype", DType.Int8, 1), new byte[1]));
    }

    [Fact]
    public void RealGguf_OptInLoadsOneSelectedBlockOnly()
    {
        string? path = Environment.GetEnvironmentVariable("OPENTAIL_KANDINSKY_IMAGESR_GGUF");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(path) && File.Exists(path),
            "Set OPENTAIL_KANDINSKY_IMAGESR_GGUF to the official Flash GGUF path to load a single block.");

        using var reader = new KandinskyFlashBlockGgufReader(path!);
        Assert.Equal(47, reader.BlockCount);
        KandinskyFlashBlockWeights block = reader.LoadBlock(0);
        block.Validate();
        Assert.Equal(3 * block.AttentionDim * block.HiddenDim, block.QkvWeight.Length);
        Assert.Equal(block.FeedForwardDim * block.HiddenDim, block.FeedForwardInWeight.Length);
        Assert.All(block.QkvWeight, value => Assert.True(float.IsFinite(value)));
    }

    [Fact]
    public void RealGguf_OptInLoadsSharedTransformerWeightsWithoutLoadingBlocks()
    {
        string? path = Environment.GetEnvironmentVariable("OPENTAIL_KANDINSKY_IMAGESR_GGUF");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(path) && File.Exists(path),
            "Set OPENTAIL_KANDINSKY_IMAGESR_GGUF to load the shared transformer weights.");
        var reader = new KandinskyFlashBlockGgufReader(path!);
        KandinskyFlashTransformer transformer;
        try { transformer = reader.LoadStreamingTransformer(); }
        finally { reader.Dispose(); }
        Assert.Throws<ObjectDisposedException>(() => transformer.Forward(new float[2560], 1, 1, 5f));
    }

    private static GgufTensorInfo Tensor(string name, DType dtype, long elementCount)
        => new(name, 1, [elementCount], dtype, 0);
}
