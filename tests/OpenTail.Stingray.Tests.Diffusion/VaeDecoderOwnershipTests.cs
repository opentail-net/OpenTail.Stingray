using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>A pipeline that keeps its weights for the next picture must find them open after the decoder is disposed.</summary>
public sealed class VaeDecoderOwnershipTests
{
    private sealed class Loader : IWeightLoader
    {
        public bool Disposed { get; private set; }
        public bool Contains(string name) => false;
        public float[] ReadF32(string name) => throw new NotSupportedException();
        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }
        public void Dispose() => Disposed = true;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Disposing_the_decoder_closes_only_weights_it_owns(bool owns)
    {
        using var loader = new Loader();
        new VaeDecoder(loader, backend: null, ownsLoader: owns).Dispose();
        Assert.Equal(owns, loader.Disposed);
    }
}
