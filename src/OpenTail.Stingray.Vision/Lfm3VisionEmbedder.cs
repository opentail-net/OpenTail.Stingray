namespace OpenTail.Stingray.Vision;

/// <summary>LFM3 image-to-soft-token adapter for the verified CPU image input path.</summary>
internal sealed class Lfm3VisionEmbedder : IVisionEmbedder
{
    private const int ProjectionLength = 2048;
    private readonly Lfm3VisionEncoder _encoder;
    private bool _disposed;

    public Lfm3VisionEmbedder(string mmprojPath) => _encoder = Lfm3VisionEncoder.Open(mmprojPath);

    public string ProjectorType => "lfm3vl";
    public int EmbeddingDim => ProjectionLength;
    public int ImageWidth => 288;
    public int ImageHeight => 256;
    public string ImageOpenMarker => "<|vision_start|>";
    public string ImageCloseMarker => "<|vision_end|>";
    public string PlaceholderMarker => "<|image|>";

    public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var image = new Lfm3RgbImage(width, height, rgb.ToArray());
        (int resizedWidth, int resizedHeight) = Lfm3ImageProcessor.SmartResize(width, height);
        Lfm3RgbImage resized = Lfm3ImageProcessor.Resize(image, resizedWidth, resizedHeight);
        float[] chw = Lfm3ImageProcessor.Normalize(resized);
        tokenCount = Lfm3ImageProcessor.TokenCount(resizedWidth, resizedHeight);
        return _encoder.Forward(chw, resizedWidth, resizedHeight);
    }

    internal float[] EmbedVideoPair(byte[] first, byte[] second, int width, int height, out int tokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float[] a = Lfm3ImageProcessor.Normalize(new Lfm3RgbImage(width, height, first));
        float[] b = Lfm3ImageProcessor.Normalize(new Lfm3RgbImage(width, height, second));
        tokenCount = Lfm3ImageProcessor.TokenCount(width, height);
        return _encoder.ForwardPair(a, b, width, height);
    }

    public float[] EmbedImageFile(string filePath, out int tokenCount)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        Lfm3RgbImage image = Lfm3ImageProcessor.LoadImage(filePath);
        return EmbedImage(image.Rgb, image.Width, image.Height, out tokenCount);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _encoder.Dispose();
        _disposed = true;
    }
}
