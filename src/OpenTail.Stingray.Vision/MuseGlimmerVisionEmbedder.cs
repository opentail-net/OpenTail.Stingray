namespace OpenTail.Stingray.Vision;

/// <summary>Preprocess Muse-Glimmer still images and project them into language-model rows.</summary>
internal sealed class MuseGlimmerVisionEmbedder : IVisionEmbedder
{
    private readonly MuseGlimmerVisionEncoder _encoder;
    private readonly MuseGlimmerImageProcessor _processor = new();
    private readonly MuseGlimmerImageProcessor _videoProcessor = MuseGlimmerImageProcessor.ForVideo();
    private bool _disposed;

    internal MuseGlimmerVisionEmbedder(string path) => _encoder = MuseGlimmerVisionEncoder.Open(path);

    public string ProjectorType => _encoder.SupportsVideo ? "muse-glimmer-1.5" : "muse-glimmer";
    public int EmbeddingDim => _encoder.ProjectionDimension;
    public int ImageWidth => 448;
    public int ImageHeight => 448;
    public string ImageOpenMarker => "<|image_start|>";
    public string ImageCloseMarker => "<|image_end|>";
    public string PlaceholderMarker => "<|patch|>";
    internal bool SupportsVideo => _encoder.SupportsVideo;

    public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var image = _processor.Preprocess(rgb.ToArray(), width, height);
        tokenCount = _processor.TokenCount(image.Width, image.Height);
        return _encoder.Forward(image.Pixels, image.Width, image.Height);
    }

    public float[] EmbedImageFile(string filePath, out int tokenCount)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        byte[] rgb = ImageIO.LoadRgb(filePath, out int width, out int height);
        return EmbedImage(rgb, width, height, out tokenCount);
    }

    internal float[] EmbedVideoPair(byte[] first, byte[] second, int width, int height, out int tokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsVideo) throw new NotSupportedException("Muse-Glimmer 1.0 video input is unavailable.");
        var a = _videoProcessor.Preprocess(first, width, height);
        var b = _videoProcessor.Preprocess(second, width, height);
        tokenCount = _videoProcessor.TokenCount(a.Width, a.Height);
        return _encoder.ForwardVideoPair(a.Pixels, b.Pixels, a.Width, a.Height);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _encoder.Dispose();
        _disposed = true;
    }
}
