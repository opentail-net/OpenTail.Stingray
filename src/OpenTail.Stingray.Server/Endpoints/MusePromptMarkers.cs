namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Per-request placeholders that survive Muse's escaping of text content. Only actual
/// media parts receive these values. Restore them after the chat template has rendered.
/// </summary>
internal sealed class MusePromptMarkers
{
    private readonly string _nonce = Guid.NewGuid().ToString("N");
    internal string Image => "STINGRAY_MUSE_IMAGE_" + _nonce;
    internal string Video => "STINGRAY_MUSE_VIDEO_" + _nonce;

    internal string Restore(string rendered) => rendered
        .Replace(Image, ImageContent.Placeholder, StringComparison.Ordinal)
        .Replace(Video, VideoContent.Placeholder, StringComparison.Ordinal);
}
