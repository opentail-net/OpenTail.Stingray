using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Nemotron3Diar;

namespace OpenTail.Stingray.Server;

/// <summary>The model that says who speaks, for <c>speakers=true</c> on the transcription route. It is loaded on first use and stays; its weights are read only, so requests share it.</summary>
internal sealed class SpeakerDiarizers(IOptions<OpenTailStingrayServerOptions> options, Func<string, ISpeakerDiarizer>? load = null) : IDisposable
{
    private readonly Lock _loading = new();
    private ISpeakerDiarizer? _loaded;

    /// <exception cref="TranscriptionModelUnavailableException">No model is set, or its file is not there.</exception>
    public ISpeakerDiarizer Get()
    {
        string? path = options.Value.SpeakerModelPath;
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            throw new TranscriptionModelUnavailableException("nemotron-3-diarization", string.IsNullOrWhiteSpace(path)
                ? "speakers=true needs the Nemotron 3 Diarization model: set STINGRAY_STT_SPEAKERS to its .gguf file."
                : $"The speaker model that STINGRAY_STT_SPEAKERS names does not exist: {path}");
        lock (_loading) return _loaded ??= (load ?? Nemotron3DiarPipeline.Load)(path);
    }

    public void Dispose() => _loaded?.Dispose();
}
