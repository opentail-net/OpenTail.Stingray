using System.Collections.Concurrent;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.CohereTranscribe;
using OpenTail.Stingray.Audio.Parakeet;
using OpenTail.Stingray.Audio.Whisper;
using OpenTail.Stingray.Core.Catalog;

namespace OpenTail.Stingray.Server;

/// <summary>Supplies the pipeline for one speech-to-text request: Whisper, or Parakeet or Cohere Transcribe when the request names it.</summary>
internal interface IWhisperPipelineProvider
{
    /// <summary>
    /// A pipeline over real weights for <paramref name="model"/>: null or empty, <c>whisper-1</c> or <c>transcribe</c> mean the catalog's default
    /// transcribe model, anything else is a transcribe entry's id. The caller owns the pipeline and disposes it.
    /// </summary>
    /// <exception cref="TranscriptionModelUnavailableException">The model is known but its files are not installed (or are damaged).</exception>
    ISpeechToTextPipeline Create(string? model);

    /// <summary>What the voice route listens with: Parakeet v3 when it is installed (quicker on a short question), else null, the default model.</summary>
    string? VoiceModel => null;
}

/// <summary>A valid transcription model whose weights are not available on this machine. The route answers 503, not a made-up transcript.</summary>
internal sealed class TranscriptionModelUnavailableException(string modelId, string message) : Exception(message)
{
    public string ModelId { get; } = modelId;
}

/// <summary>
/// Loads the installed catalog model (the same files <c>stingray setup transcribe</c> installs and <c>stingray transcribe</c> runs). The parsed weights are
/// cached per file because they are immutable and large; each request gets its own pipeline over them, since the encoder keeps per-instance work buffers
/// and is not safe to share between concurrent requests.
/// </summary>
internal sealed class InstalledWhisperPipelineProvider : IWhisperPipelineProvider
{
    private readonly Func<ModelHome> _home;
    private readonly ConcurrentDictionary<string, Lazy<WhisperGgmlModel>> _weights = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, Lazy<ParakeetWeights>> _parakeet = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, Lazy<CohereTranscribePipeline>> _cohere = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The catalog id of the voice route's preferred model.</summary>
    internal const string PreferredVoiceModel = "parakeet-v3";

    public string? VoiceModel =>
        ModelCatalog.Find(PreferredVoiceModel) is { } entry && _home().StateOf(entry) == InstallState.Installed ? entry.Id : null;

    public InstalledWhisperPipelineProvider(Func<ModelHome>? home = null) => _home = home ?? ModelHome.Default;

    /// <summary>
    /// The bytes the default transcription model and the voice route's preferred one keep resident once in use (plan 7.5): the catalog
    /// size of each that is installed. Their weights stay cached for the server's life, so the chat engine's automatic budgets reserve them. The figure comes from the install, not from a load, so the budget
    /// does not depend on which request came first. Kokoro is not counted: it loads per call and is freed after it.
    /// </summary>
    internal static long ResidentBytes(ModelHome? home = null)
    {
        var installed = home ?? ModelHome.Default();
        long bytes = 0;
        foreach (var entry in new[] { ModelCatalog.DefaultFor("transcribe"), ModelCatalog.Find(PreferredVoiceModel) })
            if (entry is not null && installed.StateOf(entry) == InstallState.Installed) bytes += entry.MainFile.Size;
        return bytes;
    }

    public ISpeechToTextPipeline Create(string? model)
    {
        var entry = Resolve(model);
        var home = _home();
        var state = home.StateOf(entry);
        if (state != InstallState.Installed)
            throw new TranscriptionModelUnavailableException(entry.Id,
                $"The transcription model '{entry.Id}' is {(state == InstallState.Partial ? "incomplete or damaged" : "not installed")} on this machine. " +
                $"Run: stingray setup {(entry == ModelCatalog.DefaultFor("transcribe") ? "transcribe" : entry.Id)}");

        string path = home.PathOf(entry.MainFile);
        if (entry.Engine == "parakeet")
            return ParakeetPipeline.FromSharedWeights(_parakeet.GetOrAdd(path,
                p => new Lazy<ParakeetWeights>(() => new ParakeetWeights(p), LazyThreadSafetyMode.ExecutionAndPublication)).Value);
        if (entry.Engine == "cohere") // it keeps nothing between recordings and has nothing to dispose, so all requests share one
            return _cohere.GetOrAdd(path, p => new Lazy<CohereTranscribePipeline>(() => CohereTranscribePipeline.Load(p), LazyThreadSafetyMode.ExecutionAndPublication)).Value;
        var weights = _weights.GetOrAdd(path, p => new Lazy<WhisperGgmlModel>(
            () => p.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? WhisperGgmlModel.LoadFromGguf(p) : WhisperGgmlModel.Load(p),
            LazyThreadSafetyMode.ExecutionAndPublication));
        return WhisperPipeline.FromGgmlModel(weights.Value);
    }

    private static CatalogEntry Resolve(string? model)
    {
        if (string.IsNullOrWhiteSpace(model) || model.Equals("whisper-1", StringComparison.OrdinalIgnoreCase)
            || model.Equals("transcribe", StringComparison.OrdinalIgnoreCase))
            return ModelCatalog.DefaultFor("transcribe")
                ?? throw new InvalidOperationException("The model catalog has no transcribe entry.");
        return ModelCatalog.Entries.FirstOrDefault(e => e.Task.Equals("transcribe", StringComparison.OrdinalIgnoreCase)
                   && e.Id.Equals(model, StringComparison.OrdinalIgnoreCase))
               ?? throw new ArgumentException($"'{model}' is not a transcribe model.", nameof(model));
    }
}
