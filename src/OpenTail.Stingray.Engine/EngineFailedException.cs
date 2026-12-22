namespace OpenTail.Stingray.Engine;

/// <summary>
/// Thrown for every request that reaches an engine whose batching loop has stopped on an unhandled error. The engine does
/// not recover by itself: the model has to be loaded again. The original error is the inner exception.
/// </summary>
public sealed class EngineFailedException(string modelId, Exception cause)
    : InvalidOperationException($"The engine for model '{modelId}' stopped after an error and cannot take requests. Load the model again.", cause)
{
    /// <summary>Model whose engine stopped.</summary>
    public string ModelId { get; } = modelId;
}
