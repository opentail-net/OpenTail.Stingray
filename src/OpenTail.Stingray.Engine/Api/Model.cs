#nullable enable

using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray;

/// <summary>
/// Concrete loaded model representation holding weights and metadata.
/// Implements <see cref="IModel"/> for lifecycle and context creation.
/// Reusable across multiple execution contexts.
/// </summary>
public sealed class Model : IModel
{
    private readonly IModelTensorSource _tensorSource;
    private readonly GgufModel? _ggufModel;
    private readonly ModelHyperparams _hp;
    private readonly string _arch;
    private readonly HashSet<ModelContext> _activeContexts = [];
    private readonly object _lock = new();
    private bool _disposed;

    /// <inheritdoc/>
    public string ModelPath { get; }

    /// <inheritdoc/>
    public string Architecture => _arch;

    /// <inheritdoc/>
    public int ContextLength => _hp.ContextLength;

    /// <inheritdoc/>
    public int EmbeddingLength => _hp.EmbeddingDim;

    /// <summary>Hyperparameters derived from model metadata.</summary>
    public ModelHyperparams Hyperparams => _hp;

    /// <summary>Model load configuration parameters.</summary>
    public ModelParams Parameters { get; }

    /// <summary>Underlying model tensor source (GGUF or SafeTensors).</summary>
    public IModelTensorSource TensorSource => _tensorSource;

    /// <summary>Underlying memory-mapped GGUF model handle, or throws if loaded from non-GGUF format.</summary>
    public GgufModel Gguf => _ggufModel ?? throw new InvalidOperationException("Model was not loaded from a GGUF file.");

    /// <summary>Whether this model was loaded from a GGUF file.</summary>
    public bool IsGguf => _ggufModel is not null;

    /// <summary>Number of currently active child contexts created from this model.</summary>
    public int ActiveContextCount
    {
        get
        {
            lock (_lock)
            {
                return _activeContexts.Count;
            }
        }
    }

    private Model(string modelPath, IModelTensorSource tensorSource, GgufModel? ggufModel, ModelHyperparams hp, string arch, ModelParams parameters)
    {
        ModelPath = modelPath;
        _tensorSource = tensorSource;
        _ggufModel = ggufModel;
        _hp = hp;
        _arch = arch;
        Parameters = parameters;
    }

    /// <summary>
    /// Loads model weights from the specified file path using default model parameters.
    /// </summary>
    public static Model Load(string modelPath) => Load(new ModelParams(modelPath));

    /// <summary>
    /// Loads model weights according to the specified model parameters.
    /// Supports GGUF files and SafeTensors packages.
    /// </summary>
    public static Model Load(ModelParams parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);

        if (parameters.UseMemoryLock)
            throw new NotSupportedException("Memory locking (mlock) is not supported in OpenTail.Stingray.");
        if (!parameters.UseMemoryMap)
            throw new NotSupportedException("Disabling memory mapping (no-mmap) is not supported in OpenTail.Stingray.");
        if (parameters.MainGpu != 0)
            throw new NotSupportedException("Multi-GPU device index selection is not supported in OpenTail.Stingray (expected MainGpu = 0).");
        if (parameters.TensorSplit is { Count: > 1 })
            throw new NotSupportedException("Multi-GPU tensor split is not supported in OpenTail.Stingray.");

        bool isDirectory = Directory.Exists(parameters.ModelPath);
        bool isSafeTensors = parameters.ModelPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || isDirectory;

        if (!File.Exists(parameters.ModelPath) && !isDirectory)
        {
            throw new FileNotFoundException($"Model file not found: {parameters.ModelPath}", parameters.ModelPath);
        }

        IModelTensorSource tensorSource;
        GgufModel? gguf = null;

        if (isSafeTensors)
        {
            if (Qwen4SafeTensorsSource.IsCheckpoint(parameters.ModelPath))
            {
                if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_SAFETENSORS") != "1")
                    throw new NotSupportedException("Qwen4 SafeTensors is experimental. Set STINGRAY_Q4E_SAFETENSORS=1 to enable the CPU text path.");
                tensorSource = Qwen4SafeTensorsSource.Open(parameters.ModelPath);
            }
            else tensorSource = SafetensorsTensorSource.Open(parameters.ModelPath);
        }
        else
        {
            gguf = GgufModel.Open(parameters.ModelPath);
            tensorSource = gguf;
        }

        ResolvedModelArchitecture resolved;
        try
        {
            resolved = ArchitectureModelResolver.Resolve(tensorSource, parameters.ModelPath, gguf);
        }
        catch
        {
            (gguf as IDisposable ?? tensorSource as IDisposable)?.Dispose();
            throw;
        }

        return new Model(parameters.ModelPath, tensorSource, gguf, resolved.Hyperparams, resolved.CanonicalArchitecture, parameters);
    }

    /// <inheritdoc/>
    public IModelContext CreateContext(IContextParams? contextParams = null)
    {
        if (contextParams?.TurboQuantHeadDim is not null)
            throw new NotSupportedException("ContextParams.TurboQuantHeadDim is not supported: the TurboQuant head dimension is always taken from the model.");

        lock (_lock)
        {
            ThrowIfDisposed();
        }

        var concreteParams = contextParams as ContextParams ?? (contextParams is not null ? new ContextParams
        {
            ContextSize = contextParams.ContextSize,
            BatchSize = contextParams.BatchSize,
            MaxConcurrentSequences = contextParams.MaxConcurrentSequences,
            ThreadCount = contextParams.ThreadCount,
            FlashAttention = contextParams.FlashAttention,
            TurboQuantMode = contextParams.TurboQuantMode,
            TurboQuantHeadDim = contextParams.TurboQuantHeadDim,
            RopeFrequencyBase = contextParams.RopeFrequencyBase,
            RopeFrequencyScale = contextParams.RopeFrequencyScale
        } : new ContextParams());

        var context = new ModelContext(this, concreteParams);
        lock (_lock)
        {
            if (_disposed)
            {
                context.Dispose();
                throw new ObjectDisposedException(nameof(Model));
            }
            _activeContexts.Add(context);
        }
        return context;
    }

    internal void UnregisterContext(ModelContext context)
    {
        lock (_lock)
        {
            _activeContexts.Remove(context);
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        ModelContext[] contexts;
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            contexts = _activeContexts.ToArray();
            _activeContexts.Clear();
        }

        // Dispose child contexts outside Model._lock to eliminate lock-order inversion
        // with ModelContext.Dispose() which calls UnregisterContext under Model._lock. Contexts
        // must be disposed, and each one's drain outcome checked, BEFORE the tensor source is
        // freed below: a context's engine can time out draining its worker and deliberately leave
        // its forward pass (and any raw pointers into this model's mapped weights) allocated rather
        // than risk a native crash — freeing the mapping underneath that still-live worker would be
        // exactly the use-after-free the engine's own timeout guard exists to prevent.
        bool allDrained = true;
        foreach (var ctx in contexts)
        {
            ctx.Dispose();
            if (!ctx.DrainedOnDispose) allDrained = false;
        }

        if (!allDrained)
        {
            Console.Error.WriteLine(
                "[Model] a context's engine did not drain its worker before dispose timed out; " +
                "retaining the mapped weights instead of freeing them under a possibly still-live worker.");
            return;
        }

        lock (_lock)
        {
            if (_tensorSource is IDisposable disposableSource)
            {
                disposableSource.Dispose();
            }
        }
    }
}
