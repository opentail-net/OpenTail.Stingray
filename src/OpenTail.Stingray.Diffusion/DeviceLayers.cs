using System.Runtime.ExceptionServices;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// The layers of a network on a device. Where the device allows it, a thread of their own uploads them one after another, so that the device computes the first
/// layers while the next ones are being put in place. Elsewhere the constructor uploads them all.
/// </summary>
internal sealed class DeviceLayers<T> : IDisposable where T : class
{
    private readonly T?[] _layers;
    private readonly Action<T> _free;
    private readonly Thread? _thread;
    private readonly object _gate = new();
    private ExceptionDispatchInfo? _failure;
    private volatile bool _stop;

    /// <param name="upload">Uploads one layer. It must only read files and upload, not compute on the device.</param>
    /// <remarks>Dispose this before the files that <paramref name="upload"/> reads: that waits for the thread.</remarks>
    public DeviceLayers(IComputeBackend device, int count, Func<int, T> upload, Action<T> free)
    {
        (_layers, _free) = (new T?[count], free);
        if (!device.CanUploadBeside)
        {
            for (int i = 0; i < count; i++) _layers[i] = upload(i);
            return;
        }
        _thread = new Thread(() =>
        {
            try
            {
                device.UploadBeside(() =>
                {
                    for (int i = 0; i < count && !_stop; i++) Set(i, upload(i));
                });
            }
            catch (Exception ex)
            {
                lock (_gate)
                {
                    _failure = ExceptionDispatchInfo.Capture(ex);
                    Monitor.PulseAll(_gate);
                }
            }
        }) { IsBackground = true, Name = "Layer upload" };
        _thread.Start();
    }

    private void Set(int layer, T value)
    {
        lock (_gate)
        {
            _layers[layer] = value;
            Monitor.PulseAll(_gate);
        }
    }

    /// <summary>Waits until the layer is there. Throws what went wrong with its upload, or with an earlier one.</summary>
    public T this[int layer]
    {
        get
        {
            lock (_gate)
            {
                while (_layers[layer] is null)
                {
                    _failure?.Throw();
                    Monitor.Wait(_gate);
                }
                return _layers[layer]!;
            }
        }
    }

    /// <summary>Gives a layer back that is not needed again. The device must be done with it.</summary>
    public void Release(int layer)
    {
        _free(this[layer]);
        _layers[layer] = null;
    }

    public void Dispose()
    {
        _stop = true;
        _thread?.Join();
        for (int i = 0; i < _layers.Length; i++)
        {
            if (_layers[i] is { } layer) _free(layer);
            _layers[i] = null;
        }
    }
}
