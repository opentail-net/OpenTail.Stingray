using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Gives a network's memory back to the system on a thread of its own, while the device decodes the picture that the network drew: for the 7 GB of Krea-2 that takes
/// 1.3 s on a Radeon 5700G. A device with memory of its own has it back before <see cref="Start"/> returns, because the decoder may need the room.
/// </summary>
internal sealed class ReleaseBeside(IComputeBackend? device) : IDisposable
{
    private readonly Stack<IDisposable> _owned = new();
    private Task? _release;

    /// <summary>Takes over something to dispose, the last one first.</summary>
    public T Own<T>(T thing) where T : IDisposable
    {
        _owned.Push(thing);
        return thing;
    }

    /// <summary>Begins to dispose what it owns. The device must have finished all work that uses it.</summary>
    public void Start()
    {
        if (device is { CanUploadBeside: true }) _release = Task.Run(() => device.UploadBeside(Release));
        else Release();
    }

    private void Release()
    {
        while (_owned.TryPop(out var thing)) thing.Dispose();
    }

    /// <summary>Waits until all is given back; without <see cref="Start"/>, as after a failure, it is given back here.</summary>
    public void Dispose()
    {
        if (_release is null) Release();
        else _release.GetAwaiter().GetResult();
    }
}
