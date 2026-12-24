using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Uploads weights on threads of its own, in the order of their use, while the prompt is read and while the device computes. It is only a head start: each upload
/// is one that its user would make itself, waits for when it is under way, and repeats or reports when it failed here.
/// </summary>
internal sealed class UploadsAhead : IDisposable
{
    // Most of an upload is the system handing out memory, one processor's work.
    private const int Threads = 2;

    private readonly Thread[] _threads;
    private int _next = -1;
    private volatile bool _stop;

    /// <param name="uploads">They may run at the same time as each other, and must only read files and upload.</param>
    /// <returns>Null when the device takes no uploads while it computes.</returns>
    public static UploadsAhead? Start(IComputeBackend? device, IEnumerable<Action> uploads) =>
        device is { CanUploadBeside: true } ? new UploadsAhead(device, [.. uploads]) : null;

    private UploadsAhead(IComputeBackend device, Action[] uploads)
    {
        _threads = new Thread[Threads];
        for (int t = 0; t < Threads; t++)
        {
            _threads[t] = new Thread(() => Run(device, uploads)) { IsBackground = true, Name = "Weights ahead" };
            _threads[t].Start();
        }
    }

    private void Run(IComputeBackend device, Action[] uploads)
    {
        try
        {
            device.UploadBeside(() =>
            {
                for (int i; !_stop && (i = Interlocked.Increment(ref _next)) < uploads.Length;) uploads[i]();
            });
        }
        catch (Exception)
        {
            // Its user meets the same fault and says what is wrong.
        }
    }

    /// <summary>Stops, and waits for the uploads that are under way. Dispose this before the files and the weights.</summary>
    public void Dispose()
    {
        _stop = true;
        foreach (var thread in _threads) thread.Join();
    }
}
