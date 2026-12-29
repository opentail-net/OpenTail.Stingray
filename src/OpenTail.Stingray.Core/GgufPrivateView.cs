using System.IO.MemoryMappedFiles;

namespace OpenTail.Stingray.Core;

/// <summary>A private, writable view of a GGUF slice. Disposal discards all writes.</summary>
public sealed unsafe class GgufPrivateView : IDisposable
{
    private readonly MemoryMappedFile _map;
    private readonly MemoryMappedViewAccessor _view;
    private byte* _pointer;
    public long Length { get; }
    public byte* Pointer => _pointer != null ? _pointer : throw new ObjectDisposedException(nameof(GgufPrivateView));

    internal GgufPrivateView(string path, long offset, long length)
    {
        Length = length;
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        _map = MemoryMappedFile.CreateFromFile(file, null, 0, MemoryMappedFileAccess.CopyOnWrite,
            HandleInheritability.None, leaveOpen: true);
        try
        {
            _view = _map.CreateViewAccessor(offset, length, MemoryMappedFileAccess.CopyOnWrite);
            byte* raw = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref raw);
            _pointer = raw + _view.PointerOffset;
        }
        catch { _map.Dispose(); throw; }
    }

    public void Dispose()
    {
        if (_pointer == null) return;
        _pointer = null;
        _view.SafeMemoryMappedViewHandle.ReleasePointer();
        _view.Dispose();
        _map.Dispose();
    }
}
