using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion;

/// <summary>The tensors of an audio.cpp-packed GGUF under their own names, without the prefix that the packer put before them.</summary>
public sealed class PackedAudioWeights(GgufModel model, string prefix) : IWeightLoader
{
    private readonly AudioCppPackedTensorSource _source = new(model);
    private readonly bool _owned;

    private PackedAudioWeights(GgufModel model, string prefix, bool owned) : this(model, prefix) => _owned = owned;

    /// <summary>Opens a file whose model is closed with the returned weights.</summary>
    public static PackedAudioWeights Open(string path, string prefix)
    {
        var model = GgufModel.Open(path);
        try { return new PackedAudioWeights(model, prefix, owned: true); }
        catch { model.Dispose(); throw; }
    }

    public bool Contains(string name) => _source.HasTensor(prefix + name);

    public float[] ReadF32(string name) => _source.GetTensor(prefix + name);

    public unsafe bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
    {
        (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
        if (!_source.HasTensor(prefix + name)) return false;
        var info = _source.GetRawInfo(prefix + name);
        if (info.NDimensions < 2) return false;
        (dataPtr, byteLen, dtype, rows, cols) = ((nint)_source.GetRawDataPtr(prefix + name), info.ByteSize, info.DType, (int)info.Dimensions[1], (int)info.Dimensions[0]);
        return true;
    }

    public void Dispose()
    {
        if (_owned) model.Dispose();
    }
}
