using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Sends a weight of a mapped model file to the graphics card, for every forward pass that runs there. The bytes go straight from the file, and the
/// file's pages are then released (<see cref="MappedPages"/>): otherwise the model would stay in memory a second time beside the card's copy.
/// </summary>
internal static unsafe class GpuWeightUpload
{
    /// <summary>As stored in the file where <paramref name="asStored"/> says that the shaders read that type, otherwise as 32-bit numbers.</summary>
    /// <param name="stored">The type the tensor holds. Its <see cref="Tensor.DType"/> stays Float32, because it counts 32-bit words.</param>
    public static Tensor Upload(VulkanBackend gpu, ReadOnlySpan<byte> data, DType type, long count, bool asStored, out DType stored)
    {
        Tensor result;
        if (asStored || type == DType.Float32)
        {
            stored = type;
            result = gpu.UploadRaw(data, TensorShape.D1((data.Length + 3) / 4), DType.Float32);
        }
        else
        {
            stored = DType.Float32;
            var f32 = new float[(int)count];
            Dequantize.ToFloat32(data, f32, type, count);
            result = gpu.Upload(f32, TensorShape.D1(f32.Length));
        }
        Release(data);
        return result;
    }

    /// <summary>For an upload that does its own conversion: the file's pages are no longer needed.</summary>
    public static void Release(ReadOnlySpan<byte> mapped)
    {
        fixed (byte* p = mapped) MappedPages.Release(p, mapped.Length);
    }
}
