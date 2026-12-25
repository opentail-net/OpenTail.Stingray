using OpenTail.Stingray.Cuda;

namespace OpenTail.Stingray.Tests.Cuda;

/// <summary>The files that hold CUDA's libraries on Windows and Linux. Needs no NVIDIA card.</summary>
public sealed class CudaLibraryResolverTests
{
    [Theory]
    [InlineData("nvcuda", "nvcuda", "libcuda.so.1")]
    [InlineData("cudart64_12", "cudart64_12", "libcudart.so.12")]
    [InlineData("cudart64_13", "cudart64_13", "libcudart.so.13")]
    [InlineData("cublas64_12", "cublas64_12", "libcublas.so.12")]
    [InlineData("cublas64_13", "cublas64_13", "libcublas.so.13")]
    [InlineData("nvrtc", "nvrtc64_120_0 nvrtc64_130_0 nvrtc64_112_0 nvrtc64_11", "libnvrtc.so.12 libnvrtc.so.13 libnvrtc.so.11.2")]
    [InlineData("kernel32", "", "")]
    public void NamesTheFiles(string name, string windows, string linux)
    {
        Assert.Equal(windows, string.Join(' ', CudaLibraryResolver.FileNames(name, linux: false)));
        Assert.Equal(linux, string.Join(' ', CudaLibraryResolver.FileNames(name, linux: true)));
    }
}
