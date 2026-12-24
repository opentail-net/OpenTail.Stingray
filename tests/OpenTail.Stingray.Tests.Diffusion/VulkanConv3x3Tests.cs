using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// 3x3 convolutions on the graphics device with half-precision weights, as in the picture converters and SDXL, against the processor. Tiles are 64 pixels in reading
/// order by 128 output channels: widths that divide 64 and widths that do not, pictures smaller than a tile or one pixel high or wide, partial blocks of channels,
/// and an input channel count that is not a multiple of 4, which takes the older kernel. With "size" 100,000 the activations are far past the fp16 range, which must not matter: only the weights are half precision.
/// </summary>
public sealed class VulkanConv3x3Tests
{
    [Theory]
    [InlineData(4, 1, 1, 1, 1f)]
    [InlineData(8, 3, 1, 90, 1f)]
    [InlineData(8, 130, 90, 1, 1f)]
    [InlineData(4, 128, 5, 7, 1f)]
    [InlineData(36, 130, 37, 41, 1f)]
    [InlineData(64, 200, 32, 64, 1f)]
    [InlineData(32, 64, 24, 24, 100_000f)]
    [InlineData(6, 16, 33, 35, 1f)]
    public void Convolution_MatchesTheProcessor(int inCh, int outCh, int height, int width, float size)
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
        using var _ = vk;

        var random = new Random(inCh + outCh + height);
        float[] Values(int count, float scale) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 0.6f) * scale)];
        float[] x = Values(inCh * height * width, size), bias = Values(outCh, size);
        Half[] halves = [.. Values(outCh * inCh * 9, 0.1f).Select(v => (Half)v)];
        float[] want = DiffusionOps.Conv2D(x, [.. halves.Select(v => (float)v)], bias, 1, inCh, height, width, outCh, 3, 3, 1, 1);

        using Tensor gx = vk.Upload(x, TensorShape.D1(x.Length), exact: true), gb = vk.Upload(bias, TensorShape.D1(outCh), exact: true),
            gw = vk.UploadRaw(MemoryMarshal.AsBytes(halves.AsSpan()).ToArray(), TensorShape.D1(halves.Length), DType.Float16);
        var got = new float[want.Length];
        foreach (bool batched in new[] { false, true })
        {
            if (batched) vk.BeginBatch();
            Tensor output = vk.Conv2dImplicitGemm(gx, gw, gb, inCh, outCh, height, width, 3);
            if (batched) vk.EndBatch();
            vk.Download(output, got);
            vk.Free(output);
            double squares = 0, errors = 0;
            for (int i = 0; i < want.Length; i++)
            {
                errors += Math.Pow((double)got[i] - want[i], 2);
                squares += (double)want[i] * want[i];
            }
            double relative = Math.Sqrt(errors / squares);
            Assert.True(relative < 1e-6, $"batched {batched}: relative error {relative:E2}");
        }
    }
}
