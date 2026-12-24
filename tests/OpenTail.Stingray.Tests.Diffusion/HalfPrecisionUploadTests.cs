using System.Runtime.InteropServices;
using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary><see cref="IWeightLoader.TryGetHalf"/>: the values of a half-precision file, where they are mapped.</summary>
public sealed class HalfPrecisionUploadTests
{
    [Fact]
    public unsafe void TheMappedValues_AreTheOnesReadF32Gives()
    {
        // One odd byte in front, so that the halves do not start at a multiple of two.
        Half[] weight = [.. Enumerable.Range(0, 6000).Select(i => (Half)((i - 3000) / 7f)), Half.Epsilon, Half.MaxValue, Half.NegativeZero];
        byte[] data = [1, .. MemoryMarshal.AsBytes(weight.AsSpan()), .. MemoryMarshal.AsBytes<float>(new float[] { 1.5f, -2f })];
        int end = 1 + weight.Length * 2;
        string header = $$"""{"odd":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"net.a.weight":{"dtype":"F16","shape":[{{weight.Length}}],"data_offsets":[1,{{end}}]},"net.b.weight":{"dtype":"F32","shape":[2],"data_offsets":[{{end}},{{end + 8}}] } }""";
        string path = Path.Combine(Path.GetTempPath(), $"stingray-half-{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(path, [.. BitConverter.GetBytes((long)Encoding.UTF8.GetByteCount(header)), .. Encoding.UTF8.GetBytes(header), .. data]);
            using var file = SafetensorsLoader.Open(path);
            using var prefixed = new PrefixWeightLoader(file, "net.");
            prefixed.AddAlias("alias", "net.a.weight");
            var reader = new CachedWeightReader(file, "net.");
            foreach (var (found, at, count) in new[]
            {
                (file.TryGetHalf("net.a.weight", out nint a, out long n), a, n),
                (prefixed.TryGetHalf("a.weight", out a, out n), a, n),       // with the prefix
                (prefixed.TryGetHalf("net.a.weight", out a, out n), a, n),   // without it
                (prefixed.TryGetHalf("alias", out a, out n), a, n),
                (reader.TryGetHalf("a.weight", out a, out n), a, n),
            })
            {
                Assert.True(found);
                Assert.Equal(weight.Length, count);
                var halves = new ReadOnlySpan<Half>((void*)at, (int)count).ToArray();
                Assert.Equal(MemoryMarshal.Cast<Half, ushort>(weight).ToArray(), MemoryMarshal.Cast<Half, ushort>(halves).ToArray());
                Assert.Equal(file.ReadF32("net.a.weight"), Array.ConvertAll(halves, v => (float)v));
            }
            Assert.False(file.TryGetHalf("net.b.weight", out _, out _));   // full precision
            Assert.False(file.TryGetHalf("missing", out _, out _));
        }
        finally { File.Delete(path); }
    }
}
