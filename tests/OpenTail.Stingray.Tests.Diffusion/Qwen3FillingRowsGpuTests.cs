using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.TextEncoders;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>A prompt's filling rows on the graphics device, and the operations in full precision that they need.</summary>
public sealed class Qwen3FillingRowsGpuTests : HeavyTestBase
{
    private const int Hidden = 256, Mlp = 512, Layers = 7, Heads = 4;

    private static byte[] Bf16(float[] values) => MemoryMarshal.AsBytes<ushort>(Array.ConvertAll(values, v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16))).ToArray();

    private static float[] Values(Random rng, int count, float size) { var a = new float[count]; for (int i = 0; i < count; i++) a[i] = (rng.NextSingle() * 2 - 1) * size; return a; }

    /// <summary>Random packed weights of about 2^-10 times their steps.</summary>
    private static byte[] Packed(Random rng, DType type, int rows, int cols)
    {
        var (bytes, halves) = VulkanSgemmQuantEntryTests.Layout(type);
        var raw = new byte[rows * (cols / 256) * bytes];
        rng.NextBytes(raw);
        for (int b = 0; b < raw.Length; b += bytes)
            foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = 0x14; }
        return raw;
    }

    /// <summary>A small Qwen3 whose matrices are packed, as a GGUF has them, or BF16 in a safetensors file.</summary>
    private static IWeightLoader Model(DType type, List<string> files)
    {
        var rng = new Random(42);
        var tensors = new List<(string Name, int Rows, int Cols)> { ("model.embed_tokens", 32, Hidden) };
        for (int l = 0; l < Layers; l++)
        {
            string p = $"model.layers.{l}.";
            tensors.AddRange([(p + "input_layernorm", Hidden, 0), (p + "post_attention_layernorm", Hidden, 0), (p + "self_attn.q_norm", 128, 0), (p + "self_attn.k_norm", 128, 0),
                (p + "self_attn.q_proj", Heads * 128, Hidden), (p + "self_attn.k_proj", 256, Hidden), (p + "self_attn.v_proj", 256, Hidden), (p + "self_attn.o_proj", Hidden, Heads * 128),
                (p + "mlp.gate_proj", Mlp, Hidden), (p + "mlp.up_proj", Mlp, Hidden), (p + "mlp.down_proj", Hidden, Mlp)]);
        }
        // Small norms before the products, as in the real one: half precision loses digits there.
        float[] Vector(string name, int count) => Array.ConvertAll(Values(rng, count, 0.5f), v => (1f + v) * (name.Contains("layernorm") ? 0.03f : 1.5f));
        if (type == DType.BFloat16)
        {
            string file = Flux3TurboTests.WriteSafetensors(null, tensors.Select(t => t.Cols == 0 ? (t.Name + ".weight", new[] { t.Rows }, Bf16(Vector(t.Name, t.Rows)))
                : (t.Name + ".weight", new[] { t.Rows, t.Cols }, Bf16(Values(rng, t.Rows * t.Cols, 0.1f)))), "BF16");
            files.Add(file);
            return SafetensorsLoader.Open(file);
        }
        var made = new PackedWeights();
        foreach (var (name, rows, cols) in tensors)
        {
            if (cols == 0) made.Add(name + ".weight", MemoryMarshal.AsBytes<float>(Vector(name, rows)).ToArray(), DType.Float32, 1, rows);
            else if (name == "model.embed_tokens") made.Add(name + ".weight", MemoryMarshal.AsBytes<float>(Values(rng, rows * cols, 0.1f)).ToArray(), DType.Float32, rows, cols);
            else made.Add(name + ".weight", Packed(rng, type, rows, cols), type, rows, cols);
        }
        return made;
    }

    private sealed class PackedWeights : IWeightLoader
    {
        private readonly Dictionary<string, (byte[] Bytes, DType Type, int Rows, int Cols)> _tensors = [];

        public void Add(string name, byte[] bytes, DType type, int rows, int cols)
        {
            var pinned = GC.AllocateArray<byte>(bytes.Length, pinned: true);
            bytes.CopyTo(pinned, 0);
            _tensors[name] = (pinned, type, rows, cols);
        }

        public bool Contains(string name) => _tensors.ContainsKey(name);

        public float[] ReadF32(string name)
        {
            var (bytes, type, rows, cols) = _tensors[name];
            var values = new float[rows * cols];
            Dequantize.ToFloat32(bytes, values, type, values.Length);
            return values;
        }

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            if (!_tensors.TryGetValue(name, out var t) || t.Rows == 1) return false;
            (dataPtr, byteLen, dtype, rows, cols) = (Marshal.UnsafeAddrOfPinnedArrayElement(t.Bytes, 0), t.Bytes.Length, t.Type, t.Rows, t.Cols);
            return true;
        }

        public void Dispose() { }
    }

    private static VulkanBackend? Device()
    {
        try { return new VulkanBackend(); } catch { return null; }
    }

    /// <summary>More layers than wait on the device at a time, filling rows with places of their own and with one place for all.</summary>
    [Theory]
    [InlineData(DType.BFloat16, null)]
    [InlineData(DType.BFloat16, 1)]
    [InlineData(DType.Q4_K, null)]
    [InlineData(DType.Q8_0, null)]
    public void FillingRowsOnTheDevice_AreTheProcessors(DType type, int? place)
    {
        using var vk = Device();
        if (vk is not { CanUploadBeside: true } || !vk.ComputesInFull(type)) { Assert.Skip("Needs an integrated Vulkan device with subgroups of 16."); return; }
        const int filling = 300;
        int[] ids = [3, 9, 27, 4, 12], after = [2, 5, Layers];
        var files = new List<string>();
        try
        {
            using var fileHere = Model(type, files);
            using var fileThere = Model(type, files);
            using var here = new Qwen3HiddenStates(fileHere, 1_000_000f);
            using var there = new Qwen3HiddenStates(fileThere, 1_000_000f) { Device = vk };
            Assert.Equal((Heads, 2, 128), (here.QueryHeads, here.KvHeads, here.HeadDim));
            var want = here.Run(ids, filling, 30, place, after, out var lastHere);
            var got = there.Run(ids, filling, 30, place, after, out var lastThere);

            // The last 256 rows come from the device, everything before them from the processor.
            int split = (ids.Length + filling - 256) * Hidden;
            Close(lastHere, lastThere, 1e-6);
            for (int i = 0; i < after.Length; i++)
            {
                Assert.Equal(want[i].Length, got[i].Length);
                Close(want[i].AsSpan(0, split), got[i].AsSpan(0, split), 1e-6);
                Close(want[i].AsSpan(split), got[i].AsSpan(split), 2e-5);
                Assert.NotEqual(want[i].AsSpan(split).ToArray(), got[i].AsSpan(split).ToArray());   // or the device did nothing
            }
        }
        finally
        {
            foreach (string file in files) File.Delete(file);
        }
    }

    [Fact]
    public void AFewFillingRows_StayOnTheProcessor()
    {
        using var vk = Device();
        if (vk is null) { Assert.Skip("No Vulkan device."); return; }
        using var here = new Qwen3HiddenStates(Model(DType.Q4_K, []), 1_000_000f);
        using var there = new Qwen3HiddenStates(Model(DType.Q4_K, []), 1_000_000f) { Device = vk };
        Assert.Equal(here.Run([3, 9, 27], 20, 30, null, [2], out _)[0], there.Run([3, 9, 27], 20, 30, null, [2], out _)[0]);
    }

    /// <summary>Small inputs, for which the products in half precision are a thousand times further off.</summary>
    [Theory]
    [InlineData(DType.BFloat16)]
    [InlineData(DType.Q4_0)]
    [InlineData(DType.Q3_K)]
    [InlineData(DType.Q4_K)]
    [InlineData(DType.Q5_K)]
    [InlineData(DType.Q6_K)]
    [InlineData(DType.Q8_0)]
    public void ProductInFull_IsExact(DType type)
    {
        using var vk = Device();
        if (vk is null || !vk.ComputesInFull(type)) { Assert.Skip("Needs a Vulkan device with subgroups of 16."); return; }
        const int rows = 200, inDim = 768, n = 300;
        var rng = new Random(42);
        var weights = new float[n * inDim];
        byte[] stored = type == DType.BFloat16 ? Bf16(Values(rng, n * inDim, 0.05f)) : Packed(rng, type, n, inDim);
        Dequantize.ToFloat32(stored, weights, type, weights.Length);
        var x = Values(rng, rows * inDim, 0.03f);
        var want = new float[rows * n];
        Parallel.For(0, rows, r =>
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int i = 0; i < inDim; i++) sum += (double)x[r * inDim + i] * weights[j * inDim + i];
                want[r * n + j] = (float)sum;
            }
        });
        using var a = vk.Upload(x, TensorShape.D2(rows, inDim), exact: true);
        using var w = type == DType.BFloat16 ? vk.UploadBf16(MemoryMarshal.Cast<byte, ushort>(stored), TensorShape.D2(n, inDim)) : vk.UploadRaw(stored, TensorShape.D2(n, inDim), type);
        using var c = vk.Allocate(TensorShape.D2(rows, n));
        vk.SgemmFull(c, a, w, rows, inDim, n);
        var got = new float[rows * n];
        vk.Download(c, got);
        Close(want, got, 3e-6);
    }

    /// <summary>Scores of any size: small ones are what the usual kernel takes in half precision.</summary>
    [Theory]
    [InlineData(5, 0.1f)]
    [InlineData(38, 1f)]
    [InlineData(200, 3f)]
    public void AttentionInFull_IsExact(int keys, float size)
    {
        using var vk = Device();
        if (vk is null || !vk.ComputesInFull(DType.BFloat16)) { Assert.Skip("Needs a Vulkan device with subgroups of 16."); return; }
        const int rows = 130, dim = 128;
        var rng = new Random(42);
        float[] q = Values(rng, rows * Heads * dim, size), k = Values(rng, keys * Heads * dim, size), v = Values(rng, keys * Heads * dim, 1f);
        var want = new float[q.Length];
        Parallel.For(0, rows * Heads, at =>
        {
            var weights = new double[keys];
            int head = at % Heads;
            for (int key = 0; key < keys; key++)
                for (int i = 0; i < dim; i++) weights[key] += (double)q[at * dim + i] * k[(key * Heads + head) * dim + i] / Math.Sqrt(dim);
            double most = weights.Max(), sum = 0;
            for (int key = 0; key < keys; key++) sum += weights[key] = Math.Exp(weights[key] - most);
            for (int i = 0; i < dim; i++)
            {
                double value = 0;
                for (int key = 0; key < keys; key++) value += weights[key] / sum * v[(key * Heads + head) * dim + i];
                want[at * dim + i] = (float)value;
            }
        });
        using var gq = vk.Upload(q, TensorShape.D1(q.Length), exact: true);
        using var gk = vk.Upload(k, TensorShape.D1(k.Length), exact: true);
        using var gv = vk.Upload(v, TensorShape.D1(v.Length), exact: true);
        using var o = vk.Allocate(TensorShape.D1(q.Length));
        vk.AttentionFull(o, gq, gk, gv, rows, keys, Heads);
        var got = new float[q.Length];
        vk.Download(o, got);
        Close(want, got, 3e-6);
    }

    private static void Close(ReadOnlySpan<float> want, ReadOnlySpan<float> got, double most)
    {
        double off = 0, size = 0;
        for (int i = 0; i < want.Length; i++) { off += ((double)want[i] - got[i]) * ((double)want[i] - got[i]); size += (double)want[i] * want[i]; }
        Assert.True(size > 0);
        Assert.True(Math.Sqrt(off / size) <= most, $"{Math.Sqrt(off / size):E2} off, at most {most:E0} wanted");
    }
}
