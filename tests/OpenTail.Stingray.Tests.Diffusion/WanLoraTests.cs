using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanLoraTests
{
    private sealed class Weights : IWeightLoader
    {
        private readonly Dictionary<string, float[]> _values = new()
        {
            ["patch_embedding.weight"] = new float[128], ["patch_embedding.bias"] = new float[2],
            ["blocks.0.self_attn.q.weight"] = [1, 0, 0, 1],
        };
        public bool Contains(string name) => _values.ContainsKey(name);
        public float[] ReadF32(string name) => _values[name];
        public bool TryGetRaw(string name, out nint ptr, out long length, out DType dtype, out int rows, out int cols)
        { (ptr, length, dtype, rows, cols) = (0, 0, default, 0, 0); return false; }
        public void Dispose() { }
    }

    [Fact]
    public void ProcessorAddsOnlyTheSelectedExpertAdapter()
    {
        const string layer = "base_model.model.blocks.0.self_attn.q";
        string file = Flux3TurboTests.WriteSafetensors(null, new[]
        {
            (layer + ".lora_A.weight", new[] { 1, 2 }, Flux3TurboTests.Bytes([1, 2])),
            (layer + ".lora_B.weight", new[] { 2, 1 }, Flux3TurboTests.Bytes([3, 4])),
        });
        try
        {
            using var plain = new WanModel(new Weights());
            using var adapted = new WanModel(new Weights(), loras: [new LoraFile(file, 0.5f)]);
            float[] x = [2, 1], a = new float[2], b = new float[2];
            plain.Linear("blocks.0.self_attn.q", x, a, 2, 2);
            adapted.Linear("blocks.0.self_attn.q", x, b, 2, 2);
            Assert.Equal(new float[] { 2, 1 }, a);
            Assert.Equal(new float[] { 8, 9 }, b); // 0.5 * [3,4] * dot([1,2], [2,1])
        }
        finally { File.Delete(file); }
    }
}
