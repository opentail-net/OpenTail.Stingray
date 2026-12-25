using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Runs small blocks with an add-on against the same blocks with the changes worked into their matrices.</summary>
internal static class AddOnBlocks
{
    /// <param name="shape">Blocks without normalisation of queries and keys and without bias, whose tensors start with the given word.</param>
    /// <param name="places">Every place that an add-on may change in blocks of this shape.</param>
    /// <param name="changed">Which of them this one changes, and what its file calls them.</param>
    public static void Check(Func<string, GatedBlockShape> shape, Func<GatedBlockShape, IEnumerable<LoraLayer>> places, Func<LoraLayer, string?> changed, bool onTheChip)
    {
        const int rank = 4, rows = 19;
        VulkanBackend? device = null;
        try { if (onTheChip) device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"no Vulkan device: {ex.Message}"); }
        GatedBlockShape plainShape = shape("plain"), changedShape = shape("changed");
        int hidden = plainShape.Hidden;
        var random = new Random(11);
        float[] Values(int count, float reach) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * reach)];
        static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes<float>(values).ToArray();

        var model = plainShape.Layers().ToDictionary(layer => layer.Name, layer => (Layer: layer, Plain: Values(layer.Rows * layer.Columns, 0.05f)));
        var worked = model.ToDictionary(m => m.Key, m => (float[])m.Value.Plain.Clone());
        List<(string, int[], byte[])> addOn = [];
        foreach (var layer in places(plainShape))
        {
            if (changed(layer) is not { } name) continue;
            float[] down = Values(rank * layer.Columns, 0.1f), up = Values(layer.Rows * rank, 0.1f), matrix = worked[layer.Name];
            for (int row = 0; row < layer.Rows; row++)
                for (int column = 0; column < layer.Columns; column++)
                    for (int r = 0; r < rank; r++) matrix[(layer.FirstRow + row) * layer.Columns + column] += 0.5f * up[row * rank + r] * down[r * layer.Columns + column];
            addOn.Add((name + ".lora_down.weight", [rank, layer.Columns], Bytes(down)));
            addOn.Add((name + ".lora_up.weight", [layer.Rows, rank], Bytes(up)));
            addOn.Add((name + ".alpha", [], Bytes([rank / 2f])));   // half strength
        }
        string path = Flux3TurboTests.WriteSafetensors(null, model.Values.SelectMany(m => new[] { (m.Layer.Name, m.Plain), (m.Layer.Name.Replace("plain", "changed"), worked[m.Layer.Name]) }
                .Select(tensor => (tensor.Item1 + ".weight", new[] { m.Layer.Rows, m.Layer.Columns }, Bytes(tensor.Item2))))),
            change = Flux3TurboTests.WriteSafetensors(null, addOn);
        try
        {
            using var file = SafetensorsLoader.Open(path);
            using var pairs = new LowRankPairs([new LoraFile(change)], places(plainShape));
            float[] start = Values(rows * hidden, 1f), ones = [.. Enumerable.Repeat(1f, hidden)];
            float[] After(GatedBlockShape of, LowRankPairs? with, IComputeBackend? on)
            {
                using IGatedBlocks blocks = on is null ? new GatedBlocksOnProcessor(file, of, with) : new GatedBlocksOnDevice(on, file, of, with);
                var x = (float[])start.Clone();
                blocks.Run(x, of.Rope(rows, (row, angles) => angles.Fill(row * 0.1f)), [new(0, rows)], _ => [of.Modulation([], ones, ones)]);
                return x;
            }

            // The chip rounds to half precision, with an add-on no more than without one.
            float[] expected = After(changedShape, null, null);
            double rounding = TorchGolden.Distance(After(changedShape, null, device), expected);
            Assert.InRange(rounding, 0, 4e-3);
            Assert.InRange(TorchGolden.Distance(After(plainShape, pairs, device), expected), 0, 1.3 * rounding + 1e-5);
            Assert.True(TorchGolden.Distance(After(plainShape, null, null), expected) > 0.05);
        }
        finally
        {
            device?.Dispose();
            File.Delete(path);
            File.Delete(change);
        }
    }
}
