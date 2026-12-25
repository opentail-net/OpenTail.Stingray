using System.Runtime.InteropServices;
using System.Text.Json;
using OpenTail.Stingray.Tests.Audio;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Numbers that a reference made, in a folder of TestData, and how far ours are from them.</summary>
internal sealed class TorchGolden(string folder)
{
    public string PathOf(string name) => AudioTestPaths.FindRepoOrModel($"tests/OpenTail.Stingray.Tests.Diffusion/TestData/{folder}/{name}")!;

    public float[] Values(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(PathOf(name + ".f32"))).ToArray();

    public JsonElement Json(string name)
    {
        using var text = JsonDocument.Parse(File.ReadAllBytes(PathOf(name + ".json")));
        return text.RootElement.Clone();
    }

    public static int[] Whole(JsonElement numbers) => [.. numbers.EnumerateArray().Select(number => number.GetInt32())];

    /// <summary>The length of the difference against the length of the reference.</summary>
    public static double Distance(ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        Assert.Equal(reference.Length, ours.Length);
        double off = 0, all = 0;
        for (int i = 0; i < ours.Length; i++) (off, all) = (off + ((double)ours[i] - reference[i]) * (ours[i] - reference[i]), all + (double)reference[i] * reference[i]);
        return Math.Sqrt(off / all);
    }

    /// <summary>Every so many values, for a reference that was kept in part.</summary>
    public static float[] Every(int step, float[] values) => [.. Enumerable.Range(0, (values.Length + step - 1) / step).Select(i => values[i * step])];
}
