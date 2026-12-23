using System.Runtime.InteropServices;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan.Fast;

/// <summary>The rounding modes are added to the modules that compute in fp16, in the order SPIR-V demands. Needs no Vulkan device.</summary>
public sealed class SpirvFloat16RoundingTests
{
    private static byte[] Module(string source)
    {
        Assert.True(ShadersPrecompiled.TryGet(ShaderCompiler.StableHash(source), out var spirv));
        return spirv.ToArray();
    }

    private static List<(uint Op, uint[] Words)> Instructions(byte[] spirv)
    {
        var words = MemoryMarshal.Cast<byte, uint>(spirv);
        var list = new List<(uint, uint[])>();
        for (int at = 5; at < words.Length;)
        {
            int length = (int)(words[at] >> 16);
            Assert.InRange(length, 1, words.Length - at);
            list.Add((words[at] & 0xFFFF, words.Slice(at, length).ToArray()));
            at += length;
        }
        return list;
    }

    [Fact]
    public void AnFp16Shader_GetsBothModes()
    {
        byte[] before = Module(Shaders.SgemmF16);
        var after = Instructions(SpirvFloat16Rounding.Apply(before, nearest: true, keepSubnormals: true));

        Assert.Equal(Instructions(before).Count + 4, after.Count);
        int lastCapability = after.FindLastIndex(i => i.Op == 17), entry = after.FindIndex(i => i.Op == 15);
        Assert.True(lastCapability < entry);
        Assert.All(after.Take(lastCapability + 1), i => Assert.Equal(17u, i.Op));
        Assert.Contains(after, i => i.Op == 17 && i.Words[1] == 4467);
        Assert.Contains(after, i => i.Op == 17 && i.Words[1] == 4464);
        uint id = after[entry].Words[2];
        Assert.Equal([4u << 16 | 16, id, 4462, 16], after[entry + 1].Words);
        Assert.Equal([4u << 16 | 16, id, 4459, 16], after[entry + 2].Words);
    }

    [Fact]
    public void OtherShaders_AndDevicesWithoutTheModes_AreLeftAlone()
    {
        byte[] full = Module(Shaders.SgemmQ4K), half = Module(Shaders.SgemmF16);
        Assert.Same(full, SpirvFloat16Rounding.Apply(full, nearest: true, keepSubnormals: true));
        Assert.Same(half, SpirvFloat16Rounding.Apply(half, nearest: false, keepSubnormals: false));
    }
}
