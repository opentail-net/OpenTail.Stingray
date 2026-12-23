using System.Reflection;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan.Fast;

/// <summary>
/// Every shader must be served from the committed table: a miss runs glslc at run time, and fails where the Vulkan SDK is not installed.
/// Needs no Vulkan device.
/// </summary>
public sealed class PrecompiledShaderTableTests
{
    private static List<(string Name, string Source)> Shaders() =>
        [.. typeof(Shaders).GetFields(BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static)
            .Where(f => f.IsLiteral && f.FieldType == typeof(string) && !f.IsPrivate && !ShadersPrecompiled.SkippedShaders.Contains(f.Name))
            .Select(f => (f.Name, ((string)f.GetRawConstantValue()!).Replace("\r\n", "\n")))];

    [Theory]
    [InlineData("\n")]
    [InlineData("\r\n")]
    public void EveryShaderIsInTheTable_WhateverLineEndingsItsFileHas(string newLine)
    {
        var missing = Shaders().Where(s => !ShadersPrecompiled.TryGet(ShaderCompiler.StableHash(s.Source.Replace("\n", newLine)), out _)).Select(s => s.Name);
        Assert.Empty(missing);
    }

    [Fact]
    public void TableHasNothingElse() => Assert.Equal(Shaders().Count, ShadersPrecompiled.Count);
}
