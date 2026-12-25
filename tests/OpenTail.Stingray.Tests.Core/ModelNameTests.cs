using OpenTail.Stingray.Engine;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

public sealed class ModelNameTests
{
    [Theory]
    [InlineData("F:/_models/Qwen3-0.6B-Q8_0.gguf", "Qwen3-0.6B-Q8_0")]
    [InlineData("Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf", "Qwen4-35B-A3B-Q4_K_M-00001-of-00002")]
    [InlineData("models/Qwen2.5-0.5B", "Qwen2.5-0.5B")]                                  // a folder, whose name has a dot
    [InlineData("models/Qwen2.5-0.5B/", "Qwen2.5-0.5B")]
    [InlineData("models/Qwen2.5-0.5B/model.safetensors", "Qwen2.5-0.5B")]
    [InlineData("models/Qwen2.5-7B/model-00001-of-00004.safetensors", "Qwen2.5-7B")]
    [InlineData("models/Qwen2.5-7B/model.safetensors.index.json", "Qwen2.5-7B")]
    [InlineData("model.gguf", "model")]                                                  // no folder to go by
    [InlineData("models/tiny/modelled.gguf", "modelled")]
    [InlineData("", "qwen3")]
    [InlineData(null, "qwen3")]
    public void ComesFromTheFile_OrItsFolder(string? path, string expected) => Assert.Equal(expected, ModelName.Of(path, "qwen3"));
}
