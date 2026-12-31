using System.Buffers.Binary;
using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The Hugging Face names of Wan's UMT5 encoder file map to the names the encoder reads (2026-12-31: byte-identical tensors, PNG identical).</summary>
public sealed class UMT5WanNamesTests
{
    [Theory]
    [InlineData("shared.weight", "token_embedding.weight")]
    [InlineData("encoder.final_layer_norm.weight", "norm.weight")]
    [InlineData("encoder.block.0.layer.0.SelfAttention.q.weight", "blocks.0.attn.q.weight")]
    [InlineData("encoder.block.23.layer.0.SelfAttention.o.weight", "blocks.23.attn.o.weight")]
    [InlineData("encoder.block.5.layer.0.SelfAttention.relative_attention_bias.weight", "blocks.5.pos_embedding.embedding.weight")]
    [InlineData("encoder.block.7.layer.0.layer_norm.weight", "blocks.7.norm1.weight")]
    [InlineData("encoder.block.7.layer.1.layer_norm.weight", "blocks.7.norm2.weight")]
    [InlineData("encoder.block.2.layer.1.DenseReluDense.wi_0.weight", "blocks.2.ffn.gate.0.weight")]
    [InlineData("encoder.block.2.layer.1.DenseReluDense.wi_1.weight", "blocks.2.ffn.fc1.weight")]
    [InlineData("encoder.block.2.layer.1.DenseReluDense.wo.weight", "blocks.2.ffn.fc2.weight")]
    public void HuggingFaceNames_MapToTheWanNames(string huggingFace, string wan) =>
        Assert.Equal(wan, UMT5Encoder.WanNameOf(huggingFace));

    [Theory]
    [InlineData("lm_head.weight")]
    [InlineData("encoder.block.0.layer.0.SelfAttention.q.bias")]
    [InlineData("encoder.block.x.layer.0.SelfAttention.q.weight")]
    [InlineData("decoder.block.0.layer.0.SelfAttention.q.weight")]
    [InlineData("encoder.block.0")]
    public void OtherNames_AreNotMapped(string name) => Assert.Null(UMT5Encoder.WanNameOf(name));

    [Fact]
    public void AddAlias_ReadsTheSameBytesUnderTheOtherName()
    {
        string path = Path.Combine(Path.GetTempPath(), "umt5-alias-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            float[] values = [1.5f, -2f, 0.25f, 4f];
            byte[] data = new byte[values.Length * sizeof(float)];
            for (int i = 0; i < values.Length; i++) BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(i * 4), values[i]);
            string header = "{\"shared.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0," + data.Length + "]}}";
            byte[] headerBytes = Encoding.UTF8.GetBytes(header);
            using (var stream = File.Create(path))
            {
                Span<byte> length = stackalloc byte[8];
                BinaryPrimitives.WriteUInt64LittleEndian(length, (ulong)headerBytes.Length);
                stream.Write(length);
                stream.Write(headerBytes);
                stream.Write(data);
            }

            using var file = SafetensorsLoader.Open(path);
            Assert.False(file.Contains("token_embedding.weight"));
            file.AddAlias("token_embedding.weight", "shared.weight");

            Assert.True(file.Contains("token_embedding.weight"));
            Assert.Equal(values, file.ReadF32("token_embedding.weight"));
            Assert.Equal(file.GetShape("shared.weight"), file.GetShape("token_embedding.weight"));
            file.AddAlias("token_embedding.weight", "missing.weight");   // an existing alias is kept, and a missing name adds nothing
            Assert.Equal(values, file.ReadF32("token_embedding.weight"));
        }
        finally
        {
            try { File.Delete(path); } catch (IOException) { }
        }
    }
}
