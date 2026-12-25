using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>What a search model's memory savings must not change, on a made-up <c>bert</c> file: how inputs are batched, and whether the weights stay as they are stored.</summary>
public sealed class TransformerEncoderBatchTests : IDisposable
{
    // 512 x 2048 is over the million weights from which a matrix stays as it is stored.
    private const int Hidden = 512, Inner = 2048, Heads = 8, Words = 64, Longest = 64;
    private readonly string _folder = Directory.CreateTempSubdirectory("encoder-batch-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Fact]
    public void InputsInParts_GiveTheBitsOfEachInputAlone()
    {
        using var model = GgufModel.Open(Write(halves: true));
        using var encoder = TransformerEncoder.LoadGguf(EncoderConfig.FromGguf(model.Metadata, 0), model);
        var inputs = Inputs();
        var alone = inputs.Select(i => encoder.EncodeBatch([i])[0]).ToArray();
        // All together; a part that ends in the middle; one input larger than the limit; every input on its own.
        foreach (int most in new[] { 8192, 70, 30, 1 })
        {
            encoder.MostTokensTogether = most;
            var together = encoder.EncodeBatch(inputs);
            for (int i = 0; i < inputs.Length; i++) Assert.True(alone[i].AsSpan().SequenceEqual(together[i]), $"{most} tokens together, input {i}");
        }
    }

    [Fact]
    public void WeightsAsStored_GiveTheBitsOfWeightsAsFloats()
    {
        float[][] Encode(bool halves)
        {
            using var model = GgufModel.Open(Write(halves));
            using var encoder = TransformerEncoder.LoadGguf(EncoderConfig.FromGguf(model.Metadata, 0), model);
            return encoder.EncodeBatch(Inputs());
        }
        var (stored, floats) = (Encode(halves: true), Encode(halves: false));
        for (int i = 0; i < stored.Length; i++) Assert.True(floats[i].AsSpan().SequenceEqual(stored[i]), $"input {i}");
        Assert.Contains(stored[0], v => v != 0 && float.IsFinite(v));
    }

    private static EncodedInput[] Inputs() =>
        [.. new[] { 40, 7, 23, 64, 1, 30 }.Select((n, i) => new EncodedInput([.. Enumerable.Range(0, n).Select(t => (t * 7 + i * 5) % Words)], new int[n]))];

    /// <summary>One layer whose matrices and word table are halves, or the same values as floats.</summary>
    private string Write(bool halves)
    {
        (string Name, long[] Dims)[] tensors =
        [
            ("token_embd.weight", [Hidden, Words]), ("position_embd.weight", [Hidden, Longest]), ("token_embd_norm.weight", [Hidden]), ("token_embd_norm.bias", [Hidden]),
            ("blk.0.attn_q.weight", [Hidden, Hidden]), ("blk.0.attn_q.bias", [Hidden]), ("blk.0.attn_k.weight", [Hidden, Hidden]), ("blk.0.attn_k.bias", [Hidden]),
            ("blk.0.attn_v.weight", [Hidden, Hidden]), ("blk.0.attn_v.bias", [Hidden]), ("blk.0.attn_output.weight", [Hidden, Hidden]), ("blk.0.attn_output.bias", [Hidden]),
            ("blk.0.attn_output_norm.weight", [Hidden]), ("blk.0.attn_output_norm.bias", [Hidden]),
            ("blk.0.ffn_up.weight", [Hidden, Inner]), ("blk.0.ffn_up.bias", [Inner]), ("blk.0.ffn_down.weight", [Inner, Hidden]), ("blk.0.ffn_down.bias", [Hidden]),
            ("blk.0.layer_output_norm.weight", [Hidden]), ("blk.0.layer_output_norm.bias", [Hidden]),
        ];
        var random = new Random(5);
        var infos = new List<SyntheticGguf.T>();
        using var data = new MemoryStream();
        foreach (var (name, dims) in tensors)
        {
            var values = new Half[dims.Aggregate(1L, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = (Half)((random.NextSingle() - 0.5f) * 0.2f);
            bool half = halves && dims.Length == 2 && name != "position_embd.weight";
            infos.Add(new(name, dims, half ? 1u : 0u, (ulong)data.Length));
            data.Write(half ? MemoryMarshal.AsBytes(values.AsSpan()) : MemoryMarshal.AsBytes(values.Select(v => (float)v).ToArray().AsSpan()));
            while (data.Length % 32 != 0) data.WriteByte(0);
        }
        byte[] file = SyntheticGguf.Build(3,
        [
            SyntheticGguf.KvStr("general.architecture", "bert"), SyntheticGguf.KvU32("bert.embedding_length", Hidden), SyntheticGguf.KvU32("bert.block_count", 1),
            SyntheticGguf.KvU32("bert.attention.head_count", Heads), SyntheticGguf.KvU32("bert.feed_forward_length", Inner), SyntheticGguf.KvU32("bert.context_length", Longest), SyntheticGguf.KvU32("bert.vocab_size", Words),
        ], infos, (int)data.Length);
        data.ToArray().CopyTo(file, file.Length - data.Length);
        string path = Path.Combine(_folder, halves ? "halves.gguf" : "floats.gguf");
        File.WriteAllBytes(path, file);
        return path;
    }
}
