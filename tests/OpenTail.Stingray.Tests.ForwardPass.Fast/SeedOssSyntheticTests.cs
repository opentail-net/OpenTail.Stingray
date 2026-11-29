using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

// seed_oss (Seed-OSS-36B) on a synthetic GGUF: decoupled head width (80 query heads of 128 in the real model, 4 of 16 here),
// biased QKV, NEOX RoPE, the post-attention norm used as the FFN pre-norm, and an untied output head. Checks what a
// synthetic model can check: the descriptor's semantics reach the hyperparameters, the logits are non-zero and have the
// vocabulary length, and batched prefill agrees with token-by-token decode. The reference check is the llama.cpp golden
// (docs/2-coverage/2026-11-30-seed-oss-port-plan.md, step 6), not this test.
public sealed class SeedOssSyntheticTests : IDisposable
{
    private readonly List<string> _tempFiles = [];

    public void Dispose()
    {
        foreach (var f in _tempFiles)
        {
            try { File.Delete(f); } catch (IOException) { }
        }
    }

    [Fact]
    public void SeedOss_DescriptorSemantics_AndPrefillMatchesDecode()
    {
        const int embedDim = 32;
        const int numHeads = 4;
        const int numKvHeads = 2;
        const int headDim = 16;       // key_length: the query width (4 * 16 = 64) differs from embedDim, as in the real model
        const int ffn = 48;
        const int vocab = 32;
        const int numLayers = 2;
        int qDim = numHeads * headDim;
        int kvDim = numKvHeads * headDim;
        int[] tokens = [3, 17, 5, 28, 9, 11, 2, 30];

        string path = Path.Combine(Path.GetTempPath(), $"seed_oss_{Guid.NewGuid():N}.gguf");
        _tempFiles.Add(path);

        var tensors = new Dictionary<string, (long[] shape, DType dtype, byte[] data)>();

        void AddTensor(string name, long[] shape, float fill = 0.5f)
        {
            long total = 1;
            foreach (var s in shape) total *= s;
            var floats = new float[total];
            for (int i = 0; i < total; i++) floats[i] = fill * MathF.Sin(i + 1);
            var bytes = new byte[total * 4];
            Buffer.BlockCopy(floats, 0, bytes, 0, bytes.Length);
            tensors[name] = (shape, DType.Float32, bytes);
        }

        AddTensor("token_embd.weight", [embedDim, vocab]);
        AddTensor("output_norm.weight", [embedDim]);
        AddTensor("output.weight", [embedDim, vocab]);     // untied head, as in the checkpoint

        for (int i = 0; i < numLayers; i++)
        {
            AddTensor($"blk.{i}.attn_norm.weight", [embedDim]);
            AddTensor($"blk.{i}.attn_q.weight", [embedDim, qDim]);
            AddTensor($"blk.{i}.attn_q.bias", [qDim]);
            AddTensor($"blk.{i}.attn_k.weight", [embedDim, kvDim]);
            AddTensor($"blk.{i}.attn_k.bias", [kvDim]);
            AddTensor($"blk.{i}.attn_v.weight", [embedDim, kvDim]);
            AddTensor($"blk.{i}.attn_v.bias", [kvDim]);
            AddTensor($"blk.{i}.attn_output.weight", [qDim, embedDim]);
            AddTensor($"blk.{i}.post_attention_norm.weight", [embedDim]);
            AddTensor($"blk.{i}.ffn_gate.weight", [embedDim, ffn]);
            AddTensor($"blk.{i}.ffn_up.weight", [embedDim, ffn]);
            AddTensor($"blk.{i}.ffn_down.weight", [ffn, embedDim]);
        }

        var metadata = new Dictionary<string, object>
        {
            ["general.architecture"] = "seed_oss",
            ["seed_oss.block_count"] = (uint)numLayers,
            ["seed_oss.context_length"] = (uint)64,
            ["seed_oss.vocab_size"] = (uint)vocab,
            ["seed_oss.embedding_length"] = (uint)embedDim,
            ["seed_oss.feed_forward_length"] = (uint)ffn,
            ["seed_oss.attention.head_count"] = (uint)numHeads,
            ["seed_oss.attention.head_count_kv"] = (uint)numKvHeads,
            ["seed_oss.attention.key_length"] = (uint)headDim,
            ["seed_oss.attention.value_length"] = (uint)headDim,
            ["seed_oss.attention.layer_norm_rms_epsilon"] = 1e-6f,
            ["seed_oss.rope.dimension_count"] = (uint)headDim,
            ["seed_oss.rope.freq_base"] = 10000000f,
        };

        WriteGgufFile(path, metadata, tensors);

        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        Assert.True(hp.IsNeoxRope, "the seed_oss descriptor declares NEOX RoPE");
        Assert.True(hp.PostAttnNormIsFfnNorm, "the post-attention norm is the FFN pre-norm");
        Assert.False(hp.HasPostAttnNorm, "no separate post-attention-output norm");
        Assert.Equal(headDim, hp.HeadDim);
        Assert.Equal(numHeads, hp.NumHeads);
        Assert.Equal(numKvHeads, hp.NumKvHeads);
        Assert.Equal(vocab, hp.VocabSize);

        using var backend = new CpuBackend();

        float[] viaPrefill;
        using (var fwd = new Engine.ForwardPass(model, backend, hp))
            viaPrefill = fwd.Prefill(tokens, 0).ToArray();

        float[] viaDecode;
        using (var fwd = new Engine.ForwardPass(model, backend, hp))
        {
            ReadOnlySpan<float> last = default;
            for (int i = 0; i < tokens.Length; i++) last = fwd.Forward(tokens[i], i);
            viaDecode = last.ToArray();
        }

        Assert.Equal(vocab, viaPrefill.Length);
        Assert.Equal(vocab, viaDecode.Length);
        Assert.True(viaDecode.Any(v => v != 0f), "the decode logits are all zero: the comparison would be vacuous");
        double maxAbs = 0;
        for (int i = 0; i < viaDecode.Length; i++)
            maxAbs = Math.Max(maxAbs, Math.Abs((double)viaPrefill[i] - viaDecode[i]));
        Assert.True(maxAbs <= 1e-5, $"batched prefill differs from token-by-token decode: max |diff| = {maxAbs:E3}");
    }

    private static void WriteGgufFile(
        string path,
        Dictionary<string, object> metadata,
        Dictionary<string, (long[] shape, DType dtype, byte[] data)> tensors)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        writer.Write((byte)'G');
        writer.Write((byte)'G');
        writer.Write((byte)'U');
        writer.Write((byte)'F');
        writer.Write((uint)3);
        writer.Write((ulong)tensors.Count);
        writer.Write((ulong)metadata.Count);

        foreach (var (key, value) in metadata)
        {
            WriteGgufString(writer, key);
            WriteGgufValue(writer, value);
        }

        long runningOffset = 0;
        var tensorOffsets = new Dictionary<string, ulong>();
        foreach (var (name, (_, _, data)) in tensors)
        {
            if (runningOffset % 32 != 0) runningOffset += 32 - (runningOffset % 32);
            tensorOffsets[name] = (ulong)runningOffset;
            runningOffset += data.Length;
        }

        foreach (var (name, (shape, dtype, _)) in tensors)
        {
            WriteGgufString(writer, name);
            writer.Write((uint)shape.Length);
            for (int d = 0; d < shape.Length; d++) writer.Write((ulong)shape[d]);
            writer.Write((uint)dtype);
            writer.Write(tensorOffsets[name]);
        }

        long currentPos = stream.Position;
        int pad = (int)((32 - (currentPos % 32)) % 32);
        for (int i = 0; i < pad; i++) writer.Write((byte)0);

        long dataBase = stream.Position;
        foreach (var (name, (_, _, data)) in tensors)
        {
            long targetPos = dataBase + (long)tensorOffsets[name];
            while (stream.Position < targetPos) writer.Write((byte)0);
            writer.Write(data);
        }
    }

    private static void WriteGgufString(BinaryWriter writer, string s)
    {
        byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(s);
        writer.Write((ulong)utf8.Length);
        writer.Write(utf8);
    }

    private static void WriteGgufValue(BinaryWriter writer, object value)
    {
        switch (value)
        {
            case uint u32:
                writer.Write((uint)4);
                writer.Write(u32);
                break;
            case float f32:
                writer.Write((uint)6);
                writer.Write(f32);
                break;
            case string s:
                writer.Write((uint)8);
                WriteGgufString(writer, s);
                break;
            default:
                throw new NotSupportedException($"Value type {value.GetType()} not supported in synthetic writer.");
        }
    }
}
