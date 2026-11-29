using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

// Regression for the external-cache prefill (PrefillWithCache -> ForwardCore) on a bailingmoe2-shaped MoE model:
// a leading dense block, group-limited routing (so batched prefill is unsupported and the sequential path runs),
// and partial RoPE (rope.dimension_count below the head size) with QK norm, as the Ring-mini checkpoint has.
// Before the fix, ForwardCore sent the dense leading layer through MoeFfn (an access violation on the real
// checkpoint) and rotated the full head width (different logits). The check is that the external-cache logits
// equal the token-by-token decode logits. The logits must be non-empty and non-zero, so the comparison cannot
// pass vacuously.
public sealed class BailingMoe2LeadingDenseSyntheticTests : IDisposable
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
    public void ExternalCachePrefill_MatchesDecode_OnLeadingDenseMoeWithPartialRope()
    {
        const int embedDim = 32;
        const int numHeads = 4;
        const int numKvHeads = 2;
        const int headDim = 16;
        const int ropeDim = 8;
        const int ffnDense = 48;
        const int ffnExpert = 24;
        const int numExperts = 8;
        const int numExpertsUsed = 2;
        const int numGroups = 4;
        const int groupsUsed = 2;
        const int vocab = 32;
        const int numLayers = 3; // layer 0 dense (leading block), layers 1 and 2 MoE
        int qDim = numHeads * headDim;
        int kvDim = numKvHeads * headDim;
        int[] tokens = [3, 17, 5, 28, 9, 11, 2, 30];

        string path = Path.Combine(Path.GetTempPath(), $"bailingmoe2_leaddense_{Guid.NewGuid():N}.gguf");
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
        AddTensor("output.weight", [embedDim, vocab]);

        for (int i = 0; i < numLayers; i++)
        {
            AddTensor($"blk.{i}.attn_norm.weight", [embedDim]);
            AddTensor($"blk.{i}.attn_q.weight", [embedDim, qDim]);
            AddTensor($"blk.{i}.attn_k.weight", [embedDim, kvDim]);
            AddTensor($"blk.{i}.attn_v.weight", [embedDim, kvDim]);
            AddTensor($"blk.{i}.attn_q_norm.weight", [headDim]);
            AddTensor($"blk.{i}.attn_k_norm.weight", [headDim]);
            AddTensor($"blk.{i}.attn_output.weight", [qDim, embedDim]);
            AddTensor($"blk.{i}.ffn_norm.weight", [embedDim]);
            if (i == 0)
            {
                AddTensor($"blk.{i}.ffn_gate.weight", [embedDim, ffnDense]);
                AddTensor($"blk.{i}.ffn_up.weight", [embedDim, ffnDense]);
                AddTensor($"blk.{i}.ffn_down.weight", [ffnDense, embedDim]);
            }
            else
            {
                AddTensor($"blk.{i}.ffn_gate_inp.weight", [embedDim, numExperts]);
                AddTensor($"blk.{i}.exp_probs_b.bias", [numExperts]);
                AddTensor($"blk.{i}.ffn_gate_exps.weight", [embedDim, ffnExpert, numExperts]);
                AddTensor($"blk.{i}.ffn_up_exps.weight", [embedDim, ffnExpert, numExperts]);
                AddTensor($"blk.{i}.ffn_down_exps.weight", [ffnExpert, embedDim, numExperts]);
                AddTensor($"blk.{i}.ffn_gate_shexp.weight", [embedDim, ffnExpert]);
                AddTensor($"blk.{i}.ffn_up_shexp.weight", [embedDim, ffnExpert]);
                AddTensor($"blk.{i}.ffn_down_shexp.weight", [ffnExpert, embedDim]);
            }
        }

        var metadata = new Dictionary<string, object>
        {
            ["general.architecture"] = "bailingmoe2",
            ["bailingmoe2.block_count"] = (uint)numLayers,
            ["bailingmoe2.context_length"] = (uint)64,
            ["bailingmoe2.vocab_size"] = (uint)vocab,
            ["bailingmoe2.embedding_length"] = (uint)embedDim,
            ["bailingmoe2.feed_forward_length"] = (uint)ffnDense,
            ["bailingmoe2.attention.head_count"] = (uint)numHeads,
            ["bailingmoe2.attention.head_count_kv"] = (uint)numKvHeads,
            ["bailingmoe2.attention.key_length"] = (uint)headDim,
            ["bailingmoe2.attention.value_length"] = (uint)headDim,
            ["bailingmoe2.attention.layer_norm_rms_epsilon"] = 1e-6f,
            ["bailingmoe2.rope.dimension_count"] = (uint)ropeDim,
            ["bailingmoe2.rope.freq_base"] = 10000f,
            ["bailingmoe2.leading_dense_block_count"] = (uint)1,
            ["bailingmoe2.expert_count"] = (uint)numExperts,
            ["bailingmoe2.expert_used_count"] = (uint)numExpertsUsed,
            ["bailingmoe2.expert_feed_forward_length"] = (uint)ffnExpert,
            ["bailingmoe2.expert_shared_feed_forward_length"] = (uint)ffnExpert,
            ["bailingmoe2.expert_group_count"] = (uint)numGroups,
            ["bailingmoe2.expert_group_used_count"] = (uint)groupsUsed,
        };

        WriteGgufFile(path, metadata, tensors);

        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        Assert.True(hp.IsMoE);
        Assert.Equal(1, hp.LeadingDenseBlockCount);
        Assert.True(hp.GroupLimitedMoeRouting);
        Assert.True(hp.RopeDim < hp.HeadDim, "the fixture must exercise partial RoPE");
        Assert.Equal(vocab, hp.VocabSize);

        using var backend = new CpuBackend();

        // External-cache admission: PrefillWithCache -> PrefillWithCacheSequential -> ForwardCore.
        float[] viaCache;
        using (var fwd = new Engine.ForwardPass(model, backend, hp))
        using (var cache = fwd.CreateCache())
            viaCache = fwd.PrefillWithCache(tokens, cache).ToArray();

        // Token-by-token decode path: the reference for this comparison.
        float[] viaDecode;
        using (var fwd = new Engine.ForwardPass(model, backend, hp))
        {
            ReadOnlySpan<float> last = default;
            for (int i = 0; i < tokens.Length; i++) last = fwd.Forward(tokens[i], i);
            viaDecode = last.ToArray();
        }

        Assert.Equal(vocab, viaDecode.Length);
        Assert.Equal(vocab, viaCache.Length);
        Assert.True(viaDecode.Any(v => v != 0f), "the decode logits are all zero: the comparison would be vacuous");
        double maxAbs = 0;
        for (int i = 0; i < viaDecode.Length; i++)
            maxAbs = Math.Max(maxAbs, Math.Abs((double)viaCache[i] - viaDecode[i]));
        Assert.True(maxAbs <= 1e-5,
            $"external-cache prefill differs from the decode path: max |diff| = {maxAbs:E3}");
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