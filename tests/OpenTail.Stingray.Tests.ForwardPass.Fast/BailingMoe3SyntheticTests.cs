using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Tests.Core;
using static OpenTail.Stingray.Tests.Core.SyntheticGguf;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// bailingmoe3 (Ling 3.0) on a tiny made-up model with every kind of layer that it has: Kimi Delta Attention, latent attention with a gate per
/// head, a dense first block, and experts chosen by group beside a shared one. That the numbers are right is the golden's task, not this one's.
/// </summary>
public sealed class BailingMoe3SyntheticTests : IDisposable
{
    private const int Emb = 64, Heads = 4, KdaHead = 40, Width = Heads * KdaHead, Kernel = 4, Vocab = 128;
    private const int Rope = 16, Nope = 8, Value = 16, KvRank = 12, QRank = 20, Experts = 8, ExpertDim = 32, DenseDim = 96;
    private static readonly uint[] KvHeads = [0, 0, 1, 0, 1];   // 0: a KDA layer
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ling3_synth_{Guid.NewGuid():N}.gguf");

    public void Dispose() => File.Delete(_path);

    [Theory]
    [InlineData(25)]
    [InlineData(2)]   // fewer tokens than the convolution looks back
    public void APromptInBatches_GivesTheSameAsOneTokenAtATime(int firstBatch)
    {
        Write();
        using var model = GgufModel.Open(_path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        using var backend = new CpuBackend();
        int[] prompt = [.. Enumerable.Range(0, 40).Select(i => (i * 37 + 5) % Vocab)];

        var expected = new float[prompt.Length][];
        using (var single = new Engine.ForwardPass(model, backend, hp))
            for (int i = 0; i < prompt.Length; i++) expected[i] = single.Forward(prompt[i], i).ToArray();
        Assert.True(Worst(expected[38], expected[39]) > 0.01f, "the model says the same whatever it reads");

        using var batched = new Engine.ForwardPass(model, backend, hp);
        for (int round = 0; round < 2; round++)   // the second round starts again: nothing of the first may be left
        {
            float worst = 0f;
            int positions = 0;
            foreach (var (from, to) in new[] { (0, firstBatch), (firstBatch, 39) })
                batched.PrefillWithPerPositionLogits(prompt[from..to], from, (i, logits) => { positions++; worst = MathF.Max(worst, Worst(logits, expected[from + i])); });
            worst = MathF.Max(worst, Worst(batched.Forward(prompt[39], 39), expected[39]));
            Assert.Equal(39, positions);
            Assert.True(worst < 1e-3f, $"round {round}: largest difference {worst}");
            batched.ResetCache();
        }
    }

    private static float Worst(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float worst = 0f;
        for (int i = 0; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
        return worst;
    }

    private void Write()
    {
        var tensors = new List<(string Name, long[] Dims, float[] Data)>();
        var random = new Random(42);
        void Add(string name, float around, float spread, params long[] dims)
        {
            var data = new float[dims.Aggregate(1L, (x, y) => x * y)];
            for (int i = 0; i < data.Length; i++) data[i] = around + spread * (2f * random.NextSingle() - 1f);
            tensors.Add((name, dims, data));
        }

        Add("token_embd.weight", 0f, 1f, Emb, Vocab);
        Add("output_norm.weight", 1f, 0.2f, Emb);
        Add("output.weight", 0f, 0.3f, Emb, Vocab);
        for (int l = 0; l < KvHeads.Length; l++)
        {
            void Layer(string name, params long[] dims) => Add($"blk.{l}.{name}.weight", 0f, 0.3f, dims);
            void Norm(string name, long size) => Add($"blk.{l}.{name}.weight", 1f, 0.2f, size);
            Norm("attn_norm", Emb);
            if (KvHeads[l] == 0)
            {
                foreach (var m in "qkv") { Layer($"attn_{m}", Emb, Width); Layer($"ssm_conv1d_{m}", Kernel, 1, Width); }
                Layer("ssm_f_a", Emb, Width);
                Layer("ssm_beta", Emb, Heads);
                Add($"blk.{l}.ssm_a", 1f, 0.5f, 1, Heads);
                Add($"blk.{l}.ssm_dt.bias", -1f, 1f, Width);
                Layer("ssm_g_a", Emb, Width);
                Norm("ssm_norm", KdaHead);
                Layer("attn_output", Width, Emb);
            }
            else
            {
                Layer("attn_q_a", Emb, QRank);
                Norm("attn_q_a_norm", QRank);
                Layer("attn_q_b", QRank, Heads * (Nope + Rope));
                Layer("attn_kv_a_mqa", Emb, KvRank + Rope);
                Norm("attn_kv_a_norm", KvRank);
                Layer("attn_k_b", Nope, KvRank, Heads);
                Layer("attn_v_b", KvRank, Value, Heads);
                Layer("attn_gate", Emb, Heads);
                Layer("attn_output", Heads * Value, Emb);
            }
            Norm("ffn_norm", Emb);
            if (l == 0)
            {
                Layer("ffn_gate", Emb, DenseDim); Layer("ffn_up", Emb, DenseDim); Layer("ffn_down", DenseDim, Emb);
                continue;
            }
            Layer("ffn_gate_inp", Emb, Experts);
            Add($"blk.{l}.exp_probs_b.bias", 0f, 0.1f, Experts);
            Layer("ffn_gate_exps", Emb, ExpertDim, Experts); Layer("ffn_up_exps", Emb, ExpertDim, Experts); Layer("ffn_down_exps", ExpertDim, Emb, Experts);
            Layer("ffn_gate_shexp", Emb, ExpertDim); Layer("ffn_up_shexp", Emb, ExpertDim); Layer("ffn_down_shexp", ExpertDim, Emb);
        }

        const string A = "bailingmoe3.";
        File.WriteAllBytes(_path, BuildF32(
        [
            KvStr("general.architecture", "bailingmoe3"), KvU32(A + "block_count", (uint)KvHeads.Length), KvU32(A + "context_length", 64),
            KvU32(A + "embedding_length", Emb), KvU32(A + "feed_forward_length", DenseDim), KvU32(A + "vocab_size", Vocab),
            KvU32(A + "attention.head_count", Heads), KvU32Array(A + "attention.head_count_kv", KvHeads),
            KvU32(A + "attention.key_length", KvRank + Rope), KvU32(A + "attention.value_length", Value),
            KvU32(A + "attention.key_length_mla", Nope + Rope), KvU32(A + "attention.value_length_mla", Value),
            KvU32(A + "attention.kv_lora_rank", KvRank), KvU32(A + "attention.q_lora_rank", QRank), KvF32(A + "attention.layer_norm_rms_epsilon", 1e-6f),
            KvU32(A + "rope.dimension_count", Rope), KvF32(A + "rope.freq_base", 10000f), KvU32(A + "ssm.conv_kernel", Kernel),
            KvU32(A + "kda.head_dim", KdaHead), KvBool(A + "kda.safe_gate", true), KvF32(A + "kda.gate_lower_bound", -5f),
            KvU32(A + "leading_dense_block_count", 1), KvU32(A + "expert_count", Experts), KvU32(A + "expert_used_count", 3),
            KvU32(A + "expert_group_count", 4), KvU32(A + "expert_group_used_count", 2), KvU32(A + "expert_gating_func", 2),
            KvU32(A + "expert_feed_forward_length", ExpertDim), KvU32(A + "expert_shared_count", 1), KvU32(A + "expert_shared_feed_forward_length", ExpertDim),
            KvBool(A + "expert_weights_norm", true), KvF32(A + "expert_weights_scale", 2.5f),
        ], tensors));
    }
}
