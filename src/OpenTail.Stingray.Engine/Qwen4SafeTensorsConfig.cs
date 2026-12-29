using System.Text.Json;

namespace OpenTail.Stingray.Engine;

/// <summary>Translates the Qwen4 MoE Hugging Face text configuration to the runtime metadata keys.</summary>
internal static class Qwen4SafeTensorsConfig
{
    public static IReadOnlyDictionary<string, object> Read(JsonElement root, ulong[] multipliers, uint[] offsets, uint[] vocabSizes)
    {
        if (root.GetProperty("model_type").GetString() != "qwen4_moe")
            throw new NotSupportedException("Expected a qwen4_moe checkpoint.");
        JsonElement t = root.GetProperty("text_config");
        int I(string key) => t.GetProperty(key).GetInt32();
        float F(string key) => t.GetProperty(key).GetSingle();
        int layers = I("num_hidden_layers"), heads = I("num_attention_heads"), headDim = I("head_dim");
        int keyHeads = I("linear_num_key_heads"), valueHeads = I("linear_num_value_heads");
        int keyDim = I("linear_key_head_dim"), valueDim = I("linear_value_head_dim");
        if (layers <= 0 || heads <= 0 || headDim <= 0 || keyHeads <= 0 || valueHeads % keyHeads != 0 || keyDim != valueDim)
            throw new NotSupportedException("Unsupported Qwen4 attention dimensions.");
        int ngram = I("ngram_size"), perNgram = I("heads_per_ngram");
        int pleHeads = checked((ngram - 1) * perNgram);
        if (pleHeads <= 0 || offsets.Length != pleHeads || vocabSizes.Length != pleHeads
            || I("ple_embed_dim") % pleHeads != 0 || multipliers.Length < ngram)
            throw new NotSupportedException("Invalid Qwen4 PLE hash constants or dimensions.");
        string[] types = t.GetProperty("layer_types").EnumerateArray().Select(v => v.GetString() ?? "").ToArray();
        if (types.Length != layers || types.Any(s => s is not ("linear_attention" or "full_attention")))
            throw new NotSupportedException("Unsupported Qwen4 layer types.");
        var rope = t.GetProperty("rope_parameters");
        int ratio = I("indexer_compress_ratio");
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            ["general.architecture"] = Qwen4ExpArchitecture.ArchitectureId,
            ["qwen4exp.block_count"] = layers,
            ["qwen4exp.embedding_length"] = I("hidden_size"),
            ["qwen4exp.vocab_size"] = I("vocab_size"),
            ["qwen4exp.context_length"] = I("max_position_embeddings"),
            ["qwen4exp.attention.head_count"] = heads,
            ["qwen4exp.attention.head_count_kv"] = I("num_key_value_heads"),
            ["qwen4exp.attention.key_length"] = headDim,
            ["qwen4exp.attention.layer_norm_rms_epsilon"] = F("rms_norm_eps"),
            ["qwen4exp.attention.recurrent_layers"] = types.Select(s => s == "linear_attention").ToArray(),
            ["qwen4exp.attention.compress_ratios"] = types.Select(s => s == "linear_attention" ? 0 : ratio).ToArray(),
            ["qwen4exp.attention.indexer.head_count"] = I("indexer_n_heads"),
            ["qwen4exp.attention.indexer.key_length"] = I("indexer_head_dim"),
            ["qwen4exp.attention.indexer.top_k"] = I("indexer_budget"),
            ["qwen4exp.full_attention_interval"] = I("full_attention_interval"),
            ["qwen4exp.ssm.conv_kernel"] = I("linear_conv_kernel_dim"),
            ["qwen4exp.ssm.inner_size"] = checked(valueHeads * valueDim),
            ["qwen4exp.ssm.state_size"] = keyDim,
            ["qwen4exp.ssm.time_step_rank"] = valueHeads,
            ["qwen4exp.ssm.group_count"] = keyHeads,
            ["qwen4exp.hyper_connection.count"] = I("hc_count"),
            ["qwen4exp.hyper_connection.low_rank"] = I("hc_lowrank"),
            ["qwen4exp.expert_count"] = I("num_experts"),
            ["qwen4exp.expert_used_count"] = I("num_experts_per_tok"),
            ["qwen4exp.expert_feed_forward_length"] = I("moe_intermediate_size"),
            ["qwen4exp.expert_shared_feed_forward_length"] = I("shared_expert_intermediate_size"),
            ["qwen4exp.rope.dimension_count"] = (int)(headDim * rope.GetProperty("partial_rotary_factor").GetSingle()),
            ["qwen4exp.rope.freq_base"] = rope.GetProperty("rope_theta").GetSingle(),
            ["qwen4exp.rope.dimension_sections"] = rope.GetProperty("mrope_section").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
            ["qwen4exp.ple.layers"] = t.GetProperty("ple_layer_ids").EnumerateArray().Select(v => v.GetInt32() - 1).ToArray(),
            ["qwen4exp.ple.ngram_size"] = ngram,
            ["qwen4exp.ple.heads_per_ngram"] = perNgram,
            ["qwen4exp.ple.conv_kernel"] = I("ple_conv_kernel_size"),
            ["qwen4exp.ple.eos_token_id"] = I("eos_token_id"),
            ["qwen4exp.ple.image_token_id"] = root.GetProperty("image_token_id").GetInt32(),
            ["qwen4exp.embedding_length_per_layer_input"] = I("ple_embed_dim") / pleHeads,
            ["qwen4exp.ple.layer_multipliers"] = multipliers,
            ["qwen4exp.ple.head_offsets"] = offsets,
            ["qwen4exp.ple.head_vocab_sizes"] = vocabSizes,
        };
    }
}
