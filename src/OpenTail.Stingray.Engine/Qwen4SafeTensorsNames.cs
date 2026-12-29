namespace OpenTail.Stingray.Engine;

internal enum Qwen4TensorTransform
{
    None, AddOne, NegativeExp, ValueRows, QkvRows, ValueColumns, ConvChannels
}

internal sealed record Qwen4TensorMapping(string Source, string Target, Qwen4TensorTransform Transform,
    int FirstRow = 0, int RowCount = 0);

/// <summary>Maps the Qwen4 MoE text checkpoint names to the runtime's GGUF tensor names.</summary>
internal static class Qwen4SafeTensorsNames
{
    private static readonly Dictionary<string, string> LayerNames = new(StringComparer.Ordinal)
    {
        ["attn_hyper_connection.hc_norm.weight"] = "hc_attn_norm.weight",
        ["attn_hyper_connection.input_mix_weight_down.weight"] = "hc_attn_down.weight",
        ["attn_hyper_connection.input_mix_weight_up.weight"] = "hc_attn_up.weight",
        ["attn_hyper_connection.block_inject_weight.weight"] = "hc_attn_inject.weight",
        ["mlp_hyper_connection.hc_norm.weight"] = "hc_ffn_norm.weight",
        ["mlp_hyper_connection.input_mix_weight_down.weight"] = "hc_ffn_down.weight",
        ["mlp_hyper_connection.input_mix_weight_up.weight"] = "hc_ffn_up.weight",
        ["mlp_hyper_connection.block_inject_weight.weight"] = "hc_ffn_inject.weight",
        ["linear_attn.A_log"] = "ssm_a",
        ["linear_attn.dt_bias"] = "ssm_dt.bias",
        ["linear_attn.conv1d.weight"] = "ssm_conv1d.weight",
        ["linear_attn.in_proj_qkv.weight"] = "attn_qkv.weight",
        ["linear_attn.in_proj_z.weight"] = "attn_gate.weight",
        ["linear_attn.in_proj_b.weight"] = "ssm_beta.weight",
        ["linear_attn.in_proj_a.weight"] = "ssm_alpha.weight",
        ["linear_attn.norm.weight"] = "ssm_norm.weight",
        ["linear_attn.out_proj.weight"] = "ssm_out.weight",
        ["self_attn.q_proj.weight"] = "attn_q.weight",
        ["self_attn.k_proj.weight"] = "attn_k.weight",
        ["self_attn.v_proj.weight"] = "attn_v.weight",
        ["self_attn.o_proj.weight"] = "attn_output.weight",
        ["self_attn.q_norm.weight"] = "attn_q_norm.weight",
        ["self_attn.k_norm.weight"] = "attn_k_norm.weight",
        ["self_attn.indexer.q_layernorm.weight"] = "indexer.q_norm.weight",
        ["self_attn.indexer.k_layernorm.weight"] = "indexer.k_norm.weight",
        ["mlp.gate.weight"] = "ffn_gate_inp.weight",
        ["mlp.experts.gate_up_proj"] = "ffn_gate_up_exps.weight",
        ["mlp.experts.down_proj"] = "ffn_down_exps.weight",
        ["mlp.shared_expert_gate.weight"] = "ffn_gate_inp_shexp.weight",
        ["mlp.shared_expert.gate_proj.weight"] = "ffn_gate_shexp.weight",
        ["mlp.shared_expert.up_proj.weight"] = "ffn_up_shexp.weight",
        ["mlp.shared_expert.down_proj.weight"] = "ffn_down_shexp.weight",
        ["ple.key_proj.weight"] = "ple_key.weight",
        ["ple.value_proj.weight"] = "ple_value.weight",
        ["ple.norm_key.weight"] = "ple_norm_key.weight",
        ["ple.norm_query.weight"] = "ple_norm_query.weight",
        ["ple.norm_conv.weight"] = "ple_norm_conv.weight",
        ["ple.conv1d.weight"] = "ple_conv1d.weight",
    };

    public static IReadOnlyList<Qwen4TensorMapping> Map(string name, int indexerRows)
    {
        string? global = name switch
        {
            "lm_head.weight" => "output.weight",
            "model.language_model.embed_tokens.weight" => "token_embd.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight" => "output_hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight" => "output_hc_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight" => "output_hc_up.weight",
            _ => null,
        };
        if (global is not null)
            return [new(name, global, name.EndsWith("hc_norm.weight", StringComparison.Ordinal) ? Qwen4TensorTransform.AddOne : Qwen4TensorTransform.None)];
        const string prefix = "model.language_model.layers.";
        if (!name.StartsWith(prefix, StringComparison.Ordinal)) return [];
        int dot = name.IndexOf('.', prefix.Length);
        if (dot < 0 || !int.TryParse(name.AsSpan(prefix.Length, dot - prefix.Length), out int layer) || layer < 0) return [];
        string tail = name[(dot + 1)..], target = "blk." + layer + ".";
        if (tail == "self_attn.indexer.index_qk_proj.weight")
        {
            if (indexerRows <= 0) throw new ArgumentOutOfRangeException(nameof(indexerRows));
            return [new(name, target + "indexer.q_proj.weight", Qwen4TensorTransform.None, 0, indexerRows),
                new(name, target + "indexer.k_proj.weight", Qwen4TensorTransform.None, indexerRows, -1)];
        }
        if (!LayerNames.TryGetValue(tail, out string? canonical)) return [];
        var transform = tail switch
        {
            "linear_attn.A_log" => Qwen4TensorTransform.NegativeExp,
            "linear_attn.in_proj_qkv.weight" => Qwen4TensorTransform.QkvRows,
            "linear_attn.in_proj_z.weight" or "linear_attn.in_proj_b.weight" or "linear_attn.in_proj_a.weight"
                or "linear_attn.dt_bias" => Qwen4TensorTransform.ValueRows,
            "linear_attn.out_proj.weight" => Qwen4TensorTransform.ValueColumns,
            "linear_attn.conv1d.weight" => Qwen4TensorTransform.ConvChannels,
            "ple.norm_key.weight" or "ple.norm_query.weight" or "ple.norm_conv.weight" => Qwen4TensorTransform.AddOne,
            _ when tail.EndsWith("norm.weight", StringComparison.Ordinal) && tail != "linear_attn.norm.weight"
                => Qwen4TensorTransform.AddOne,
            _ => Qwen4TensorTransform.None,
        };
        return [new(name, target + canonical, transform)];
    }
}
