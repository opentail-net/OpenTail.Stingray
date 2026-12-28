namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>Maps the single-picture Wan names used by the Qwen 2.1 VAE to its Diffusers checkpoint names.</summary>
public static class QwenImage21VaeWeights
{
    public static string? DiffusersName(string name)
    {
        var parts = name.Split('.');
        if (parts.Length == 2 && parts[0] is "conv1" or "conv2")
            return (parts[0] == "conv1" ? "quant_conv." : "post_quant_conv.") + parts[1];
        if (parts.Length < 3 || parts[0] is not ("encoder" or "decoder")) return null;
        string side = parts[0];
        if (parts[1] == "conv1") return side + ".conv_in." + string.Join('.', parts[2..]);
        if (parts[1] == "head" && parts.Length >= 4)
            return side + (parts[2] == "0" ? ".norm_out." : ".conv_out.") + string.Join('.', parts[3..]);
        if (parts[1] == "middle" && parts.Length >= 4)
        {
            if (parts[2] == "1") return side + ".mid_block.attentions.0." + string.Join('.', parts[3..]);
            if (parts[2] is "0" or "2")
                return side + ".mid_block.resnets." + (parts[2] == "0" ? "0" : "1") + "." + Residual(parts[3..]);
        }
        if (parts.Length >= 7 && ((side == "encoder" && parts[1] == "downsamples" && parts[3] == "downsamples")
            || (side == "decoder" && parts[1] == "upsamples" && parts[3] == "upsamples")))
        {
            string block = side + (side == "encoder" ? ".down_blocks." : ".up_blocks.") + parts[2];
            if (parts[4] == (side == "encoder" ? "2" : "3"))
                return block + (side == "encoder" ? ".downsampler." : ".upsampler.") + string.Join('.', parts[5..]);
            return block + ".resnets." + parts[4] + "." + Residual(parts[5..]);
        }
        return null;
    }

    private static string Residual(string[] parts)
    {
        if (parts.Length < 2) return "";
        if (parts[0] == "shortcut") return "conv_shortcut." + string.Join('.', parts[1..]);
        if (parts[0] != "residual" || parts.Length < 3) return "";
        string? layer = parts[1] switch { "0" => "norm1", "2" => "conv1", "3" => "norm2", "6" => "conv2", _ => null };
        return layer is null ? "" : layer + "." + string.Join('.', parts[2..]);
    }
}
