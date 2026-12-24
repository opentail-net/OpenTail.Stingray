using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Diffusion;

/// <summary>What an add-on file (LoRA) has for one layer: two thin matrices whose product, times <paramref name="Scale"/>, is added to the layer's weight.</summary>
internal sealed partial record LoraPart(SafetensorsLoader File, string Layer, string Down, string Up, float Scale, int Rank)
{
    private static readonly (string Down, string Up)[] Endings =
        [(".lora_down.weight", ".lora_up.weight"), (".lora_A.weight", ".lora_B.weight"), ("_lora.down.weight", "_lora.up.weight"), (".lora.down.weight", ".lora.up.weight")];

    /// <summary>The layer's name in the one form that the models' names are brought to as well: "unet_", "te_" or "te2_", then the name with underscores.</summary>
    public string PlainName => Plain(Layer);

    /// <summary>A name of the network (not of a text encoder) in the form of <see cref="PlainName"/>.</summary>
    public static string PlainNetworkName(string layer) => "unet_" + layer.Replace('.', '_');

    /// <summary>Opens an add-on and lists its parts. The caller disposes the file.</summary>
    public static List<LoraPart> Open(LoraFile lora, out SafetensorsLoader file)
    {
        string name = Path.GetFileName(lora.Path);
        if (!System.IO.File.Exists(lora.Path)) throw new FileNotFoundException($"LoRA not found: {lora.Path}", lora.Path);
        var opened = SafetensorsLoader.Open(lora.Path);
        try
        {
            if (opened.TensorNames.FirstOrDefault(OtherKind().IsMatch) is { } other)
                throw new NotSupportedException($"{name} is a kind of add-on that is not supported (it has {other}). Only plain LoRA is.");
            var parts = new List<LoraPart>();
            foreach (string down in opened.TensorNames)
            {
                var (downEnd, upEnd) = Endings.FirstOrDefault(e => down.EndsWith(e.Down, StringComparison.Ordinal));
                if (downEnd is null) continue;
                string layer = down[..^downEnd.Length], up = layer + upEnd, alpha = layer + ".alpha";
                if (!opened.Contains(up)) throw new InvalidDataException($"{name} is damaged: it has {down} but not {up}.");
                int rank = opened.GetShape(down)[0];
                parts.Add(new(opened, layer, down, up, lora.Strength * (opened.Contains(alpha) ? opened.ReadF32(alpha)[0] / rank : 1f), rank));
            }
            if (parts.Count == 0) throw new InvalidDataException($"{name} is not a LoRA: it has no lora_down or lora_A weights.");
            file = opened;
            return parts;
        }
        catch
        {
            opened.Dispose();
            throw;
        }
    }

    /// <summary>Refuses an add-on of which some parts have no place in the model.</summary>
    public static void RequireAll(LoraFile lora, int used, int parts)
    {
        string name = Path.GetFileName(lora.Path);
        if (used == 0) throw new InvalidDataException($"{name} was made for another model: none of its {parts} parts has a place in this one.");
        if (used < parts) throw new InvalidDataException($"{name} does not fit this model: only {used} of its {parts} parts have a place in it.");
    }

    /// <summary>LoHa, LoKr, OFT, DoRA and the three-part form for convolutions.</summary>
    [GeneratedRegex(@"\.(hada_|lokr_|oft_|dora_scale|lora_mid|lora_magnitude_vector)")]
    private static partial Regex OtherKind();

    private static string Plain(string layer)
    {
        foreach (var (start, plain) in ((string, string)[])[("lora_", ""), ("base_model.model.", "unet_"), ("model.diffusion_model.", "unet_"), ("diffusion_model.", "unet_"),
                     ("text_encoder_2.", "te2_"), ("text_encoder.", "te_"), ("unet.", "unet_"), ("transformer.", "unet_")])
            if (layer.StartsWith(start, StringComparison.Ordinal)) { layer = plain + layer[start.Length..]; break; }
        if (layer.Contains(".processor.", StringComparison.Ordinal)) // The oldest form of Diffusers.
            layer = layer.Replace(".processor.", ".", StringComparison.Ordinal) + (layer.EndsWith("to_out", StringComparison.Ordinal) ? "_0" : "");
        return layer.Replace('.', '_');
    }
}
