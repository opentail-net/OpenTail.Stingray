using System.Globalization;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion;

/// <summary>An add-on file (LoRA) and how strongly it counts.</summary>
public sealed record LoraFile(string Path, float Strength = 1f)
{
    /// <summary>"file.safetensors" or "file.safetensors:0.8".</summary>
    public static LoraFile Parse(string text)
    {
        int colon = text.LastIndexOf(':');
        return colon > 0 && float.TryParse(text.AsSpan(colon + 1), NumberStyles.Float, CultureInfo.InvariantCulture, out float strength) && float.IsFinite(strength)
            ? new(text[..colon], strength) : new(text);
    }
}

/// <summary>
/// A Stable Diffusion 1.5 or SDXL checkpoint with add-ons (LoRA) worked into its weights: each weight that an add-on changes is computed when it is read, so nothing
/// is kept twice. An add-on holds, for some of the matrices and convolutions, two thin matrices whose product is added. Three ways of naming them are known: after the
/// checkpoint's own names (Kohya for SDXL), after those of Diffusers in the same form (Kohya for SD 1.5), and those of Diffusers with dots.
/// </summary>
public sealed partial class LoraWeights : IWeightLoader
{
    /// <summary>One pair. It changes <see cref="Rows"/> rows of the weight from <see cref="FirstRow"/> on.</summary>
    private sealed record Pair(SafetensorsLoader File, string Down, string Up, float Scale, int Rank, int FirstRow, int Rows);

    private static readonly (string Down, string Up)[] Endings =
        [(".lora_down.weight", ".lora_up.weight"), (".lora_A.weight", ".lora_B.weight"), ("_lora.down.weight", "_lora.up.weight"), (".lora.down.weight", ".lora.up.weight")];

    private readonly SafetensorsLoader _checkpoint;
    private readonly List<SafetensorsLoader> _files = [];
    private readonly Dictionary<string, List<Pair>> _pairs = new(StringComparer.Ordinal);

    /// <param name="checkpoint">Disposed with this object.</param>
    /// <param name="loras">At least one; read until this object is disposed.</param>
    public LoraWeights(SafetensorsLoader checkpoint, IReadOnlyList<LoraFile> loras)
    {
        _checkpoint = checkpoint;
        var places = Places(checkpoint.TensorNames);
        try
        {
            foreach (var lora in loras) Add(lora, places);
        }
        catch
        {
            foreach (var file in _files) file.Dispose();
            throw;
        }
    }

    /// <summary>Opens a checkpoint, with its add-ons when there are any.</summary>
    internal static IWeightLoader OpenCheckpoint(string path, IReadOnlyList<LoraFile>? loras)
    {
        bool gguf = path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
        if (loras is null or []) return gguf ? GgufWeightLoader.Open(path) : SafetensorsLoader.Open(path);
        if (gguf) throw new NotSupportedException($"A LoRA needs the model as a .safetensors file, not {Path.GetFileName(path)}.");
        var checkpoint = SafetensorsLoader.Open(path);
        try { return new LoraWeights(checkpoint, loras); }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    private void Add(LoraFile lora, Dictionary<string, (string Weight, int Part)> places)
    {
        string name = Path.GetFileName(lora.Path);
        if (!File.Exists(lora.Path)) throw new FileNotFoundException($"LoRA not found: {lora.Path}", lora.Path);
        var file = SafetensorsLoader.Open(lora.Path);
        _files.Add(file);
        if (file.TensorNames.FirstOrDefault(OtherKind().IsMatch) is { } other)
            throw new NotSupportedException($"{name} is a kind of add-on that is not supported (it has {other}). Only plain LoRA is.");

        int parts = 0, used = 0;
        foreach (string down in file.TensorNames)
        {
            var (downEnd, upEnd) = Endings.FirstOrDefault(e => down.EndsWith(e.Down, StringComparison.Ordinal));
            if (downEnd is null) continue;
            parts++;
            string layer = down[..^downEnd.Length], up = layer + upEnd;
            if (!file.Contains(up)) throw new InvalidDataException($"{name} is damaged: it has {down} but not {up}.");
            if (!places.TryGetValue(Plain(layer), out var place)) continue;

            int[] a = file.GetShape(down), b = file.GetShape(up), whole = _checkpoint.GetShape(place.Weight);
            int rank = a[0], rows = b[0], firstRow = place.Part < 0 ? 0 : place.Part * rows;
            long size = whole.Aggregate(1L, (product, side) => product * side), wanted = (long)rows * Size(a) / rank * (place.Part < 0 ? 1 : 3);
            if (Size(b) != (long)rows * rank || size != wanted)
                throw new InvalidDataException($"{name} was made for another model: its {layer} does not fit {place.Weight} [{string.Join(", ", whole)}].");
            string alpha = layer + ".alpha";
            float scale = lora.Strength * (file.Contains(alpha) ? file.ReadF32(alpha)[0] / rank : 1f);
            if (!_pairs.TryGetValue(place.Weight, out var pairs)) _pairs[place.Weight] = pairs = [];
            pairs.Add(new(file, down, up, scale, rank, firstRow, rows));
            used++;
        }
        if (parts == 0) throw new InvalidDataException($"{name} is not a LoRA: it has no lora_down or lora_A weights.");
        if (used == 0) throw new InvalidDataException($"{name} was made for another model: none of its {parts} parts has a place in this one.");
        if (used < parts) throw new InvalidDataException($"{name} does not fit this model: only {used} of its {parts} parts have a place in it.");

        static long Size(int[] shape) => shape.Aggregate(1L, (product, side) => product * side);
    }

    /// <summary>LoHa, LoKr, OFT, DoRA and the three-part form for convolutions.</summary>
    [GeneratedRegex(@"\.(hada_|lokr_|oft_|dora_scale|lora_mid|lora_magnitude_vector)")]
    private static partial Regex OtherKind();

    /// <summary>A layer's name in an add-on in the one form that <see cref="Places"/> uses.</summary>
    private static string Plain(string layer)
    {
        foreach (var (start, plain) in ((string, string)[])[("lora_", ""), ("base_model.model.", "unet_"), ("model.diffusion_model.", "unet_"), ("diffusion_model.", "unet_"),
                     ("text_encoder_2.", "te2_"), ("text_encoder.", "te_"), ("unet.", "unet_")])
            if (layer.StartsWith(start, StringComparison.Ordinal)) { layer = plain + layer[start.Length..]; break; }
        if (layer.Contains(".processor.", StringComparison.Ordinal)) // The oldest form of Diffusers.
            layer = layer.Replace(".processor.", ".", StringComparison.Ordinal) + (layer.EndsWith("to_out", StringComparison.Ordinal) ? "_0" : "");
        return layer.Replace('.', '_');
    }

    /// <summary>Every name an add-on may use for a weight of the checkpoint. OpenCLIP keeps query, key and value in one matrix: there it is one of three parts.</summary>
    private static Dictionary<string, (string Weight, int Part)> Places(IEnumerable<string> checkpoint)
    {
        var places = new Dictionary<string, (string, int)>(StringComparer.Ordinal);
        foreach (string weight in checkpoint)
        {
            if (After(weight, "model.diffusion_model.") is { } unet && Layer(unet) is { } block)
            {
                places.TryAdd("unet_" + block.Replace('.', '_'), (weight, -1));
                places.TryAdd("unet_" + DiffusersName(block).Replace('.', '_'), (weight, -1));
            }
            else if ((After(weight, "cond_stage_model.transformer.") ?? After(weight, "conditioner.embedders.0.transformer.") ?? After(weight, "text_encoders.clip_l.transformer.")) is { } first
                     && Layer(first) is { } layer)
            {
                places.TryAdd("te_" + layer.Replace('.', '_'), (weight, -1));
                places.TryAdd("te1_" + layer.Replace('.', '_'), (weight, -1));
            }
            else if (After(weight, "text_encoders.clip_g.transformer.") is { } second && Layer(second) is { } layer2)
            {
                places.TryAdd("te2_" + layer2.Replace('.', '_'), (weight, -1));
            }
            else if (After(weight, "conditioner.embedders.1.model.transformer.resblocks.") is { } open)
            {
                string at = "te2_text_model_encoder_layers_" + open[..open.IndexOf('.')];
                switch (open[(open.IndexOf('.') + 1)..])
                {
                    case "attn.in_proj_weight":
                        places.TryAdd(at + "_self_attn_q_proj", (weight, 0));
                        places.TryAdd(at + "_self_attn_k_proj", (weight, 1));
                        places.TryAdd(at + "_self_attn_v_proj", (weight, 2));
                        break;
                    case "attn.out_proj.weight": places.TryAdd(at + "_self_attn_out_proj", (weight, -1)); break;
                    case "mlp.c_fc.weight": places.TryAdd(at + "_mlp_fc1", (weight, -1)); break;
                    case "mlp.c_proj.weight": places.TryAdd(at + "_mlp_fc2", (weight, -1)); break;
                }
            }
        }
        return places;

        static string? After(string text, string start) => text.StartsWith(start, StringComparison.Ordinal) ? text[start.Length..] : null;
        static string? Layer(string weight) => weight.EndsWith(".weight", StringComparison.Ordinal) ? weight[..^".weight".Length] : null;
    }

    /// <summary>The name Diffusers has for a layer of the network, from the one in the checkpoint: "input_blocks.4.1.proj_in" is "down_blocks.1.attentions.0.proj_in".
    /// Both families have two layers to a level on the way down and three on the way up.</summary>
    internal static string DiffusersName(string layer)
    {
        string[] p = layer.Split('.');
        switch (p[0])
        {
            case "time_embed": return p[1] == "0" ? "time_embedding.linear_1" : "time_embedding.linear_2";
            case "label_emb": return p[2] == "0" ? "add_embedding.linear_1" : "add_embedding.linear_2";
            case "out": return p[1] == "0" ? "conv_norm_out" : "conv_out";
            case "middle_block": return "mid_block." + (p[1] == "1" ? $"attentions.0.{Rest(2)}" : $"resnets.{(p[1] == "0" ? 0 : 1)}.{InResnet(Rest(2))}");
            case "input_blocks" when p[1] == "0": return "conv_in";
            case "input_blocks":
            {
                int at = int.Parse(p[1], CultureInfo.InvariantCulture) - 1;
                return $"down_blocks.{at / 3}." + (at % 3 == 2 ? "downsamplers.0.conv" : p[2] == "0" ? $"resnets.{at % 3}.{InResnet(Rest(3))}" : $"attentions.{at % 3}.{Rest(3)}");
            }
            case "output_blocks":
            {
                int at = int.Parse(p[1], CultureInfo.InvariantCulture);
                return $"up_blocks.{at / 3}." + (p[3] == "conv" ? "upsamplers.0.conv" : p[2] == "0" ? $"resnets.{at % 3}.{InResnet(Rest(3))}" : $"attentions.{at % 3}.{Rest(3)}");
            }
            default: return layer;
        }

        string Rest(int from) => string.Join('.', p[from..]);
        static string InResnet(string inner) => inner switch
        {
            "in_layers.0" => "norm1", "in_layers.2" => "conv1", "emb_layers.1" => "time_emb_proj",
            "out_layers.0" => "norm2", "out_layers.3" => "conv2", "skip_connection" => "conv_shortcut", _ => inner,
        };
    }

    public bool Contains(string name) => _checkpoint.Contains(name);

    public float[] ReadF32(string name)
    {
        var weight = _checkpoint.ReadF32(name);
        if (!_pairs.TryGetValue(name, out var pairs)) return weight;
        foreach (var pair in pairs)
        {
            float[] down = pair.File.ReadF32(pair.Down), up = pair.File.ReadF32(pair.Up);
            int columns = down.Length / pair.Rank;
            Parallel.For(0, pair.Rows, row =>
            {
                var target = weight.AsSpan((pair.FirstRow + row) * columns, columns);
                for (int r = 0; r < pair.Rank; r++)
                    TensorPrimitives.MultiplyAdd(down.AsSpan(r * columns, columns), pair.Scale * up[row * pair.Rank + r], target, target);
            });
        }
        return weight;
    }

    /// <inheritdoc/>
    public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
    {
        if (!_pairs.ContainsKey(name)) return _checkpoint.TryGetRaw(name, out dataPtr, out byteLen, out dtype, out rows, out cols);
        (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
        return false;
    }

    /// <inheritdoc/>
    public bool TryGetHalf(string name, out nint data, out long count)
    {
        if (!_pairs.ContainsKey(name)) return _checkpoint.TryGetHalf(name, out data, out count);
        (data, count) = (0, 0);
        return false;
    }

    /// <inheritdoc/>
    public void ReleasePages() => _checkpoint.ReleasePages();

    public void Dispose()
    {
        foreach (var file in _files) file.Dispose();
        _checkpoint.Dispose();
    }
}
