using System.Collections;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Settings of Inkling 2 (<c>inkling2_loop</c>), named as in llama.cpp's <c>inkling2.cpp</c> and <c>inkling2-loop.cpp</c>, which this port follows.
/// Plan and contracts: docs/2-coverage/2026-12-26-inkling2-port-plan.md.
/// </summary>
internal sealed record Inkling2Hyperparams
{
    public required int Layers { get; init; }
    public required int Width { get; init; }
    public required int Heads { get; init; }
    public required int KvHeads { get; init; }
    public required int HeadDim { get; init; }
    public required int Experts { get; init; }
    public required int ExpertsUsed { get; init; }
    public required int ExpertWidth { get; init; }
    public required float ExpertScale { get; init; }
    public required int Vocab { get; init; }
    public required int ContextLength { get; init; }
    public required float NormEps { get; init; }
    public required int Window { get; init; }
    /// <summary>True for a layer that sees only <see cref="Window"/> positions, false for one that sees everything.</summary>
    public required bool[] Windowed { get; init; }
    public required int ConvTaps { get; init; }
    public required float SituBeta { get; init; }
    public required float SituLinearBeta { get; init; }
    public required int BlockSize { get; init; }
    public required float LogitCap { get; init; }
    public required int RelativeLength { get; init; }
    public required int RelativeExtent { get; init; }
    public required float QkClip { get; init; }
    public required float RelativeClip { get; init; }
    public required int LogScaleFloor { get; init; }
    public required float LogScaleAlpha { get; init; }
    public required int LoopStart { get; init; }
    public required int LoopEnd { get; init; }
    public required int LoopCount { get; init; }

    public int KvWidth => KvHeads * HeadDim;
    public int QueryWidth => Heads * HeadDim;
    public int LoopLayers => LoopEnd - LoopStart;

    /// <summary>Layer steps of one token, each with a cache of its own: the layers once, and the looped ones once more for every further pass.</summary>
    public int Slots => Layers + (LoopCount - 1) * LoopLayers;

    /// <summary>The distances a layer's position table covers.</summary>
    public int Extent(int layer) => Windowed[layer] ? Window : RelativeExtent;

    public static Inkling2Hyperparams From(IReadOnlyDictionary<string, object> meta)
    {
        string arch = Convert.ToString(meta["general.architecture"]) ?? "";
        object Get(string key) => meta.TryGetValue($"{arch}.{key}", out var v) ? v : throw new InvalidDataException($"{arch}: the file has no '{arch}.{key}'.");
        static object First(object v) => v is IList list ? list[0]! : v;
        int Int(string key) => checked((int)Convert.ToInt64(First(Get(key))));
        float Float(string key) => Convert.ToSingle(First(Get(key)));

        int layers = Int("block_count");
        int Same(string key)
        {
            // The reference allows another value for every layer; no file does that, and this pass sizes its buffers once.
            if (Get(key) is IList list)
                foreach (object v in list)
                    if (Convert.ToInt64(v) != Convert.ToInt64(list[0])) throw new NotSupportedException($"{arch}: '{key}' differs between layers.");
            return Int(key);
        }

        var pattern = (IList)Get("attention.sliding_window_pattern");
        if (pattern.Count != layers) throw new InvalidDataException($"{arch}: the window pattern has {pattern.Count} entries for {layers} layers.");
        var windowed = new bool[layers];
        for (int i = 0; i < layers; i++) windowed[i] = Convert.ToBoolean(pattern[i]);

        bool loops = meta.ContainsKey($"{arch}.loop.count");
        var hp = new Inkling2Hyperparams
        {
            Layers = layers,
            Width = Int("embedding_length"),
            Heads = Same("attention.head_count"),
            KvHeads = Same("attention.head_count_kv"),
            HeadDim = Int("attention.key_length"),
            Experts = Int("expert_count"),
            ExpertsUsed = Same("expert_used_count"),
            ExpertWidth = Same("expert_feed_forward_length"),
            ExpertScale = meta.ContainsKey($"{arch}.expert_weights_scale") ? Float("expert_weights_scale") : 1f,
            Vocab = Int("vocab_size_unpadded"),
            ContextLength = Int("context_length"),
            NormEps = Float("attention.layer_norm_rms_epsilon"),
            Window = Int("attention.sliding_window"),
            Windowed = windowed,
            ConvTaps = Int("shortconv.l_cache"),
            SituBeta = Float("activation.situ_beta"),
            SituLinearBeta = Float("activation.situ_linear_beta"),
            BlockSize = Int("attn_res.block_size"),
            LogitCap = meta.ContainsKey($"{arch}.final_logit_softcapping") ? Float("final_logit_softcapping") : 0f,
            RelativeLength = Int("attention.relative_length"),
            RelativeExtent = Int("attention.relative_extent"),
            QkClip = Float("attention.qk_clip"),
            RelativeClip = Float("attention.relative_clip"),
            LogScaleFloor = Int("attention.log_scale_floor"),
            LogScaleAlpha = Float("attention.log_scale_alpha"),
            LoopStart = loops ? Int("loop.start") : 0,
            LoopEnd = loops ? Int("loop.end") : 0,
            LoopCount = loops ? Int("loop.count") : 1,
        };

        if (hp.Heads % hp.KvHeads != 0 || hp.ConvTaps < 2 || hp.BlockSize < 1 || hp.LogScaleFloor < 1 || hp.ExpertsUsed < 1 || hp.ExpertsUsed > hp.Experts)
            throw new InvalidDataException($"{arch}: impossible sizes in the file.");
        if (loops && (hp.LoopCount < 1 || hp.LoopStart < 1 || hp.LoopStart >= hp.LoopEnd || hp.LoopEnd > layers || hp.LoopStart % hp.BlockSize != 0 || hp.LoopEnd % hp.BlockSize != 0))
            throw new InvalidDataException($"{arch}: impossible loop [{hp.LoopStart}, {hp.LoopEnd}) x {hp.LoopCount}.");
        return hp;
    }
}

/// <summary>One of the four places where a later pass of the loop mixes in what the pass before it found.</summary>
internal readonly record struct Inkling2Control(DeepSeek4TensorRef Down, DeepSeek4TensorRef Gain, DeepSeek4TensorRef Forget);

/// <summary>The weights of one layer. Small tensors are read out as floats, the large ones stay in the mapped file.</summary>
internal sealed class Inkling2Layer
{
    public required DeepSeek4TensorRef Q { get; init; }
    public required DeepSeek4TensorRef K { get; init; }
    public required DeepSeek4TensorRef V { get; init; }
    public required DeepSeek4TensorRef Out { get; init; }
    public required DeepSeek4TensorRef Gate { get; init; }
    public required DeepSeek4TensorRef Relative { get; init; }
    public required DeepSeek4TensorRef Sink { get; init; }
    /// <summary>Taps of the K and V convolutions computed from the input; full layers only.</summary>
    public DeepSeek4TensorRef? KTaps { get; init; }
    public DeepSeek4TensorRef? VTaps { get; init; }

    /// <summary>One norm for a window layer; three (Q, K, V) for a full one.</summary>
    public required float[][] InputNorms { get; init; }
    public required float[] QScale { get; init; }
    public required float[] RelativeScale { get; init; }
    /// <summary>[distance][relative length].</summary>
    public required float[] RelativeBias { get; init; }

    // Convolution weights as [tap][channel], oldest input first.
    public required float[] KConv { get; init; }
    public required float[] VConv { get; init; }
    public required float[] AttnConv { get; init; }
    public required float[] FfnConv { get; init; }

    /// <summary>Queries of the mix over depth: none in layer 0, one in a window layer, three in a full one.</summary>
    public float[]? AttnMix { get; init; }
    public required float[] FfnMix { get; init; }

    public required float[] FfnNorm { get; init; }
    public required DeepSeek4TensorRef Router { get; init; }
    public float[]? RouterBias { get; init; }
    public required DeepSeek4TensorRef GateUp { get; init; }
    public required DeepSeek4TensorRef Down { get; init; }

    /// <summary>Looped layers only: the four message queries, and the controls for Q, K, V and the FFN input.</summary>
    public float[]? MessageQueries { get; init; }
    public Inkling2Control[]? Controls { get; init; }
}

internal sealed class Inkling2Weights
{
    public required DeepSeek4TensorRef Embedding { get; init; }
    public required float[] EmbeddingNorm { get; init; }
    public required DeepSeek4TensorRef Output { get; init; }
    public required float[] OutputNorm { get; init; }
    public required float[] OutputMix { get; init; }
    public required Inkling2Layer[] Layers { get; init; }

    public static unsafe Inkling2Weights Load(GgufModel model, Inkling2Hyperparams hp)
    {
        DeepSeek4TensorRef? Find(string name)
        {
            var info = model.FindTensor(name);
            return info is null ? null : new DeepSeek4TensorRef(name, info.Value, model.GetTensorDataPtr(info.Value));
        }

        DeepSeek4TensorRef Need(string name, params ReadOnlySpan<long> shape)
        {
            var t = Find(name) ?? throw new InvalidDataException($"inkling2: the file has no tensor '{name}'.");
            for (int i = 0; i < Math.Max(shape.Length, t.Info.Dimensions.Length); i++)
            {
                long want = i < shape.Length ? shape[i] : 1, has = i < t.Info.Dimensions.Length ? (long)t.Info.Dimensions[i] : 1;
                if (want != has) throw new InvalidDataException($"inkling2: '{name}' has the shape [{string.Join(", ", t.Info.Dimensions)}], expected [{string.Join(", ", shape.ToArray())}].");
            }
            return t;
        }

        float[] Floats(string name, params ReadOnlySpan<long> shape)
        {
            var t = Need(name, shape);
            long count = 1;
            foreach (long d in shape) count *= d;
            var values = new float[count];
            Cpu.Dequantize.ToFloat32(new ReadOnlySpan<byte>(t.DataPtr, checked((int)DTypeInfo.ByteSize((int)count, t.DType))), values, t.DType, (int)count);
            return values;
        }

        // The file holds a channel's taps together; the pass multiplies whole rows of channels.
        float[] Conv(string name, int channels)
        {
            float[] file = Floats(name, hp.ConvTaps, channels), byTap = new float[file.Length];
            for (int c = 0; c < channels; c++)
                for (int tap = 0; tap < hp.ConvTaps; tap++)
                    byTap[tap * channels + c] = file[c * hp.ConvTaps + tap];
            return byTap;
        }

        int e = hp.Width, kv = hp.KvWidth, qw = hp.QueryWidth, rel = hp.RelativeLength;
        long paddedVocab = Find("output.weight") is { } o ? (long)o.Info.Dimensions[1] : 0;
        if (paddedVocab < hp.Vocab) throw new InvalidDataException("inkling2: the output table is smaller than the vocabulary.");

        var layers = new Inkling2Layer[hp.Layers];
        for (int il = 0; il < layers.Length; il++)
        {
            string p = $"blk.{il}.";
            bool window = hp.Windowed[il], looped = hp.LoopCount > 1 && il >= hp.LoopStart && il < hp.LoopEnd;
            Inkling2Control Control(string which) => new(
                Need($"{p}loop_{which}_ctrl_down.weight", 2 * e, LoopRank(which)), Need($"{p}loop_{which}_ctrl_gain.weight", LoopRank(which), e), Need($"{p}loop_{which}_ctrl_forget.weight", LoopRank(which), e));
            long LoopRank(string which) => Find($"{p}loop_{which}_ctrl_gain.weight") is { } g ? (long)g.Info.Dimensions[0] : 0;

            layers[il] = new Inkling2Layer
            {
                Q = Need(p + "attn_q.weight", e, qw),
                K = Need(p + "attn_k.weight", e, kv),
                V = Need(p + "attn_v.weight", e, kv),
                Out = Need(p + "attn_output.weight", qw, e),
                Gate = Need(p + "attn_gate.weight", e, qw),
                Relative = Need(p + "attn_rel.weight", e, rel * hp.Heads),
                Sink = Need(p + "attn_sink_proj.weight", e, hp.Heads),
                KTaps = window ? null : Need(p + "attn_k_conv_proj.weight", e, hp.ConvTaps * hp.KvHeads),
                VTaps = window ? null : Need(p + "attn_v_conv_proj.weight", e, hp.ConvTaps * hp.KvHeads),
                InputNorms = window
                    ? [Floats(p + "attn_norm.weight", e)]
                    : [Floats(p + "attn_q_inp_norm.weight", e), Floats(p + "attn_k_inp_norm.weight", e), Floats(p + "attn_v_inp_norm.weight", e)],
                QScale = Floats(p + "attn_q_clip.weight", hp.HeadDim, hp.Heads),
                RelativeScale = Floats(p + "attn_rel_clip.weight", rel, hp.Heads),
                RelativeBias = Floats(p + "attn_rel_bias.weight", rel, hp.Extent(il)),
                KConv = Conv(p + "attn_k_conv.weight", kv),
                VConv = Conv(p + "attn_v_conv.weight", kv),
                AttnConv = Conv(p + "attn_post_conv.weight", e),
                FfnConv = Conv(p + "ffn_post_conv.weight", e),
                AttnMix = il == 0 ? null : Floats(p + "attn_res_query.weight", e, window ? 1 : 3),
                FfnMix = Floats(p + "ffn_res_query.weight", e),
                FfnNorm = Floats(p + "ffn_norm.weight", e),
                Router = Need(p + "ffn_gate_inp.weight", e, hp.Experts),
                RouterBias = Find(p + "exp_probs_b.bias") is null ? null : Floats(p + "exp_probs_b.bias", hp.Experts),
                GateUp = Need(p + "ffn_gate_up_exps.weight", e, 2 * hp.ExpertWidth, hp.Experts),
                Down = Need(p + "ffn_down_exps.weight", hp.ExpertWidth, e, hp.Experts),
                MessageQueries = looped ? Floats(p + "loop_msg_query.weight", e, 4) : null,
                Controls = looped ? [Control("q"), Control("k"), Control("v"), Control("ffn")] : null,
            };
        }

        return new Inkling2Weights
        {
            Embedding = Need("token_embd.weight", e, paddedVocab),
            EmbeddingNorm = Floats("token_embd_norm.weight", e),
            Output = Need("output.weight", e, paddedVocab),
            OutputNorm = Floats("output_norm.weight", e),
            OutputMix = Floats("output_res_query.weight", e),
            Layers = layers,
        };
    }
}
