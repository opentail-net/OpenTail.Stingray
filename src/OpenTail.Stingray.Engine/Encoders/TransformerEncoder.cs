using System.Numerics.Tensors;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// Bidirectional post-LN transformer encoder, CPU F32, loaded from a HF checkpoint directory
/// (<c>config.json</c> + <c>model.safetensors</c>). Families (<see cref="EncoderFamily"/>):
/// <list type="bullet">
/// <item>BERT / ELECTRA / RoBERTa / XLM-R (HF <c>modeling_bert.py</c>, <c>modeling_roberta.py</c>; llama.cpp
/// <c>src/models/bert.cpp</c>): embeddings = LN(word + position[offset + i] + token_type); layer
/// <c>h = LN(x + Wo·MHA(x))</c>, <c>x' = LN(h + W2·gelu(W1·h))</c>.</item>
/// <item>MPNet (HF <c>modeling_mpnet.py</c>): as RoBERTa, no token types, plus a bucketed relative position bias
/// (<c>encoder.relative_attention_bias</c>, T5 bidirectional buckets, max distance 128) added to every layer's
/// scaled attention scores.</item>
/// <item>NomicBERT (vLLM <c>bert_with_rope.py</c>, llama.cpp <c>bert.cpp</c> NOMIC_BERT branch): no position table;
/// RoPE (NeoX halves, <c>rotary_emb_base</c>) on q/k; fused bias-free <c>Wqkv</c>; FFN
/// <c>fc2(silu(fc12·h) ⊙ fc11·h)</c>; post-LN <c>norm1</c>/<c>norm2</c>.</item>
/// </list>
///
/// <para>Batches are packed without padding: every Linear runs once over all tokens of all sequences
/// (one GEMM per weight), and attention runs per sequence over its own tokens only. That makes a batched
/// result identical to encoding each input alone, with no attention mask to get wrong.</para>
/// </summary>
public sealed class TransformerEncoder : IDisposable
{
    private readonly WordTable _words;
    private readonly float[]? _posEmb, _typeEmb;
    private readonly float[] _embLnW, _embLnB;
    private readonly float[]? _relBias;   // MPNet: [buckets, heads]
    private readonly float[]? _ropeInvFreq; // NomicBERT: [headDim / 2]
    private readonly float[]? _alibiSlopes; // JinaBERT v2: [heads], the ALiBi slope per head (bias = -slope · |i - j|)
    private readonly bool _geluTanh;        // the plain FFN's GELU form (EncoderConfig.GeluTanh)
    private readonly Layer[] _layers;

    public EncoderConfig Config { get; }

    /// <summary>Tensor-name prefix of the encoder inside the checkpoint ("" or e.g. "bert.").</summary>
    public string Prefix { get; }

    /// <summary>The FFN gate: none (one GELU input), SwiGLU (nomic-bert) or GELU-tanh gated (jina-bert-v2, ggml <c>geglu_split</c>).</summary>
    private enum GluKind { None, SwiGlu, GeluTanh }

    private sealed class Layer : IDisposable
    {
        public required PackedLinearF32 Qkv, AttnOut, Ffn1, Ffn2;
        public required float[] AttnLnW, AttnLnB, OutLnW, OutLnB;

        /// <summary>Ffn1 outputs [gate | up] (2 × intermediate) for a gated FFN instead of one GELU input.</summary>
        public GluKind Glu;

        public void Dispose()
        {
            Qkv.Dispose(); AttnOut.Dispose(); Ffn1.Dispose(); Ffn2.Dispose();
        }
    }

    /// <summary>A row of values for each word: as floats, or in the file's own type, unpacked when the word is met (a text meets a few hundred of 250,000).</summary>
    private sealed unsafe class WordTable(int width, float[]? plain, byte[] stored, DType type)
    {
        private readonly int _rowBytes = width / DTypeInfo.BlockSize(type) * DTypeInfo.BytesPerBlock(type);

        public static implicit operator WordTable(float[] plain) => new(1, plain, [], DType.Float32);

        /// <summary>A copy of the tensor as it is stored, so that the file is not needed afterwards.</summary>
        public static WordTable Of(GgufModel model, string name)
        {
            var t = model.FindTensor(name) ?? throw new InvalidDataException($"GGUF is missing tensor '{name}'.");
            int width = (int)t.Dimensions[0], rowBytes = width / DTypeInfo.BlockSize(t.DType) * DTypeInfo.BytesPerBlock(t.DType);
            var stored = GC.AllocateUninitializedArray<byte>(checked((int)(t.ElementCount / width * rowBytes)));
            new ReadOnlySpan<byte>(model.GetTensorDataPtr(t), stored.Length).CopyTo(stored);
            return new(width, null, stored, t.DType);
        }

        public void Read(int word, Span<float> row)
        {
            if (plain is not null) { plain.AsSpan(word * row.Length, row.Length).CopyTo(row); return; }
            fixed (byte* from = stored)
            fixed (float* to = row)
                Cpu.SimdKernels.DequantRow(from + (long)word * _rowBytes, to, width, type);
        }
    }

    private TransformerEncoder(EncoderConfig config, string prefix, WordTable words, float[]? pos, float[]? type,
        float[] lnW, float[] lnB, float[]? relBias, Layer[] layers)
    {
        Config = config;
        Prefix = prefix;
        _words = words;
        _posEmb = pos;
        _typeEmb = type;
        _embLnW = lnW;
        _embLnB = lnB;
        _relBias = relBias;
        _layers = layers;
        _geluTanh = config.GeluTanh;
        if (config.Family == EncoderFamily.NomicBert)
        {
            int half = config.HeadDim / 2;
            _ropeInvFreq = new float[half];
            for (int i = 0; i < half; i++) _ropeInvFreq[i] = 1f / MathF.Pow(config.RopeTheta, 2f * i / config.HeadDim);
        }
        if (config.AlibiMaxBias > 0f)
        {
            _alibiSlopes = new float[config.NumHeads];
            for (int hd = 0; hd < config.NumHeads; hd++)
                _alibiSlopes[hd] = OpenTail.Stingray.Core.ModelHyperparams.AlibiSlope(config.AlibiMaxBias, config.NumHeads, hd);
        }
    }

    /// <summary>In-place GELU, tanh form: <c>0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))</c> (ggml <c>gelu</c>, not the erf form).</summary>
    internal static unsafe void GeluTanhInPlace(Span<float> x)
    {
        fixed (float* p = x) SimdKernels.GeluInPlace(p, x.Length);
    }

    private static readonly string[] s_prefixes = ["", "bert.", "roberta.", "electra.", "mpnet.", "model."];

    /// <summary>Finds the encoder prefix in a checkpoint (e.g. "bert." for <c>BertForSequenceClassification</c>).</summary>
    public static string DetectPrefix(SafetensorsLoader st) =>
        s_prefixes.FirstOrDefault(p => st.Contains(p + "embeddings.word_embeddings.weight"))
        ?? throw new InvalidDataException("No BERT-style 'embeddings.word_embeddings.weight' tensor found.");

    /// <summary>Reads a LayerNorm's (weight, bias), accepting the old TF-era gamma/beta names.</summary>
    public static (float[] W, float[] B) ReadLayerNorm(SafetensorsLoader st, string name) =>
        st.Contains(name + ".weight")
            ? (st.ReadF32(name + ".weight"), st.ReadF32(name + ".bias"))
            : (st.ReadF32(name + ".gamma"), st.ReadF32(name + ".beta"));

    public static TransformerEncoder Load(string modelDir)
    {
        var config = EncoderConfig.FromFile(Path.Combine(modelDir, "config.json"));
        using var st = SafetensorsLoader.OpenDirectory(modelDir);
        return Load(config, st);
    }

    public static TransformerEncoder Load(EncoderConfig c, SafetensorsLoader st)
    {
        if (c.Family != EncoderFamily.NomicBert && c.HiddenAct != "gelu")
            throw new NotSupportedException($"hidden_act '{c.HiddenAct}' is not supported yet (only exact-erf 'gelu').");
        string p = DetectPrefix(st);
        int h = c.HiddenSize;
        var word = st.ReadF32(p + "embeddings.word_embeddings.weight");
        float[]? pos = c.Family == EncoderFamily.NomicBert ? null : st.ReadF32(p + "embeddings.position_embeddings.weight");
        float[]? type = c.TypeVocabSize > 0 && st.Contains(p + "embeddings.token_type_embeddings.weight")
            ? st.ReadF32(p + "embeddings.token_type_embeddings.weight")
            : null;
        var (lnW, lnB) = c.Family == EncoderFamily.NomicBert ? ReadLayerNorm(st, p + "emb_ln") : ReadLayerNorm(st, p + "embeddings.LayerNorm");
        float[]? relBias = c.Family == EncoderFamily.MpNet ? st.ReadF32(p + "encoder.relative_attention_bias.weight") : null;
        if (relBias is not null && relBias.Length != c.RelativeAttentionBuckets * c.NumHeads)
            throw new InvalidDataException($"relative_attention_bias has {relBias.Length} floats, expected {c.RelativeAttentionBuckets}x{c.NumHeads}.");

        var layers = new Layer[c.NumLayers];
        for (int i = 0; i < c.NumLayers; i++)
            layers[i] = c.Family switch
            {
                EncoderFamily.NomicBert => LoadNomicLayer(c, st, $"{p}encoder.layers.{i}."),
                EncoderFamily.MpNet => LoadBertLayer(c, st, $"{p}encoder.layer.{i}.", "attention.attn.", ["q", "k", "v"], "attention.attn.o", "attention.LayerNorm"),
                _ => LoadBertLayer(c, st, $"{p}encoder.layer.{i}.", "attention.self.", ["query", "key", "value"], "attention.output.dense", "attention.output.LayerNorm"),
            };
        return new TransformerEncoder(c, p, word, pos, type, lnW, lnB, relBias, layers);
    }

    /// <summary>
    /// Loads a GGUF <c>bert</c>-architecture encoder (llama.cpp tensor names). The word table and the large matrices are copied in the type
    /// they are stored in, so a Q8_0 encoder takes about its file's size; both are unpacked to F32 as they are used.
    /// </summary>
    public static unsafe TransformerEncoder LoadGguf(EncoderConfig c, OpenTail.Stingray.Core.GgufModel m)
    {
        float[] R(string name) => ReadGgufF32(m, name);
        bool Has(string name) => m.FindTensor(name) is not null;
        int h = c.HiddenSize, inter = c.IntermediateSize;
        // nomic-bert (llama.cpp bert.cpp NOMIC branch): no position table, no projection or FFN biases, SwiGLU FFN with
        // gate and up as separate tensors (converter: ffn_gate <- mlp.fc12, ffn_up <- mlp.fc11). An absent bias is zeros: adding an
        // exact zero leaves every value unchanged. The bert branch below reads exactly what it always has.
        bool nomic = c.Family == EncoderFamily.NomicBert;
        // jina-bert-v2 (llama.cpp jina-bert-v2.cpp): separate biased Q/K/V, a gated GELU FFN whose gate and up tensors have no bias,
        // no position table. Like nomic, an absent bias reads as zeros (exact: adding zero changes nothing). bert stays strict.
        bool jina = c.Family == EncoderFamily.JinaBertV2;
        bool lenient = c.Family != EncoderFamily.Bert;
        float[] Bias(string name, int n) => lenient && !Has(name) ? new float[n] : R(name);

        var pos = Has("position_embd.weight") ? R("position_embd.weight") : null;
        float[]? type = c.TypeVocabSize > 0 && Has("token_types.weight") ? R("token_types.weight") : null;
        var lnW = R("token_embd_norm.weight");
        var lnB = R("token_embd_norm.bias");

        var layers = new Layer[c.NumLayers];
        for (int i = 0; i < c.NumLayers; i++)
        {
            string l = $"blk.{i}.";
            bool fused = Has(l + "attn_qkv.weight");
            float[] qkvBias = fused ? nomic ? new float[3 * h] : R(l + "attn_qkv.bias")
                : [.. Bias(l + "attn_q.bias", h), .. Bias(l + "attn_k.bias", h), .. Bias(l + "attn_v.bias", h)];
            layers[i] = new Layer
            {
                Qkv = fused ? ReadGgufLinear(m, qkvBias, l + "attn_qkv.weight") : ReadGgufLinear(m, qkvBias, l + "attn_q.weight", l + "attn_k.weight", l + "attn_v.weight"),
                AttnOut = ReadGgufLinear(m, Bias(l + "attn_output.bias", h), l + "attn_output.weight"),
                // Gated FFN, gate first: [gate | up] rows (nomic: SwiGLU; jina: GELU(gate) * up). No gate or up bias in either family.
                Ffn1 = nomic || jina ? ReadGgufLinear(m, null, l + "ffn_gate.weight", l + "ffn_up.weight")
                    : ReadGgufLinear(m, Bias(l + "ffn_up.bias", inter), l + "ffn_up.weight"),
                Ffn2 = ReadGgufLinear(m, Bias(l + "ffn_down.bias", h), l + "ffn_down.weight"),
                AttnLnW = R(l + "attn_output_norm.weight"), AttnLnB = R(l + "attn_output_norm.bias"),
                OutLnW = R(l + "layer_output_norm.weight"), OutLnB = R(l + "layer_output_norm.bias"),
                Glu = c.Family switch
                {
                    EncoderFamily.NomicBert => GluKind.SwiGlu,
                    EncoderFamily.JinaBertV2 => GluKind.GeluTanh,
                    _ => GluKind.None,
                },
            };
        }
        return new TransformerEncoder(c, "", WordTable.Of(m, "token_embd.weight"), pos, type, lnW, lnB, null, layers);
    }

    /// <summary>
    /// One layer from the rows of one or more tensors, which have the same inputs: in the type they are stored in where the kernel can read that, else as floats. The
    /// file is not needed afterwards.
    /// </summary>
    internal static unsafe PackedLinearF32 ReadGgufLinear(GgufModel m, float[]? bias, params string[] names)
    {
        var tensors = names.Select(n => m.FindTensor(n) ?? throw new InvalidDataException($"GGUF is missing tensor '{n}'.")).ToArray();
        var (type, inputs) = (tensors[0].DType, (int)tensors[0].Dimensions[0]);
        // Small matrices stay floats: they fit the caches, and a question of ten tokens took all-MiniLM 7.7 ms instead of 2.6 when they were unpacked for it.
        bool large = tensors.Sum(t => t.ElementCount) >= 1_000_000;
        if (large && PackedSgemmF32.CanGemmStreaming(type, inputs) && tensors.All(t => t.DType == type && t.Dimensions[0] == inputs))
            return PackedLinearF32.Stored(type, [.. tensors.Select(t => ((nint)m.GetTensorDataPtr(t), (int)(t.ElementCount / inputs)))], bias, inputs);
        float[] weights = [.. names.SelectMany(n => ReadGgufF32(m, n))];
        return new PackedLinearF32(weights, bias, weights.Length / inputs, inputs);
    }

    internal static unsafe float[] ReadGgufF32(OpenTail.Stingray.Core.GgufModel m, string name)
    {
        var t = m.FindTensor(name) ?? throw new InvalidDataException($"GGUF is missing tensor '{name}'.");
        long n = t.ElementCount;
        int cols = (int)t.Dimensions[0];
        long rows = n / cols;
        long bytesPerRow = (long)(cols / OpenTail.Stingray.Core.DTypeInfo.BlockSize(t.DType)) * OpenTail.Stingray.Core.DTypeInfo.BytesPerBlock(t.DType);
        var dst = new float[n];
        byte* src = m.GetTensorDataPtr(t);
        fixed (float* d = dst)
            for (long r = 0; r < rows; r++)
                OpenTail.Stingray.Cpu.SimdKernels.DequantRow(src + r * bytesPerRow, d + r * cols, cols, t.DType);
        return dst;
    }

    private static Layer LoadBertLayer(EncoderConfig c, SafetensorsLoader st, string l, string qkvPrefix, string[] qkvNames, string attnOut, string attnLn)
    {
        int h = c.HiddenSize;
        float[] R(string n) => st.ReadF32(l + n);
        // Fuse Q, K, V into one [3H, H] weight so each layer runs a single GEMM for all three.
        var qkvW = new float[3 * h * h];
        var qkvB = new float[3 * h];
        for (int j = 0; j < 3; j++)
        {
            R($"{qkvPrefix}{qkvNames[j]}.weight").CopyTo(qkvW, j * h * h);
            R($"{qkvPrefix}{qkvNames[j]}.bias").CopyTo(qkvB, j * h);
        }
        var (aW, aB) = ReadLayerNorm(st, l + attnLn);
        var (oW, oB) = ReadLayerNorm(st, l + "output.LayerNorm");
        return new Layer
        {
            Qkv = new PackedLinearF32(qkvW, qkvB, 3 * h, h),
            AttnOut = new PackedLinearF32(R(attnOut + ".weight"), R(attnOut + ".bias"), h, h),
            Ffn1 = new PackedLinearF32(R("intermediate.dense.weight"), R("intermediate.dense.bias"), c.IntermediateSize, h),
            Ffn2 = new PackedLinearF32(R("output.dense.weight"), R("output.dense.bias"), h, c.IntermediateSize),
            AttnLnW = aW, AttnLnB = aB, OutLnW = oW, OutLnB = oB,
        };
    }

    private static Layer LoadNomicLayer(EncoderConfig c, SafetensorsLoader st, string l)
    {
        int h = c.HiddenSize, inter = c.IntermediateSize;
        // [gate | up] = [fc12 | fc11] so one GEMM feeds SiluAndMul.
        var gateUp = new float[2 * inter * h];
        st.ReadF32(l + "mlp.fc12.weight").CopyTo(gateUp, 0);
        st.ReadF32(l + "mlp.fc11.weight").CopyTo(gateUp, inter * h);
        var (aW, aB) = ReadLayerNorm(st, l + "norm1");
        var (oW, oB) = ReadLayerNorm(st, l + "norm2");
        return new Layer
        {
            Qkv = new PackedLinearF32(st.ReadF32(l + "attn.Wqkv.weight"), null, 3 * h, h),
            AttnOut = new PackedLinearF32(st.ReadF32(l + "attn.out_proj.weight"), null, h, h),
            Ffn1 = new PackedLinearF32(gateUp, null, 2 * inter, h),
            Ffn2 = new PackedLinearF32(st.ReadF32(l + "mlp.fc2.weight"), null, h, inter),
            AttnLnW = aW, AttnLnB = aB, OutLnW = oW, OutLnB = oB,
            Glu = GluKind.SwiGlu,
        };
    }

    /// <summary>Last hidden state of one input, row-major [tokens, hidden].</summary>
    public float[] Encode(EncodedInput input) => EncodeBatch([input])[0];

    /// <summary>
    /// Inputs run together up to this many tokens. The working arrays take about 40 KB a token in a model of 1,024 values, so a reranker's 70 pieces of
    /// 700 tokens would need 2 GB at once; no input's result depends on the others in its batch.
    /// </summary>
    internal int MostTokensTogether { get; set; } = 8192;

    /// <summary>Last hidden state per input, each row-major [tokens_i, hidden].</summary>
    public float[][] EncodeBatch(IReadOnlyList<EncodedInput> batch)
    {
        for (int s = 0; s < batch.Count; s++)
            if (batch[s].Ids.Length > Config.MaxSequenceLength)
                throw new ArgumentException($"Input {s} has {batch[s].Ids.Length} tokens; this model takes at most {Config.MaxSequenceLength}.");

        var result = new float[batch.Count][];
        Work? work = null;
        for (int from = 0, to; from < batch.Count; from = to)
        {
            int tokens = 0;
            for (to = from; to < batch.Count && (to == from || tokens + batch[to].Ids.Length <= MostTokensTogether); to++) tokens += batch[to].Ids.Length;
            if (work is null || work.Tokens < tokens) work = new Work(this, to == batch.Count ? tokens : Math.Max(tokens, MostTokensTogether));
            EncodeTogether(batch, from, to, work, result);
        }
        return result;
    }

    /// <summary>The working arrays of one call, for up to <see cref="Tokens"/> tokens at a time.</summary>
    private sealed class Work
    {
        public readonly int Tokens;
        public readonly float[] X, Qkv, Ctx, Tmp, Ffn, Act;

        public Work(TransformerEncoder encoder, int tokens)
        {
            Tokens = tokens;
            int h = encoder.Config.HiddenSize, inter = encoder.Config.IntermediateSize;
            bool gated = encoder._layers.Length > 0 && encoder._layers[0].Glu != GluKind.None;
            float[] Rows(int width) => GC.AllocateUninitializedArray<float>(checked(tokens * width));
            (X, Qkv, Ctx, Tmp, Ffn) = (Rows(h), Rows(3 * h), Rows(h), Rows(h), Rows(gated ? 2 * inter : inter));
            Act = gated ? Rows(inter) : Ffn;
        }
    }

    /// <summary>Inputs <paramref name="from"/> up to <paramref name="to"/> in one batch.</summary>
    private void EncodeTogether(IReadOnlyList<EncodedInput> inputs, int from, int to, Work work, float[][] result)
    {
        int h = Config.HiddenSize, inter = Config.IntermediateSize;
        var batch = new EncodedInput[to - from];
        var offsets = new int[batch.Length + 1];
        for (int s = 0; s < batch.Length; s++)
        {
            batch[s] = inputs[from + s];
            offsets[s + 1] = offsets[s] + batch[s].Ids.Length;
        }
        int t = offsets[^1];
        var (x, qkv, ctx, tmp, ffn, act) = (work.X, work.Qkv, work.Ctx, work.Tmp, work.Ffn, work.Act);
        Embed(batch, offsets, x);
        foreach (var layer in _layers)
        {
            layer.Qkv.Forward(x, qkv, t);
            if (_ropeInvFreq is not null) ApplyRope(qkv, offsets);
            Attention(qkv, ctx, offsets);
            layer.AttnOut.Forward(ctx, tmp, t);
            AddLayerNorm(tmp, x, layer.AttnLnW, layer.AttnLnB, t);   // x = LN(x + attn)
            layer.Ffn1.Forward(x, ffn, t);
            if (layer.Glu == GluKind.SwiGlu)
                Parallel.For(0, t, r =>
                {
                    var gate = ffn.AsSpan(r * 2 * inter, inter);
                    var up = ffn.AsSpan(r * 2 * inter + inter, inter);
                    var o = act.AsSpan(r * inter, inter);
                    TensorPrimitives.Sigmoid(gate, o);          // silu(gate) * up
                    TensorPrimitives.Multiply(o, gate, o);
                    TensorPrimitives.Multiply(o, up, o);
                });
            else if (layer.Glu == GluKind.GeluTanh)
                Parallel.For(0, t, r =>
                {
                    var gate = ffn.AsSpan(r * 2 * inter, inter);
                    var up = ffn.AsSpan(r * 2 * inter + inter, inter);
                    var o = act.AsSpan(r * inter, inter);
                    GeluTanhInPlace(gate);                       // gelu_tanh(gate) * up (ggml geglu_split)
                    TensorPrimitives.Multiply(gate, up, o);
                });
            else if (_geluTanh)
                Parallel.For(0, t, r => GeluTanhInPlace(ffn.AsSpan(r * inter, inter)));
            else
                Parallel.For(0, t, r => ErfGelu.InPlace(ffn.AsSpan(r * inter, inter)));
            layer.Ffn2.Forward(act, tmp, t);
            AddLayerNorm(tmp, x, layer.OutLnW, layer.OutLnB, t);    // x = LN(x + ffn)
        }

        for (int s = 0; s < batch.Length; s++)
            result[from + s] = x.AsSpan(offsets[s] * h, (offsets[s + 1] - offsets[s]) * h).ToArray();
    }

    private void Embed(EncodedInput[] batch, int[] offsets, float[] x)
    {
        int h = Config.HiddenSize;
        Parallel.For(0, batch.Length, s =>
        {
            var ids = batch[s].Ids;
            var types = batch[s].TypeIds;
            for (int i = 0; i < ids.Length; i++)
            {
                if ((uint)ids[i] >= (uint)Config.VocabSize)
                    throw new ArgumentException($"Token id {ids[i]} is outside the vocab ({Config.VocabSize}).");
                var row = x.AsSpan((offsets[s] + i) * h, h);
                _words.Read(ids[i], row);
                if (_posEmb is not null)
                    TensorPrimitives.Add(row, _posEmb.AsSpan((Config.PositionOffset + i) * h, h), row);
                if (_typeEmb is not null)
                {
                    int type = types.Length > i ? types[i] : 0;
                    TensorPrimitives.Add(row, _typeEmb.AsSpan(type * h, h), row);
                }
                LayerNormInPlace(row, _embLnW, _embLnB, Config.LayerNormEps);
            }
        });
    }

    /// <summary>x[r] = LN(x[r] + delta[r]) for every row.</summary>
    private void AddLayerNorm(float[] delta, float[] x, float[] w, float[] b, int rows)
    {
        int h = Config.HiddenSize;
        float eps = Config.LayerNormEps;
        Parallel.For(0, rows, r =>
        {
            var row = x.AsSpan(r * h, h);
            TensorPrimitives.Add(row, delta.AsSpan(r * h, h), row);
            LayerNormInPlace(row, w, b, eps);
        });
    }

    private static void LayerNormInPlace(Span<float> row, float[] w, float[] b, float eps)
    {
        float mean = TensorPrimitives.Sum(row) / row.Length;
        TensorPrimitives.Subtract(row, mean, row);
        float variance = TensorPrimitives.SumOfSquares(row) / row.Length;
        TensorPrimitives.Multiply(row, 1f / MathF.Sqrt(variance + eps), row);
        TensorPrimitives.FusedMultiplyAdd(row, w, b, row);
    }

    /// <summary>NeoX-style rotary on the Q and K parts of each qkv row: pairs (i, i + d/2), angle pos·invFreq[i].</summary>
    private void ApplyRope(float[] qkv, int[] offsets)
    {
        int h = Config.HiddenSize, d = Config.HeadDim, half = d / 2, heads = Config.NumHeads, stride = 3 * h;
        var invFreq = _ropeInvFreq!;
        Parallel.For(0, offsets.Length - 1, s =>
        {
            Span<float> cos = stackalloc float[half], sin = stackalloc float[half];
            for (int i = 0; i < offsets[s + 1] - offsets[s]; i++)
            {
                for (int k = 0; k < half; k++)
                {
                    float angle = i * invFreq[k];
                    cos[k] = MathF.Cos(angle);
                    sin[k] = MathF.Sin(angle);
                }
                var row = qkv.AsSpan((offsets[s] + i) * stride, 2 * h); // Q then K
                for (int part = 0; part < 2 * heads; part++)
                {
                    var v = row.Slice(part * d, d);
                    for (int k = 0; k < half; k++)
                    {
                        float a = v[k], b = v[k + half];
                        v[k] = a * cos[k] - b * sin[k];
                        v[k + half] = b * cos[k] + a * sin[k];
                    }
                }
            }
        });
    }

    /// <summary>MPNet/T5 relative-position bucket for <c>relative = key - query</c>
    /// (HF <c>MPNetEncoder.relative_position_bucket</c> / <c>T5Attention._relative_position_bucket</c>, float32 log like
    /// torch). Bidirectional (encoders) splits the buckets by sign; unidirectional (T5 decoder self-attention) only
    /// buckets keys at or before the query.</summary>
    internal static int RelativePositionBucket(int relative, int numBuckets, int maxDistance = 128, bool bidirectional = true)
    {
        int ret = 0, n = -relative;
        if (bidirectional)
        {
            numBuckets /= 2;
            if (n < 0) ret += numBuckets;
            n = Math.Abs(n);
        }
        else
            n = Math.Max(n, 0);
        int maxExact = numBuckets / 2;
        if (n < maxExact) return ret + n;
        float scaled = MathF.Log(n / (float)maxExact) / (float)Math.Log(maxDistance / (double)maxExact) * (numBuckets - maxExact);
        return ret + Math.Min(maxExact + (int)scaled, numBuckets - 1);
    }

    /// <summary>Softmax(QK^T/√d [+ position bias])·V per sequence and head; qkv rows are [Q | K | V].</summary>
    private void Attention(float[] qkv, float[] ctx, int[] offsets)
    {
        int h = Config.HiddenSize, heads = Config.NumHeads, stride = 3 * h;
        Parallel.For(0, offsets.Length - 1, s =>
        {
            int o = offsets[s], len = offsets[s + 1] - o;
            AttentionScoreEdit? edit = null;
            if (_relBias is not null)
            {
                // Bucket per relative distance (key - query) in [-(len-1), len-1].
                var bucketOf = new int[2 * len + 1];
                for (int rel = -len; rel <= len; rel++) bucketOf[rel + len] = RelativePositionBucket(rel, Config.RelativeAttentionBuckets);
                edit = (hd, i, scores) =>
                {
                    for (int j = 0; j < scores.Length; j++) scores[j] += _relBias[bucketOf[j - i + len] * heads + hd];
                };
            }
            else if (_alibiSlopes is not null)
            {
                // JinaBERT v2 (llama.cpp: the non-causal mask holds -|i - j|, and softmax adds slope · mask): both sides of i.
                edit = (hd, i, scores) =>
                {
                    float slope = _alibiSlopes[hd];
                    for (int j = 0; j < scores.Length; j++) scores[j] -= slope * MathF.Abs(j - i);
                };
            }
            PackedAttention.Run(qkv.AsSpan(o * stride), qkv.AsSpan(o * stride + h), qkv.AsSpan(o * stride + 2 * h), ctx.AsSpan(o * h, len * h),
                len, len, heads, Config.HeadDim, edit: edit, stride: stride);
        });
    }

    public void Dispose()
    {
        foreach (var l in _layers) l.Dispose();
    }
}
