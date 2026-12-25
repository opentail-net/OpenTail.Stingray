using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.YuE2;

/// <summary>
/// YuE2's language model as the text engine takes one: a Qwen3 of 28 layers. The file keeps queries, keys and values in one matrix, and the
/// gate and up of the MLP in another; each part is a run of rows, so it is served where the file is mapped.
/// </summary>
/// <remarks>
/// In the file a weight has 16 bits. By default the matrices are kept in 8 (Q8_0) in memory instead: a word is written in the time
/// that the memory takes to deliver every weight once.
/// </remarks>
internal sealed unsafe class YuE2LanguageSource : IModelTensorSource, IDisposable
{
    private const string Prefix = "text_encoders.model.";

    private readonly SafetensorsLoader _file;
    private readonly Dictionary<string, (GgufTensorInfo Info, nint Data, long Bytes)> _tensors = new(StringComparer.Ordinal);
    private readonly List<nint> _owned = [];

    public IReadOnlyList<GgufTensorInfo> Tensors { get; }

    public IReadOnlyDictionary<string, object> Metadata { get; }

    public int Hidden { get; }

    public int Vocabulary { get; }

    /// <param name="file">Not owned: it stays open for as long as this does.</param>
    /// <param name="compact">Keep the matrices in 8 bits instead of reading the file's 16.</param>
    public YuE2LanguageSource(SafetensorsLoader file, bool compact = true)
    {
        _file = file;
        int[] words = file.GetShape(Prefix + "embed_tokens.weight");
        (Vocabulary, Hidden) = (words[0], words[1]);
        int head = file.GetShape(Prefix + "layers.0.self_attn.q_norm.weight")[0], heads = Hidden / head;
        int merged = file.GetShape(Prefix + "layers.0.self_attn.qkv_proj.weight")[0];
        int query = heads * head, key = (merged - query) / 2, inner = file.GetShape(Prefix + "layers.0.mlp.gate_up_proj.weight")[0] / 2;

        try
        {
            // Only the rows of the words in the text are read from this table.
            Matrix("token_embd.weight", "embed_tokens.weight", 0, Vocabulary, compact: false);
            Matrix("output.weight", "lm_head.weight", 0, Vocabulary, compact);
            Numbers("output_norm.weight", "norm.weight");
            int layers = 0;
            for (; file.Contains($"{Prefix}layers.{layers}.input_layernorm.weight"); layers++)
            {
                string to = $"blk.{layers}.", from = $"layers.{layers}.";
                Numbers(to + "attn_norm.weight", from + "input_layernorm.weight");
                Numbers(to + "ffn_norm.weight", from + "post_attention_layernorm.weight");
                Numbers(to + "attn_q_norm.weight", from + "self_attn.q_norm.weight");
                Numbers(to + "attn_k_norm.weight", from + "self_attn.k_norm.weight");
                Matrix(to + "attn_q.weight", from + "self_attn.qkv_proj.weight", 0, query, compact);
                Matrix(to + "attn_k.weight", from + "self_attn.qkv_proj.weight", query, key, compact);
                Matrix(to + "attn_v.weight", from + "self_attn.qkv_proj.weight", query + key, key, compact);
                Matrix(to + "attn_output.weight", from + "self_attn.o_proj.weight", 0, Hidden, compact);
                Matrix(to + "ffn_gate.weight", from + "mlp.gate_up_proj.weight", 0, inner, compact);
                Matrix(to + "ffn_up.weight", from + "mlp.gate_up_proj.weight", inner, inner, compact);
                Matrix(to + "ffn_down.weight", from + "mlp.down_proj.weight", 0, Hidden, compact);
            }

            Metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                ["general.architecture"] = "qwen3",
                ["qwen3.vocab_size"] = Vocabulary,
                ["qwen3.context_length"] = YuE2Tokens.Context,
                ["qwen3.embedding_length"] = Hidden,
                ["qwen3.block_count"] = layers,
                ["qwen3.attention.head_count"] = heads,
                ["qwen3.attention.head_count_kv"] = key / head,
                ["qwen3.attention.key_length"] = head,
                ["qwen3.attention.value_length"] = head,
                ["qwen3.feed_forward_length"] = inner,
                ["qwen3.attention.layer_norm_rms_epsilon"] = TextEncoders.Qwen3HiddenStates.Eps,
                ["qwen3.rope.freq_base"] = YuE2SoundModel.RopeTheta,
                ["_opentailllm.has_qk_norm"] = true,
            };
        }
        catch
        {
            Dispose();
            throw;
        }
        Tensors = [.. _tensors.Values.Select(tensor => tensor.Info)];
    }

    /// <summary>Some rows of a matrix [rows, in] of the file.</summary>
    private void Matrix(string name, string source, int firstRow, int rows, bool compact)
    {
        source = Prefix + source;
        int width = _file.GetShape(source)[1];
        if (!_file.TryGetMappedPointer(source, out byte* mapped, out _, out string type)) throw new KeyNotFoundException($"{source} not found");
        var kind = type switch
        {
            "BF16" => DType.BFloat16,
            "F16" => DType.Float16,
            _ => throw new NotSupportedException($"YuE2: {source} is {type}; the language model is read from BF16 or F16."),
        };
        byte* at = mapped + (long)firstRow * width * 2;
        if (!compact)
        {
            Add(name, [width, rows], kind, at, (long)rows * width * 2);
            return;
        }

        int rowBytes = width / 32 * 34;
        byte* blocks = Own((long)rows * rowBytes);
        nint from = (nint)at, to = (nint)blocks;
        Parallel.For(0, rows, () => new float[width], (r, _, row) =>
        {
            Dequantize.ToFloat32(new ReadOnlySpan<byte>((byte*)from + (long)r * width * 2, width * 2), row, kind, width);
            FastVectorTypeConverter.ConvertF32ToQ8_0(row, new Span<byte>((byte*)to + (long)r * rowBytes, rowBytes));
            return row;
        }, _ => { });
        Add(name, [width, rows], DType.Q8_0, blocks, (long)rows * rowBytes);
    }

    /// <summary>A short row of numbers, in full precision.</summary>
    private void Numbers(string name, string source)
    {
        float[] values = _file.ReadF32(Prefix + source);
        byte* copy = Own((long)values.Length * sizeof(float));
        values.CopyTo(new Span<float>(copy, values.Length));
        Add(name, [values.Length], DType.Float32, copy, (long)values.Length * sizeof(float));
    }

    private byte* Own(long bytes)
    {
        var data = (byte*)NativeMemory.Alloc((nuint)bytes);
        _owned.Add((nint)data);
        return data;
    }

    private void Add(string name, long[] sizes, DType type, byte* data, long bytes) =>
        _tensors[name] = (new GgufTensorInfo(name, sizes.Length, sizes, type, DataOffset: 0), (nint)data, bytes);

    public GgufTensorInfo? FindTensor(string name) => _tensors.TryGetValue(name, out var tensor) ? tensor.Info : null;

    public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) => new((byte*)_tensors[tensor.Name].Data, checked((int)_tensors[tensor.Name].Bytes));

    public byte* GetTensorDataPtr(GgufTensorInfo tensor) => (byte*)_tensors[tensor.Name].Data;

    /// <summary>The scores of some neighbouring words, from what the last layer gives after its norm.</summary>
    public void Scores(ReadOnlySpan<float> state, int firstWord, Span<float> scores)
    {
        var (info, data, bytes) = _tensors["output.weight"];
        fixed (float* from = state, to = scores)
            Cpu.SimdKernels.MatVec(to, (byte*)data + bytes / Vocabulary * firstWord, from, scores.Length, Hidden, info.DType);
    }

    public void Dispose()
    {
        foreach (nint data in _owned) NativeMemory.Free((void*)data);
        _owned.Clear();
        _tensors.Clear();
    }
}
