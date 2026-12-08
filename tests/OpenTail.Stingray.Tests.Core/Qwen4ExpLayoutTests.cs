using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Qwen4Exp tensor-name resolution for the two GGUF layouts (older names; newer merged names from llama.cpp
/// de96f03 qwen4exp.cpp). Uses synthetic F32 files only: no checkpoint is read.
/// </summary>
public sealed class Qwen4ExpLayoutTests : IDisposable
{
    private readonly List<string> _files = [];

    // Small synthetic shape: n_embd 4, hc 2 (hc_dim 8), low_rank 3, ssm state 2, groups 1, dt_rank 2.
    // conv_dim = 2*2*1 + 2*2 = 8, value_dim = 4, beta/alpha rows = 2 each.
    private static Qwen4ExpHyperparams SmallHp() => Qwen4ExpHyperparams.FromMetadata(new Dictionary<string, object>
    {
        ["qwen4exp.ssm.state_size"] = 2,
        ["qwen4exp.ssm.group_count"] = 1,
        ["qwen4exp.ssm.time_step_rank"] = 2,
        ["qwen4exp.hyper_connection.count"] = 2,
        ["qwen4exp.hyper_connection.low_rank"] = 3,
    }, totalLayers: 4);

    public void Dispose()
    {
        foreach (var f in _files)
        {
            try { File.Delete(f); } catch { }
        }
    }

    [Fact]
    public void Hyperparams_NewerDottedKeys_WinOverOlderUnderscoreKeys()
    {
        var hp = Qwen4ExpHyperparams.FromMetadata(new Dictionary<string, object>
        {
            ["qwen4exp.attention.indexer.head_count"] = 4,
            ["qwen4exp.attention.indexer.key_length"] = 128,
            ["qwen4exp.attention.indexer.top_k"] = 2048,
            ["qwen4exp.embedding_length_per_layer_input"] = 128,
            ["qwen4exp.attention.indexer_head_count"] = 99,
            ["qwen4exp.attention.indexer_key_length"] = 99,
            ["qwen4exp.attention.indexer_top_k"] = 99,
            ["qwen4exp.embedding_length_per_layer"] = 99,
        }, totalLayers: 40);

        Assert.Equal(4, hp.IndexerHeadCount);
        Assert.Equal(128, hp.IndexerKeyLength);
        Assert.Equal(2048, hp.IndexerTopK);
        Assert.Equal(128, hp.PleEmbeddingLengthPerLayer);
    }

    [Fact]
    public void Hyperparams_OlderUnderscoreKeys_AreUsedWhenDottedKeysAreAbsent()
    {
        var hp = Qwen4ExpHyperparams.FromMetadata(new Dictionary<string, object>
        {
            ["qwen4exp.attention.indexer_head_count"] = 4,
            ["qwen4exp.attention.indexer_key_length"] = 128,
            ["qwen4exp.attention.indexer_top_k"] = 2048,
            ["qwen4exp.embedding_length_per_layer"] = 64,
        }, totalLayers: 40);

        Assert.Equal(4, hp.IndexerHeadCount);
        Assert.Equal(128, hp.IndexerKeyLength);
        Assert.Equal(2048, hp.IndexerTopK);
        Assert.Equal(64, hp.PleEmbeddingLengthPerLayer);
    }

    [Fact]
    public void LoadLayer_NewerMergedLayout_SplitsRowsIntoZeroCopyViews()
    {
        // qkv_gate rows [qkv(8) ; gate(4)], beta_alpha rows [beta(2) ; alpha(2)], hc_attn_down_inject rows [down(3) ; inject(2)].
        // Element value = row * 100 + col, so every view can be checked by the value at its first element.
        string path = WriteGguf(
            Tensor("blk.0.attn_qkv_gate.weight", [4, 12]),
            Tensor("blk.0.ssm_beta_alpha.weight", [4, 4]),
            Tensor("blk.0.hc_attn_down_inject.weight", [8, 5]),
            Tensor("blk.0.hc_attn_norm.weight", [8]));
        using var model = GgufModel.Open(path);

        var layer = Qwen4ExpTensorSet.LoadLayer(model, 0, isRecr: true, isPle: false, SmallHp());

        Assert.Equal(new long[] { 4, 8 }, layer.AttnQkv!.Value.Info.Dimensions);
        Assert.Equal(new long[] { 4, 4 }, layer.AttnGate!.Value.Info.Dimensions);
        Assert.Equal(0f, Read(layer.AttnQkv!.Value, 0));
        Assert.Equal(703f, Read(layer.AttnQkv!.Value, 7 * 4 + 3));
        Assert.Equal(800f, Read(layer.AttnGate!.Value, 0));
        Assert.Equal(1103f, Read(layer.AttnGate!.Value, 3 * 4 + 3));

        Assert.Equal(0f, Read(layer.SsmBeta!.Value, 0));
        Assert.Equal(100f, Read(layer.SsmBeta!.Value, 1 * 4));
        Assert.Equal(200f, Read(layer.SsmAlpha!.Value, 0));
        Assert.Equal(300f, Read(layer.SsmAlpha!.Value, 1 * 4));

        Assert.Equal(new long[] { 8, 3 }, layer.HcAttnDown!.Value.Info.Dimensions);
        Assert.Equal(new long[] { 8, 2 }, layer.HcAttnInject!.Value.Info.Dimensions);
        Assert.Equal(0f, Read(layer.HcAttnDown!.Value, 0));
        Assert.Equal(201f, Read(layer.HcAttnDown!.Value, 2 * 8 + 1));
        Assert.Equal(300f, Read(layer.HcAttnInject!.Value, 0));
        Assert.Equal(401f, Read(layer.HcAttnInject!.Value, 1 * 8 + 1));

        // Names that are not merged are still resolved as before.
        Assert.NotNull(layer.HcAttnNorm);
        Assert.Equal("blk.0.hc_attn_norm.weight", layer.HcAttnNorm!.Value.Name);
    }

    [Fact]
    public void LoadLayer_OlderSeparateLayout_ResolvesOriginalNamesAndPointers()
    {
        string path = WriteGguf(
            Tensor("blk.0.attn_qkv.weight", [4, 8]),
            Tensor("blk.0.attn_gate.weight", [4, 4]),
            Tensor("blk.0.ssm_beta.weight", [4, 2]),
            Tensor("blk.0.ssm_alpha.weight", [4, 2]),
            Tensor("blk.0.hc_attn_down.weight", [8, 3]),
            Tensor("blk.0.hc_attn_inject.weight", [8, 2]));
        using var model = GgufModel.Open(path);

        var layer = Qwen4ExpTensorSet.LoadLayer(model, 0, isRecr: true, isPle: false, SmallHp());

        AssertSameTensor(model, "blk.0.attn_qkv.weight", layer.AttnQkv);
        AssertSameTensor(model, "blk.0.attn_gate.weight", layer.AttnGate);
        AssertSameTensor(model, "blk.0.ssm_beta.weight", layer.SsmBeta);
        AssertSameTensor(model, "blk.0.ssm_alpha.weight", layer.SsmAlpha);
        AssertSameTensor(model, "blk.0.hc_attn_down.weight", layer.HcAttnDown);
        AssertSameTensor(model, "blk.0.hc_attn_inject.weight", layer.HcAttnInject);
    }

    [Fact]
    public void LoadLayer_QsaLayer_IndexerNamesResolvePerTensor()
    {
        // Newer name for q_proj, older name for k_proj: each tensor takes whichever name the file has.
        string path = WriteGguf(
            Tensor("blk.3.indexer.q_proj.weight", [4, 6]),
            Tensor("blk.3.index_k_proj.weight", [4, 2]),
            Tensor("blk.3.indexer.q_norm.weight", [2]));
        using var model = GgufModel.Open(path);

        var layer = Qwen4ExpTensorSet.LoadLayer(model, 3, isRecr: false, isPle: false, SmallHp());

        Assert.Equal("blk.3.indexer.q_proj.weight", layer.IndexQProj!.Value.Name);
        Assert.Equal("blk.3.index_k_proj.weight", layer.IndexKProj!.Value.Name);
        Assert.Equal("blk.3.indexer.q_norm.weight", layer.IndexQNorm!.Value.Name);
        Assert.Null(layer.IndexKNorm);
    }

    [Fact]
    public void LoadLayer_MergedTensorWithoutHyperparameters_Throws()
    {
        string path = WriteGguf(Tensor("blk.0.attn_qkv_gate.weight", [4, 12]));
        using var model = GgufModel.Open(path);

        var ex = Assert.Throws<InvalidOperationException>(() =>
            Qwen4ExpTensorSet.LoadLayer(model, 0, isRecr: true, isPle: false, hp: null));
        Assert.Contains("blk.0.attn_qkv_gate.weight", ex.Message);
    }

    [Fact]
    public void LoadLayer_MergedRowCountDisagreesWithHyperparameters_Throws()
    {
        // Hyperparameters expect 8 + 4 = 12 rows; the file has 11.
        string path = WriteGguf(Tensor("blk.0.attn_qkv_gate.weight", [4, 11]));
        using var model = GgufModel.Open(path);

        var ex = Assert.Throws<InvalidOperationException>(() =>
            Qwen4ExpTensorSet.LoadLayer(model, 0, isRecr: true, isPle: false, SmallHp()));
        Assert.Contains("has 11 rows", ex.Message);
    }

    private static (string Name, long[] Dims, float[] Values) Tensor(string name, long[] dims)
    {
        long count = 1;
        foreach (var d in dims) count *= d;
        var values = new float[count];
        // Row-major over [cols, rows]: row r holds r*100 + column.
        long cols = dims[0];
        for (long i = 0; i < count; i++)
            values[i] = (i / cols) * 100f + i % cols;
        return (name, dims, values);
    }

    private static unsafe float Read(Qwen4ExpTensorRef t, long index) => ((float*)t.DataPtr)[index];

    private static void AssertSameTensor(GgufModel model, string name, Qwen4ExpTensorRef? actual)
    {
        Assert.NotNull(actual);
        Assert.Equal(name, actual!.Value.Name);
        unsafe
        {
            Assert.True(actual.Value.DataPtr == model.GetTensorDataPtr(model.FindTensor(name)!.Value),
                $"'{name}' should point at the whole tensor");
        }
    }

    private string WriteGguf(params (string Name, long[] Dims, float[] Values)[] tensors)
    {
        string path = Path.Combine(Path.GetTempPath(), $"qwen4exp-layout-{Guid.NewGuid():N}.gguf");
        _files.Add(path);
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);

        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);
        bw.Write((ulong)tensors.Length);
        bw.Write(0UL); // no metadata

        ulong offset = 0;
        foreach (var t in tensors)
        {
            var nameBytes = Encoding.UTF8.GetBytes(t.Name);
            bw.Write((ulong)nameBytes.Length);
            bw.Write(nameBytes);
            bw.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) bw.Write((ulong)d);
            bw.Write((uint)DType.Float32);
            bw.Write(offset);
            offset += (ulong)(t.Values.Length * sizeof(float));
        }

        long pad = (32 - fs.Position % 32) % 32;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        foreach (var t in tensors)
            foreach (var v in t.Values) bw.Write(v);

        return path;
    }
}
