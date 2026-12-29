using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Synthetic checks for the EmbeddingGemma (<c>gemma-embedding</c>) encoder that need no checkpoint: the layer pattern (sliding on
/// <c>il % 6 &lt; 5</c>, llama.cpp 36d818e16 <c>llama-hparams.cpp</c> 8 to 15), the GGUF routing in <see cref="EncoderPipelineFactory"/>, and the
/// refusals of another architecture and of a header without the required keys. The real-weight goldens are
/// <c>EncoderEmbeddingGoldenTests.GemmaEmbedding_*</c>.
/// </summary>
public sealed class GemmaEmbeddingSyntheticTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "gemma_embed_synth_" + Guid.NewGuid().ToString("N"));

    public GemmaEmbeddingSyntheticTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { }
    }

    [Fact]
    public void LayerPattern_IsFiveSlidingThenOneFull_OnAll24Layers()
    {
        var full = Enumerable.Range(0, 24).Where(il => !GemmaEmbeddingEncoder.IsSlidingLayer(il)).ToArray();
        Assert.Equal(new[] { 5, 11, 17, 23 }, full);
    }

    [Fact]
    public void GgufRouting_RecognisesBothGemmaEmbeddingArchitectures()
    {
        string gemma = WriteHeader("gemma.gguf", "gemma-embedding");
        string nomic = WriteHeader("nomic.gguf", "nomic-bert");
        string gemma2 = WriteHeader("gemma2.gguf", "gemma-embedding2");
        Assert.True(EncoderPipelineFactory.IsGgufGemmaEmbedding(gemma));
        Assert.True(EncoderPipelineFactory.IsGgufGemmaEmbedding(gemma2));
        Assert.False(EncoderPipelineFactory.IsGgufGemmaEmbedding(nomic));
        Assert.False(EncoderPipelineFactory.IsGgufBertEncoder(gemma));
    }

    [Fact]
    public void Load_RefusesAnotherArchitecture()
    {
        string path = WriteHeader("nomic-load.gguf", "nomic-bert");
        using var m = GgufModel.Open(path);
        Assert.Throws<NotSupportedException>(() => GemmaEmbeddingEncoder.Load(m));
    }

    [Fact]
    public void Load_RefusesAGemmaHeaderWithoutItsRequiredKeys()
    {
        string path = WriteHeader("gemma-nokeys.gguf", "gemma-embedding");
        using var m = GgufModel.Open(path);
        var ex = Assert.Throws<InvalidDataException>(() => GemmaEmbeddingEncoder.Load(m));
        Assert.Contains("gemma-embedding.embedding_length", ex.Message);
    }

    [Fact]
    public void Gemma2Load_RefusesAnIncompleteHeader()
    {
        using var model = GgufModel.Open(WriteHeader("gemma2-nokeys.gguf", "gemma-embedding2"));
        var ex = Assert.Throws<InvalidDataException>(() => GemmaEmbedding2Encoder.Load(model));
        Assert.Contains("gemma-embedding2.embedding_length", ex.Message);
    }

    /// <summary>Writes a metadata-only GGUF v3 header (no tensors) with <paramref name="arch"/> as <c>general.architecture</c>.</summary>
    private string WriteHeader(string name, string arch)
    {
        string path = Path.Combine(_dir, name);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var w = new BinaryWriter(fs, Encoding.UTF8);
        w.Write(0x46554747u); // "GGUF"
        w.Write(3u);          // version
        w.Write((ulong)0);    // tensor count
        w.Write((ulong)1);    // metadata count
        WriteString(w, "general.architecture");
        w.Write((uint)GgufValueType.String);
        WriteString(w, arch);
        long pad = 32 - (fs.Position % 32);
        if (pad != 32)
            for (long p = 0; p < pad; p++) w.Write((byte)0);
        return path;
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }
}
