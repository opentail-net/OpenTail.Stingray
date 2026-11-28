using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Synthetic checks of the GGUF encoder header reader (no checkpoint): the nomic-bert keys (llama.cpp <c>nomic-bert.cpp</c> layout) and the
/// bert keys, which must be read exactly as before. The NomicBERT rotary base, the epsilon and the family are what the real-weight golden
/// depends on, so each is pinned here.
/// </summary>
public sealed class EncoderConfigGgufTests
{
    private static Dictionary<string, object> NomicHeader() => new()
    {
        ["general.architecture"] = "nomic-bert",
        ["nomic-bert.embedding_length"] = 768,
        ["nomic-bert.block_count"] = 12,
        ["nomic-bert.attention.head_count"] = 12,
        ["nomic-bert.feed_forward_length"] = 3072,
        ["nomic-bert.context_length"] = 2048,
        ["nomic-bert.vocab_size"] = 30522,
        ["nomic-bert.attention.layer_norm_epsilon"] = 1e-12f,
        ["nomic-bert.rope.freq_base"] = 1000f,
        ["nomic-bert.pooling_type"] = 1,
    };

    [Fact]
    public void NomicBert_Header_ReadsTheNomicKeys_RotaryBaseAndSwiGluFamily()
    {
        var c = EncoderConfig.FromGguf(NomicHeader(), typeVocabSize: 2);

        Assert.Equal(EncoderFamily.NomicBert, c.Family);
        Assert.Equal("nomic-bert", c.ModelType);
        Assert.Equal(768, c.HiddenSize);
        Assert.Equal(12, c.NumLayers);
        Assert.Equal(12, c.NumHeads);
        Assert.Equal(3072, c.IntermediateSize);
        Assert.Equal(2048, c.MaxPositions);
        Assert.Equal(30522, c.VocabSize);
        Assert.Equal(2, c.TypeVocabSize);
        Assert.Equal(0, c.PositionOffset);
        Assert.Equal("swiglu", c.HiddenAct);
        Assert.Equal(1e-12f, c.LayerNormEps);
        Assert.Equal(1000f, c.RopeTheta);
    }

    [Fact]
    public void NomicBert_WithoutRopeBase_DefaultsToTenThousand()
    {
        var md = NomicHeader();
        md.Remove("nomic-bert.rope.freq_base");

        Assert.Equal(10000f, EncoderConfig.FromGguf(md, typeVocabSize: 2).RopeTheta);
    }

    [Fact]
    public void Bert_Header_IsReadAsBefore_AbsolutePositionsGeluAndNoRope()
    {
        var md = new Dictionary<string, object>
        {
            ["general.architecture"] = "bert",
            ["bert.embedding_length"] = 384,
            ["bert.block_count"] = 6,
            ["bert.attention.head_count"] = 12,
            ["bert.feed_forward_length"] = 1536,
            ["bert.context_length"] = 512,
            ["bert.attention.layer_norm_epsilon"] = 1e-12f,
        };

        var c = EncoderConfig.FromGguf(md, typeVocabSize: 2);

        Assert.Equal(EncoderFamily.Bert, c.Family);
        Assert.Equal("bert", c.ModelType);
        Assert.Equal(384, c.HiddenSize);
        Assert.Equal(512, c.MaxPositions);
        Assert.Equal("gelu", c.HiddenAct);
        Assert.Equal(0f, c.RopeTheta);
        Assert.True(c.GeluTanh);            // llama.cpp's BERT graph: ggml_gelu (tanh form)
    }

    [Fact]
    public void JinaBertV2_Header_ReadsTheGatedFamily_AlibiBiasAndTheLongContext()
    {
        var md = new Dictionary<string, object>
        {
            ["general.architecture"] = "jina-bert-v2",
            ["jina-bert-v2.embedding_length"] = 768,
            ["jina-bert-v2.block_count"] = 12,
            ["jina-bert-v2.attention.head_count"] = 12,
            ["jina-bert-v2.feed_forward_length"] = 3072,
            ["jina-bert-v2.context_length"] = 8192,
            ["jina-bert-v2.vocab_size"] = 30528,
            ["jina-bert-v2.attention.layer_norm_epsilon"] = 1e-12f,
            ["jina-bert-v2.pooling_type"] = 1,
        };

        var c = EncoderConfig.FromGguf(md, typeVocabSize: 2);

        Assert.Equal(EncoderFamily.JinaBertV2, c.Family);
        Assert.Equal("jina-bert-v2", c.ModelType);
        Assert.Equal(12, c.NumHeads);
        Assert.Equal(8192, c.MaxPositions);
        Assert.Equal(30528, c.VocabSize);
        Assert.Equal(0, c.PositionOffset);
        Assert.Equal("gelu-glu", c.HiddenAct);
        Assert.Equal(8f, c.AlibiMaxBias);   // llama.cpp jina-bert-v2.cpp: f_max_alibi_bias = 8 (no GGUF key)
        Assert.Equal(0f, c.RopeTheta);      // no rotary
    }

    [Fact]
    public void UnknownArchitecture_IsRefused_NamingTheSupportedOnes()
    {
        var md = NomicHeader();
        md["general.architecture"] = "llama";

        var ex = Assert.Throws<NotSupportedException>(() => EncoderConfig.FromGguf(md, typeVocabSize: 2));
        Assert.Contains("nomic-bert", ex.Message);
    }
}
