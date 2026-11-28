using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// What the two ModernBERT pipelines (<see cref="ModernBertRerankPipeline"/> and <see cref="ModernBertEmbeddingPipeline"/>) share: the open
/// GGUF, its tokenizer, the encoder and the BOS and EOS ids. <see cref="Open"/> is the one place that loads them and closes the GGUF
/// again when a step fails. The pipelines keep only their framing and their public methods.
/// </summary>
internal sealed class ModernBertCheckpoint : IDisposable
{
    private readonly GgufModel _model;

    private ModernBertCheckpoint(string name, GgufModel model, GgufTokenizer tokenizer, ModernBertEncoder encoder)
    {
        Name = name;
        _model = model;
        Tokenizer = tokenizer;
        Encoder = encoder;
        Bos = tokenizer.BosTokenId;
        Eos = tokenizer.EosTokenId;
    }

    /// <summary>The GGUF's file name, reported as the model name.</summary>
    public string Name { get; }
    public GgufTokenizer Tokenizer { get; }
    public ModernBertEncoder Encoder { get; }
    public int Bos { get; }
    public int Eos { get; }

    /// <summary>Opens the GGUF and loads the tokenizer and the encoder. The caller disposes the result.</summary>
    public static ModernBertCheckpoint Open(string path)
    {
        var model = GgufModel.Open(path);
        try
        {
            var tokenizer = GgufTokenizer.FromGgufModel(model);
            var encoder = ModernBertEncoder.Load(model);
            return new ModernBertCheckpoint(Path.GetFileName(path), model, tokenizer, encoder);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        Encoder.Dispose();
        _model.Dispose();
    }
}
