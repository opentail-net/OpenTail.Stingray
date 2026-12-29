// Copyright (c) Zhongkai Fu. All rights reserved.
// The media sequence layout is adapted from TensorSharp under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Numerics.Tensors;
using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>One ordered text or RGB24 image part in an EmbeddingGemma 2 input.</summary>
public abstract record GemmaEmbedding2InputPart
{
    public sealed record Text(string Value) : GemmaEmbedding2InputPart;
    public sealed record Image(ReadOnlyMemory<byte> Rgb, int Width, int Height, int? MaxTokens = null) : GemmaEmbedding2InputPart;
}

/// <summary>A pooled embedding and the number of input rows used.</summary>
public sealed record GemmaEmbedding2ImageResult(float[] Vector, int Tokens);

/// <summary>CPU EmbeddingGemma 2 text/image encoder using its paired Gemma 4 vision projector.</summary>
public sealed class GemmaEmbedding2ImagePipeline : IDisposable
{
    private readonly GgufModel _textModel;
    private readonly GemmaEmbedding2Encoder _text;
    private readonly Gemma4VVisionModel _visionModel;
    private readonly Gemma4VVisionEncoder _vision;
    private readonly GgufTokenizer _tokenizer;
    private readonly int _imageStart, _imageEnd, _maxImageTokens;
    private bool _disposed;

    private GemmaEmbedding2ImagePipeline(GgufModel textModel, GemmaEmbedding2Encoder text,
        Gemma4VVisionModel visionModel, GgufTokenizer tokenizer, int maxImageTokens)
    {
        _textModel = textModel;
        _text = text;
        _visionModel = visionModel;
        _vision = new(visionModel);
        _tokenizer = tokenizer;
        _maxImageTokens = maxImageTokens;
        if (visionModel.ProjectionDim != text.HiddenSize)
            throw new InvalidDataException("Vision projection width must match the text model hidden width.");
        _imageStart = Control("<|image>");
        _imageEnd = Control("<image|>");
        _ = Gemma4VImageSizing.TargetSize(1, 1, visionModel.PatchSize, visionModel.NMerge, maxImageTokens);
    }

    /// <summary>Load a text GGUF and its matching gemma4v projector. The caller owns the returned pipeline.</summary>
    public static GemmaEmbedding2ImagePipeline Load(string textPath, string projectorPath, int maxImageTokens = 280)
    {
        var model = GgufModel.Open(textPath);
        GemmaEmbedding2Encoder? text = null;
        Gemma4VVisionModel? vision = null;
        try
        {
            text = GemmaEmbedding2Encoder.Load(model);
            var tokenizer = GgufTokenizer.FromGgufModel(model);
            vision = Gemma4VVisionModel.Open(projectorPath);
            return new(model, text, vision, tokenizer, maxImageTokens);
        }
        catch
        {
            vision?.Dispose();
            text?.Dispose();
            model.Dispose();
            throw;
        }
    }

    private int Control(string name) => _tokenizer.SpecialTokens.TryGetValue(name, out int id) && id >= 0
        ? id : throw new InvalidDataException($"EmbeddingGemma 2 tokenizer is missing '{name}'.");

    /// <summary>
    /// Encode ordered text and RGB images as one sequence. Image projections enter the
    /// transformer without the token-embedding scale. The result is mean-pooled.
    /// </summary>
    public GemmaEmbedding2ImageResult Embed(IReadOnlyList<GemmaEmbedding2InputPart> parts,
        int? dimensions = null, bool normalize = true, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(parts);
        if (parts.Count == 0) throw new ArgumentException("At least one input part is required.", nameof(parts));
        int size = dimensions ?? _text.EmbeddingDimensions;
        if (size != _text.EmbeddingDimensions && (size is not (128 or 256 or 512) || size > _text.EmbeddingDimensions))
            throw new ArgumentOutOfRangeException(nameof(dimensions));

        var ids = new List<int> { _tokenizer.BosTokenId };
        var imageRows = new List<float[]>();
        var pending = new StringBuilder();
        void CheckRoom(int additional)
        {
            if (additional < 0 || (long)ids.Count + additional > _text.MaxSequenceLength)
                throw new ArgumentException("Input exceeds the EmbeddingGemma 2 context length.", nameof(parts));
        }
        void Flush()
        {
            if (pending.Length == 0) return;
            string text = pending.ToString();
            if (text.Contains("<|image>", StringComparison.Ordinal) || text.Contains("<image|>", StringComparison.Ordinal))
                throw new ArgumentException("Supply images as image parts.", nameof(parts));
            var tokens = _tokenizer.Encode(text);
            CheckRoom(tokens.Count);
            ids.AddRange(tokens);
            pending.Clear();
        }

        foreach (var part in parts)
        {
            cancellationToken.ThrowIfCancellationRequested();
            switch (part)
            {
                case GemmaEmbedding2InputPart.Text text:
                    ArgumentNullException.ThrowIfNull(text.Value);
                    pending.Append(text.Value);
                    break;
                case GemmaEmbedding2InputPart.Image image:
                    Flush();
                    if (image.Width <= 0 || image.Height <= 0 ||
                        image.Rgb.Length != checked(image.Width * image.Height * 3))
                        throw new ArgumentException("Expected a complete RGB24 image.", nameof(parts));
                    int maxTokens = image.MaxTokens ?? _maxImageTokens;
                    var (w, h) = Gemma4VImageSizing.TargetSize(image.Width, image.Height,
                        _visionModel.PatchSize, _visionModel.NMerge, maxTokens);
                    int count = _vision.TokenCountFor(w, h);
                    CheckRoom(checked(count + 2));
                    var pixels = Gemma4VImageSizing.Preprocess(image.Rgb.Span, image.Width, image.Height,
                        _visionModel, maxTokens);
                    float[] rows = _vision.Forward(pixels.Chw, pixels.Width, pixels.Height);
                    if (rows.Length != checked(count * _text.HiddenSize))
                        throw new InvalidDataException("Invalid vision projection shape.");
                    ids.Add(_imageStart);
                    for (int i = 0; i < count; i++) ids.Add(-1);
                    ids.Add(_imageEnd);
                    imageRows.Add(rows);
                    break;
                default:
                    throw new ArgumentException("Unsupported or null input part.", nameof(parts));
            }
        }
        Flush();
        if (ids[^1] != _tokenizer.EosTokenId)
        {
            CheckRoom(1);
            ids.Add(_tokenizer.EosTokenId);
        }
        int length = checked(imageRows.Sum(row => row.Length));
        var raw = new float[length];
        int offset = 0;
        foreach (float[] row in imageRows) { row.CopyTo(raw, offset); offset += row.Length; }
        cancellationToken.ThrowIfCancellationRequested();
        float[] vector = _text.EncodeMixed(ids, raw);
        if (size != vector.Length) vector = vector[..size];
        if (normalize)
        {
            float norm = MathF.Sqrt(TensorPrimitives.SumOfSquares(vector));
            if (norm > 0) TensorPrimitives.Divide(vector, norm, vector);
        }
        return new(vector, ids.Count);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _visionModel.Dispose();
        _text.Dispose();
        _textModel.Dispose();
        _disposed = true;
    }
}
