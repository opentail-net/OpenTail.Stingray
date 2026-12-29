// Copyright (c) Zhongkai Fu. All rights reserved.
// Video sampling adapted from TensorSharp's EmbeddingGemma2MultimodalEncoder
// under BSD-3-Clause. See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Globalization;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>Sample a video into ordered image parts for the CPU EmbeddingGemma 2 encoder.</summary>
public static class GemmaEmbedding2Video
{
    /// <summary>Return source frame indices at the requested rate, spread across the clip when capped.</summary>
    public static int[] SampleFrameIndices(int sourceFrames, double sourceFps, double targetFps = 1, int maxFrames = 32)
    {
        if (sourceFrames <= 0 || !double.IsFinite(sourceFps) || sourceFps <= 0)
            throw new ArgumentOutOfRangeException(nameof(sourceFrames), "A positive frame count and rate are required.");
        if (!double.IsFinite(targetFps) || targetFps <= 0 || maxFrames is < 1 or > 128)
            throw new ArgumentOutOfRangeException(nameof(targetFps), "The target rate must be positive and the frame cap must be 1 to 128.");
        double sampled = Math.Max(1, Math.Floor(sourceFrames / sourceFps * targetFps));
        if (!double.IsFinite(sampled) || sampled > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(targetFps), "The requested sample count exceeds the supported range.");
        int count = (int)sampled, selected = Math.Min(count, maxFrames);
        var indices = new int[selected];
        for (int i = 0; i < selected; i++)
        {
            int sample = count <= maxFrames ? i : selected == 1 ? 0 : (int)Math.Floor((double)i * (count - 1) / (selected - 1));
            indices[i] = Math.Min(sourceFrames - 1, (int)Math.Floor(sample * sourceFps / targetFps));
        }
        return indices;
    }

    /// <summary>
    /// Encode sampled RGB frames as one embedding. The caller supplies a frame reader
    /// and owns video decoding. Timestamps can be included as text before each frame.
    /// </summary>
    public static GemmaEmbedding2ImageResult Embed(GemmaEmbedding2ImagePipeline pipeline, int sourceFrames,
        double sourceFps, Func<int, GemmaEmbedding2InputPart.Image> readFrame, double targetFps = 1,
        int maxFrames = 32, int videoSoftTokens = 140, bool includeTimestamps = false,
        int? dimensions = null, bool normalize = true, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(pipeline);
        ArgumentNullException.ThrowIfNull(readFrame);
        if (videoSoftTokens is not (70 or 140 or 280 or 560 or 1120))
            throw new ArgumentOutOfRangeException(nameof(videoSoftTokens), "Use a supported Gemma 4 soft-token budget.");
        int[] indices = SampleFrameIndices(sourceFrames, sourceFps, targetFps, maxFrames);
        var parts = new List<GemmaEmbedding2InputPart>(indices.Length * 2);
        foreach (int index in indices)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (includeTimestamps)
            {
                int seconds = checked((int)(index / sourceFps));
                parts.Add(new GemmaEmbedding2InputPart.Text(
                    (parts.Count == 0 ? "" : " ") + string.Create(CultureInfo.InvariantCulture, $"{seconds / 60:00}:{seconds % 60:00} ")));
            }
            var frame = readFrame(index) ?? throw new InvalidDataException("The video reader returned no frame.");
            parts.Add(frame with { MaxTokens = videoSoftTokens });
        }
        cancellationToken.ThrowIfCancellationRequested();
        return pipeline.Embed(parts, dimensions, normalize, cancellationToken);
    }
}
