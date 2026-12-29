// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is adapted from TensorSharp's Lfm3VisionEncoder.cs and is licensed under the
// BSD-3-Clause license. See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Numerics.Tensors;

namespace OpenTail.Stingray.Vision;

/// <summary>
/// Experimental CPU forward for the LFM3-VL image tower and projector. This remains internal
/// until end-to-end image prompt parity is established.
/// </summary>
internal sealed unsafe class Lfm3VisionEncoder : IDisposable
{
    private const int EmbeddingLength = 1024;
    private const int ProjectionLength = 2048;
    private const int PatchLength = 3 * 16 * 16;
    private const int HeadCount = 16;
    private const int KvHeadCount = 8;
    private const int HeadDim = EmbeddingLength / HeadCount;
    private const float RopeTheta = 1_000_000f;

    private readonly GgufModel _gguf;
    private readonly float _eps;
    private readonly int _feedForwardLength;
    private readonly VisionTensorRef _patch0, _patch1, _embeddingNorm;
    private readonly float[] _inputNormWeight, _inputNormBias, _projector0Bias, _projector2Bias;
    private readonly VisionTensorRef _projector0, _projector2;
    private readonly Block[] _blocks;
    private bool _disposed;

    private sealed class Block
    {
        public bool IsConvolution;
        public VisionTensorRef Ln1, Ln2, Gate, Up, Down;
        public VisionTensorRef ConvIn, ConvKernel, ConvOut;
        public float[]? ConvKernelValues;
        public VisionTensorRef Query, Key, Value, AttentionOut, QueryNorm, KeyNorm;
    }

    private Lfm3VisionEncoder(GgufModel gguf)
    {
        _gguf = gguf;
        ValidateMetadata(gguf, out float eps, out int feedForwardLength);
        _eps = eps;
        _feedForwardLength = feedForwardLength;

        _patch0 = Require("v.patch_embd.weight", DType.Float16, [16, 16, 3, EmbeddingLength]);
        _patch1 = Require("v.patch_embd.weight.1", DType.Float16, [16, 16, 3, EmbeddingLength]);
        _embeddingNorm = Require("v.embedding_norm.weight", DType.Float32, [EmbeddingLength]);

        _inputNormWeight = LoadFloats(Require("mm.input_norm.weight", DType.Float32, [EmbeddingLength]));
        _inputNormBias = LoadFloats(Require("mm.input_norm.bias", DType.Float32, [EmbeddingLength]));
        _projector0 = Require("mm.0.weight", DType.Q8_0, [4 * EmbeddingLength, 4 * EmbeddingLength]);
        _projector0Bias = LoadFloats(Require("mm.0.bias", DType.Float32, [4 * EmbeddingLength]));
        _projector2 = Require("mm.2.weight", DType.Q8_0, [4 * EmbeddingLength, ProjectionLength]);
        _projector2Bias = LoadFloats(Require("mm.2.bias", DType.Float32, [ProjectionLength]));

        _blocks = new Block[14];
        for (int layer = 0; layer < _blocks.Length; layer++)
        {
            string prefix = $"v.blk.{layer}.";
            var block = new Block
            {
                Ln1 = Require(prefix + "ln1.weight", DType.Float32, [EmbeddingLength]),
                Ln2 = Require(prefix + "ln2.weight", DType.Float32, [EmbeddingLength]),
                Gate = Require(prefix + "ffn_gate.weight", DType.Q8_0, [EmbeddingLength, _feedForwardLength]),
                Up = Require(prefix + "ffn_up.weight", DType.Q8_0, [EmbeddingLength, _feedForwardLength]),
                Down = Require(prefix + "ffn_down.weight", DType.Q8_0, [_feedForwardLength, EmbeddingLength]),
            };

            block.IsConvolution = gguf.FindTensor(prefix + "conv2d_in_proj.weight").HasValue;
            if (block.IsConvolution)
            {
                block.ConvIn = Require(prefix + "conv2d_in_proj.weight", DType.Q8_0, [EmbeddingLength, 3 * EmbeddingLength]);
                block.ConvKernel = Require(prefix + "conv2d_spatial.weight", DType.Float32, [3, 3, 1, EmbeddingLength]);
                block.ConvKernelValues = LoadFloats(block.ConvKernel);
                block.ConvOut = Require(prefix + "conv2d_out_proj.weight", DType.Q8_0, [EmbeddingLength, EmbeddingLength]);
            }
            else
            {
                block.Query = Require(prefix + "attn_q.weight", DType.Q8_0, [EmbeddingLength, EmbeddingLength]);
                block.Key = Require(prefix + "attn_k.weight", DType.Q8_0, [EmbeddingLength, KvHeadCount * HeadDim]);
                block.Value = Require(prefix + "attn_v.weight", DType.Q8_0, [EmbeddingLength, KvHeadCount * HeadDim]);
                block.AttentionOut = Require(prefix + "attn_out.weight", DType.Q8_0, [EmbeddingLength, EmbeddingLength]);
                block.QueryNorm = Require(prefix + "attn_q_norm.weight", DType.Float32, [HeadDim]);
                block.KeyNorm = Require(prefix + "attn_k_norm.weight", DType.Float32, [HeadDim]);
            }
            _blocks[layer] = block;
        }
    }

    public static Lfm3VisionEncoder Open(string mmprojPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mmprojPath);
        var gguf = GgufModel.Open(mmprojPath);
        try
        {
            return new Lfm3VisionEncoder(gguf);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    /// <summary>Encode a preprocessed, normalized CHW image with sides divisible by 32.</summary>
    public float[] Forward(ReadOnlySpan<float> chw, int width, int height)
        => ForwardPair(chw, chw, width, height);

    /// <summary>Encode two normalized frames as one temporal patch.</summary>
    internal float[] ForwardPair(ReadOnlySpan<float> chw, ReadOnlySpan<float> nextChw, int width, int height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (width < 32 || height < 32 || width % 32 != 0 || height % 32 != 0)
            throw new ArgumentException($"LFM3 preprocessed dimensions must be positive multiples of 32, got {width}x{height}.");
        if (chw.Length != 3L * width * height || nextChw.Length != chw.Length)
            throw new ArgumentException($"Expected {3L * width * height} CHW floats for {width}x{height}, got {chw.Length}.", nameof(chw));

        int gridWidth = width / 16, gridHeight = height / 16;
        int tokenCount = checked(gridWidth * gridHeight);
        float[] patches = Lfm3ImageProcessor.Patchify(chw.ToArray(), width, height);
        float[] nextPatches = Lfm3ImageProcessor.Patchify(nextChw.ToArray(), width, height);
        var hidden = new float[tokenCount * EmbeddingLength];
        var second = new float[hidden.Length];
        VisionOps.MatVecAny(patches, _patch0.Data, _patch0.Info.DType, null, tokenCount, PatchLength, EmbeddingLength, hidden);
        VisionOps.MatVecAny(nextPatches, _patch1.Data, _patch1.Info.DType, null, tokenCount, PatchLength, EmbeddingLength, second);
        TensorPrimitives.Add(hidden, second, hidden);
        RmsNorm(hidden, tokenCount, EmbeddingLength, _embeddingNorm, _eps);

        var normed = new float[hidden.Length];
        var mixed = new float[hidden.Length];
        var query = new float[hidden.Length];
        var key = new float[tokenCount * KvHeadCount * HeadDim];
        var value = new float[key.Length];
        var attention = new float[hidden.Length];
        int maxFfnValues = checked(tokenCount * _feedForwardLength);
        var gate = new float[maxFfnValues];
        var up = new float[maxFfnValues];

        for (int layer = 0; layer < _blocks.Length; layer++)
        {
            Block block = _blocks[layer];
            Array.Copy(hidden, normed, hidden.Length);
            RmsNorm(normed, tokenCount, EmbeddingLength, block.Ln1, _eps);

            if (block.IsConvolution)
            {
                var convProjection = new float[checked(tokenCount * 3 * EmbeddingLength)];
                VisionOps.MatVecAny(normed, block.ConvIn.Data, block.ConvIn.Info.DType, null,
                    tokenCount, EmbeddingLength, 3 * EmbeddingLength, convProjection, q8ActivationRounding: MidpointRounding.ToEven);
                var gated = new float[hidden.Length];
                var middle = new float[hidden.Length];
                for (int token = 0; token < tokenCount; token++)
                {
                    int source = token * 3 * EmbeddingLength;
                    int destination = token * EmbeddingLength;
                    for (int channel = 0; channel < EmbeddingLength; channel++)
                    {
                        float first = convProjection[source + channel];
                        middle[destination + channel] = convProjection[source + EmbeddingLength + channel];
                        gated[destination + channel] = first * convProjection[source + 2 * EmbeddingLength + channel];
                    }
                }

                var convolved = Depthwise3x3(gated, gridWidth, gridHeight, block.ConvKernelValues!);
                TensorPrimitives.Multiply(middle, convolved, mixed);
                VisionOps.MatVecAny(mixed, block.ConvOut.Data, block.ConvOut.Info.DType, null,
                    tokenCount, EmbeddingLength, EmbeddingLength, attention, q8ActivationRounding: MidpointRounding.ToEven);
            }
            else
            {
                VisionOps.MatVecAny(normed, block.Query.Data, block.Query.Info.DType, null,
                    tokenCount, EmbeddingLength, EmbeddingLength, query, q8ActivationRounding: MidpointRounding.ToEven);
                VisionOps.MatVecAny(normed, block.Key.Data, block.Key.Info.DType, null,
                    tokenCount, EmbeddingLength, KvHeadCount * HeadDim, key, q8ActivationRounding: MidpointRounding.ToEven);
                VisionOps.MatVecAny(normed, block.Value.Data, block.Value.Info.DType, null,
                    tokenCount, EmbeddingLength, KvHeadCount * HeadDim, value, q8ActivationRounding: MidpointRounding.ToEven);
                RmsNorm(query, tokenCount * HeadCount, HeadDim, block.QueryNorm, _eps);
                RmsNorm(key, tokenCount * KvHeadCount, HeadDim, block.KeyNorm, _eps);
                VisionOps.ApplyMRoPE(query, key, gridWidth, gridHeight, HeadCount, KvHeadCount, HeadDim,
                    RopeTheta, independentSections: true);
                VisionOps.AttentionGqa(query, key, value, tokenCount, HeadCount, KvHeadCount, HeadDim, mixed);
                VisionOps.MatVecAny(mixed, block.AttentionOut.Data, block.AttentionOut.Info.DType, null,
                    tokenCount, EmbeddingLength, EmbeddingLength, attention, q8ActivationRounding: MidpointRounding.ToEven);
            }
            TensorPrimitives.Add(hidden, attention, hidden);

            Array.Copy(hidden, normed, hidden.Length);
            RmsNorm(normed, tokenCount, EmbeddingLength, block.Ln2, _eps);
            VisionOps.MatVecAny(normed, block.Gate.Data, block.Gate.Info.DType, null,
                tokenCount, EmbeddingLength, _feedForwardLength, gate, q8ActivationRounding: MidpointRounding.ToEven);
            VisionOps.MatVecAny(normed, block.Up.Data, block.Up.Info.DType, null,
                tokenCount, EmbeddingLength, _feedForwardLength, up, q8ActivationRounding: MidpointRounding.ToEven);
            VisionOps.Silu(gate.AsSpan(0, maxFfnValues));
            TensorPrimitives.Multiply(gate.AsSpan(0, maxFfnValues), up.AsSpan(0, maxFfnValues), up.AsSpan(0, maxFfnValues));
            VisionOps.MatVecAny(up, block.Down.Data, block.Down.Info.DType, null,
                tokenCount, _feedForwardLength, EmbeddingLength, attention, q8ActivationRounding: MidpointRounding.ToEven);
            TensorPrimitives.Add(hidden, attention, hidden);
        }

        fixed (float* normWeight = _inputNormWeight, normBias = _inputNormBias)
            VisionOps.LayerNorm(hidden, tokenCount, EmbeddingLength, normWeight, normBias, 1e-6f);

        int mergedWidth = gridWidth / 2, mergedHeight = gridHeight / 2;
        int mergedCount = checked(mergedWidth * mergedHeight);
        var merged = new float[checked(mergedCount * 4 * EmbeddingLength)];
        for (int y = 0; y < mergedHeight; y++)
        for (int x = 0; x < mergedWidth; x++)
        {
            int outputOffset = (y * mergedWidth + x) * 4 * EmbeddingLength;
            int topLeft = (2 * y * gridWidth + 2 * x) * EmbeddingLength;
            int topRight = topLeft + EmbeddingLength;
            int bottomLeft = topLeft + gridWidth * EmbeddingLength;
            int bottomRight = bottomLeft + EmbeddingLength;
            Array.Copy(hidden, topLeft, merged, outputOffset, EmbeddingLength);
            Array.Copy(hidden, topRight, merged, outputOffset + EmbeddingLength, EmbeddingLength);
            Array.Copy(hidden, bottomLeft, merged, outputOffset + 2 * EmbeddingLength, EmbeddingLength);
            Array.Copy(hidden, bottomRight, merged, outputOffset + 3 * EmbeddingLength, EmbeddingLength);
        }

        var projected = new float[merged.Length];
        fixed (float* bias = _projector0Bias)
            VisionOps.MatVecAny(merged, _projector0.Data, _projector0.Info.DType, bias,
                mergedCount, 4 * EmbeddingLength, 4 * EmbeddingLength, projected, q8ActivationRounding: MidpointRounding.ToEven);
        OpenTail.Stingray.Cpu.ErfGelu.InPlace(projected);
        var output = new float[checked(mergedCount * ProjectionLength)];
        fixed (float* bias = _projector2Bias)
            VisionOps.MatVecAny(projected, _projector2.Data, _projector2.Info.DType, bias,
                mergedCount, 4 * EmbeddingLength, ProjectionLength, output, q8ActivationRounding: MidpointRounding.ToEven);
        return output;
    }

    private static float[] Depthwise3x3(float[] input, int width, int height, float[] weights)
    {
        int channels = EmbeddingLength;
        var output = new float[input.Length];
        Parallel.For(0, height, y =>
        {
            for (int x = 0; x < width; x++)
            for (int channel = 0; channel < channels; channel++)
            {
                float sum = 0f;
                for (int ky = 0; ky < 3; ky++)
                {
                    int iy = y + ky - 1;
                    if ((uint)iy >= (uint)height) continue;
                    for (int kx = 0; kx < 3; kx++)
                    {
                        int ix = x + kx - 1;
                        if ((uint)ix >= (uint)width) continue;
                        float w = weights[channel * 9 + ky * 3 + kx];
                        sum += input[(iy * width + ix) * channels + channel] * w;
                    }
                }
                output[(y * width + x) * channels + channel] = sum;
            }
        });
        return output;
    }

    private VisionTensorRef Require(string name, DType dtype, long[] shape)
    {
        var info = _gguf.FindTensor(name)
            ?? throw new InvalidDataException($"LFM3 mmproj is missing tensor '{name}'.");
        if (info.DType != dtype)
            throw new NotSupportedException($"LFM3 tensor '{name}' uses {info.DType}, expected {dtype}.");
        if (!info.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LFM3 tensor '{name}' has shape [{string.Join(',', info.Dimensions)}], expected [{string.Join(',', shape)}].");
        return new VisionTensorRef(info, _gguf.GetTensorDataPtr(info));
    }

    private static void ValidateMetadata(GgufModel gguf, out float eps, out int feedForwardLength)
    {
        if (gguf.GetMetadata("general.architecture", "") != "clip" ||
            gguf.GetMetadata("clip.vision.projector_type", "") != "lfm3vl" ||
            !gguf.GetMetadata("clip.has_vision_encoder", false))
            throw new NotSupportedException("The mmproj does not contain an LFM3-VL vision encoder.");

        RequireEquals("clip.vision.patch_size", 16);
        RequireEquals("clip.vision.spatial_merge_size", 2);
        RequireEquals("clip.vision.embedding_length", EmbeddingLength);
        RequireEquals("clip.vision.block_count", 14);
        RequireEquals("clip.vision.projection_dim", ProjectionLength);
        RequireEquals("clip.vision.attention.head_count", HeadCount);
        RequireEquals("clip.vision.attention.head_count_kv", KvHeadCount);
        if (!gguf.GetMetadata("clip.use_silu", true))
            throw new NotSupportedException("The LFM3-VL vision tower does not declare a SwiGLU FFN.");
        if (gguf.GetMetadata("clip.vision.image_resize_algo", "bicubic") != "bicubic")
            throw new NotSupportedException("The LFM3 image processor requires bicubic image resizing.");
        ValidateRgbMetadata("clip.vision.image_mean", 0.5f);
        ValidateRgbMetadata("clip.vision.image_std", 0.5f);

        feedForwardLength = gguf.GetMetadata("clip.vision.feed_forward_length", 0);
        eps = gguf.GetMetadata("clip.vision.attention.layer_norm_epsilon", 0f);
        if (feedForwardLength < 1 || !float.IsFinite(eps) || eps <= 0f)
            throw new InvalidDataException("LFM3 mmproj has invalid feed-forward width or normalization epsilon.");

        void RequireEquals(string key, int expected)
        {
            int actual = gguf.GetMetadata(key, 0);
            if (actual != expected) throw new NotSupportedException($"LFM3 mmproj '{key}' is {actual}, expected {expected}.");
        }

        void ValidateRgbMetadata(string key, float expected)
        {
            if (!gguf.Metadata.TryGetValue(key, out object? boxed) || boxed is not Array values || values.Length != 3)
                throw new InvalidDataException($"LFM3 mmproj is missing RGB metadata '{key}'.");
            for (int i = 0; i < 3; i++)
            {
                float actual = Convert.ToSingle(values.GetValue(i));
                if (!float.IsFinite(actual) || actual != expected)
                    throw new NotSupportedException($"LFM3 mmproj '{key}[{i}]' is {actual}, expected {expected}.");
            }
        }
    }

    private static float[] LoadFloats(VisionTensorRef tensor)
        => VisionOps.DequantizeToFloat32(tensor);

    private static void RmsNorm(float[] values, int rows, int width, VisionTensorRef weight, float eps) =>
        VisionOps.RmsNorm(values, rows, width, (float*)weight.Data, eps);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gguf.Dispose();
    }
}
