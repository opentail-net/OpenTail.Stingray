namespace OpenTail.Stingray.Tests.Vision;

public sealed class Lfm3ImageProcessorTests
{
    private const string MmprojFileName = "mmproj-LFM3-Omni-2B-Q8_0.gguf";

    [Theory]
    [InlineData(100, 80, 288, 256)]
    [InlineData(1000, 250, 992, 256)]
    [InlineData(360, 1280, 352, 1280)]
    [InlineData(1920, 1080, 1920, 1088)] // aligned area stays below the 2,097,152-pixel cap
    [InlineData(3000, 4000, 1248, 1664)]
    public void SmartResizeMatchesLlamaCpp(int width, int height, int expectedWidth, int expectedHeight)
    {
        Assert.Equal((expectedWidth, expectedHeight), Lfm3ImageProcessor.SmartResize(width, height));
    }

    [Fact]
    public void ResizeAndNormalizeMatchLlamaCppVisionInputExactly()
    {
        var image = ReferenceSyntheticImage(100, 80, 1);
        float[] chw = Lfm3ImageProcessor.Preprocess(image);
        byte[] bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(chw.AsSpan()).ToArray();
        string hash = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes));

        Assert.Equal(288 * 256 * 3, chw.Length);
        Assert.Equal("8dcc591b8f27c77bcdc608b9c3f4de76f80ae34e3539639c488d1ea7d159edbf", hash);
    }

    [Fact]
    public void TokenCountUsesMergedPatchGrid()
    {
        Assert.Equal(72, Lfm3ImageProcessor.TokenCount(288, 256));
        Assert.Throws<ArgumentOutOfRangeException>(() => Lfm3ImageProcessor.SmartResize(0, 80));
    }

    [Fact]
    public void RealMmprojHasExactLfm3OmniMetadataAndTensorInventory()
    {
        string? path = VisionTestPaths.FindAnywhere(MmprojFileName);
        Assert.SkipWhen(path is null, $"{MmprojFileName} not present");

        using var model = OpenTail.Stingray.Core.GgufModel.Open(path!);

        Assert.Equal(3u, model.Header.Version);
        Assert.Equal(458UL, model.Header.TensorCount);
        Assert.Equal(57UL, model.Header.MetadataKvCount);
        Assert.Equal("clip", model.GetMetadata("general.architecture", ""));
        Assert.Equal("LFM3 Omni 2B", model.GetMetadata("general.name", ""));
        Assert.Equal("lfm1.0", model.GetMetadata("general.license.name", ""));

        Assert.Equal("lfm3vl", model.GetMetadata("clip.vision.projector_type", ""));
        Assert.Equal(14, model.GetMetadata("clip.vision.block_count", 0));
        Assert.Equal(1024, model.GetMetadata("clip.vision.embedding_length", 0));
        Assert.Equal(2048, model.GetMetadata("clip.vision.projection_dim", 0));
        Assert.Equal(16, model.GetMetadata("clip.vision.patch_size", 0));
        Assert.Equal(2, model.GetMetadata("clip.vision.spatial_merge_size", 0));
        Assert.Equal(65_536, model.GetMetadata("clip.vision.image_min_pixels", 0));
        Assert.Equal(2_097_152, model.GetMetadata("clip.vision.image_max_pixels", 0));

        Assert.Equal("lfm3a", model.GetMetadata("clip.audio.projector_type", ""));
        Assert.Equal(17, model.GetMetadata("clip.audio.block_count", 0));
        Assert.Equal(768, model.GetMetadata("clip.audio.embedding_length", 0));
        Assert.Equal("lfm3a_gen", model.GetMetadata("clip.gen.audio.projector_type", ""));
        Assert.Equal(3, model.GetMetadata("clip.gen.audio.block_count", 0));
        Assert.True(model.GetMetadata("clip.has_vision_encoder", false));
        Assert.True(model.GetMetadata("clip.has_audio_encoder", false));
        Assert.True(model.GetMetadata("clip.has_gen_audio_encoder", false));

        string[] actual = model.Tensors.Select(t => t.Name).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        string[] expected = ExpectedMmprojTensorNames().OrderBy(n => n, StringComparer.Ordinal).ToArray();
        Assert.Equal(expected, actual);

        var tensors = model.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        AssertTensor(tensors, "v.patch_embd.weight", OpenTail.Stingray.Core.DType.Float16, 16, 16, 3, 1024);
        AssertTensor(tensors, "v.patch_embd.weight.1", OpenTail.Stingray.Core.DType.Float16, 16, 16, 3, 1024);
        AssertTensor(tensors, "v.blk.0.conv2d_spatial.weight", OpenTail.Stingray.Core.DType.Float32, 3, 3, 1, 1024);
        AssertTensor(tensors, "v.blk.2.attn_q.weight", OpenTail.Stingray.Core.DType.Q8_0, 1024, 1024);
        AssertTensor(tensors, "a.blk.0.conv_dw.weight", OpenTail.Stingray.Core.DType.Float32, 3, 768);
        AssertTensor(tensors, "a.blk.2.attn_q.weight", OpenTail.Stingray.Core.DType.Q8_0, 768, 768);
        AssertTensor(tensors, "mm.input_norm.weight", OpenTail.Stingray.Core.DType.Float32, 1024);
    }

    private static void AssertTensor(
        IReadOnlyDictionary<string, OpenTail.Stingray.Core.GgufTensorInfo> tensors,
        string name,
        OpenTail.Stingray.Core.DType dtype,
        params long[] dimensions)
    {
        var tensor = Assert.Contains(name, tensors);
        Assert.Equal(dtype, tensor.DType);
        Assert.Equal(dimensions, tensor.Dimensions);
    }

    private static HashSet<string> ExpectedMmprojTensorNames()
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        int[] visionConvBlocks = [0, 1, 3, 5, 7, 9, 11, 13];
        int[] audioConvBlocks = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13];
        int[] audioGenConvBlocks = [0, 1, 3, 5, 7];

        for (int block = 0; block < 14; block++)
        {
            string prefix = $"v.blk.{block}";
            AddNames(names, prefix, "ffn_down.weight", "ffn_gate.weight", "ffn_up.weight", "ln1.weight", "ln2.weight");
            if (visionConvBlocks.Contains(block))
                AddNames(names, prefix, "conv2d_in_proj.weight", "conv2d_out_proj.weight", "conv2d_spatial.weight");
            else
                AddNames(names, prefix, "attn_k.weight", "attn_k_norm.weight", "attn_out.weight", "attn_q.weight", "attn_q_norm.weight", "attn_v.weight");
        }
        AddNames(names, "v", "embedding_norm.weight", "patch_embd.weight", "patch_embd.weight.1");

        for (int block = 0; block < 17; block++)
        {
            string prefix = $"a.blk.{block}";
            AddNames(names, prefix, "ffn_down.weight", "ffn_gate.weight", "ffn_up.weight", "ln1.weight", "ln2.weight");
            if (audioConvBlocks.Contains(block))
                AddNames(names, prefix, "conv_dw.weight", "conv_pw1.weight", "conv_pw2.weight");
            else
                AddNames(names, prefix, "attn_k.weight", "attn_k_norm.weight", "attn_out.weight", "attn_q.weight", "attn_q_norm.weight", "attn_v.weight");
        }
        foreach (int layer in new[] { 0, 2, 3, 5, 6 })
            AddNames(names, $"a.conv1d.{layer}", "weight", "bias");
        AddNames(names, "a.post_ln", "weight");
        AddNames(names, "a.pre_encode.out", "weight", "bias");

        for (int block = 0; block < 3; block++)
        {
            string prefix = $"a.gen.code.blk.{block}";
            AddNames(names, prefix,
                "attn_gate.weight", "attn_k_norm.weight", "attn_k.weight", "attn_out.weight", "attn_q_norm.weight", "attn_q.weight", "attn_v.weight",
                "ffn_down.weight", "ffn_gate.weight", "ffn_up.weight", "ln1.weight", "ln2.weight");
        }
        AddNames(names, "a.gen.code", "embd.weight", "head_norm.weight", "mask_embd", "out_embd.weight", "output_norm.weight", "proj_in.weight", "proj_in.bias");

        for (int block = 0; block < 8; block++)
        {
            string prefix = $"a.gen.wav.tfm.blk.{block}";
            AddNames(names, prefix,
                "attn_post_norm.weight", "ffn_down.weight", "ffn_gate.weight", "ffn_post_norm.weight", "ffn_up.weight", "ln1.weight", "ln2.weight");
            if (audioGenConvBlocks.Contains(block))
                AddNames(names, prefix, "conv_dw.weight", "conv_pw1.weight", "conv_pw2.weight");
            else
                AddNames(names, prefix, "attn_gate.weight", "attn_k_norm.weight", "attn_k.weight", "attn_out.weight", "attn_q_norm.weight", "attn_q.weight", "attn_v.weight");
        }
        AddNames(names, "a.gen.wav.tfm", "in_proj.weight", "in_proj.bias", "out_proj.weight", "out_proj.bias", "output_norm.weight");
        AddNames(names, "a.gen.wav.quant.first", "codebook.weight", "out_proj.weight", "out_proj.bias");

        AddNames(names, "mm", "input_norm.weight", "input_norm.bias", "0.weight", "0.bias", "2.weight", "2.bias");
        foreach (int layer in new[] { 0, 1, 3 })
            AddNames(names, $"mm.a.mlp.{layer}", "weight", "bias");

        return names;
    }

    private static void AddNames(HashSet<string> names, string prefix, params string[] suffixes)
    {
        foreach (string suffix in suffixes)
            Assert.True(names.Add($"{prefix}.{suffix}"), $"duplicate expected tensor {prefix}.{suffix}");
    }

    // Matches the synthetic RGB fixture used by the pinned llama.cpp mtmd probe in
    // TensorSharp InferenceWeb.Tests/Lfm3VisionSynthetic.cs, under that repository's BSD-3-Clause license.
    internal static Lfm3RgbImage ReferenceSyntheticImage(int width, int height, uint seed)
    {
        var rgb = new byte[checked(width * height * 3)];
        unchecked
        {
            uint cx = (uint)width / 3, cy = (uint)(2 * height) / 5;
            for (uint y = 0; y < (uint)height; y++)
                for (uint x = 0; x < (uint)width; x++)
                {
                    uint dx = x > cx ? x - cx : cx - x, dy = y > cy ? y - cy : cy - y;
                    uint ring = ((dx * dx + dy * dy) / (uint)(width / 16 + 1)) & 63u;
                    for (uint c = 0; c < 3; c++)
                    {
                        uint k = x * 73856093u ^ y * 19349663u ^ (seed * 83492791u + c * 2654435761u);
                        k ^= k >> 13;
                        k *= 0x5bd1e995u;
                        k ^= k >> 15;
                        uint baseValue = (x * (c + 1) * 160u) / (uint)width + (y * (3 - c) * 120u) / (uint)height;
                        uint block = ((x / 24u + y / 24u + c) & 1u) * 40u;
                        rgb[((int)y * width + (int)x) * 3 + (int)c] = (byte)((baseValue + ring + block + (k >> 27)) & 255u);
                    }
                }
        }
        return new Lfm3RgbImage(width, height, rgb);
    }
}
