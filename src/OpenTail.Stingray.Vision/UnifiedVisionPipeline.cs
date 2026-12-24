
namespace OpenTail.Stingray.Vision;

/// <summary>
/// Unified factory and dispatcher for multimodal vision models.
/// Supports: Nemotron-V2-VL, Dots-OCR, DeepSeek-OCR, Kimi-VL, GLM-4V, LLaVA, InternVL,
/// Pixtral, MiniCPM-V, Qwen 2.5/3 VL, Gemma 4 UV, Gemma 4 ViT, Gemma 3, Llama 4,
/// HunyuanVL, Step3VL, YoutuVL, EXAONE 4.5, MiMo-VL.
/// Automatically determines the projector type from the GGUF file and provides an <see cref="IVisionEmbedder"/>.
/// </summary>
public static class UnifiedVisionPipeline
{
    public static IVisionEmbedder Open(string mmprojPath)
    {
        if (string.IsNullOrWhiteSpace(mmprojPath))
            throw new ArgumentException("mmprojPath must not be null or empty.", nameof(mmprojPath));

        if (!File.Exists(mmprojPath))
            throw new FileNotFoundException($"Vision model file not found: {mmprojPath}", mmprojPath);

        // Inspect metadata to determine projector type
        using var gguf = GgufModel.Open(mmprojPath);

        string? projType = null;
        if (gguf.Metadata.TryGetValue("clip.vision.projector_type", out var ptObj) && ptObj is string ptStr)
            projType = ptStr.Trim().ToLowerInvariant();
        else if (gguf.Metadata.TryGetValue("clip.projector_type", out var ptObj2) && ptObj2 is string ptStr2)
            projType = ptStr2.Trim().ToLowerInvariant();

        // Bug found 2026-09-12 testing LLaVA-1.5-7B: legacy llava.cpp-era mmprojs (this one
        // included) carry no `projector_type` string at all -- only the boolean
        // `clip.has_llava_projector` flag llama.cpp's own clip.cpp treats as authoritative for
        // "this is a real LLaVA MLP projector". Without checking it first, such a checkpoint fell
        // through to the generic structural-inference section below, where InternVL's detector
        // (`v.class_embd` present) fires first and wrongly wins -- `v.class_embd` is just the
        // standard CLIP ViT class token, present on ANY CLIP-based vision tower including LLaVA's,
        // not something InternVL-specific. Real, measured symptom before this fix: LLaVA-1.5-7B's
        // real mmproj routed to InternVlVisionModel, which then threw a hard dimension-mismatch
        // error (InternVL's 768-dim projector output vs LLaVA's 4096-dim expected input) instead
        // of ever reaching LlavaVisionModel, whose own structural check (`mm.0.weight` present)
        // would have correctly matched if only it ran first.
        if (projType is null && gguf.Metadata.TryGetValue("clip.has_llava_projector", out var llavaFlagObj)
            && llavaFlagObj is bool llavaFlag && llavaFlag)
        {
            var model = LlavaVisionModel.Open(mmprojPath);
            return new LlavaAdapter(model);
        }

        if (projType != null && (projType.Contains("nemotron") || projType.Contains("nemotron_v2_vl") || projType.Contains("nemotron-v2-vl")))
        {
            var model = NemotronVisionModel.Open(mmprojPath);
            return new NemotronAdapter(model);
        }

        if (projType != null && (projType.Contains("paddleocr") || projType.Contains("paddle_ocr")))
        {
            var model = PaddleOcrVisionModel.Open(mmprojPath);
            return new PaddleOcrAdapter(model);
        }

        if (projType != null && (projType.Contains("dotsocr") || projType.Contains("dots_ocr")))
        {
            var model = DotsOcrVisionModel.Open(mmprojPath);
            return new DotsOcrAdapter(model);
        }

        if (projType != null && (projType.Contains("cogvlm") || projType.Contains("cogagent")))
        {
            var model = CogVlmVisionModel.Open(mmprojPath);
            return new CogVlmAdapter(model);
        }

        if (projType != null && (projType.Contains("granite4") || projType.Contains("granite-vision") || projType.Contains("granite4-vision")))
        {
            var model = Granite4VisionModel.Open(mmprojPath);
            return new Granite4Adapter(model);
        }

        if (projType != null && (projType.Contains("mobilenetv5") || projType.Contains("mobilenet_v5")))
        {
            var model = MobileNetV5VisionModel.Open(mmprojPath);
            return new MobileNetV5Adapter(model);
        }

        if (projType is "deepseekocr2")
            return new DeepSeekOcr2Adapter(GgufModel.Open(mmprojPath));

        if (projType != null && (projType.Contains("deepseekocr") || projType.Contains("deepseek-ocr") || projType.Contains("deepseek_ocr")))
        {
            var model = DeepSeekOcrVisionModel.Open(mmprojPath);
            return new DeepSeekOcrAdapter(model);
        }

        if (projType != null && (projType.Contains("kimi") || projType.Contains("kimik25") || projType.Contains("kimivl")))
        {
            var model = KimiVisionModel.Open(mmprojPath);
            return new KimiAdapter(model);
        }

        if (projType != null && (projType.Contains("glm4v") || projType.Contains("glm-4v") || projType.Contains("glm_edge")))
        {
            var model = Glm4VisionModel.Open(mmprojPath);
            return new Glm4Adapter(model);
        }

        if (projType != null && (projType == "llava" || projType.Contains("llava-onevision") || projType.Contains("llava-next") || projType == "mlp"))
        {
            var model = LlavaVisionModel.Open(mmprojPath);
            return new LlavaAdapter(model);
        }

        if (projType != null && projType.Contains("internvl"))
        {
            var model = InternVlVisionModel.Open(mmprojPath);
            return new InternVlAdapter(model);
        }

        if (projType != null && projType.Contains("pixtral"))
        {
            var model = PixtralVisionModel.Open(mmprojPath);
            return new PixtralAdapter(model);
        }

        if (projType != null && (projType.Contains("minicpm") || projType.Contains("resampler")))
        {
            var model = MiniCpmVisionModel.Open(mmprojPath);
            return new MiniCpmAdapter(model);
        }

        if (projType != null && (projType.Contains("qwen2.5vl") || projType.Contains("qwen2vl") || projType.Contains("qwen3vl") || projType.Contains("qwenvl")))
        {
            var model = QwenVlVisionModel.Open(mmprojPath);
            return new QwenVlAdapter(model);
        }

        if (projType != null && (projType.Contains("hunyuanvl") || projType.Contains("hunyuan_vl")))
        {
            var model = HunyuanVlVisionModel.Open(mmprojPath);
            return new HunyuanVlAdapter(model);
        }

        if (projType != null && (projType.Contains("step3vl") || projType.Contains("step3")))
        {
            var model = Step3VlVisionModel.Open(mmprojPath);
            return new Step3VlAdapter(model);
        }

        if (projType != null && (projType.Contains("youtuvl") || projType.Contains("youtu_vl")))
        {
            var model = YoutuVlVisionModel.Open(mmprojPath);
            return new YoutuVlAdapter(model);
        }

        if (projType != null && (projType.Contains("exaone4") || projType.Contains("exaone_4")))
        {
            var model = Exaone4VisionModel.Open(mmprojPath);
            return new Exaone4Adapter(model);
        }

        if (projType != null && (projType.Contains("mimovl") || projType.Contains("mimo_vl") || projType.Contains("mimo")))
        {
            var model = MimoVlVisionModel.Open(mmprojPath);
            return new MimoVlAdapter(model);
        }

        // Check if gemma4uv / encoder-free
        if (projType == "gemma4uv" || (projType == null && gguf.Tensors.Any(t => t.Name == "v.patch_embd.weight") && !gguf.Tensors.Any(t => t.Name.StartsWith("v.blk.0.") || t.Name.StartsWith("v.blocks.0."))))
        {
            var model = VisionModel.Open(mmprojPath);
            return new GemmaUvAdapter(model);
        }

        if (projType == "gemma4v")
        {
            var model = Gemma4VVisionModel.Open(mmprojPath);
            return new Gemma4VAdapter(model);
        }

        if (projType == "gemma3" || projType == "gemma3nv")
        {
            var model = Gemma3VisionModel.Open(mmprojPath);
            return new Gemma3Adapter(model);
        }

        if (projType == "llama4")
        {
            var model = Llama4VisionModel.Open(mmprojPath);
            return new Llama4Adapter(model);
        }

        // Structural inference from tensor topology when projector_type metadata is absent:
        if (gguf.Tensors.Any(t => t.Name.Contains("v.registers") || t.Name.Contains("mm.reg_norm.weight")))
        {
            var model = NemotronVisionModel.Open(mmprojPath);
            return new NemotronAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("resample_query_1024")))
            return new DeepSeekOcr2Adapter(GgufModel.Open(mmprojPath));

        if (gguf.Tensors.Any(t => t.Name.Contains("model.view_seperator") || t.Name.Contains("resample_query_1024")))
        {
            var model = DeepSeekOcrVisionModel.Open(mmprojPath);
            return new DeepSeekOcrAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("mm.input_norm.weight") && t.Name.Contains("mm.2.weight")))
        {
            var model = DotsOcrVisionModel.Open(mmprojPath);
            return new DotsOcrAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("mm.input_norm.weight") && t.Name.Contains("mm.1.weight")))
        {
            var model = KimiVisionModel.Open(mmprojPath);
            return new KimiAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("mm.patch_merger.weight") && t.Name.Contains("mm.fc.weight")))
        {
            var model = Glm4VisionModel.Open(mmprojPath);
            return new Glm4Adapter(model);
        }

        // LLaVA's `mm.0.weight` (2-layer MLP projector) checked BEFORE InternVL's `v.class_embd`
        // below -- a bare CLS token is generic to any CLIP-based vision tower (LLaVA's included),
        // not InternVL-specific, so it must not win when a more specific LLaVA signal is present
        // too. See the `clip.has_llava_projector` fix above this method for the real-world case
        // this defends (belt-and-suspenders for an mmproj lacking that flag too).
        if (gguf.Tensors.Any(t => t.Name == "mm.0.weight" && t.Name != "mm.0.bias"))
        {
            var model = LlavaVisionModel.Open(mmprojPath);
            return new LlavaAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("v.class_embd") || t.Name.Contains("v.cls_embd")))
        {
            var model = InternVlVisionModel.Open(mmprojPath);
            return new InternVlAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("v.token_embd.img_break") || t.Name.Contains("mm.patch_merger.weight")))
        {
            var model = PixtralVisionModel.Open(mmprojPath);
            return new PixtralAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.Contains("resampler.query") || t.Name.Contains("mm.model.query")))
        {
            var model = MiniCpmVisionModel.Open(mmprojPath);
            return new MiniCpmAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name.StartsWith("v.patch_embd.0.") || t.Name.StartsWith("v.patch_embd.1.")))
        {
            var model = QwenVlVisionModel.Open(mmprojPath);
            return new QwenVlAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name == "mm.pre_norm.weight") && gguf.Tensors.Any(t => t.Name == "mm.model.fc.weight"))
        {
            var model = HunyuanVlVisionModel.Open(mmprojPath);
            return new HunyuanVlAdapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name == "mm.soft_emb_norm.weight" || t.Name == "v.post_ln.weight"))
        {
            var model = Gemma3VisionModel.Open(mmprojPath);
            return new Gemma3Adapter(model);
        }

        if (gguf.Tensors.Any(t => t.Name == "v.blocks.0.attn_q.input_min"))
        {
            var model = Gemma4VVisionModel.Open(mmprojPath);
            return new Gemma4VAdapter(model);
        }

        throw new NotSupportedException(
            $"Unsupported or unrecognized vision projector type '{projType ?? "unknown"}' in {Path.GetFileName(mmprojPath)}. " +
            "Supported types: nemotron_v2_vl, dotsocr, deepseekocr, kimik25, glm4v, llava, internvl, pixtral, minicpmv, " +
            "qwen2.5vl, gemma4uv, gemma4v, gemma3, llama4, hunyuanvl, step3vl, youtuvl, exaone4, mimovl.");
    }

    private sealed class NemotronAdapter : IVisionEmbedder
    {
        private readonly NemotronVisionModel _model;
        private readonly NemotronVisionEncoder _encoder;

        public NemotronAdapter(NemotronVisionModel model)
        {
            _model = model;
            _encoder = new NemotronVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against the real GGUF vocab (nemotron-nano-12b-v2-vl-Q2_K.gguf): the only
        // image-related special token is "<image>" -- see Granite4Adapter's comment for the
        // same finding and why "<image_pad>"/"</image>" never worked here.
        public string ImageOpenMarker => "";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<image>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = NemotronImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class DotsOcrAdapter : IVisionEmbedder
    {
        private readonly DotsOcrVisionModel _model;
        private readonly DotsOcrVisionEncoder _encoder;

        public DotsOcrAdapter(DotsOcrVisionModel model)
        {
            _model = model;
            _encoder = new DotsOcrVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against the real GGUF vocab (dots.ocr-Q8_0.gguf, Qwen2-based tokenizer) --
        // these are NOT "<image>"/"</image>"/"<image_pad>" (that trio never existed in this
        // model's vocab, which is why every --image request against dots.ocr silently found 0
        // placeholder tokens after templating; see docs/done/vl-migration-plan-2026-08-20.md).
        // 2026-09-26: llama-mtmd-cli wraps dots.ocr images in <|img|> ... <|endofimg|> (ids 151666 /
        // 151667, both in this vocab); the Qwen2-VL <|vision_start|>/<|vision_end|> pair this used
        // is not what the model was trained with.
        public string ImageOpenMarker => "<|img|>";
        public string ImageCloseMarker => "<|endofimg|>";
        public string PlaceholderMarker => "<|imgpad|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = DotsOcrImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class DeepSeekOcrAdapter : IVisionEmbedder
    {
        private readonly DeepSeekOcrVisionModel _model;
        private readonly DeepSeekOcrVisionEncoder _encoder;

        public DeepSeekOcrAdapter(DeepSeekOcrVisionModel model)
        {
            _model = model;
            _encoder = new DeepSeekOcrVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against the real GGUF vocab (deepseek-ocr-2-Q4_K_M.gguf): the only
        // image-related special token is "<image>" -- see Granite4Adapter's comment for the
        // same finding and why "<image_pad>"/"</image>" never worked here.
        public string ImageOpenMarker => "";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<image>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = DeepSeekOcrImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    /// <summary>DeepSeek-OCR2 (SAM + Qwen2 query encoder), llama.cpp deepseekocr2.cpp. The image is followed
    /// by a plain newline text token, as mtmd's img_end for DEEPSEEKOCR/DEEPSEEKOCR2.</summary>
    private sealed class DeepSeekOcr2Adapter : IVisionEmbedder
    {
        private readonly GgufModel _gguf;
        private readonly DeepSeekOcr2VisionEncoder _encoder;

        public DeepSeekOcr2Adapter(GgufModel gguf)
        {
            _gguf = gguf;
            _encoder = new DeepSeekOcr2VisionEncoder(gguf);
        }

        public string ProjectorType => "deepseekocr2";
        public int EmbeddingDim => _encoder.EmbeddingDim;
        public int ImageWidth => DeepSeekOcr2ImagePreprocessor.BaseSize;
        public int ImageHeight => DeepSeekOcr2ImagePreprocessor.BaseSize;
        public string ImageOpenMarker => "";
        public string ImageCloseMarker => "\n";
        public string PlaceholderMarker => "<image>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            // mtmd: tiles (row-major, 144 tokens each) first, then the 257-token global view.
            var tiles = DeepSeekOcr2ImagePreprocessor.PreprocessTiles(rgb, width, height, out _, out _);
            float[] global = _encoder.EncodeGlobalView(DeepSeekOcr2ImagePreprocessor.PreprocessGlobalView(rgb, width, height), out int nGlobal);
            if (tiles.Count == 0) { tokenCount = nGlobal; return global; }
            var parts = tiles.Select(_encoder.EncodeTile).ToList();
            parts.Add(global);
            tokenCount = parts.Sum(p => p.Length) / _encoder.EmbeddingDim;
            return [.. parts.SelectMany(p => p)];
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _gguf.Dispose();
    }

    private sealed class KimiAdapter : IVisionEmbedder
    {
        private readonly KimiVisionModel _model;
        private readonly KimiVisionEncoder _encoder;

        public KimiAdapter(KimiVisionModel model)
        {
            _model = model;
            _encoder = new KimiVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against moonshotai/Kimi-VL-A3B-Instruct's real chat_template.jinja (fetched via
        // HF API). Kimi-VL is NOT Qwen2.5-VL-style despite the old "<|vision_start|>" guess -- its
        // real template emits "<|media_start|>image<|media_content|><|media_pad|><|media_end|>" for
        // each image. The critical part (the placeholder that gets counted/expanded with soft
        // tokens) is "<|media_pad|>", not "<|image_pad|>" -- that was a real, confirmed bug. The
        // literal "image" text and "<|media_content|>" token between open and placeholder can't be
        // represented by this interface's single-open-marker model, so this is a best-effort fix:
        // exact placeholder count now works, the wrapper text is a close-but-imperfect subset.
        public string ImageOpenMarker => "<|media_start|>";
        public string ImageCloseMarker => "<|media_end|>";
        public string PlaceholderMarker => "<|media_pad|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = KimiImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize, _model.MergeFactor);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Glm4Adapter : IVisionEmbedder
    {
        private readonly Glm4VisionModel _model;
        private readonly Glm4VisionEncoder _encoder;

        public Glm4Adapter(Glm4VisionModel model)
        {
            _model = model;
            _encoder = new Glm4VisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<|begin_of_image|>";
        public string ImageCloseMarker => "<|end_of_image|>";
        public string PlaceholderMarker => "<|image|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = Glm4ImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize, _model.MergeFactor);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class LlavaAdapter : IVisionEmbedder
    {
        private readonly LlavaVisionModel _model;
        private readonly LlavaVisionEncoder _encoder;

        public LlavaAdapter(LlavaVisionModel model)
        {
            _model = model;
            _encoder = new LlavaVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // mtmd adds no marker tokens around MLP-projector (LLaVA/Granite) images; the placeholder is replaced
        // by the soft tokens alone (2026-09-27, matched against llama-server).
        public string ImageOpenMarker => "";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<image>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var g = _model.Gguf;
            float[] mean = VisionOps.GetTensorArrayOrMeta(g, "clip.vision.image_mean") ?? [0.48145466f, 0.4578275f, 0.40821073f];
            float[] std = VisionOps.GetTensorArrayOrMeta(g, "clip.vision.image_std") ?? [0.26862954f, 0.26130258f, 0.27577711f];
            var pins = new List<(int W, int H)>();
            if (VisionOps.GetTensorArrayOrMeta(g, "clip.vision.image_grid_pinpoints") is { } pp)
                for (int i = 0; i + 1 < pp.Length; i += 2) pins.Add(((int)pp[i], (int)pp[i + 1]));
            int side = _model.ImageSize, grid = side / _model.PatchSize;

            // mtmd (MLP projector, no slice template, ov_img_first = false) feeds the slices row-major and the overview image LAST.
            // Verified 2026-10-01 against llama-server on a real LLaVA-1.6 checkpoint (docs/1-correctness/15): overview-first gave a mean
            // first-token log-prob gap of 0.22 vs llama.cpp, overview-last 0.07.
            // Granite Vision 3.2 (explicit clip.vision.feature_layer) was verified token-for-token against llama-server with the
            // overview FIRST (2026-09-27, 2242-token invoice), so it keeps that order; plain LLaVA-1.6 uses overview-last.
            var views = LlavaImagePreprocessor.PreprocessViews(rgb, width, height, side, pins, mean, std);
            if (!g.Metadata.ContainsKey("clip.vision.feature_layer")) views = LlavaImagePreprocessor.OverviewLast(views);
            var parts = new List<float[]>(views.Count);
            tokenCount = 0;
            foreach (var chw in views)
            {
                parts.Add(_encoder.Forward(chw, side, side, grid, grid, out int n));
                tokenCount += n;
            }
            return parts.Count == 1 ? parts[0] : [.. parts.SelectMany(p => p)];
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class InternVlAdapter : IVisionEmbedder
    {
        private readonly InternVlVisionModel _model;
        private readonly InternVlVisionEncoder _encoder;

        public InternVlAdapter(InternVlVisionModel model)
        {
            _model = model;
            _encoder = new InternVlVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<img>";
        public string ImageCloseMarker => "</img>";
        public string PlaceholderMarker => "<IMG_CONTEXT>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = InternVlImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class PixtralAdapter : IVisionEmbedder
    {
        private readonly PixtralVisionModel _model;
        private readonly PixtralVisionEncoder _encoder;

        public PixtralAdapter(PixtralVisionModel model)
        {
            _model = model;
            _encoder = new PixtralVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "[IMG]";
        public string ImageCloseMarker => "[/IMG]";
        public string PlaceholderMarker => "[IMG_PAD]";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = PixtralImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize, _model.ImageSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class MiniCpmAdapter : IVisionEmbedder
    {
        private readonly MiniCpmVisionModel _model;
        private readonly MiniCpmVisionEncoder _encoder;

        public MiniCpmAdapter(MiniCpmVisionModel model)
        {
            _model = model;
            _encoder = new MiniCpmVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<image>";
        public string ImageCloseMarker => "</image>";
        public string PlaceholderMarker => "<unk>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var slices = MiniCpmImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize);
            return _encoder.Forward(slices, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class QwenVlAdapter : IVisionEmbedder
    {
        private readonly QwenVlVisionModel _model;
        private readonly QwenVlVisionEncoder _encoder;

        public QwenVlAdapter(QwenVlVisionModel model)
        {
            _model = model;
            _encoder = new QwenVlVisionEncoder(model);
        }

        public (int Width, int Height) LastTokenGrid { get; private set; }
        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.OutputTokenDim;
        public int ImageWidth => 448;
        public int ImageHeight => 448;
        public string ImageOpenMarker => "<|vision_start|>";
        public string ImageCloseMarker => "<|vision_end|>";
        public string PlaceholderMarker => "<|image_pad|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = QwenVlImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize, _model.SpatialMergeFactor,
                _model.ImageMean, _model.ImageStd);
            int cell = _model.PatchSize * _model.SpatialMergeFactor;
            LastTokenGrid = (pre.TargetWidth / cell, pre.TargetHeight / cell);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class HunyuanVlAdapter : IVisionEmbedder
    {
        private readonly HunyuanVlVisionModel _model;
        private readonly HunyuanVlVisionEncoder _encoder;

        public HunyuanVlAdapter(HunyuanVlVisionModel model)
        {
            _model = model;
            _encoder = new HunyuanVlVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Checked against HunyuanVL's real chat template (no local model to grep bytes against,
        // but no real Tencent Hunyuan-VL repo is even published on HF yet -- used the closest
        // available evidence, hf-tiny-v2/tiny-random-HunYuanVLForConditionalGeneration's
        // chat_template.jinja, an HF-testing repo that mirrors the real tokenizer/vocab; lower
        // confidence than the grep-verified fixes elsewhere in this file, flagged as such).
        // HunyuanVL uses its own unique numbered-placeholder convention, nothing like
        // "<image_pad>": open/placeholder/close are
        // "<｜hy_place▁holder▁no▁100｜>" / "<｜hy_place▁holder▁no▁102｜>" / "<｜hy_place▁holder▁no▁101｜>"
        // (note: 102 = placeholder, 100/101 = open/close -- the template emits them in that order).
        public string ImageOpenMarker => "<｜hy_place▁holder▁no▁100｜>";
        public string ImageCloseMarker => "<｜hy_place▁holder▁no▁101｜>";
        public string PlaceholderMarker => "<｜hy_place▁holder▁no▁102｜>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = HunyuanVlImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Step3VlAdapter : IVisionEmbedder
    {
        private readonly Step3VlVisionModel _model;
        private readonly Step3VlVisionEncoder _encoder;

        public Step3VlAdapter(Step3VlVisionModel model)
        {
            _model = model;
            _encoder = new Step3VlVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _encoder.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // mtmd MTMD_SLICE_TMPL_STEP3VL: markers come from LastSegments, not a single open/close pair.
        public string ImageOpenMarker => "";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<|image_pad|>";
        public IReadOnlyList<VisionSegment>? LastSegments { get; private set; }

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var g = _model.Gguf;
            float[] mean = VisionOps.GetTensorArrayOrMeta(g, "clip.vision.image_mean") ?? [0.48145466f, 0.4578275f, 0.40821073f];
            float[] std = VisionOps.GetTensorArrayOrMeta(g, "clip.vision.image_std") ?? [0.26862954f, 0.26130258f, 0.27577711f];
            int longest = g.Metadata.TryGetValue("clip.vision.preproc_image_size", out var le) ? Convert.ToInt32(le) : 3024;
            var pre = Step3VlImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, longest, mean, std);

            // llama.cpp order: crops row by row (<patch_newline> between rows, none after the last), then the overview.
            var parts = new List<float[]>();
            var segs = new List<VisionSegment>();
            int at = 0;
            for (int i = 0; i < pre.Crops.Count; i++)
            {
                var v = pre.Crops[i];
                float[] emb = _encoder.Forward(v.Chw, v.Size, v.Size, v.Size / _model.PatchSize, v.Size / _model.PatchSize, out int n);
                segs.Add(new VisionSegment("<patch_start>", 0, 0));
                segs.Add(new VisionSegment(null, at, n));
                segs.Add(new VisionSegment("<patch_end>", 0, 0));
                if ((i + 1) % pre.GridW == 0 && i + 1 < pre.Crops.Count) segs.Add(new VisionSegment("<patch_newline>", 0, 0));
                parts.Add(emb);
                at += n;
            }
            var ov = pre.Overview;
            float[] ovEmb = _encoder.Forward(ov.Chw, ov.Size, ov.Size, ov.Size / _model.PatchSize, ov.Size / _model.PatchSize, out int nOv);
            segs.Add(new VisionSegment("<im_start>", 0, 0));
            segs.Add(new VisionSegment(null, at, nOv));
            segs.Add(new VisionSegment("<im_end>", 0, 0));
            parts.Add(ovEmb);
            at += nOv;

            LastSegments = segs;
            tokenCount = at;
            return [.. parts.SelectMany(p => p)];
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class YoutuVlAdapter : IVisionEmbedder
    {
        private readonly YoutuVlVisionModel _model;
        private readonly YoutuVlVisionEncoder _encoder;

        public YoutuVlAdapter(YoutuVlVisionModel model)
        {
            _model = model;
            _encoder = new YoutuVlVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against tencent/Youtu-VL-4B-Instruct's real chat_template.json (fetched via HF
        // API, not downloaded as a full model -- Qwen2.5-VL convention).
        public string ImageOpenMarker => "<|vision_start|>";
        public string ImageCloseMarker => "<|vision_end|>";
        public string PlaceholderMarker => "<|image_pad|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = YoutuVlImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize, _model.SpatialMergeFactor);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Exaone4Adapter : IVisionEmbedder
    {
        private readonly Exaone4VisionModel _model;
        private readonly Exaone4VisionEncoder _encoder;

        public Exaone4Adapter(Exaone4VisionModel model)
        {
            _model = model;
            _encoder = new Exaone4VisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // EXAONE 4.5's vocabulary has no <image> token: its chat template emits
        // "<vision><|image_pad|></vision>" per image, and llama.cpp mtmd (PROJECTOR_TYPE_EXAONE4_5)
        // wraps the soft tokens in <vision> ... </vision>.
        public string ImageOpenMarker => "<vision>";
        public string ImageCloseMarker => "</vision>";
        public string PlaceholderMarker => "<|image_pad|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = Exaone4ImagePreprocessor.Preprocess(rgb, width, height);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class MimoVlAdapter : IVisionEmbedder
    {
        private readonly MimoVlVisionModel _model;
        private readonly MimoVlVisionEncoder _encoder;

        public MimoVlAdapter(MimoVlVisionModel model)
        {
            _model = model;
            _encoder = new MimoVlVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against XiaomiMiMo/MiMo-VL-7B-RL's real tokenizer_config.json (fetched via HF
        // API, not downloaded as a full model -- confirms the "Qwen2.5-VL-shaped ViT" comment in
        // llama.cpp's mimovl.cpp also extends to the chat template convention).
        public string ImageOpenMarker => "<|vision_start|>";
        public string ImageCloseMarker => "<|vision_end|>";
        public string PlaceholderMarker => "<|image_pad|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = MimoVlImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize, _model.NMerge, _model.ImageSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class GemmaUvAdapter : IVisionEmbedder
    {
        private readonly VisionModel _model;
        private readonly GemmaUvVisionEmbedder _embedder;

        public GemmaUvAdapter(VisionModel model)
        {
            _model = model;
            _embedder = new GemmaUvVisionEmbedder(model);
        }

        public string ProjectorType => "gemma4uv";
        public int EmbeddingDim => _model.EmbeddingLength;
        public int ImageWidth => 480;
        public int ImageHeight => 480;
        public string ImageOpenMarker => "<|image|>";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<|image|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = ImagePreprocessor.Preprocess(rgb.ToArray(), width, height, _model);
            return _embedder.Forward(pre.Chw, pre.Height, pre.Width, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Gemma4VAdapter : IVisionEmbedder
    {
        private readonly Gemma4VVisionModel _model;
        private readonly Gemma4VVisionEncoder _encoder;

        public Gemma4VAdapter(Gemma4VVisionModel model)
        {
            _model = model;
            _encoder = new Gemma4VVisionEncoder(model);
        }

        public string ProjectorType => "gemma4v";
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<|image|>";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<|image|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var img = Gemma4VImagePreprocessor.Preprocess(rgb.ToArray(), width, height, _model);
            tokenCount = _encoder.TokenCount;
            return _encoder.Forward(img.Chw);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Gemma3Adapter : IVisionEmbedder
    {
        private readonly Gemma3VisionModel _model;
        private readonly Gemma3VisionEncoder _encoder;

        public Gemma3Adapter(Gemma3VisionModel model)
        {
            _model = model;
            _encoder = new Gemma3VisionEncoder(model);
        }

        public string ProjectorType => "gemma3";
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Real Gemma 3 markers (confirmed against examples/llama.cpp/llama.cpp/tools/mtmd/mtmd.cpp's
        // PROJECTOR_TYPE_GEMMA3 case: img_beg="<start_of_image>", img_end="<end_of_image>") --
        // this class previously carried Gemma4VAdapter's "<|image|>" verbatim from a copy-paste,
        // which isn't a real Gemma 3 special token at all, so the placeholder was never found in
        // the tokenized prompt (found 2026-09-02 while verifying an unrelated GPU-path change).
        public string ImageOpenMarker => "<start_of_image>";
        public string ImageCloseMarker => "<end_of_image>";
        public string PlaceholderMarker => "<start_of_image>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var img = Gemma3ImagePreprocessor.Preprocess(rgb.ToArray(), width, height, _model);
            tokenCount = _encoder.TokenCount;
            return _encoder.Forward(img.Chw);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Llama4Adapter : IVisionEmbedder
    {
        private readonly Llama4VisionModel _model;
        private readonly Llama4VisionEncoder _encoder;

        public Llama4Adapter(Llama4VisionModel model)
        {
            _model = model;
            _encoder = new Llama4VisionEncoder(model);
        }

        public string ProjectorType => "llama4";
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<|image_start|>";
        public string ImageCloseMarker => "<|image_end|>";
        public string PlaceholderMarker => "<|image|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var img = Llama4ImagePreprocessor.Preprocess(rgb.ToArray(), width, height, _model);
            tokenCount = _encoder.TokenCount;
            return _encoder.Forward(img.Chw);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class PaddleOcrAdapter : IVisionEmbedder
    {
        private readonly PaddleOcrVisionModel _model;
        private readonly PaddleOcrVisionEncoder _encoder;

        public PaddleOcrAdapter(PaddleOcrVisionModel model)
        {
            _model = model;
            _encoder = new PaddleOcrVisionEncoder(model);
        }

        public (int Width, int Height) LastTokenGrid { get; private set; }
        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // Verified against PaddlePaddle/PaddleOCR-VL's real chat_template.jinja (fetched via HF
        // API, not downloaded as a full model). PaddleOCR-VL has its own convention, NOT Qwen's
        // "<|image_pad|>" despite that token also existing (unused) in its vocab -- the template
        // literally emits "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" as one fused unit
        // per image, so open/placeholder/close are three distinct real tokens here.
        public string ImageOpenMarker => "<|IMAGE_START|>";
        public string ImageCloseMarker => "<|IMAGE_END|>";
        public string PlaceholderMarker => "<|IMAGE_PLACEHOLDER|>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = PaddleOcrImagePreprocessor.Preprocess(rgb, width, height, _model.PatchSize);
            LastTokenGrid = (pre.PatchesX / 2, pre.PatchesY / 2);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class CogVlmAdapter : IVisionEmbedder
    {
        private readonly CogVlmVisionModel _model;
        private readonly CogVlmVisionEncoder _encoder;

        public CogVlmAdapter(CogVlmVisionModel model)
        {
            _model = model;
            _encoder = new CogVlmVisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<boi>";
        public string ImageCloseMarker => "<eoi>";
        public string PlaceholderMarker => "<image_pad>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = CogVlmImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class Granite4Adapter : IVisionEmbedder
    {
        private readonly Granite4VisionModel _model;
        private readonly Granite4VisionEncoder _encoder;

        public Granite4Adapter(Granite4VisionModel model)
        {
            _model = model;
            _encoder = new Granite4VisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        // 8 QFormer streams x projection_dim per token: stream 0 is the input embedding, 1..7 are the text
        // model's deepstack slices (granite.deepstack_mapping).
        public int EmbeddingDim => _model.ProjectionDim * _model.FeatureLayers.Length;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        // mtmd (PROJECTOR_TYPE_GRANITE4_VISION): img_beg = "<image>", img_end = "" -- the "<image>" token precedes
        // the soft tokens, replacing the media marker in the rendered template.
        public string ImageOpenMarker => "<image>";
        public string ImageCloseMarker => "";
        public string PlaceholderMarker => "<image>";

        /// <summary>
        /// mtmd_image_preprocessor_granite: llava_uhd views (overview, then best-pinpoint 384 tiles, row-major);
        /// every tile gets one trailing newline token, the overview only when there are no tiles. The newline
        /// token is <c>v.image_newline</c> in all 8 stream slots (granite4-vision.cpp build_newline_row).
        /// </summary>
        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var g = _model.Gguf;
            var pins = new List<(int W, int H)>();
            if (VisionOps.GetTensorArrayOrMeta(g, "clip.vision.image_grid_pinpoints") is { } pp)
                for (int i = 0; i + 1 < pp.Length; i += 2) pins.Add(((int)pp[i], (int)pp[i + 1]));
            int side = _model.ImageSize, grid = side / _model.PatchSize;
            var views = LlavaImagePreprocessor.PreprocessViews(rgb, width, height, side, pins, _model.ImageMean, _model.ImageStd);

            float[] nl = VisionOps.GetTensorArray(g, "v.image_newline", "model.image_newline") ?? throw new InvalidOperationException("Missing v.image_newline");
            int dim = EmbeddingDim;
            var nlRow = new float[dim];
            for (int o = 0; o < dim; o += nl.Length) Array.Copy(nl, 0, nlRow, o, nl.Length);

            var parts = new List<float[]>();
            tokenCount = 0;
            for (int v = 0; v < views.Count; v++)
            {
                parts.Add(_encoder.Forward(views[v], side, side, grid, grid, out int n));
                tokenCount += n;
                bool newline = views.Count == 1 || v > 0;
                if (newline) { parts.Add(nlRow); tokenCount++; }
            }
            return [.. parts.SelectMany(p => p)];
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }

    private sealed class MobileNetV5Adapter : IVisionEmbedder
    {
        private readonly MobileNetV5VisionModel _model;
        private readonly MobileNetV5VisionEncoder _encoder;

        public MobileNetV5Adapter(MobileNetV5VisionModel model)
        {
            _model = model;
            _encoder = new MobileNetV5VisionEncoder(model);
        }

        public string ProjectorType => _model.ProjectorType;
        public int EmbeddingDim => _model.ProjectionDim;
        public int ImageWidth => _model.ImageSize;
        public int ImageHeight => _model.ImageSize;
        public string ImageOpenMarker => "<image>";
        public string ImageCloseMarker => "</image>";
        public string PlaceholderMarker => "<image_pad>";

        public float[] EmbedImage(ReadOnlySpan<byte> rgb, int width, int height, out int tokenCount)
        {
            var pre = MobileNetV5ImagePreprocessor.Preprocess(rgb, width, height, _model.ImageSize, _model.PatchSize);
            return _encoder.Forward(pre.Chw, pre.TargetWidth, pre.TargetHeight, pre.PatchesX, pre.PatchesY, out tokenCount);
        }

        public float[] EmbedImageFile(string filePath, out int tokenCount)
        {
            var rgb = ImageIO.LoadRgb(filePath, out int w, out int h);
            return EmbedImage(rgb, w, h, out tokenCount);
        }

        public void Dispose() => _model.Dispose();
    }
}
