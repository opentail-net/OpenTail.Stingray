namespace OpenTail.Stingray.Audio.MossTts;

/// <summary>Decoded stereo waveform (interleaved L/R samples, real 48kHz).</summary>
public readonly struct MossTtsAudioWaveform(float[] left, float[] right)
{
    public float[] Left { get; } = left;
    public float[] Right { get; } = right;
}

/// <summary>
/// Native C# port of MOSS-Audio-Tokenizer-Nano's decoder forward pass, from
/// `examples/audio.cpp/src/framework/codecs/moss_audio_tokenizer_codec_runtime.cpp`'s
/// `MossAudioTokenizerDecoder::decode`/`Impl::prepare_graph` (not guessed). Real pipeline,
/// genuinely "CNN-free" (the reference's own description): dequantize RVQ codes to a
/// `[frames, CodeDim]` latent (see `MossTtsAudioCodecQuantizerWeights.DecodeFrame`) -&gt;
/// `PatchUpsample` by 4 (`decoder_initial_patch`) -&gt; four stages of [Linear input_proj -&gt; N
/// causal-RoPE-attention/LayerScale/exact-erf-GELU-MLP transformer layers -&gt; optional Linear
/// output_proj] each followed by its own `PatchUpsample` (by 2, 2, 2, 240 for the real nano
/// config) -&gt; a final `[interleavedFrames, 1]` stream that is really `[frames, 2]`
/// left/right-interleaved 48kHz stereo (`Channels=2`, matching the reference's "channel 0 = even
/// samples, channel 1 = odd samples" de-interleave).
///
/// <para>A row sees itself and the <c>Context - 1</c> rows before it, as in the reference's `causal_context_mask`. The attention works through the rows in blocks, so a long
/// clip needs no full `steps x steps` mask.</para>
/// </summary>
public static class MossTtsAudioCodecDecoder
{
    /// <summary>
    /// Decodes `[NumQuantizers][frames]` RVQ codes (row per quantizer, matching
    /// <see cref="MossTtsAudioCodes"/>'s flattened `[frame * Codebooks + codebook]` layout after
    /// transposition -- see the overload below for that convenience) into a real stereo waveform.
    /// </summary>
    public static MossTtsAudioWaveform Decode(
        MossTtsAudioCodecQuantizerWeights quantizer,
        MossTtsAudioCodecDecoderWeights decoderWeights,
        int[][] codesPerQuantizer)
    {
        int numQuantizers = codesPerQuantizer.Length;
        if (numQuantizers != MossTtsAudioCodecQuantizerWeights.NumQuantizers)
            throw new ArgumentException($"Expected {MossTtsAudioCodecQuantizerWeights.NumQuantizers} codebooks, got {numQuantizers}.");
        int frames = codesPerQuantizer[0].Length;
        if (frames <= 0) throw new ArgumentException("MOSS codec decoder requires a non-empty code sequence.");

        const int codeDim = MossTtsAudioCodecQuantizerWeights.CodeDim, channels = MossTtsAudioCodecDecoderWeights.Channels;
        var latent = new float[frames * codeDim];
        var perFrameCodes = new int[numQuantizers];
        for (int f = 0; f < frames; f++)
        {
            for (int q = 0; q < numQuantizers; q++) perFrameCodes[q] = codesPerQuantizer[q][f];
            quantizer.DecodeFrame(perFrameCodes).CopyTo(latent, f * codeDim);
        }

        float[] hidden = PatchUpsample(latent, codeDim, MossTtsAudioCodecDecoderWeights.DecoderInitialPatch);
        foreach (var stage in decoderWeights.Stages) hidden = PatchUpsample(RunTransformerStage(hidden, stage), stage.OutputDim, stage.Patch);

        // hidden is now the samples themselves, left and right in turn.
        var left = new float[hidden.Length / channels];
        var right = new float[left.Length];
        for (int i = 0; i < left.Length; i++) (left[i], right[i]) = (hidden[channels * i], hidden[channels * i + 1]);
        return new MossTtsAudioWaveform(left, right);
    }

    /// <summary>
    /// Real `PatchedPretransform` reshape-upsample: `[frames, packed]` -&gt; `[frames*patch, packed/patch]`,
    /// where `output[frame*patch + p, c] = input[frame, c*patch + p]` (derived directly from the
    /// reference's `reshape(len,channels,patch) -&gt; transpose(2,3) -&gt; reshape(len*patch,channels)`,
    /// not guessed).
    /// </summary>
    public static float[] PatchUpsample(float[] input, int packed, int patch)
    {
        int frames = input.Length / packed, channels = packed / patch, at = 0;
        var output = new float[input.Length];
        for (int f = 0; f < frames; f++)
            for (int p = 0; p < patch; p++)
                for (int c = 0; c < channels; c++) output[at++] = input[f * packed + c * patch + p];
        return output;
    }

    /// <summary>The exact inverse of <see cref="PatchUpsample"/>, for the encoder: `[l, channels]` -&gt; `[l/patch, channels*patch]`.</summary>
    public static float[] PatchDownsample(float[] input, int channels, int patch)
    {
        int packed = channels * patch, frames = input.Length / packed, at = 0;
        var output = new float[frames * packed];
        for (int f = 0; f < frames; f++)
            for (int p = 0; p < patch; p++)
                for (int c = 0; c < channels; c++) output[f * packed + c * patch + p] = input[at++];
        return output;
    }

    /// <summary>One stage over <paramref name="input"/> [n, InputDim], giving [n, OutputDim].</summary>
    internal static float[] RunTransformerStage(float[] input, MossTtsAudioCodecTransformerStageWeights stage)
    {
        int n = input.Length / stage.InputDim, dim = stage.DModel, headDim = dim / stage.NumHeads;
        float[] x = CodecTransformerKernels.Linear(input, stage.InputProjWeight, n, stage.InputDim, dim);
        var rope = new CodecTransformerKernels.Rope(n, headDim, MossTtsAudioCodecDecoderWeights.RopeBase, interleaved: true);
        var room = new CodecTransformerKernels.Room(n * dim, n * Math.Max(3 * dim, stage.Layers.Max(w => w.Fc1Weight.Length / dim)));
        foreach (var w in stage.Layers)
            CodecTransformerKernels.GeluLayer(x, n, new(w.Norm1Weight, w.Norm1Bias, Matrix(w.InProjWeight, 3 * dim, dim), Matrix(w.OutProjWeight, dim, dim), w.LayerScale1, w.Norm2Weight, w.Norm2Bias,
                Matrix(w.Fc1Weight, w.Fc1Weight.Length / dim, dim), Matrix(w.Fc2Weight, dim, w.Fc2Weight.Length / dim), w.LayerScale2), stage.NumHeads, headDim, stage.Context, MossTtsAudioCodecDecoderWeights.LayerNormEps, rope, room);
        return stage.OutputProjWeight is { } proj ? CodecTransformerKernels.Linear(x, proj, n, dim, stage.OutputDim) : x;

        static DenseMatrix Matrix(float[] values, int outDim, int inDim) => DenseMatrix.Create(values, outDim, inDim, DensePrecision.Float32);
    }
}
