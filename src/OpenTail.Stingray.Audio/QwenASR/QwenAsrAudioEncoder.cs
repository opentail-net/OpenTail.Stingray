using OpenTail.Stingray.Cpu;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace OpenTail.Stingray.Audio.QwenASR;

/// <summary>
/// Configuration for the Qwen3-ASR Audio Transformer (AuT) Encoder.
/// </summary>
public sealed record QwenAsrEncoderConfig
{
    public int InMelChannels { get; init; } = 128;
    public int EncoderDim { get; init; } = 896;     // 896 for 0.6B, 1024 for 1.7B
    public int NumLayers { get; init; } = 18;       // 18 for 0.6B, 24 for 1.7B
    public int NumHeads { get; init; } = 14;        // 14 for 0.6B, 16 for 1.7B
    public int QwenHiddenDim { get; init; } = 1024; // 1024 for 0.6B, 2048 for 1.7B
    public int WindowSizeInfer { get; init; } = 800; // 8 seconds attention window
    /// <summary>Real chunk-size divisor (`audio_config.n_window`, confirmed via
    /// examples/audio.cpp's real qwen3_asr_audio_encoder_token_count/audio_encoder.cpp:
    /// `chunk_frame_limit = n_window * 2`): the conv stem does NOT run over the whole mel
    /// sequence at once -- it splits input frames into independent chunks of at most
    /// `NWindow*2` frames each, runs the SAME 3-stage conv stem on every chunk separately (its
    /// own edge padding per chunk, not just at the sequence ends), and restarts the sinusoidal
    /// positional embedding at position 0 for every chunk, before concatenating all chunks'
    /// tokens. See <see cref="Forward"/>'s doc comment for why this matters (a single
    /// continuous-sequence conv gives the WRONG token count and content for any audio longer
    /// than one chunk).</summary>
    public int NWindow { get; init; } = 50;
}

/// <summary>
/// Audio Transformer (AuT) Encoder for Qwen3-ASR: 3-stage full Conv2D stem (each stride-2,
/// giving 8x downsampling in BOTH time and mel-frequency: 128 mel bins -> 16, confirmed
/// against the real checkpoint's tensor shapes -- `audio.conv_out.weight` is `[7680,896]` and
/// `480*16=7680` exactly, see docs/audio-review-progress.md's QwenASR section) -> Linear
/// projection into encoder dim -> sinusoidal absolute positional embedding (Whisper's own
/// convention, reused since this checkpoint ships no positional-embedding tensor, i.e. it's
/// non-learned) -> 18x pre-LN Whisper-style Transformer blocks (plain LayerNorm with bias,
/// GELU FFN, no rel-pos bias, no conv module, no macaron step -- simpler than Parakeet's
/// FastConformer) -> final LayerNorm -> 2-layer GELU adapter MLP into the Qwen3 LLM's
/// embedding space. Block-level math (attention/FFN/LayerNorm/GELU) follows the same real,
/// golden-verified pattern as `Whisper/WhisperEncoder.cs` (this checkpoint's AuT is
/// architecturally a Whisper-style encoder, just with a 2D rather than 1D conv stem, and
/// WITH a key bias unlike Whisper's encoder which omits it).
///
/// NOT YET golden-verified against a real oracle (no reference Python/C++ AuT implementation
/// has been run this session) -- structurally complete only, same caveat as every other
/// pipeline in this doc before its golden-verification pass.
/// </summary>
public sealed unsafe class QwenAsrAudioEncoder : IDisposable
{
    public QwenAsrEncoderConfig Config { get; }
    private readonly QwenAsrWeights? _weights;
    [ThreadStatic] private static float[]? t_colBuf;

    private static float[] GetThreadColBuf(int requiredSize)
    {
        if (t_colBuf is null || t_colBuf.Length < requiredSize)
            t_colBuf = new float[requiredSize];
        return t_colBuf;
    }

    public QwenAsrAudioEncoder(QwenAsrEncoderConfig? config = null, QwenAsrWeights? weights = null)
    {
        Config = config ?? new QwenAsrEncoderConfig();
        _weights = weights;
    }

    /// <summary>
    /// Processes mel frames (frame-major [numMelFrames, InMelChannels], as produced by
    /// <see cref="QwenAsrMelExtractor"/>) through the real conv stem + AuT transformer +
    /// adapter projection into Qwen3 LLM token embeddings.
    /// Output: [numAudioTokens, QwenHiddenDim].
    ///
    /// <para><b>Real chunking, confirmed against `examples/audio.cpp`'s
    /// `qwen3_asr_audio_encoder_token_count`/`audio_encoder.cpp` (root-caused 2026-09-06 chasing
    /// a Qwen3-ForcedAligner off-by-2-audio-tokens bug that turned out to be this, affecting the
    /// base ASR pipeline too for any audio longer than one chunk)</b>: the conv stem does NOT
    /// run over the whole mel sequence as one continuous conv -- input frames are split into
    /// independent chunks of at most <see cref="QwenAsrEncoderConfig.NWindow"/>*2 frames each,
    /// the SAME 3-stage conv stem runs on every chunk SEPARATELY (its own edge padding at every
    /// chunk boundary, not just the sequence's own start/end), and the sinusoidal positional
    /// embedding restarts at position 0 for every chunk, before all chunks' tokens are
    /// concatenated. A single continuous-sequence conv (this method's previous behavior)
    /// produces a WRONG token count and content for any audio longer than one chunk (confirmed:
    /// 75 tokens here vs the real reference's 77, for a 593-mel-frame/~5.9s clip) -- the extra
    /// per-chunk edge padding accumulates real extra tokens a single continuous conv can't
    /// produce.</para>
    ///
    /// <para>NOT yet implemented: the real windowed (not full) self-attention mask the reference
    /// applies across chunks when the total token count exceeds one attention window
    /// (`max_chunk_tokens * (WindowSizeInfer/NWindow/2)` &#8776; 104 tokens for the default
    /// config) -- full attention across the whole concatenated sequence (this method's existing
    /// behavior) is only correct up to that many tokens (roughly a 13-second clip). Longer audio
    /// needs the real windowing restriction ported too; flagged rather than guessed.</para>
    /// </summary>
    public (float[] ProjectedTokens, int NumTokens) Forward(ReadOnlySpan<float> mel, int numMelFrames)
    {
        if (_weights == null)
            throw new InvalidOperationException("QwenAsrAudioEncoder requires real QwenAsrWeights -- no procedural fallback exists for the AuT encoder.");
        if (numMelFrames <= 0 || mel.IsEmpty)
            return ([], 0);

        var w = _weights;
        int nMels = Config.InMelChannels;
        int c = 480; // audio.conv_channels
        int encDim = Config.EncoderDim;
        int chunkFrameLimit = Config.NWindow * 2;

        // Real chunk-padding fix, 2026-09-07 (see docs/audio-review-progress.md's audio-encoder
        // bisection entries): the reference pads EVERY chunk's mel data to a UNIFORM
        // `chunk_frames_ = max(chunk_lengths_)` width (zero-padded on the right, real samples
        // first) before convolving -- this port previously convolved each chunk at its own
        // actual (unpadded) length, which only differs from the reference for a non-uniform
        // FINAL chunk (interior chunks are already exactly `chunkFrameLimit` long). A small,
        // edge-only effect (only the last chunk's own boundary tokens), confirmed via this
        // session's real per-frame dump comparison to be a minor contributor next to the mel-
        // extraction/conv-orientation bugs already fixed, but real and worth closing.
        int numChunks = (numMelFrames + chunkFrameLimit - 1) / chunkFrameLimit;
        int paddedChunkFrames = chunkFrameLimit;
        if (numChunks == 1) paddedChunkFrames = Math.Min(chunkFrameLimit, numMelFrames);

        var swEnc = System.Diagnostics.Stopwatch.StartNew();
        var chunkAllRows = new float[numChunks][];
        var chunkTokenCounts = new int[numChunks];
        bool parallelInner = numChunks == 1;

        fixed (float* pMelSource = mel)
        {
            nint melSourceAddr = (nint)pMelSource;
            Parallel.For(0, numChunks, chunkIdx =>
            {
                float* pMelSrc = (float*)melSourceAddr;
                int chunkStart = chunkIdx * chunkFrameLimit;
                int chunkLen = Math.Min(chunkFrameLimit, numMelFrames - chunkStart);

                var chunkMel = new float[nMels * paddedChunkFrames];
                for (int m = 0; m < nMels; m++)
                {
                    float* src = pMelSrc + (long)m * numMelFrames + chunkStart;
                    fixed (float* dst = &chunkMel[m * paddedChunkFrames])
                        Buffer.MemoryCopy(src, dst, (long)chunkLen * sizeof(float), (long)chunkLen * sizeof(float));
                }

                var swS = System.Diagnostics.Stopwatch.StartNew();
                var stage1 = Conv2dStage1(chunkMel, hin: nMels, win: paddedChunkFrames, w.Conv1WeightCL, w.Conv1Bias, c, parallelInner, out int h1, out int w1);
                long ts1 = swS.ElapsedMilliseconds;
                swS.Restart();
                var stage2 = Conv2dStage23(stage1, cin: c, hin: h1, win: w1, w.Conv2WeightCL, w.Conv2Bias, c, parallelInner, out int h2, out int w2);
                long ts2 = swS.ElapsedMilliseconds;
                swS.Restart();
                var stage3 = Conv2dStage23(stage2, cin: c, hin: h2, win: w2, w.Conv3WeightCL, w.Conv3Bias, c, parallelInner, out int h3, out int w3);
                long ts3 = swS.ElapsedMilliseconds;
                if (chunkIdx == 0 && Environment.GetEnvironmentVariable("STINGRAY_FORCEDALIGNER_PERF") == "1")
                    Console.WriteLine($"[Enc-Conv-Stages] S1={ts1}ms S2={ts2}ms S3={ts3}ms");

                // h3 = downsampled mel-freq count (128/8=16), w3 = downsampled time-token count --
                // the TIME axis (w3) is now the real per-token index, matching the reference. Real
                // per-chunk valid-token trim (`qwen3_asr_audio_encoder_token_count`, ported exactly):
                // padding a short last chunk up to `paddedChunkFrames` makes the raw conv output
                // wider than this chunk's real valid token count -- trim to match.
                int chunkT = Math.Min(w3, EncoderTokenCount(chunkLen));
                int flatDim = c * h3; // 480 * 16 = 7680, matches audio.conv_out.weight's input dim

                var allRows = new float[chunkT * flatDim];
                for (int ti = 0; ti < chunkT; ti++)
                {
                    int rowOff = ti * flatDim;
                    for (int ch = 0; ch < c; ch++)
                    {
                        int chFlatOff = ch * h3;
                        for (int fh = 0; fh < h3; fh++)
                            allRows[rowOff + chFlatOff + fh] = stage3[(fh * w3 + ti) * c + ch];
                    }
                }
                chunkAllRows[chunkIdx] = allRows;
                chunkTokenCounts[chunkIdx] = chunkT;
            });
        }

        long tStagesMs = swEnc.ElapsedMilliseconds;

        int t = 0;
        for (int i = 0; i < numChunks; i++) t += chunkTokenCounts[i];

        int flatDimConv = c * 16;
        var allChunkRows = new float[t * flatDimConv];
        int rowCopyOffset = 0;
        for (int chunkIdx = 0; chunkIdx < numChunks; chunkIdx++)
        {
            var rows = chunkAllRows[chunkIdx];
            rows.CopyTo(allChunkRows.AsSpan(rowCopyOffset * flatDimConv, rows.Length));
            rowCopyOffset += chunkTokenCounts[chunkIdx];
        }

        var x = new float[t * encDim];
        w.ConvOut.Forward(allChunkRows, x, t);

        long tMatMulMs = swEnc.ElapsedMilliseconds - tStagesMs;

        int tokenOffset = 0;
        for (int chunkIdx = 0; chunkIdx < numChunks; chunkIdx++)
        {
            int chunkT = chunkTokenCounts[chunkIdx];
            var chunkPosEmb = SinusoidalPositionalEmbeddings(chunkT, encDim);
            for (int ti = 0; ti < chunkT; ti++)
            {
                int rowOff = (tokenOffset + ti) * encDim;
                int peOff = ti * encDim;
                for (int d = 0; d < encDim; d++)
                    x[rowOff + d] += chunkPosEmb[peOff + d];
            }
            tokenOffset += chunkT;
        }

        long tConvMs = swEnc.ElapsedMilliseconds;
        if (Environment.GetEnvironmentVariable("STINGRAY_FORCEDALIGNER_PERF") == "1")
            Console.WriteLine($"[Enc-Conv-Breakdown] Stages={tStagesMs}ms ConvOut={tMatMulMs}ms TotalConv={tConvMs}ms");

        if (Environment.GetEnvironmentVariable("STINGRAY_FA_DUMP_DIR") is { } dumpDirConvPos)
        {
            var bytes = new byte[x.Length * 4];
            Buffer.BlockCopy(x, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(dumpDirConvPos, "our_enc_after_conv_pos.bin"), bytes);
        }

        swEnc.Restart();
        int ffnDim = w.AudioLayerWeights[0].FfnUp.OutDim;
        var normed = new float[t * encDim];
        var q = new float[t * encDim];
        var k = new float[t * encDim];
        var v = new float[t * encDim];
        var attnRaw = new float[t * encDim];
        var attnOut = new float[t * encDim];
        var ffnUp = new float[t * ffnDim];

        long tLn = 0, tQkv = 0, tAttn = 0, tAttnOut = 0, tFfnUp = 0, tGelu = 0, tFfnDown = 0;
        foreach (var layer in w.AudioLayerWeights)
            EncoderBlock(x, layer, t, encDim, Config.NumHeads, normed, q, k, v, attnRaw, attnOut, ffnUp,
                ref tLn, ref tQkv, ref tAttn, ref tAttnOut, ref tFfnUp, ref tGelu, ref tFfnDown);
        long tLayersMs = swEnc.ElapsedMilliseconds;
        if (Environment.GetEnvironmentVariable("STINGRAY_FORCEDALIGNER_PERF") == "1")
            Console.WriteLine($"[Enc-Layers-Breakdown] LN={tLn}ms QKV={tQkv}ms Attn={tAttn}ms Out={tAttnOut}ms FfnUp={tFfnUp}ms Gelu={tGelu}ms FfnDown={tFfnDown}ms Total={tLayersMs}ms");

        if (Environment.GetEnvironmentVariable("STINGRAY_FA_DUMP_DIR") is { } dumpDirTransformer)
        {
            var bytes = new byte[x.Length * 4];
            Buffer.BlockCopy(x, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(dumpDirTransformer, "our_enc_after_transformer.bin"), bytes);
        }

        swEnc.Restart();
        LayerNormRows(x, x, w.LnPostWeight, w.LnPostBias, t, encDim);

        // Adapter: proj1 (encDim -> encDim) + GELU -> proj2 (encDim -> QwenHiddenDim).
        int qwenDim = Config.QwenHiddenDim;
        var projected = new float[t * qwenDim];
        w.Proj1.Forward(x, normed, t);
        Cpu.ErfGelu.InPlace(normed);
        w.Proj2.Forward(normed, projected, t);
        long tAdapterMs = swEnc.ElapsedMilliseconds;
        if (Environment.GetEnvironmentVariable("STINGRAY_FORCEDALIGNER_PERF") == "1" || Environment.GetEnvironmentVariable("STINGRAY_FORCEDALIGNER_TRACE") == "1")
            Console.Error.WriteLine($"[Enc-Perf] Conv={tConvMs}ms Layers={tLayersMs}ms Adapter={tAdapterMs}ms (t={t})");

        return (projected, t);
    }

    private static void EncoderBlock(
        float[] x, QwenAsrAudioLayerWeights l, int t, int dim, int heads,
        float[] normed, float[] q, float[] k, float[] v, float[] attnRaw, float[] attnOut, float[] ffnUp,
        ref long tLn, ref long tQkv, ref long tAttn, ref long tAttnOut, ref long tFfnUp, ref long tGelu, ref long tFfnDown)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        void Lap(ref long total) { total += sw.ElapsedMilliseconds; sw.Restart(); }

        LayerNormRows(x, normed, l.AttnNormWeight, l.AttnNormBias, t, dim);
        Lap(ref tLn);
        l.AttnQ.Forward(normed, q, t);
        l.AttnK.Forward(normed, k, t);
        l.AttnV.Forward(normed, v, t);
        Lap(ref tQkv);
        PackedAttention.Run(q, k, v, attnRaw, t, t, heads, dim / heads);
        Lap(ref tAttn);
        l.AttnOut.Forward(attnRaw, attnOut, t);
        Lap(ref tAttnOut);
        TensorPrimitives.Add(x, attnOut, x);

        LayerNormRows(x, normed, l.FfnNormWeight, l.FfnNormBias, t, dim);
        Lap(ref tLn);
        l.FfnUp.Forward(normed, ffnUp, t);
        Lap(ref tFfnUp);
        Cpu.ErfGelu.InPlace(ffnUp);
        Lap(ref tGelu);
        l.FfnDown.Forward(ffnUp, attnOut, t);
        Lap(ref tFfnDown);
        TensorPrimitives.Add(x, attnOut, x);
        Lap(ref tLn);
    }

    private static void LayerNormRows(float[] x, float[] output, float[] weight, float[] bias, int t, int dim)
    {
        fixed (float* px = x, pOut = output, pW = weight, pB = bias)
        {
            nint xAddr = (nint)px, outAddr = (nint)pOut, wAddr = (nint)pW, bAddr = (nint)pB;
            Parallel.For(0, t, i => SimdKernels.LayerNorm((float*)outAddr + (long)i * dim, (float*)xAddr + (long)i * dim, (float*)wAddr, (float*)bAddr, dim, 1e-5f));
        }
    }

    // -----------------------------------------------------------------
    // Conv2d stem: optimized im2col + dense GEMM formulation.
    // All three AuT conv layers are full dense convs with 3x3 kernel, stride 2, pad 1.
    // Stage 1 extracts 9 receptive field samples per pixel directly with fused GELU.
    // Stages 2 & 3 pack receptive fields into an im2col matrix and evaluate via an unrolled
    // 2x4 AVX2/FMA GEMM microkernel with fused bias-add and exact-erf GELU.
    // -----------------------------------------------------------------
    private static unsafe float[] Conv2dStage1(
        float[] chunkMel,
        int hin, int win,
        float[] weightCL, float[] bias,
        int cout,
        bool parallel,
        out int hout, out int wout)
    {
        int houtLocal = (hin + 2 * 1 - 3) / 2 + 1;
        int woutLocal = (win + 2 * 1 - 3) / 2 + 1;
        hout = houtLocal;
        wout = woutLocal;

        var output = new float[houtLocal * woutLocal * cout];

        fixed (float* pMel = chunkMel, pW = weightCL, pBias = bias, pOut = output)
        {
            nint melAddr = (nint)pMel, wAddr = (nint)pW, biasAddr = (nint)pBias, outAddr = (nint)pOut;

            void ProcessRow(int ho)
            {
                float* pMelLocal = (float*)melAddr;
                float* pWLocal = (float*)wAddr;
                float* pBiasLocal = (float*)biasAddr;
                float* pOutLocal = (float*)outAddr;

                Span<float> s = stackalloc float[9];
                int hi0 = ho * 2 - 1;
                for (int wo = 0; wo < woutLocal; wo++)
                {
                    int m = ho * woutLocal + wo;
                    float* oRow = pOutLocal + (long)m * cout;
                    int wi0 = wo * 2 - 1;

                    for (int kh = 0; kh < 3; kh++)
                    {
                        int hi = hi0 + kh;
                        for (int kw = 0; kw < 3; kw++)
                        {
                            int wi = wi0 + kw;
                            s[kh * 3 + kw] = (hi >= 0 && hi < hin && wi >= 0 && wi < win)
                                ? pMelLocal[hi * win + wi]
                                : 0f;
                        }
                    }

                    float s0 = s[0], s1 = s[1], s2 = s[2];
                    float s3 = s[3], s4 = s[4], s5 = s[5];
                    float s6 = s[6], s7 = s[7], s8 = s[8];

                    for (int co = 0; co < cout; co++)
                    {
                        float* wRow = pWLocal + (long)co * 9;
                        float sum = pBiasLocal[co] +
                            s0 * wRow[0] + s1 * wRow[1] + s2 * wRow[2] +
                            s3 * wRow[3] + s4 * wRow[4] + s5 * wRow[5] +
                            s6 * wRow[6] + s7 * wRow[7] + s8 * wRow[8];
                        oRow[co] = Cpu.ErfGelu.Apply(sum);
                    }
                }
            }

            if (parallel)
                Parallel.For(0, houtLocal, ProcessRow);
            else
                for (int ho = 0; ho < houtLocal; ho++)
                    ProcessRow(ho);
        }
        return output;
    }

    private static unsafe float[] Conv2dStage23(
        float[] inputCL,
        int cin, int hin, int win,
        float[] weightCL, float[] bias,
        int cout,
        bool parallel,
        out int hout, out int wout)
    {
        int houtLocal = (hin + 2 * 1 - 3) / 2 + 1;
        int woutLocal = (win + 2 * 1 - 3) / 2 + 1;
        hout = houtLocal;
        wout = woutLocal;

        int mTotal = houtLocal * woutLocal;
        int kDim = 9 * cin;
        var output = new float[mTotal * cout];

        fixed (float* pIn = inputCL, pW = weightCL, pBias = bias, pOut = output)
        {
            nint inAddr = (nint)pIn, wAddr = (nint)pW, biasAddr = (nint)pBias, outAddr = (nint)pOut;

            void ProcessRow(int ho)
            {
                float* pInLocal = (float*)inAddr;
                float* pWLocal = (float*)wAddr;
                float* pBiasLocal = (float*)biasAddr;
                float* pOutLocal = (float*)outAddr;

                float[] rowCol = GetThreadColBuf(woutLocal * kDim);
                fixed (float* pRowCol = rowCol)
                {
                    // Step 1: pack row ho into rowCol
                    int hi0 = ho * 2 - 1;
                    for (int wo = 0; wo < woutLocal; wo++)
                    {
                        float* dstRow = pRowCol + (long)wo * kDim;
                        int wi0 = wo * 2 - 1;
                        for (int kh = 0; kh < 3; kh++)
                        {
                            int hi = hi0 + kh;
                            for (int kw = 0; kw < 3; kw++)
                            {
                                int wi = wi0 + kw;
                                float* dstSlice = dstRow + (kh * 3 + kw) * cin;
                                if (hi >= 0 && hi < hin && wi >= 0 && wi < win)
                                {
                                    float* srcSlice = pInLocal + (long)(hi * win + wi) * cin;
                                    Buffer.MemoryCopy(srcSlice, dstSlice, (long)cin * sizeof(float), (long)cin * sizeof(float));
                                }
                                else
                                {
                                    Unsafe.InitBlockUnaligned(dstSlice, 0, (uint)(cin * sizeof(float)));
                                }
                            }
                        }
                    }

                    // Step 2: Dense GEMM on this row's pixels directly to output
                    int numPairs = woutLocal / 2;
                    for (int pairIdx = 0; pairIdx < numPairs; pairIdx++)
                    {
                        int m0 = pairIdx * 2;
                        int m1 = m0 + 1;
                        float* a0 = pRowCol + (long)m0 * kDim;
                        float* a1 = pRowCol + (long)m1 * kDim;
                        float* o0 = pOutLocal + (long)(ho * woutLocal + m0) * cout;
                        float* o1 = pOutLocal + (long)(ho * woutLocal + m1) * cout;

                        for (int co = 0; co < cout; co += 4)
                        {
                            float* w0 = pWLocal + (long)co * kDim;
                            float* w1 = pWLocal + (long)(co + 1) * kDim;
                            float* w2 = pWLocal + (long)(co + 2) * kDim;
                            float* w3 = pWLocal + (long)(co + 3) * kDim;

                            OpenTail.Stingray.Cpu.SimdKernels.Gemm2x4_AvxFma(a0, a1, w0, w1, w2, w3, kDim,
                                out float r00, out float r01, out float r02, out float r03,
                                out float r10, out float r11, out float r12, out float r13);

                            float v00 = r00 + pBiasLocal[co];
                            float v01 = r01 + pBiasLocal[co + 1];
                            float v02 = r02 + pBiasLocal[co + 2];
                            float v03 = r03 + pBiasLocal[co + 3];

                            float v10 = r10 + pBiasLocal[co];
                            float v11 = r11 + pBiasLocal[co + 1];
                            float v12 = r12 + pBiasLocal[co + 2];
                            float v13 = r13 + pBiasLocal[co + 3];

                            o0[co]     = Cpu.ErfGelu.Apply(v00);
                            o0[co + 1] = Cpu.ErfGelu.Apply(v01);
                            o0[co + 2] = Cpu.ErfGelu.Apply(v02);
                            o0[co + 3] = Cpu.ErfGelu.Apply(v03);

                            o1[co]     = Cpu.ErfGelu.Apply(v10);
                            o1[co + 1] = Cpu.ErfGelu.Apply(v11);
                            o1[co + 2] = Cpu.ErfGelu.Apply(v12);
                            o1[co + 3] = Cpu.ErfGelu.Apply(v13);
                        }
                    }

                    if ((woutLocal & 1) != 0)
                    {
                        int m0 = woutLocal - 1;
                        float* a0 = pRowCol + (long)m0 * kDim;
                        float* o0 = pOutLocal + (long)(ho * woutLocal + m0) * cout;
                        for (int co = 0; co < cout; co += 4)
                        {
                            float* w0 = pWLocal + (long)co * kDim;
                            float* w1 = pWLocal + (long)(co + 1) * kDim;
                            float* w2 = pWLocal + (long)(co + 2) * kDim;
                            float* w3 = pWLocal + (long)(co + 3) * kDim;

                            OpenTail.Stingray.Cpu.SimdKernels.MatVec1x4_AvxFma(a0, w0, w1, w2, w3, kDim,
                                out float r00, out float r01, out float r02, out float r03);

                            float v00 = r00 + pBiasLocal[co];
                            float v01 = r01 + pBiasLocal[co + 1];
                            float v02 = r02 + pBiasLocal[co + 2];
                            float v03 = r03 + pBiasLocal[co + 3];

                            o0[co]     = Cpu.ErfGelu.Apply(v00);
                            o0[co + 1] = Cpu.ErfGelu.Apply(v01);
                            o0[co + 2] = Cpu.ErfGelu.Apply(v02);
                            o0[co + 3] = Cpu.ErfGelu.Apply(v03);
                        }
                    }
                }
            }

            if (parallel)
                Parallel.For(0, houtLocal, ProcessRow);
            else
                for (int ho = 0; ho < houtLocal; ho++)
                    ProcessRow(ho);
        }
        return output;
    }

    /// <summary>
    /// Real `sinusoidal_positions` layout, corrected 2026-09-07 (see
    /// docs/audio-review-progress.md's "ROOT CAUSE FOUND, PRECISELY" entry): the reference
    /// (`audio_encoder.cpp`'s `sinusoidal_positions`) writes SPLIT-HALF sin/cos -- all `sin`
    /// values in the first half of the channel dimension `[0, channels/2)`, all `cos` values in
    /// the second half `[channels/2, channels)` -- NOT interleaved `(sin,cos,sin,cos,...)` pairs.
    /// This port previously used the interleaved layout, which silently scrambled every
    /// dimension of the positional contribution added to every single encoder token -- found via
    /// a real frame-by-frame comparison against the reference's dumped audio-encoder output that
    /// showed every one of 77 frames badly diverging despite matching aggregate statistics.
    /// </summary>
    /// <summary>Real per-chunk valid-token count, ported exactly from
    /// `qwen3_asr_audio_encoder_token_count` (`types.h`, not guessed): each full 100-frame chunk
    /// always yields exactly 13 tokens; the remainder (`frames % 100`) goes through the same
    /// 3x floor-div-by-2 downsample formula as the conv stem's real stride-2 halving.</summary>
    private static int EncoderTokenCount(int inputFrames)
    {
        int leave = inputFrames % 100;
        int featLengths = FloorDiv(leave - 1, 2) + 1;
        return FloorDiv(FloorDiv(featLengths - 1, 2) + 1 - 1, 2) + 1 + (inputFrames / 100) * 13;
    }

    private static int FloorDiv(int numerator, int denominator)
    {
        int quotient = numerator / denominator;
        int remainder = numerator % denominator;
        if (remainder != 0 && (remainder < 0) != (denominator < 0)) quotient--;
        return quotient;
    }

    private static float[] SinusoidalPositionalEmbeddings(int length, int channels)
    {
        var pe = new float[length * channels];
        int half = channels / 2;
        float logTimescale = MathF.Log(10000.0f) / (half - 1);
        for (int p = 0; p < length; p++)
        {
            int off = p * channels;
            for (int i = 0; i < half; i++)
            {
                float invFreq = MathF.Exp(-i * logTimescale);
                float angle = p * invFreq;
                pe[off + i] = MathF.Sin(angle);
                pe[off + half + i] = MathF.Cos(angle);
            }
        }
        return pe;
    }

    /// <summary>Linear layer via a <see cref="CfmLinearWeight"/> (real hardware F16C when available, F32 fallback otherwise) plus bias.</summary>
    private static float[] LinearBias(float[] input, CfmLinearWeight weight, float[] bias)
    {
        var output = weight.MatVec(input);
        for (int o = 0; o < output.Length; o++) output[o] += bias[o];
        return output;
    }

    private static unsafe float[] LayerNorm(float[] x, float[] weight, float[] bias, float eps = 1e-5f)
    {
        var output = new float[x.Length];
        fixed (float* op = output, xp = x, wp = weight, bp = bias)
        {
            OpenTail.Stingray.Cpu.SimdKernels.LayerNorm(op, xp, wp, bp, x.Length, eps);
        }
        return output;
    }

    public void Dispose()
    {
    }
}
