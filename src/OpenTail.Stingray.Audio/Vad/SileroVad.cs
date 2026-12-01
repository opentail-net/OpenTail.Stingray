
namespace OpenTail.Stingray.Audio.Vad;

/// <summary>
/// Native managed C# port of Silero VAD's real 16kHz forward pass. Real weights are loaded from
/// `models/silero_vad.onnx` via <see cref="SileroVadWeights"/> -- see that class's doc comment
/// for the full real architecture (learned-STFT conv -> magnitude -> 4x fused reparam_conv ->
/// LSTM -> decoder conv -> sigmoid), decoded directly from the real ONNX graph this session
/// (see docs/audio-review-progress.md's Silero VAD section), not guessed or assumed from the
/// model's public description.
///
/// Operates on 512-sample (32ms @ 16kHz) frames, matching Silero's own real chunking
/// convention: `(512 + pad_end=64 - kernel=256) / stride=128 + 1 = 4` STFT frames per chunk.
/// </summary>
public sealed class SileroVad : IVoiceActivityDetector
{
    private const int FrameSize = 512;
    // Real Silero v5 input is 64 samples of context (the previous frame's tail, zeros after Reset)
    // + the 512-sample frame = 576, which the graph reflect-pads at the end by 64 -> 640.
    private const int ContextSize = 64;
    private const int ModelInputLen = ContextSize + FrameSize; // 576
    private const int PaddedLen = ModelInputLen + SileroVadWeights.PadEnd; // 640
    private const int NumStftFrames = (PaddedLen - SileroVadWeights.SttKernel) / SileroVadWeights.SttStride + 1; // 4

    private readonly SileroVadWeights? _weights;
    private readonly float[] _hState = new float[SileroVadWeights.HiddenDim];
    private readonly float[] _cState = new float[SileroVadWeights.HiddenDim];
    private readonly float[] _context = new float[ContextSize];

    public SileroVad(SileroVadWeights? weights = null)
    {
        _weights = weights;
    }

    /// <summary>Loads real Silero VAD weights directly from `models/silero_vad.onnx` (NOT the messy auto-converted .gguf -- see <see cref="SileroVadWeights"/>'s doc comment for why).</summary>
    public static SileroVad Load(string onnxPath) => new(new SileroVadWeights(onnxPath));

    /// <summary>Loads real weights from <c>STINGRAY_SILERO_VAD_PATH</c>, else the first
    /// <c>models/silero_vad.onnx</c> found walking up from the working directory or the app
    /// directory; returns null when none exists. (A weightless <c>new SileroVad()</c> can't run:
    /// <see cref="ProcessFrame"/> throws, which is what broke <c>stt --vad</c> until 2026-09-25.)</summary>
    public static SileroVad? TryLoadDefault()
    {
        string? env = Environment.GetEnvironmentVariable("STINGRAY_SILERO_VAD_PATH");
        if (!string.IsNullOrEmpty(env) && File.Exists(env)) return Load(env);
        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            for (var dir = new DirectoryInfo(start); dir is not null; dir = dir.Parent)
            {
                string candidate = Path.Combine(dir.FullName, "models", "silero_vad.onnx");
                if (File.Exists(candidate)) return Load(candidate);
            }
        }
        // The repo's models folders found nothing: the shared model drives (for example F:\_models) hold the same file.
        string? onDrive = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("silero_vad.onnx");
        return onDrive is null ? null : Load(onDrive);
    }

    /// <summary>Evaluates one 512-sample frame and returns real speech probability in [0.0, 1.0]. Requires real weights (no procedural fallback -- see docs/audio-review-progress.md).</summary>
    public float ProcessFrame(ReadOnlySpan<float> frame512)
    {
        if (_weights is null)
            throw new InvalidOperationException("SileroVad.ProcessFrame requires real SileroVadWeights -- construct via SileroVad.Load(onnxPath).");
        var w = _weights;

        // 1. Model input = [64-sample context | 512-sample frame]: the official v5 wrapper prepends
        // the previous chunk's last 64 samples (fixed 2026-09-25 -- this port used to feed the bare
        // frame, giving 3 STFT frames instead of 4 and probabilities up to 0.75 off onnxruntime).
        // Then reflect-pad the END only by 64 samples (NOT symmetric head+tail -- confirmed from
        // the real ONNX Pad node's amount tensor [0,0,0,64]).
        Span<float> padded = stackalloc float[PaddedLen];
        _context.CopyTo(padded);
        int len = Math.Min(frame512.Length, FrameSize);
        frame512[..len].CopyTo(padded[ContextSize..]);
        if (len < FrameSize) padded.Slice(ContextSize + len, FrameSize - len).Clear();
        padded.Slice(ModelInputLen - ContextSize, ContextSize).CopyTo(_context);
        for (int i = 0; i < SileroVadWeights.PadEnd; i++)
        {
            // torch/onnx 'reflect' mode: mirror excluding the boundary sample itself.
            padded[ModelInputLen + i] = padded[ModelInputLen - 2 - i];
        }

        // 2. Learned STFT: Conv1d(padded, StftBasis[258,1,256], stride=128) -> real/imag halves.
        Span<float> real = stackalloc float[SileroVadWeights.NumFreqBins * NumStftFrames];
        Span<float> imag = stackalloc float[SileroVadWeights.NumFreqBins * NumStftFrames];
        int stftKernel = SileroVadWeights.SttKernel;
        for (int f = 0; f < NumStftFrames; f++)
        {
            var paddedSlice = padded.Slice(f * SileroVadWeights.SttStride, stftKernel);
            for (int k = 0; k < SileroVadWeights.NumFreqBins; k++)
            {
                int rBase = k * stftKernel;
                int iBase = (SileroVadWeights.NumFreqBins + k) * stftKernel;
                real[k * NumStftFrames + f] = TensorPrimitives.Dot(paddedSlice, w.StftBasis.AsSpan(rBase, stftKernel));
                imag[k * NumStftFrames + f] = TensorPrimitives.Dot(paddedSlice, w.StftBasis.AsSpan(iBase, stftKernel));
            }
        }

        // 3. Magnitude spectrogram [129, NumStftFrames].
        Span<float> mag = stackalloc float[SileroVadWeights.NumFreqBins * NumStftFrames];
        for (int i = 0; i < mag.Length; i++)
            mag[i] = MathF.Sqrt(real[i] * real[i] + imag[i] * imag[i]);

        // 4. 4x fused reparam_conv + ReLU (channel-first [C,T] layout throughout, matching the
        // real ONNX Conv1d channel-first convention).
        Span<float> enc0 = stackalloc float[128 * NumStftFrames];
        Conv1dReluSamePad(mag, SileroVadWeights.NumFreqBins, NumStftFrames, w.Encoder0Weight, w.Encoder0Bias, 128, kernel: 3, stride: 1, enc0, out int len0);

        Span<float> enc1 = stackalloc float[64 * ((len0 - 1) / 2 + 1)];
        Conv1dReluSamePad(enc0[..(128 * len0)], 128, len0, w.Encoder1Weight, w.Encoder1Bias, 64, kernel: 3, stride: 2, enc1, out int len1);

        Span<float> enc2 = stackalloc float[64 * ((len1 - 1) / 2 + 1)];
        Conv1dReluSamePad(enc1[..(64 * len1)], 64, len1, w.Encoder2Weight, w.Encoder2Bias, 64, kernel: 3, stride: 2, enc2, out int len2);

        Span<float> enc3 = stackalloc float[128 * len2];
        Conv1dReluSamePad(enc2[..(64 * len2)], 64, len2, w.Encoder3Weight, w.Encoder3Bias, 128, kernel: 3, stride: 1, enc3, out int len3);

        // 5. Standard ONNX LSTM (single layer, hidden=128), one timestep per remaining encoder
        // frame (len3 -- with FrameSize=512 this is always 1, but the loop is general).
        // ONNX LSTM gate order is i,o,f,c (NOT PyTorch's i,f,g,o) -- see SileroVadWeights' doc
        // comment. Bias is Wb+Rb concatenated ([1,1024]=8*128): both halves are summed per gate.
        Span<float> lstmOut = stackalloc float[SileroVadWeights.HiddenDim * len3];
        Span<float> gates = stackalloc float[4 * SileroVadWeights.HiddenDim];
        int hd = SileroVadWeights.HiddenDim;
        Span<float> encCol = stackalloc float[hd];
        for (int t = 0; t < len3; t++)
        {
            for (int d = 0; d < hd; d++) encCol[d] = enc3[d * len3 + t];
            for (int g = 0; g < 4 * hd; g++)
            {
                float val = w.LstmBias[g] + w.LstmBias[4 * hd + g];
                val += TensorPrimitives.Dot(encCol, w.LstmWih.AsSpan(g * hd, hd));
                val += TensorPrimitives.Dot(_hState.AsSpan(), w.LstmWhh.AsSpan(g * hd, hd));
                gates[g] = val;
            }

            for (int d = 0; d < hd; d++)
            {
                float iGate = Sigmoid(gates[d]);
                float oGate = Sigmoid(gates[hd + d]);
                float fGate = Sigmoid(gates[2 * hd + d]);
                float cGate = MathF.Tanh(gates[3 * hd + d]);

                _cState[d] = fGate * _cState[d] + iGate * cGate;
                _hState[d] = oGate * MathF.Tanh(_cState[d]);
                lstmOut[d * len3 + t] = _hState[d];
            }
        }

        // 6. Decoder: ReLU(lstmOut) -> Conv1d(_, DecoderWeight[1,128,1]) -> Sigmoid -> mean over
        // time. The ReLU (real graph: Unsqueeze(hn) -> Relu_4 -> Conv_5(decoder)) was the one
        // real bug in this port -- found via bisection against a standalone-extracted real
        // onnxruntime run of just the encoder+LSTM (see docs/audio-review-progress.md's Silero
        // VAD section): both the encoder output AND the raw LSTM hidden state matched real
        // onnxruntime output exactly, but the final probability didn't until this ReLU was
        // added -- the LSTM math itself was correct all along.
        float sumProb = 0f;
        for (int t = 0; t < len3; t++)
        {
            float logit = w.DecoderBias[0];
            for (int d = 0; d < SileroVadWeights.HiddenDim; d++)
                logit += MathF.Max(0f, lstmOut[d * len3 + t]) * w.DecoderWeight[d];
            sumProb += Sigmoid(logit);
        }
        return sumProb / len3;
    }

    /// <summary>Channel-first Conv1d with explicit "same"-style padding matching the real ONNX pads=[1,1] convention (pad=1 on both sides for kernel=3), followed by ReLU.</summary>
    private static void Conv1dReluSamePad(
        ReadOnlySpan<float> input, int inChannels, int inLen,
        ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, int outChannels,
        int kernel, int stride, Span<float> output, out int outLen)
    {
        const int pad = 1; // matches the real ONNX Conv nodes' pads=[1,1] for kernel=3
        outLen = (inLen + 2 * pad - kernel) / stride + 1;
        for (int oc = 0; oc < outChannels; oc++)
        {
            float b = bias[oc];
            int wBase = oc * inChannels * kernel;
            for (int ot = 0; ot < outLen; ot++)
            {
                float acc = b;
                int inStart = ot * stride - pad;
                for (int ic = 0; ic < inChannels; ic++)
                {
                    int wIcBase = wBase + ic * kernel;
                    int inIcBase = ic * inLen;
                    for (int k = 0; k < kernel; k++)
                    {
                        int inT = inStart + k;
                        if ((uint)inT < (uint)inLen)
                            acc += input[inIcBase + inT] * weight[wIcBase + k];
                    }
                }
                output[oc * outLen + ot] = MathF.Max(0f, acc);
            }
        }
    }

    /// <summary>Scans an entire audio waveform and returns speech timestamp segments.</summary>
    public IReadOnlyList<VadSpeechSegment> DetectSegments(ReadOnlySpan<float> audio, VadParams? parameters = null)
    {
        parameters ??= new VadParams();
        if (audio.IsEmpty) return [];

        Reset();
        int totalFrames = audio.Length / FrameSize;
        if (totalFrames == 0) return [];

        float[] probs = new float[totalFrames];
        for (int f = 0; f < totalFrames; f++)
        {
            var chunk = audio.Slice(f * FrameSize, FrameSize);
            probs[f] = ProcessFrame(chunk);
        }

        return VadSegmenter.BuildSegments(probs, parameters, FrameSize);
    }

    /// <summary>Resets the internal recurrent LSTM states (hidden and cell state vectors).</summary>
    public void Reset()
    {
        Array.Clear(_hState);
        Array.Clear(_cState);
        Array.Clear(_context);
    }

    private static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-Math.Clamp(x, -20f, 20f)));

    public void Dispose()
    {
    }
}
