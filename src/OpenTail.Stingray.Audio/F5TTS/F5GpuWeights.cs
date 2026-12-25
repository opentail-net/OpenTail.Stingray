using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Audio.F5TTS;

/// <summary>
/// GPU-resident VRAM representation of F5-TTS's 22 DiT transformer blocks + final norm/proj layer
/// -- the same playbook as <c>WanGpuWeights</c>/<c>FluxGpuWeights</c> (docs/069/072): upload every
/// projection + bias once, reused across every ODE step and every block invocation.
/// Input/text/time embedding stay CPU-side deliberately -- they run ONCE per generation (already
/// cached/precomputed outside the ODE loop by <c>F5TtsPipeline</c>, unlike the 22-block loop which
/// runs every single step), so their relative cost is small; the real win here is the per-block
/// loop, not these one-shot embeddings.
/// </summary>
public sealed class F5GpuWeights : IDisposable
{
    private readonly IComputeBackend _backend;
    private bool _disposed;

    public sealed class BlockWeights : IDisposable
    {
        private readonly IComputeBackend _backend;

        public CoreTensor AttnNormLinearW { get; }
        public CoreTensor AttnNormLinearB { get; }
        public CoreTensor ToQW { get; }
        public CoreTensor ToQB { get; }
        public CoreTensor ToKW { get; }
        public CoreTensor ToKB { get; }
        public CoreTensor ToVW { get; }
        public CoreTensor ToVB { get; }
        public CoreTensor ToOutW { get; }
        public CoreTensor ToOutB { get; }
        public CoreTensor FfInW { get; }
        public CoreTensor FfInB { get; }
        public CoreTensor FfOutW { get; }
        public CoreTensor FfOutB { get; }

        public BlockWeights(IComputeBackend backend, F5DiTBlockWeights bw)
        {
            _backend = backend;
            AttnNormLinearW = UploadWeight(backend, bw.AttnNormLinear); AttnNormLinearB = UploadBias(backend, bw.AttnNormLinear);
            ToQW = UploadWeight(backend, bw.ToQ); ToQB = UploadBias(backend, bw.ToQ);
            ToKW = UploadWeight(backend, bw.ToK); ToKB = UploadBias(backend, bw.ToK);
            ToVW = UploadWeight(backend, bw.ToV); ToVB = UploadBias(backend, bw.ToV);
            ToOutW = UploadWeight(backend, bw.ToOut); ToOutB = UploadBias(backend, bw.ToOut);
            FfInW = UploadWeight(backend, bw.FfIn); FfInB = UploadBias(backend, bw.FfIn);
            FfOutW = UploadWeight(backend, bw.FfOut); FfOutB = UploadBias(backend, bw.FfOut);
        }

        /// <summary>From plain arrays, for models of the same shape such as CosyVoice3's DiT.</summary>
        public BlockWeights(IComputeBackend backend, int dim, int ffn,
            float[] attnNormW, float[] attnNormB,
            float[] qW, float[] qB, float[] kW, float[] kB, float[] vW, float[] vB, float[] outW, float[] outB,
            float[] ffInW, float[] ffInB, float[] ffOutW, float[] ffOutB)
        {
            _backend = backend;
            AttnNormLinearW = F5GpuWeights.UploadWeight(backend, attnNormW, TensorShape.D2(dim * 6, dim));
            AttnNormLinearB = backend.Upload(attnNormB, TensorShape.D1(dim * 6), exact: true);

            ToQW = F5GpuWeights.UploadWeight(backend, qW, TensorShape.D2(dim, dim));
            ToQB = backend.Upload(qB, TensorShape.D1(dim), exact: true);
            ToKW = F5GpuWeights.UploadWeight(backend, kW, TensorShape.D2(dim, dim));
            ToKB = backend.Upload(kB, TensorShape.D1(dim), exact: true);
            ToVW = F5GpuWeights.UploadWeight(backend, vW, TensorShape.D2(dim, dim));
            ToVB = backend.Upload(vB, TensorShape.D1(dim), exact: true);
            ToOutW = F5GpuWeights.UploadWeight(backend, outW, TensorShape.D2(dim, dim));
            ToOutB = backend.Upload(outB, TensorShape.D1(dim), exact: true);

            FfInW = F5GpuWeights.UploadWeight(backend, ffInW, TensorShape.D2(ffn, dim));
            FfInB = backend.Upload(ffInB, TensorShape.D1(ffn), exact: true);
            FfOutW = F5GpuWeights.UploadWeight(backend, ffOutW, TensorShape.D2(dim, ffn));
            FfOutB = backend.Upload(ffOutB, TensorShape.D1(dim), exact: true);
        }

        public void Dispose()
        {
            _backend.Free(AttnNormLinearW); _backend.Free(AttnNormLinearB);
            _backend.Free(ToQW); _backend.Free(ToQB);
            _backend.Free(ToKW); _backend.Free(ToKB);
            _backend.Free(ToVW); _backend.Free(ToVB);
            _backend.Free(ToOutW); _backend.Free(ToOutB);
            _backend.Free(FfInW); _backend.Free(FfInB);
            _backend.Free(FfOutW); _backend.Free(FfOutB);
        }
    }

    public BlockWeights[] Blocks { get; }
    public CoreTensor NormOutLinearW { get; }
    public CoreTensor NormOutLinearB { get; }
    public CoreTensor ProjOutW { get; }
    public CoreTensor ProjOutB { get; }

    private static CoreTensor UploadWeight(IComputeBackend backend, float[] f32Data, TensorShape shape)
    {
        if (backend.BestSgemmPrecision == SgemmPrecision.Fp16)
        {
            var half = new Half[f32Data.Length];
            for (int i = 0; i < f32Data.Length; i++) half[i] = (Half)f32Data[i];
            return backend.UploadHalf(half, shape);
        }
        if (backend.BestSgemmPrecision == SgemmPrecision.Bf16)
        {
            var bf16 = new ushort[f32Data.Length];
            for (int i = 0; i < f32Data.Length; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(f32Data[i]);
                bf16[i] = (ushort)(bits >> 16);
            }
            return backend.UploadBf16(bf16, shape);
        }
        return backend.Upload(f32Data, shape, exact: true);
    }

    private static CoreTensor UploadWeight(IComputeBackend backend, F5Linear layer) => UploadWeight(backend, layer.ReadWeight(), TensorShape.D2(layer.OutDim, layer.InDim));

    private static CoreTensor UploadBias(IComputeBackend backend, F5Linear layer) => backend.Upload(layer.Bias, TensorShape.D1(layer.OutDim), exact: true);

    public F5GpuWeights(IComputeBackend backend, F5TtsWeights w)
    {
        _backend = backend;
        Blocks = new BlockWeights[F5TtsWeights.NumLayers];
        for (int i = 0; i < F5TtsWeights.NumLayers; i++)
            Blocks[i] = new BlockWeights(backend, w.Blocks[i]);

        NormOutLinearW = UploadWeight(backend, w.NormOutLinear); NormOutLinearB = UploadBias(backend, w.NormOutLinear);
        ProjOutW = UploadWeight(backend, w.ProjOut); ProjOutB = UploadBias(backend, w.ProjOut);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var b in Blocks) b.Dispose();
        _backend.Free(NormOutLinearW);
        _backend.Free(NormOutLinearB);
        _backend.Free(ProjOutW);
        _backend.Free(ProjOutB);
    }
}
