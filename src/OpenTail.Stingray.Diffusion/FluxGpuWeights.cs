using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// GPU-resident VRAM representation of FLUX.1 MM-DiT weights.
/// Uploads all linear projections, modulations, and normalization vectors to device VRAM once,
/// enabling zero CPU-GPU round-trip execution during all denoising steps.
/// </summary>
public sealed class FluxGpuWeights : IDisposable
{
    private readonly IComputeBackend _backend;
    private bool _disposed;

    public CoreTensor ImgInWeight { get; }
    public CoreTensor ImgInBias { get; }
    public CoreTensor TxtInWeight { get; }
    public CoreTensor TxtInBias { get; }

    public DoubleBlockGpuWeights[] DoubleBlocks { get; }
    public SingleBlockGpuWeights[] SingleBlocks { get; }

    /// <summary>Null for a model whose blocks read a table (<see cref="FluxParams.HasModulationTable"/>), as in every block.</summary>
    public Modulation? FinalMod { get; }
    /// <summary>Null for a model that draws pixels, with the bias.</summary>
    public CoreTensor? FinalLinearWeight { get; }
    public CoreTensor? FinalLinearBias { get; }

    /// <summary>The layer that makes a block's shifts, scales and gates of the conditioning vector.</summary>
    public sealed record Modulation(CoreTensor Weight, CoreTensor Bias)
    {
        /// <param name="count">How many vectors it makes.</param>
        internal static Modulation? Upload(IComputeBackend backend, IWeightLoader weights, FluxParams p, string layer, int count) => p.HasModulationTable ? null
            : new(UploadWeight(backend, weights, $"{layer}.weight", TensorShape.D2(p.HiddenSize * count, p.HiddenSize)), UploadVector(backend, weights, $"{layer}.bias", p.HiddenSize * count));

        internal void Free(IComputeBackend backend)
        {
            backend.Free(Weight);
            backend.Free(Bias);
        }
    }

    public sealed class DoubleBlockGpuWeights : IDisposable
    {
        private readonly IComputeBackend _backend;

        public Modulation? ImgMod { get; }
        public Modulation? TxtMod { get; }

        public CoreTensor TxtAttnQkv { get; }
        public CoreTensor ImgAttnQkv { get; }
        public CoreTensor TxtAttnQkvBias { get; }
        public CoreTensor ImgAttnQkvBias { get; }

        public CoreTensor TxtQkNormQScale { get; }
        public CoreTensor TxtQkNormKScale { get; }
        public CoreTensor ImgQkNormQScale { get; }
        public CoreTensor ImgQkNormKScale { get; }

        public CoreTensor TxtAttnProjWeight { get; }
        public CoreTensor TxtAttnProjBias { get; }
        public CoreTensor ImgAttnProjWeight { get; }
        public CoreTensor ImgAttnProjBias { get; }

        public CoreTensor TxtMlp0Weight { get; }
        public CoreTensor TxtMlp0Bias { get; }
        public CoreTensor TxtMlp2Weight { get; }
        public CoreTensor TxtMlp2Bias { get; }

        public CoreTensor ImgMlp0Weight { get; }
        public CoreTensor ImgMlp0Bias { get; }
        public CoreTensor ImgMlp2Weight { get; }
        public CoreTensor ImgMlp2Bias { get; }

        public DoubleBlockGpuWeights(IComputeBackend backend, IWeightLoader weights, FluxParams fp, int idx)
        {
            _backend = backend;
            int d = fp.HiddenSize;
            string p = $"double_blocks.{idx}";

            ImgMod = Modulation.Upload(backend, weights, fp, $"{p}.img_mod.lin", 6);
            TxtMod = Modulation.Upload(backend, weights, fp, $"{p}.txt_mod.lin", 6);

            TxtAttnQkv = UploadWeight(backend, weights, $"{p}.txt_attn.qkv.weight", TensorShape.D2(d * 3, d));
            ImgAttnQkv = UploadWeight(backend, weights, $"{p}.img_attn.qkv.weight", TensorShape.D2(d * 3, d));
            TxtAttnQkvBias = UploadVector(backend, weights, $"{p}.txt_attn.qkv.bias", d * 3);
            ImgAttnQkvBias = UploadVector(backend, weights, $"{p}.img_attn.qkv.bias", d * 3);

            TxtQkNormQScale = UploadVector(backend, weights, $"{p}.txt_attn.norm.query_norm.scale", 128);
            TxtQkNormKScale = UploadVector(backend, weights, $"{p}.txt_attn.norm.key_norm.scale", 128);
            ImgQkNormQScale = UploadVector(backend, weights, $"{p}.img_attn.norm.query_norm.scale", 128);
            ImgQkNormKScale = UploadVector(backend, weights, $"{p}.img_attn.norm.key_norm.scale", 128);

            TxtAttnProjWeight = UploadWeight(backend, weights, $"{p}.txt_attn.proj.weight", TensorShape.D2(d, d));
            TxtAttnProjBias = UploadVector(backend, weights, $"{p}.txt_attn.proj.bias", d);

            ImgAttnProjWeight = UploadWeight(backend, weights, $"{p}.img_attn.proj.weight", TensorShape.D2(d, d));
            ImgAttnProjBias = UploadVector(backend, weights, $"{p}.img_attn.proj.bias", d);

            TxtMlp0Weight = UploadWeight(backend, weights, $"{p}.txt_mlp.0.weight", TensorShape.D2(d * 4, d));
            TxtMlp0Bias = UploadVector(backend, weights, $"{p}.txt_mlp.0.bias", d * 4);
            TxtMlp2Weight = UploadWeight(backend, weights, $"{p}.txt_mlp.2.weight", TensorShape.D2(d, d * 4));
            TxtMlp2Bias = UploadVector(backend, weights, $"{p}.txt_mlp.2.bias", d);

            ImgMlp0Weight = UploadWeight(backend, weights, $"{p}.img_mlp.0.weight", TensorShape.D2(d * 4, d));
            ImgMlp0Bias = UploadVector(backend, weights, $"{p}.img_mlp.0.bias", d * 4);
            ImgMlp2Weight = UploadWeight(backend, weights, $"{p}.img_mlp.2.weight", TensorShape.D2(d, d * 4));
            ImgMlp2Bias = UploadVector(backend, weights, $"{p}.img_mlp.2.bias", d);
        }

        public void Dispose()
        {
            ImgMod?.Free(_backend);
            TxtMod?.Free(_backend);
            _backend.Free(TxtAttnQkv);
            _backend.Free(ImgAttnQkv);
            _backend.Free(TxtAttnQkvBias);
            _backend.Free(ImgAttnQkvBias);
            _backend.Free(TxtQkNormQScale);
            _backend.Free(TxtQkNormKScale);
            _backend.Free(ImgQkNormQScale);
            _backend.Free(ImgQkNormKScale);
            _backend.Free(TxtAttnProjWeight);
            _backend.Free(TxtAttnProjBias);
            _backend.Free(ImgAttnProjWeight);
            _backend.Free(ImgAttnProjBias);
            _backend.Free(TxtMlp0Weight);
            _backend.Free(TxtMlp0Bias);
            _backend.Free(TxtMlp2Weight);
            _backend.Free(TxtMlp2Bias);
            _backend.Free(ImgMlp0Weight);
            _backend.Free(ImgMlp0Bias);
            _backend.Free(ImgMlp2Weight);
            _backend.Free(ImgMlp2Bias);
        }
    }

    public sealed class SingleBlockGpuWeights : IDisposable
    {
        private readonly IComputeBackend _backend;

        public Modulation? Mod { get; }
        public CoreTensor Linear1Weight { get; }
        public CoreTensor QkNormQScale { get; }
        public CoreTensor QkNormKScale { get; }
        public CoreTensor Linear2Weight { get; }
        public CoreTensor Linear1Bias { get; }
        public CoreTensor Linear2Bias { get; }

        public SingleBlockGpuWeights(IComputeBackend backend, IWeightLoader weights, FluxParams fp, int idx)
        {
            _backend = backend;
            int d = fp.HiddenSize;
            string p = $"single_blocks.{idx}";

            Mod = Modulation.Upload(backend, weights, fp, $"{p}.modulation.lin", 3);

            Linear1Weight = UploadWeight(backend, weights, $"{p}.linear1.weight", TensorShape.D2(d * 7, d));
            Linear1Bias = UploadVector(backend, weights, $"{p}.linear1.bias", d * 7);
            QkNormQScale = UploadVector(backend, weights, $"{p}.norm.query_norm.scale", 128);
            QkNormKScale = UploadVector(backend, weights, $"{p}.norm.key_norm.scale", 128);
            Linear2Weight = UploadWeight(backend, weights, $"{p}.linear2.weight", TensorShape.D2(d, d * 5));
            Linear2Bias = UploadVector(backend, weights, $"{p}.linear2.bias", d);
        }

        public void Dispose()
        {
            Mod?.Free(_backend);
            _backend.Free(Linear1Weight);
            _backend.Free(Linear1Bias);
            _backend.Free(QkNormQScale);
            _backend.Free(QkNormKScale);
            _backend.Free(Linear2Weight);
            _backend.Free(Linear2Bias);
        }
    }

    public FluxGpuWeights(IComputeBackend backend, IWeightLoader weights, FluxParams p)
    {
        _backend = backend;
        int d = p.HiddenSize;

        ImgInWeight = QuantizedGpuUpload.UploadFloats(backend, weights.ReadF32(p.PictureInput + ".weight"), TensorShape.D2(d, p.InChannels));
        ImgInBias = UploadVector(backend, weights, p.PictureInput + ".bias", d);

        TxtInWeight = QuantizedGpuUpload.UploadFloats(backend, weights.ReadF32("txt_in.weight"), TensorShape.D2(d, p.ContextDim));
        TxtInBias = UploadVector(backend, weights, "txt_in.bias", d);

        DoubleBlocks = new DoubleBlockGpuWeights[p.DoubleBlocks];
        for (int i = 0; i < p.DoubleBlocks; i++)
            DoubleBlocks[i] = new DoubleBlockGpuWeights(backend, weights, p, i);

        SingleBlocks = new SingleBlockGpuWeights[p.SingleBlocks];
        for (int i = 0; i < p.SingleBlocks; i++)
            SingleBlocks[i] = new SingleBlockGpuWeights(backend, weights, p, i);

        if (!p.IsPixelSpace)
        {
            FinalMod = Modulation.Upload(backend, weights, p, "final_layer.adaLN_modulation.1", 2);
            FinalLinearWeight = QuantizedGpuUpload.UploadFloats(backend, weights.ReadF32("final_layer.linear.weight"), TensorShape.D2(p.OutChannels, d));
            FinalLinearBias = UploadVector(backend, weights, "final_layer.linear.bias", p.OutChannels);
        }

        GC.Collect();
    }

    /// <summary>Every large matrix of the blocks, to see whether they fit on a device.</summary>
    internal static IEnumerable<(string Name, int Rows, int Columns)> BlockMatrices(FluxParams p)
    {
        int d = p.HiddenSize;
        for (int i = 0; i < p.DoubleBlocks; i++)
            foreach (string side in new[] { "img", "txt" })
            {
                string block = $"double_blocks.{i}.{side}_";
                yield return (block + "attn.qkv.weight", 3 * d, d);
                yield return (block + "attn.proj.weight", d, d);
                yield return (block + "mlp.0.weight", 4 * d, d);
                yield return (block + "mlp.2.weight", d, 4 * d);
                if (!p.HasModulationTable) yield return (block + "mod.lin.weight", 6 * d, d);
            }
        for (int i = 0; i < p.SingleBlocks; i++)
        {
            yield return ($"single_blocks.{i}.linear1.weight", 7 * d, d);
            yield return ($"single_blocks.{i}.linear2.weight", d, 5 * d);
            if (!p.HasModulationTable) yield return ($"single_blocks.{i}.modulation.lin.weight", 3 * d, d);
        }
    }

    /// <summary>Weights stay as the file stores them where the device's product reads that (see <see cref="QuantizedGpuUpload"/>): the Q4_K_S DiT is ~6.5 GB there
    /// instead of ~24 GB of FP16. STINGRAY_FLUX_GPU_FP16=1 forces the FP16 path.</summary>
    private static CoreTensor UploadWeight(IComputeBackend backend, IWeightLoader weights, string name, TensorShape shape) =>
        Environment.GetEnvironmentVariable("STINGRAY_FLUX_GPU_FP16") == "1" ? QuantizedGpuUpload.UploadFloats(backend, weights.ReadF32(name), shape)
        : QuantizedGpuUpload.UploadMatrix(backend, weights, name, shape);

    /// <summary>A bias or the scales of a normalisation; zeros for a bias that the file leaves out.</summary>
    private static CoreTensor UploadVector(IComputeBackend backend, IWeightLoader weights, string name, int length) =>
        backend.Upload(name.EndsWith(".bias", StringComparison.Ordinal) && !weights.Contains(name) ? new float[length] : weights.ReadF32(name), TensorShape.D1(length), exact: true);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _backend.Free(ImgInWeight);
        _backend.Free(ImgInBias);
        _backend.Free(TxtInWeight);
        _backend.Free(TxtInBias);

        for (int i = 0; i < DoubleBlocks.Length; i++)
            DoubleBlocks[i]?.Dispose();

        for (int i = 0; i < SingleBlocks.Length; i++)
            SingleBlocks[i]?.Dispose();

        FinalMod?.Free(_backend);
        if (FinalLinearWeight is not null) _backend.Free(FinalLinearWeight);
        if (FinalLinearBias is not null) _backend.Free(FinalLinearBias);
    }
}
