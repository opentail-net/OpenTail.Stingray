using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Chroma;

/// <summary>
/// The Chroma1 transformer: FLUX.1's blocks (<see cref="FluxDiT"/>) with their settings from one table (<see cref="ChromaModulationTable"/>), reading T5 alone. Radiance is the same transformer on
/// patches of pixels, with <see cref="RadiancePixelHead"/> at the end. References: stable-diffusion.cpp <c>src/model/diffusion/flux.hpp</c>, ComfyUI <c>comfy/ldm/chroma/</c>.
/// </summary>
public sealed class ChromaModel : IDisposable
{
    /// <summary>The names of empty tensors by which Radiance's files tell how they were trained.</summary>
    private const string PredictsPicture = "__x0__", NumbersWords = "__sequential__", LargePatches = "__32x32__";

    /// <summary>One prompt, ready for every step.</summary>
    private sealed record Prompt(int Rows, float[] States, (float[] Cos, float[] Sin) Rope)
    {
        public (CoreTensor States, CoreTensor Cos, CoreTensor Sin)? OnDevice { get; init; }
    }

    private readonly FluxParams _p;
    private readonly FluxDiT _blocks;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly ChromaModulationTable _table;
    private readonly RadiancePixelHead? _head;
    private readonly IVisionOpsBackend? _device;
    private readonly bool _predictsPicture, _numbersWords;
    private FluxGpuWorkspace? _workspace;
    private Prompt[] _prompts = [];
    private int _height, _width;

    /// <param name="weights">Closed with this object.</param>
    /// <param name="device">Runs the blocks of every step there when their weights fit.</param>
    public ChromaModel(IWeightLoader weights, IComputeBackend? device = null)
    {
        if (weights.Contains(LargePatches)) throw new NotSupportedException("This Chroma Radiance draws in patches of 32 pixels, which is not supported. Use one without \"x32\" in its name.");
        _p = ParamsOf(weights);
        _device = QuantizedGpuUpload.BlocksFitOn(device, weights, FluxGpuWeights.BlockMatrices(_p).Concat(_p.IsPixelSpace ? RadiancePixelHead.Matrices(_p) : [])) ? (IVisionOpsBackend)device! : null;
        _blocks = new FluxDiT(weights, _p, _device);
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        _table = new ChromaModulationTable(_reader, _linear, _p);
        _head = _p.IsPixelSpace ? new RadiancePixelHead(_reader, _linear, _p, weights, _device) : null;
        (_predictsPicture, _numbersWords) = (weights.Contains(PredictsPicture), weights.Contains(NumbersWords));
    }

    public FluxParams Params => _p;
    public bool RunsOnDevice => _device is not null;

    /// <summary>Whether a file holds a Chroma transformer, by its tensors.</summary>
    internal static bool IsChroma(IWeightLoader weights) => weights.Contains("distilled_guidance_layer.in_proj.weight");

    /// <summary>Whether it is Radiance, which draws pixels.</summary>
    internal static bool IsRadiance(IWeightLoader weights) => weights.Contains("img_in_patch.weight");

    private static FluxParams ParamsOf(IWeightLoader weights)
    {
        int d = weights.ReadF32("txt_in.bias").Length;
        int Blocks(string kind) => Enumerable.Range(0, int.MaxValue).First(i => !weights.Contains($"{kind}_blocks.{i}{(kind == "single" ? "" : ".img_attn")}.norm.query_norm.scale"));
        var p = new FluxParams { HiddenSize = d, NumHeads = d / 128, DoubleBlocks = Blocks("double"), SingleBlocks = Blocks("single"), HasModulationTable = true };
        return IsRadiance(weights) ? p with { IsPixelSpace = true, LatentChannels = 3, PatchSize = 16, VaeScaleFactor = 1, InChannels = 3 * 16 * 16, OutChannels = 3 * 16 * 16 } : p;
    }

    /// <summary>Takes over the prompts of a picture; every later <see cref="Forward"/> reads one of them.</summary>
    /// <param name="height">Of the latent (of the picture for Radiance), as is <paramref name="width"/>. A multiple of the patch.</param>
    /// <param name="texts">T5's states [words, 4096] of each prompt.</param>
    public void Prepare(int height, int width, params IReadOnlyList<float[]> texts)
    {
        if (height % _p.PatchSize != 0 || width % _p.PatchSize != 0) throw new ArgumentException($"The sides {height} x {width} are not multiples of {_p.PatchSize}.");
        FreePrompts();
        (_height, _width) = (height, width);
        int[] places = Flux2DRoPE.ImagePatchIds(height / _p.PatchSize, width / _p.PatchSize);
        _prompts = [.. texts.Select(states =>
        {
            int rows = states.Length / _p.ContextDim;
            int[] all = [.. new int[2 * rows], .. places];
            return new Prompt(rows, states, Flux2DRoPE.BuildFreqs(all, all.Length / 2, _p.HeadDim, first: _numbersWords ? [.. Enumerable.Range(0, rows)] : []));
        })];
        if (_device is null) return;

        var longest = _prompts.MaxBy(prompt => prompt.Rows)!;
        var weights = _blocks.GetOrCreateGpuWeights();
        _workspace = new FluxGpuWorkspace(_device, _p, places.Length / 2, longest.Rows, longest.Rope.Cos, longest.Rope.Sin);
        CoreTensor Turns(float[] values) => _device.Upload(values, TensorShape.D2(values.Length / 64, 64), exact: true);
        for (int i = 0; i < _prompts.Length; i++)
            _prompts[i] = _prompts[i] with { OnDevice = (_blocks.ProjectTxtGpu(_prompts[i].States, longest.Rows, weights, _device), Turns(_prompts[i].Rope.Cos), Turns(_prompts[i].Rope.Sin)) };
    }

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">The noisy latent [16, height, width], or for Radiance the noisy picture [3, height, width].</param>
    /// <param name="level">Its noise level, above 0 and at most 1.</param>
    /// <param name="prompt">Which of the prompts of <see cref="Prepare"/>.</param>
    public float[] Forward(float[] latent, float level, int prompt = 0)
    {
        float[] patches = EulerFlowScheduler.PackLatent(latent, _p.LatentChannels, _height, _width, _p.PatchSize), table = _table.At(level);
        var text = _prompts[prompt];
        float[] rows = text.OnDevice is var (states, cos, sin) ? OnDevice(patches, table, text.Rows, states, cos, sin) : _blocks.Forward(patches, text.States, text.Rope, table);
        if (_head is null) return EulerFlowScheduler.UnpackLatent(rows, _p.LatentChannels, _height, _width, _p.PatchSize);

        float[] drawn = _head.Draw(latent, rows, _height, _width);
        if (_predictsPicture)
            for (int i = 0; i < drawn.Length; i++) drawn[i] = (latent[i] - drawn[i]) / level;
        return drawn;
    }

    private float[] OnDevice(float[] patches, float[] table, int words, CoreTensor states, CoreTensor cos, CoreTensor sin)
    {
        _workspace!.Read(words, cos, sin);
        using var input = _device!.Upload(patches, TensorShape.D2(_workspace.NumImg, _p.InChannels), exact: true);
        var output = _blocks.ForwardGpu(input, states, table, _workspace, _blocks.GetOrCreateGpuWeights(), _device);
        var rows = new float[output.ElementCount];
        _device.Download(output, rows);
        return rows;
    }

    private void FreePrompts()
    {
        foreach (var prompt in _prompts)
            if (prompt.OnDevice is var (states, cos, sin))
                foreach (var tensor in new[] { states, cos, sin }) _device!.Free(tensor);
        _prompts = [];
        _workspace?.Dispose();
        _workspace = null;
    }

    public void Dispose()
    {
        FreePrompts();
        _head?.Dispose();
        _linear.Dispose();
        _blocks.Dispose();
    }
}
