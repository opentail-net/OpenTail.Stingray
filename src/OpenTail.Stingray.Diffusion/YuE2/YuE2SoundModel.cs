using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Diffusion.YuE2;

/// <summary>
/// Makes sound from the music's words: the language model's layers read the words, and a second set of the same 28 layers, with weights of its own,
/// takes noise away from the sound's frames. Its rows see all that the first set keeps in the same layer, and each other in both directions.
/// Reference: ComfyUI comfy/ldm/yue2/model.py (adapted from M-A-P's YuE2, Apache-2.0).
/// </summary>
internal sealed class YuE2SoundModel : IDisposable
{
    public const float RopeTheta = 1_000_000f;

    /// <summary>Numbers of one frame of sound, a 25th of a second.</summary>
    public const int Channels = 64;

    private const string Prefix = "model.diffusion_model.";
    private const int TimeWaves = 256;

    private readonly SafetensorsLoader _file;
    private readonly Qwen3HiddenStates _reader, _sound;
    private readonly GatedBlockShape _shape;
    private readonly GatedBlocksOnDevice? _blocks;
    private Qwen3HiddenStates.Memory? _onDevice;
    private readonly float[] _inWeight, _inBias, _outWeight, _outBias;

    public int Hidden => _sound.Hidden;

    public bool RunsOnDevice => _blocks is not null;

    /// <param name="file">Not owned: it stays open for as long as this does.</param>
    /// <param name="device">Takes the noise away there when the weights fit. The words are read on the processor, once for a song.</param>
    public YuE2SoundModel(SafetensorsLoader file, IComputeBackend? device = null)
    {
        _file = file;
        _reader = new Qwen3HiddenStates(file, RopeTheta, "text_encoders.");
        _sound = new Qwen3HiddenStates(file, RopeTheta, Prefix);
        _inWeight = file.ReadF32(Prefix + "vae2llm.weight");
        _inBias = file.ReadF32(Prefix + "vae2llm.bias");
        _outWeight = file.ReadF32(Prefix + "llm2vae.weight");
        _outBias = file.ReadF32(Prefix + "llm2vae.bias");
        _shape = new GatedBlockShape(Prefix + "model.layers", _sound.Layers, Hidden, _sound.QueryHeads, _sound.HeadDim, _sound.Intermediate, RotaryPairs: _sound.HeadDim / 2, Qwen3HiddenStates.Eps,
            ["self_attn.qkv_proj"], "self_attn.o_proj", ["mlp.gate_up_proj"], "mlp.down_proj", "self_attn.q_norm.weight", "self_attn.k_norm.weight", QkvByHead: false, Bias: false) { KeyHeads = _sound.KvHeads };
        if (GatedBlocksOnDevice.FitsOn(device, file, _shape)) _blocks = new GatedBlocksOnDevice(device!, file, _shape);
    }

    /// <summary>What the first set of layers keeps of some words, with room for the frames that are made from them.</summary>
    public Qwen3HiddenStates.Memory Remember(int[] words, int frames)
    {
        var x = new float[words.Length * Hidden];
        for (int t = 0; t < words.Length; t++) _reader.ReadRow("model.embed_tokens.weight", words[t], x.AsSpan(t * Hidden, Hidden));
        var memory = _reader.NewMemory(words.Length + frames + 2);
        _reader.RunRows(x, words.Length, memory, causal: true, keep: true);
        return memory;
    }

    /// <summary>The direction from the frames' sound to noise, for frames [Channels, frames] at a noise level from 1 to 0.</summary>
    public float[] Forward(float[] latent, int frames, float level, Qwen3HiddenStates.Memory words)
    {
        // An empty row stands before the frames and one after them.
        int rows = frames + 2;
        var given = new float[rows * Channels];
        for (int c = 0; c < Channels; c++)
            for (int f = 0; f < frames; f++) given[(f + 1) * Channels + c] = latent[c * frames + f];

        var x = new float[rows * Hidden];
        DiffusionOps.Linear(given, _inWeight, _inBias, x, rows, Channels, Hidden);
        var time = Time(level);
        var place = Places(rows);
        DiffusionParallel.For(0, rows, t =>
        {
            var row = x.AsSpan(t * Hidden, Hidden);
            System.Numerics.Tensors.TensorPrimitives.Add(row, time, row);
            System.Numerics.Tensors.TensorPrimitives.Add(row, place.AsSpan(t * Hidden, Hidden), row);
        });

        if (_blocks is null) _sound.RunRows(x, rows, words, causal: false, keep: false);
        else RunOnDevice(x, rows, words);
        _sound.ApplyFinalNorm(x);

        var made = new float[rows * Channels];
        DiffusionOps.Linear(x, _outWeight, _outBias, made, rows, Hidden, Channels);
        var velocity = new float[Channels * frames];
        for (int c = 0; c < Channels; c++)
            for (int f = 0; f < frames; f++) velocity[c * frames + f] = made[(f + 1) * Channels + c];
        return velocity;
    }

    private float[][][]? _scales;
    private (int Before, int Rows, (float[] Cos, float[] Sin) Turns) _rope;

    private void RunOnDevice(float[] x, int rows, Qwen3HiddenStates.Memory words)
    {
        if (_onDevice != words)
        {
            _blocks!.Remember(words.Length, words.Capacity - words.Length, block => (words.Keys[block], words.Values[block]));
            _onDevice = words;
        }
        _scales ??= [.. Enumerable.Range(0, _shape.Count).Select(block => new[]
        {
            _shape.Modulation([], _file.ReadF32(_shape.Name(block, "input_layernorm.weight")), _file.ReadF32(_shape.Name(block, "post_attention_layernorm.weight"))),
        })];
        if ((_rope.Before, _rope.Rows) != (words.Length, rows))
            _rope = (words.Length, rows, _shape.Rope(rows, (row, angles) =>
            {
                for (int i = 0; i < angles.Length; i++) angles[i] = (words.Length + row) * MathF.Pow(RopeTheta, -2f * i / _shape.HeadDim);
            }));
        _blocks!.Run(x, _rope.Turns, [new BlockRows(0, rows)], block => _scales[block]);
    }

    private float[] Time(float level)
    {
        var waves = DiffusionOps.SinusoidalTimestepEmbedding(level, TimeWaves, flipSinToCos: true);
        float[] hidden = new float[Hidden], time = new float[Hidden];
        DiffusionOps.Linear(waves, Read("time_embedder.mlp.0.weight"), Read("time_embedder.mlp.0.bias"), hidden, 1, TimeWaves, Hidden);
        DiffusionOps.SiluInPlace(hidden);
        DiffusionOps.Linear(hidden, Read("time_embedder.mlp.2.weight"), Read("time_embedder.mlp.2.bias"), time, 1, Hidden, Hidden);
        return time;
    }

    private float[] Read(string name) => _file.ReadF32(Prefix + name);

    private float[] _places = [];

    /// <summary>A row for each place in the sound, from a table in the file.</summary>
    private unsafe float[] Places(int rows)
    {
        if (_places.Length == rows * Hidden) return _places;
        const string table = Prefix + "latent_pos_embed.pe";
        int[] shape = _file.GetShape(table);
        if (rows > shape[0]) throw new ArgumentException($"YuE2: {rows} frames at once; the model knows {shape[0]} places.");
        if (!_file.TryGetMappedPointer(table, out byte* data, out _, out string type) || type != "BF16") throw new NotSupportedException($"{table} is {type}");
        _places = new float[rows * Hidden];
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(data, rows * Hidden * 2), _places, DType.BFloat16, rows * Hidden);
        return _places;
    }

    public void Dispose()
    {
        _blocks?.Dispose();
        _reader.Dispose();
        _sound.Dispose();
    }
}
