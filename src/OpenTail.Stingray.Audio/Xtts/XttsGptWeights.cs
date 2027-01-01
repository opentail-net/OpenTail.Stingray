using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Xtts;

/// <summary>
/// Real XTTS-v2 GPT2 trunk weights (`gpt.gpt.*`), from the real `coqui/XTTS-v2` `model.pth`, or that file converted to
/// safetensors.
///
/// <para>Confirmed against the real `coqui-ai-TTS` source
/// (`TTS/tts/layers/tortoise/autoregressive.py`'s `build_hf_gpt_transformer`): `gpt.gpt` is a
/// PLAIN, STANDARD HuggingFace `GPT2Model` (`transformers.GPT2Model`) -- its own token/positional
/// embeddings (`wte`/`wpe`) are deleted and handled externally by XTTS's own
/// `gpt.text_embedding`/`gpt.mel_embedding`/`gpt.*_pos_embedding`, but the `h.N.*` transformer
/// blocks themselves are 100% vanilla GPT2 decoder math -- no custom modification.</para>
///
/// <para><b>Critical, easy-to-get-backwards detail</b>: HF GPT2 uses `Conv1D`
/// (`transformers.pytorch_utils.Conv1D`), NOT `nn.Linear`, for `c_attn`/`c_proj`/`mlp.c_fc`/
/// `mlp.c_proj`. `Conv1D`'s real weight is stored `[in_features, out_features]` (the OPPOSITE of
/// `nn.Linear`'s `[out,in]`, and the opposite of every other pipeline's convention in this
/// codebase) -- confirmed directly from the real safetensors header (`c_attn.weight` shape
/// `(1024, 3072)` for a 1024-in/3072-out projection). <b>Transposed to this codebase's usual
/// `[out,in]` row-major layout HERE, at load time</b>, which <see cref="DenseMatrix"/> takes.</para>
///
/// <para>A step reads every matrix of the layers, so its time goes with their size: see <see cref="PrecisionEnvironmentVariable"/>.</para>
/// </summary>
public sealed class XttsGptWeights
{
    /// <summary>Environment switch for the precision of the layers' matrices: <c>16</c> means 16-bit floats, <c>0</c> float32, as the checkpoint has them; unset or any other value means Q8_0.</summary>
    public const string PrecisionEnvironmentVariable = "STINGRAY_TTS_XTTS_Q8";

    public const int ModelDim = 1024;
    public const int NumHeads = 16;
    public const int HeadDim = ModelDim / NumHeads;
    public const int NumLayers = 30;
    public const int FfnDim = ModelDim * 4;

    public Gpt2Network Network { get; }
    public DensePrecision Precision { get; }
    public float[] FinalNormWeight { get; }
    public float[] FinalNormBias { get; }

    /// <remarks>
    /// Q8_0 was held against float32 on 2027-01-01 before it became the default. Over 301 steps of real speech one first choice differed, by 0.009 logits, and the same codes sound the same to 0.16 dB
    /// (<c>XttsPrecisionTests</c>). Of 32 clips each, Whisper base read 31 back word for word in both, and UTMOS gave 4.04 and 4.05 of 5.
    /// </remarks>
    /// <param name="precision">Of the layers' matrices; null reads <see cref="PrecisionEnvironmentVariable"/>.</param>
    public XttsGptWeights(IWeightLoader loader, DensePrecision? precision = null)
    {
        Precision = precision ?? DenseMatrix.PrecisionFrom(PrecisionEnvironmentVariable, DensePrecision.Q8);
        var layers = new Gpt2Layer[NumLayers];
        for (int i = 0; i < NumLayers; i++) layers[i] = ReadLayer(loader, $"gpt.gpt.h.{i}.");
        Network = new Gpt2Network(layers, NumHeads, exactGelu: false);

        FinalNormWeight = loader.ReadF32("gpt.gpt.ln_f.weight");
        FinalNormBias = loader.ReadF32("gpt.gpt.ln_f.bias");
    }

    private Gpt2Layer ReadLayer(IWeightLoader loader, string prefix)
    {
        float[] Read(string name) => loader.ReadF32(prefix + name);
        DenseMatrix Matrix(string name, int outDim, int inDim) => DenseMatrix.Create(Transpose(Read(name), inDim, outDim), outDim, inDim, Precision);
        return new Gpt2Layer
        {
            Norm1 = Read("ln_1.weight"), Norm1Bias = Read("ln_1.bias"),
            Qkv = Matrix("attn.c_attn.weight", 3 * ModelDim, ModelDim), QkvBias = Read("attn.c_attn.bias"),
            Mix = Matrix("attn.c_proj.weight", ModelDim, ModelDim), MixBias = Read("attn.c_proj.bias"),
            Norm2 = Read("ln_2.weight"), Norm2Bias = Read("ln_2.bias"),
            Up = Matrix("mlp.c_fc.weight", FfnDim, ModelDim), UpBias = Read("mlp.c_fc.bias"),
            Down = Matrix("mlp.c_proj.weight", ModelDim, FfnDim), DownBias = Read("mlp.c_proj.bias"),
        };
    }

    /// <summary>[rows, columns] to [columns, rows].</summary>
    private static float[] Transpose(float[] x, int rows, int columns)
    {
        if (x.Length != rows * columns) throw new InvalidDataException($"An XTTS matrix has {x.Length} values instead of {rows} x {columns}.");
        var y = new float[x.Length];
        Parallel.For(0, columns, c => { for (int r = 0; r < rows; r++) y[c * rows + r] = x[r * columns + c]; });
        return y;
    }
}
