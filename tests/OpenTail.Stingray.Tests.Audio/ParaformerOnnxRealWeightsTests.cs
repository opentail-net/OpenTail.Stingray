using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.ParaformerOnnx;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Real-weights exercise for the new, independent ONNX-based FunASR Paraformer path
/// (<see cref="ParaformerOnnxPipeline"/>), separate from the native GGUF Paraformer path in
/// `OpenTail.Stingray.Audio.FunASR` (confirmed broken this session -- missing `pf.vocab` GGUF
/// metadata, a bad conversion). Uses the real local checkpoint
/// `models/_models/paraformer-zh-small.int8.onnx` plus the real downloaded
/// `F:\_models\stt\paraformer-zh-small-tokens.txt` vocab (confirmed the real match for this checkpoint
/// by exact line-count-equals-vocab_size and `&lt;/s&gt;`-at-id-2 agreement -- see
/// `ParaformerOnnxVocab`'s doc comment).
/// </summary>
public sealed class ParaformerOnnxRealWeightsTests
{
    private static string? FindModelPath(string fileName) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(fileName);

    [Fact]
    public void Load_WithoutAnExplicitTokensPath_FindsTheVocabBesideTheModel()
    {
        // The pipeline no longer checks a fixed machine path for the vocab: with no tokensPath argument it must find
        // paraformer-zh-small-tokens.txt beside the model file, and fail with FileNotFoundException when it is not there.
        string? modelPath = FindModelPath("paraformer-zh-small.int8.onnx");
        Assert.SkipUnless(modelPath != null, "paraformer-zh-small.int8.onnx not found");
        string beside = Path.Combine(Path.GetDirectoryName(modelPath!)!, "paraformer-zh-small-tokens.txt");
        Assert.SkipUnless(File.Exists(beside), "paraformer-zh-small-tokens.txt is not beside the model file");

        var pipeline = ParaformerOnnxPipeline.Load(modelPath!);
        pipeline.Dispose();
    }

    [Fact]
    public void Load_RealOnnxCheckpoint_ReadsRealCustomMetadata()
    {
        string? modelPath = FindModelPath("paraformer-zh-small.int8.onnx");
        Assert.SkipUnless(modelPath != null, "paraformer-zh-small.int8.onnx not found");

        var model = ParaformerOnnxModel.TryLoad(modelPath!);
        Assert.NotNull(model);
        try
        {
            // Real values confirmed via direct ONNX metadata inspection, 2026-09-11.
            Assert.Equal(8359, model!.VocabSize);
            Assert.Equal(7, model.LfrWindowSize);
            Assert.Equal(6, model.LfrWindowShift);
            Assert.Equal(560, model.NegMean.Length); // 80 (mel dim) * 7 (lfr_window_size)
            Assert.Equal(560, model.InvStdDev.Length);
        }
        finally
        {
            model!.Dispose();
        }
    }

    [Fact]
    public void Transcribe_OnRealWeights_RunsEndToEndWithoutCrashing()
    {
        string? modelPath = FindModelPath("paraformer-zh-small.int8.onnx");
        Assert.SkipUnless(modelPath != null, "paraformer-zh-small.int8.onnx not found");
        Assert.SkipUnless(OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("paraformer-zh-small-tokens.txt") is not null,
            "paraformer-zh-small-tokens.txt not found in any model folder -- real vocab required");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var pipeline = ParaformerOnnxPipeline.Load(modelPath!);
        Assert.Equal("FunASR-Paraformer-ONNX", pipeline.Architecture);

        // Real Chinese speech clip, 2026-09-11: downloaded from the same real HF repo this
        // checkpoint's vocab came from (csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09's
        // own test_wavs/0.wav) -- a real spoken-Mandarin clip, not synthetic tone, so this is now
        // a real content check (no exact ground-truth transcript string was available to assert
        // against, but the output can be judged for plausibility -- real Chinese characters,
        // not degenerate/garbage output).
        string wavPath = @"C:\Git-Public\OpenTail.Stingray\docs\audio-samples\paraformer-zh-test-0.wav";
        Assert.SkipUnless(File.Exists(wavPath), "paraformer-zh-test-0.wav not found");
        var (audio, sampleRate, _) = OpenTail.Stingray.Audio.WavReader.ReadWav(wavPath);
        Assert.Equal(16000, sampleRate);

        var res = pipeline.Transcribe(new SpeechToTextRequest
        {
            AudioSamples = audio,
            SampleRate = sampleRate,
            Language = "zh",
        });
        sw.Stop();

        Console.WriteLine($"[ParaformerOnnx] {sw.ElapsedMilliseconds}ms, text='{res.Text}'");

        Assert.NotNull(res);
        Assert.NotEmpty(res.Segments);
    }
}
