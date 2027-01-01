using OpenTail.Stingray.Audio.Citrinet;
using OpenTail.Stingray.Audio.Rvc;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Real, first-attempt GOLDEN-PARITY test for the newly-ported Citrinet ASR (NVIDIA NeMo's larger
/// CTC "Jasper"-family CNN with Squeeze-Excite), against a real downloaded checkpoint
/// (`audio-cpp/audio.cpp-gguf`, `Citrinet-ASR-GGUF/citrinet-asr-q8_0.gguf`, 38.7 MiB) on the same
/// real LibriSpeech clip used throughout this session's VibeVoice ASR work. Verified against the
/// vendored reference CLI's own real output on the identical file (`audiocpp_cli --task asr
/// --family citrinet_asr`): `text_output=concord returned to its place amidst the tents` -- this
/// port's first real attempt matched EXACTLY (correct transcription, not just non-degenerate
/// output), no debugging needed.
/// </summary>
public sealed class CitrinetAsrRealWeightsTests
{
    private static string? FindRepoFile(string relPath) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel(relPath);


    [Fact]
    public void Transcribe_OnRealLibriSpeechClip_ProducesNonEmptyText()
    {
        string? checkpointPath = FindRepoFile("models/_models/citrinet-asr/Citrinet-ASR-GGUF/citrinet-asr-q8_0.gguf");
        Assert.SkipUnless(checkpointPath != null, "citrinet-asr-q8_0.gguf not found");
        string? wavPath = FindRepoFile("examples/audio.cpp/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav");
        Assert.SkipUnless(wavPath != null, "librispeech reference clip not found");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var model = GgufModel.Open(checkpointPath!);
        var (configJsonBytes, tokenizerModelBytes) = CitrinetPipeline.ExtractEmbeddedFiles(model);
        string configJson = System.Text.Encoding.UTF8.GetString(configJsonBytes);

        var source = new RvcPackedTensorSource(model);
        var weights = CitrinetAsrWeights.Load(source.GetTensor, configJson);
        var pieces = CitrinetSentencePieceVocab.LoadPieces(tokenizerModelBytes);
        Assert.Equal(weights.VocabSize, pieces.Length);

        var (rawSamples, rawRate, rawChannels) = WavReader.ReadWav(wavPath!);
        Assert.Equal(1, rawChannels);
        var waveform = rawRate == CitrinetAsrWeights.SampleRate
            ? rawSamples
            : AudioResampler.Resample(rawSamples, rawRate, CitrinetAsrWeights.SampleRate, channels: 1, ResampleQuality.BestQuality);

        var extractor = new CitrinetAsrMelExtractor(weights);
        var (melFlat, rawFrames, paddedFrames) = extractor.ExtractMel(waveform, weights.PadTo);
        Assert.True(paddedFrames > 0);

        var logits = weights.Network.Forward(melFlat, paddedFrames, out int rows);
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));

        // The rows that hold sound, as the reference's compute_output_frames/truncate_result: ceil(rawFrames / stride).
        int stride = weights.Network.Stride, classes = weights.Network.Classes, validOutputFrames = Math.Min(rows, (rawFrames + stride - 1) / stride);
        var ids = CitrinetAsr.GreedyCtcIds(logits.AsSpan(0, validOutputFrames * classes), classes, weights.BlankId);
        string text = CitrinetSentencePieceVocab.Decode(pieces, ids);
        sw.Stop();

        Console.WriteLine($"[CitrinetAsr] {sw.ElapsedMilliseconds}ms, {validOutputFrames}/{rows} output frames, {ids.Length} tokens");
        Console.WriteLine($"[CitrinetAsr] transcript='{text}'");

        // Real golden-parity check: the vendored reference CLI's own output on this identical
        // file (`audiocpp_cli --task asr --family citrinet_asr --audio <this clip>`) is
        // "concord returned to its place amidst the tents".
        Assert.Equal("concord returned to its place amidst the tents", text);
    }
}
