using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark stage B4 (docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md): the fine model on the real checkpoint. Shapes,
/// finiteness, determinism and the codebook-range checks. Skips visibly when the checkpoint is absent.
/// </summary>
public sealed class BarkFineTests
{
    private static BarkFineModel Load()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\tts\bark-small\pytorch_model.bin";
        Assert.SkipUnless(File.Exists(path), "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
        var tensors = TorchCheckpointReader.Read(path);
        return BarkFineModel.Load(name => tensors[name].Data, name => tensors.ContainsKey(name));
    }

    private static int[][] RandomCodes(int frames, int seed)
    {
        var rng = new Random(seed);
        var codes = new int[frames][];
        for (int f = 0; f < frames; f++)
        {
            codes[f] = new int[BarkFineModel.CodebooksTotal];
            for (int c = 0; c < codes[f].Length; c++) codes[f][c] = rng.Next(BarkFineModel.Vocab);
        }
        return codes;
    }

    [Fact]
    public void Logits_RealCheckpoint_HaveOneRowPerFrameAndTheFineVocabulary()
    {
        var fine = Load();
        int[][] codes = RandomCodes(12, seed: 4);
        float[][] logits = fine.Logits(codes, codebookIdx: 1);
        Assert.Equal(12, logits.Length);
        Assert.All(logits, row => Assert.Equal(BarkFineModel.Vocab, row.Length));
        Assert.All(logits, row => Assert.All(row, v => Assert.True(float.IsFinite(v))));
    }

    [Fact]
    public void Logits_AreDeterministicAndDependOnTheCodebookHead()
    {
        var fine = Load();
        int[][] codes = RandomCodes(6, seed: 8);
        float[][] a = fine.Logits(codes, codebookIdx: 2);
        float[][] b = fine.Logits(codes, codebookIdx: 2);
        Assert.Equal(a[3], b[3]);
        float[][] other = fine.Logits(codes, codebookIdx: 3);
        Assert.NotEqual(a[3], other[3]);
    }

    [Fact]
    public void Logits_RejectCodebookZeroAndOutOfRangeCodes()
    {
        var fine = Load();
        var codes = RandomCodes(2, seed: 1);
        Assert.Throws<ArgumentOutOfRangeException>(() => fine.Logits(codes, codebookIdx: 0));
        codes[0][0] = BarkFineModel.Vocab;
        Assert.Throws<ArgumentOutOfRangeException>(() => fine.Logits(codes, codebookIdx: 1));
    }
}
