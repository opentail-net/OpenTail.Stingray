namespace OpenTail.Stingray.Tests.Embeddings;

/// <summary>
/// <see cref="TorchCheckpointReader"/> against the same checkpoint's own safetensors: timm's
/// mobilenetv3_small_100.lamb_in1k ships both <c>pytorch_model.bin</c> (zip pickle) and <c>model.safetensors</c>, so
/// every tensor must match exactly (same F32 values, same shape, same names).
/// </summary>
public sealed class TorchCheckpointReaderTests
{
    [Fact]
    public void PytorchBin_MatchesSafetensors_BitForBit()
    {
        string? dir = BertEncoderOnnxParityTests.FindRepoDir("models/_models/hf/timm__mobilenetv3_small_100.lamb_in1k");
        Assert.SkipUnless(dir != null && File.Exists(Path.Combine(dir, "pytorch_model.bin")), "timm mobilenetv3_small_100 pytorch_model.bin not found");

        var torch = TorchCheckpointReader.Read(Path.Combine(dir!, "pytorch_model.bin"));
        using var st = SafetensorsLoader.Open(Path.Combine(dir!, "model.safetensors"));
        var stNames = st.TensorNames.ToHashSet();
        int compared = 0;
        foreach (var (name, t) in torch)
        {
            if (name.EndsWith("num_batches_tracked", StringComparison.Ordinal)) continue; // int64 BN counters: not weights
            Assert.Contains(name, stNames);
            Assert.Equal(st.GetShape(name), t.Shape);
            Assert.Equal(st.ReadF32(name), t.Data);
            compared++;
        }
        Console.WriteLine($"[TorchReader] {compared} tensors identical to model.safetensors ({torch.Count} read)");
        Assert.True(compared > 100);
    }

    /// <summary>A checkpoint of one tensor "w" = (1, -2), which <paramref name="wrapper"/> wraps: {'w': wrapper(tensor, True, OrderedDict())}.</summary>
    private static string Checkpoint(string wrapper)
    {
        const string ordered = "ccollections\nOrderedDict\n)R";
        const string tensor = "ctorch._utils\n_rebuild_tensor_v2\n((X\x07\0\0\0storagectorch\nFloatStorage\nX\x01\0\0\00X\x03\0\0\0cpuK\x02tQK\0K\x02\x85K\x01\x85\x89" + ordered + "tR";
        string path = Path.Combine(Path.GetTempPath(), $"torch-{Guid.NewGuid():N}.pt");
        using var zip = System.IO.Compression.ZipFile.Open(path, System.IO.Compression.ZipArchiveMode.Create);
        using (var pickle = zip.CreateEntry("m/data.pkl").Open()) pickle.Write(System.Text.Encoding.Latin1.GetBytes($"\x80\x02}}X\x01\0\0\0w{wrapper}({tensor}\x88{ordered}tRs."));
        using (var data = zip.CreateEntry("m/data/0").Open()) data.Write([0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0]);
        return path;
    }

    [Fact]
    public void AParameter_IsTheTensorInIt_AndNothingElseIsCalled()
    {
        string good = Checkpoint("ctorch._utils\n_rebuild_parameter\n"), bad = Checkpoint("cos\nsystem\n");
        try
        {
            TorchTensor w = Assert.Single(TorchCheckpointReader.Read(good)).Value;
            Assert.Equal([2], w.Shape);
            Assert.Equal([1f, -2f], w.Data);
            Assert.Contains("os.system", Assert.Throws<NotSupportedException>(() => TorchCheckpointReader.Read(bad)).Message);
        }
        finally
        {
            File.Delete(good);
            File.Delete(bad);
        }
    }
}
