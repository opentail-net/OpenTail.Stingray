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

    /// <summary>A checkpoint of one tensor "w", (1, -2) unless told otherwise, which <paramref name="wrapper"/> wraps: {'w': wrapper(tensor, True, OrderedDict())}.</summary>
    private static string Checkpoint(string wrapper, string shape = "K\x02\x85", string stride = "K\x01\x85", params float[] values)
    {
        const string ordered = "ccollections\nOrderedDict\n)R";
        if (values.Length == 0) values = [1f, -2f];
        string tensor = "ctorch._utils\n_rebuild_tensor_v2\n((X\x07\0\0\0storagectorch\nFloatStorage\nX\x01\0\0\00X\x03\0\0\0cpuK" + (char)values.Length + "tQK\0" + shape + stride + "\x89" + ordered + "tR";
        string path = Path.Combine(Path.GetTempPath(), $"torch-{Guid.NewGuid():N}.pt");
        using var zip = System.IO.Compression.ZipFile.Open(path, System.IO.Compression.ZipArchiveMode.Create);
        using (var pickle = zip.CreateEntry("m/data.pkl").Open()) pickle.Write(System.Text.Encoding.Latin1.GetBytes($"\x80\x02}}X\x01\0\0\0w{wrapper}({tensor}\x88{ordered}tRs."));
        using (var data = zip.CreateEntry("m/data/0").Open()) data.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
        return path;
    }

    /// <summary>A transposed view keeps its storage as it was: shape (3, 2) with strides (1, 3) over 1 to 6 reads 1 4, 2 5, 3 6. Chatterbox's <c>conds.pt</c> has one.</summary>
    [Fact]
    public void ATransposedTensor_IsReadInTheOrderOfItsShape()
    {
        string path = Checkpoint("ctorch._utils\n_rebuild_parameter\n", "K\x03K\x02\x86", "K\x01K\x03\x86", 1, 2, 3, 4, 5, 6);
        try
        {
            TorchTensor w = Assert.Single(TorchCheckpointReader.Read(path)).Value;
            Assert.Equal([3, 2], w.Shape);
            Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], w.Data);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void ATensorReadByName_IsTheSameAsInAFullRead()
    {
        string path = Checkpoint("ctorch._utils\n_rebuild_parameter\n", "K\x03K\x02\x86", "K\x01K\x03\x86", 1, 2, 3, 4, 5, 6);
        try
        {
            using (var checkpoint = TorchCheckpointReader.Open(path))
            {
                Assert.Equal(["w"], checkpoint.Names);
                Assert.True(checkpoint.Contains("w"));
                Assert.False(checkpoint.Contains("v"));
                Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], checkpoint.Tensor("w").Data);
                Assert.Equal(checkpoint.Tensor("w").Data, checkpoint.Tensor("w").Data); // the file can be read again
                Assert.Throws<KeyNotFoundException>(() => checkpoint.Tensor("v"));
            }
        }
        finally { File.Delete(path); } // closed: the file can go
    }

    /// <summary>XTTS keeps its weights in a dict "model" beside its settings, which are an object of a class of its own: nothing of that class is made, and the names lose "model.".</summary>
    [Fact]
    public void WithAPrefix_OnlyItsNamesCount_AndAnObjectBesideThemIsPassedOver()
    {
        string path = Path.Combine(Path.GetTempPath(), $"torch-{Guid.NewGuid():N}.pt");
        const string tensor = "ctorch._utils\n_rebuild_tensor_v2\n((X\x07\0\0\0storagectorch\nFloatStorage\nX\x01\0\0\00X\x03\0\0\0cpuK\x02tQK\0K\x02\x85K\x01\x85\u0089ccollections\nOrderedDict\n)RtR";
        // {'config': SomeClass.__new__(SomeClass) with the state {}, 'v': tensor, 'model': {'w': tensor}}
        string pickle = $"\x80\x02}}(X\x06\0\0\0configcTTS.config\nXttsConfig\n)\x81}}bX\x01\0\0\0v{tensor}X\x05\0\0\0model}}X\x01\0\0\0w{tensor}su.";
        using (var zip = System.IO.Compression.ZipFile.Open(path, System.IO.Compression.ZipArchiveMode.Create))
        {
            using (var entry = zip.CreateEntry("m/data.pkl").Open()) entry.Write(System.Text.Encoding.Latin1.GetBytes(pickle));
            using (var data = zip.CreateEntry("m/data/0").Open()) data.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>([1f, -2f]));
        }
        try
        {
            using IWeightLoader weights = TorchCheckpointReader.Open(path, "model.");
            Assert.True(weights.Contains("w"));
            Assert.False(weights.Contains("v"));
            Assert.False(weights.Contains("model.w"));
            Assert.Equal([1f, -2f], weights.ReadF32("w"));
        }
        finally { File.Delete(path); }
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
