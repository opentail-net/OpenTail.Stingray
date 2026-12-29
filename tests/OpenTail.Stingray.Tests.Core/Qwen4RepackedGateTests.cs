using System.Diagnostics;
using System.Security.Cryptography;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

[CollectionDefinition("Qwen4 repack environment", DisableParallelization = true)]
public sealed class Qwen4RepackEnvironmentCollection;

[Collection("Qwen4 repack environment")]
public sealed unsafe class Qwen4RepackedGateTests
{
    private static string ReadCorpus()
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "docs", "models", "qwen4.md"))) root = root.Parent;
        if (root is null) throw new DirectoryNotFoundException("Cannot locate the Qwen4 test corpus.");
        return File.ReadAllText(Path.Combine(root.FullName, "docs", "models", "qwen4.md"));
    }

    [Fact]
    public void CopyAndCowProduceSameResultsWithoutChangingGguf()
    {
        if (!SimdKernels.CanRepackQ4Kx8(256, 512)) return;
        const int rows = 256, cols = 512, experts = 2, tokens = 7;
        byte[] weights = new byte[rows * cols / 256 * 144 * experts];
        new Random(73).NextBytes(weights);
        for (int i = 0; i < weights.Length; i += 144)
        {
            weights[i] = 0; weights[i + 1] = 0x1c;
            weights[i + 2] = 0; weights[i + 3] = 0x18;
        }
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".gguf");
        try
        {
            using (var f = File.Create(path))
            using (var w = new BinaryWriter(f))
            {
                w.Write(0x46554747u); w.Write(3u); w.Write(1UL); w.Write(0UL);
                byte[] name = "gate"u8.ToArray(); w.Write((ulong)name.Length); w.Write(name);
                w.Write(3u); w.Write((ulong)cols); w.Write((ulong)rows); w.Write((ulong)experts);
                w.Write((uint)DType.Q4_K); w.Write(0UL);
                while (f.Position % 32 != 0) w.Write((byte)0);
                w.Write(weights);
            }
            byte[] hash = SHA256.HashData(File.ReadAllBytes(path));
            using (var model = GgufModel.Open(path))
            using (var copy = new Qwen4RepackedGateCache(model, false, 1024 * 1024))
            using (var cow = new Qwen4RepackedGateCache(model, true, 1024 * 1024))
            using (var bounded = new Qwen4RepackedGateCache(model, false, 160 * 1024))
            {
                var info = model.Tensors.Single();
                var tensor = new Qwen4ExpTensorRef(info.Name, info, model.GetTensorDataPtr(info));
                using (var view = model.MapTensorCopyOnWrite(info, 0, weights.Length / experts))
                {
                    Assert.True(new ReadOnlySpan<byte>(view.Pointer, 32).SequenceEqual(weights.AsSpan(0, 32)));
                    view.Pointer[0] ^= 0xff;
                    Assert.Equal(weights[0], tensor.DataPtr[0]);
                }
                var rng = new Random(17);
                float[] input = Enumerable.Range(0, tokens * cols).Select(_ => (float)rng.NextDouble() - 0.5f).ToArray();
                float[] a = new float[tokens * rows], b = new float[tokens * rows], baseline = new float[tokens * rows];
                for (int expert = 0; expert < experts; expert++)
                {
                    Assert.True(copy.TryMultiply(tensor, expert, 0, rows, cols, input, a, tokens));
                    Assert.True(cow.TryMultiply(tensor, expert, 0, rows, cols, input, b, tokens));
                    Assert.Equal(a, b);
                    fixed (float* x = input, y = baseline)
                        MultiTokenMatVec.MatVec(y, tensor.DataPtr + expert * (weights.Length / experts), x, tokens, rows, cols, DType.Q4_K);
                    double error = 0, norm = 0;
                    for (int i = 0; i < a.Length; i++) { error += Math.Pow(a[i] - baseline[i], 2); norm += (double)baseline[i] * baseline[i]; }
                    Console.WriteLine($"gate relative error {Math.Sqrt(error / norm):G6}");
                    Assert.True(Math.Sqrt(error / norm) < 0.0001);
                    Assert.True(bounded.TryMultiply(tensor, expert, 0, rows, cols, input, b, tokens));
                    Assert.Equal(a, b);
                    Assert.True(copy.TryMultiply(tensor, expert, 0, rows, cols, input, a, tokens, q8k: true));
                    Assert.True(cow.TryMultiply(tensor, expert, 0, rows, cols, input, b, tokens, q8k: true));
                    Assert.Equal(a, b);
                    Assert.All(a, value => Assert.True(float.IsFinite(value)));
                }
            }
            Assert.Equal(hash, SHA256.HashData(File.ReadAllBytes(path)));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void CheckpointPrefillInterleaved()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_REPACK_BENCH") == "1", "Opt in to the checkpoint prefill comparison.");
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var gate = tensors.Layers[0].FfnGateExps ?? tensors.Layers[0].FfnGateUpExps!.Value;
        int cols = (int)gate.Info.Dimensions[0];
        int rows = (int)(tensors.Layers[0].FfnGateExps?.Info.Dimensions[1] ?? gate.Info.Dimensions[1] / 2);
        float[] probe = Enumerable.Range(0, 7 * cols).Select(i => MathF.Sin(i * 0.17f)).ToArray();
        float[] packedProbe = new float[7 * rows], plainProbe = new float[7 * rows];
        using (var cache = new Qwen4RepackedGateCache(model, false, 64L * 1024 * 1024))
        {
            Assert.True(cache.TryMultiply(gate, 11, 0, rows, cols, probe, packedProbe, 7));
            fixed (float* x = probe, y = plainProbe)
                MultiTokenMatVec.MatVec(y, gate.DataPtr + (long)11 * gate.Info.Dimensions[1] * (cols / 256) * 144, x, 7, rows, cols, DType.Q4_K);
            double err = 0, norm = 0;
            for (int i = 0; i < packedProbe.Length; i++) { err += Math.Pow(packedProbe[i] - plainProbe[i], 2); norm += (double)plainProbe[i] * plainProbe[i]; }
            Console.WriteLine($"real gate relative error {Math.Sqrt(err / norm):G6} rows={rows} cols={cols}");
            Assert.True(Math.Sqrt(err / norm) < 0.0001);
        }
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        int[] seed = tokenizer.Encode(ReadCorpus()).ToArray();
        int n = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_Q4E_REPACK_TOKENS"), out int requested) ? requested : 64;
        int[] tokens = Enumerable.Range(0, n).Select(i => seed[i % seed.Length]).ToArray();
        string? saved = Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK");
        float[]? reference = null;
        try
        {
            foreach (string mode in new[] { "0", "copy", "cow", "cow", "copy", "0" })
            {
                Environment.SetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK", mode);
                using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: n + 16);
                using var process = Process.GetCurrentProcess();
                process.Refresh(); long before = process.PrivateMemorySize64;
                var sw = Stopwatch.StartNew();
                float[] logits = pass.Prefill(tokens).ToArray();
                sw.Stop(); process.Refresh();
                reference ??= logits;
                double dot = 0, aa = 0, bb = 0;
                for (int i = 0; i < logits.Length; i++) { dot += (double)reference[i] * logits[i]; aa += (double)reference[i] * reference[i]; bb += (double)logits[i] * logits[i]; }
                Console.WriteLine($"repack={mode} tokens={n} ms={sw.ElapsedMilliseconds} privateDeltaMiB={(process.PrivateMemorySize64 - before) / 1048576.0:F1} cosine={dot / Math.Sqrt(aa * bb):F6} top={Qwen4ExpTestSupport.Argmax(reference)}/{Qwen4ExpTestSupport.Argmax(logits)}");
                Assert.True(double.IsFinite(dot / Math.Sqrt(aa * bb)));
            }
        }
        finally { Environment.SetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK", saved); }
    }

    [Fact]
    public void CheckpointPerplexity()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_REPACK_PPL") == "1", "Opt in to the checkpoint perplexity comparison.");
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        string corpus = ReadCorpus();
        const int targets = 512, batch = 16;
        int[] tokens = tokenizer.Encode(corpus).Take(targets + 1).ToArray();
        Assert.Equal(targets + 1, tokens.Length);
        string? saved = Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK");
        try
        {
            foreach (string mode in new[] { "0", "copy", "cow" })
            {
                Environment.SetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK", mode);
                using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: targets + 16);
                double loss = 0;
                for (int p = 0; p < targets; p += batch)
                {
                    float[][] logits = pass.BatchVerify(tokens.AsSpan(p, batch).ToArray(), p);
                    for (int j = 0; j < batch; j++)
                    {
                        float[] row = logits[j];
                        float max = row.Max();
                        double sum = 0;
                        for (int v = 0; v < row.Length; v++) sum += Math.Exp(row[v] - max);
                        loss += Math.Log(sum) + max - row[tokens[p + j + 1]];
                    }
                }
                double ppl = Math.Exp(loss / targets);
                Console.WriteLine($"repack={mode} targets={targets} perplexity={ppl:F6}");
                Assert.True(double.IsFinite(ppl));
            }
        }
        finally { Environment.SetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK", saved); }
    }
}
