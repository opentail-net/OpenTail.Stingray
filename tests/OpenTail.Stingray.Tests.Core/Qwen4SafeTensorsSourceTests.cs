using System.Runtime.InteropServices;
using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4SafeTensorsSourceTests
{
    [Fact]
    public void OfficialDeferredAndEagerWeightsProduceIdenticalShortDecode()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_LAZY_PARITY") == "1",
            "Native lazy/eager inference comparison requires explicit opt-in.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_SAFETENSORS_LAZY_WEIGHTS"));
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var process = System.Diagnostics.Process.GetCurrentProcess();
        var timer = System.Diagnostics.Stopwatch.StartNew();
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var lazy = Qwen4ExpTensorSet.Load(native, hp, layers);
        Assert.Equal((0, 0L), native.TransformedWeightStats);
        Report("lazy setup");
        float[][] expected;
        using (var pass = new Qwen4ExpForwardPass(native, hp, lazy, maxContextLength: 32))
            expected = [pass.Forward(5, 0).ToArray(), pass.Forward(12, 1).ToArray()];
        Report("two-token lazy decode");

        // A forwarding source selects the eager resolution path while sharing the native
        // transform cache, avoiding a second copy of the checkpoint's transformed weights.
        var eager = Qwen4ExpTensorSet.Load(new EagerSource(native), hp, layers);
        using var eagerPass = new Qwen4ExpForwardPass(native, hp, eager, maxContextLength: 32);
        Assert.Equal(expected[0], eagerPass.Forward(5, 0).ToArray());
        Assert.Equal(expected[1], eagerPass.Forward(12, 1).ToArray());
        Report("eager comparison complete");

        void Report(string stage)
        {
            process.Refresh();
            var copies = native.TransformedWeightStats;
            Console.WriteLine($"{stage}: elapsed {timer.Elapsed.TotalSeconds:F2}s, working set {process.WorkingSet64 / 1048576} MiB, " +
                $"process peak {process.PeakWorkingSet64 / 1048576} MiB, transformed {copies.Tensors} tensors / {copies.Bytes / 1048576.0:F2} MiB.");
        }
    }

    private sealed unsafe class EagerSource(Qwen4SafeTensorsSource native) : IModelTensorSource, IQwen4PleTable
    {
        public IReadOnlyList<GgufTensorInfo> Tensors => native.Tensors;
        public IReadOnlyDictionary<string, object> Metadata => native.Metadata;
        public GgufTensorInfo PleInfo => native.PleInfo;
        public byte* GetPleRow(long row) => native.GetPleRow(row);
        public GgufTensorInfo? FindTensor(string name) => native.FindTensor(name);
        public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) => native.GetTensorData(tensor);
        public byte* GetTensorDataPtr(GgufTensorInfo tensor) => native.GetTensorDataPtr(tensor);
    }

    [Fact]
    public unsafe void OfficialDeferredWeightsResolveToCachedTransforms()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_LAZY") == "1",
            "Native deferred-weight verification requires explicit opt-in.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_SAFETENSORS_LAZY_WEIGHTS"));
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var source = Qwen4SafeTensorsSource.Open(directory!);
        string[] names = ["blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.0.ssm_a", "blk.0.ssm_dt.bias"];
        var tensors = names.Select(name => Qwen4ExpTensorSet.Find(source, name)!.Value).ToArray();
        Assert.Equal((0, 0L), source.TransformedWeightStats);
        var pointers = new nint[tensors.Length * 2];
        Parallel.For(0, pointers.Length, i => pointers[i] = (nint)tensors[i % tensors.Length].DataPtr);
        var copies = source.TransformedWeightStats;
        Assert.True(copies.Tensors > 0 && copies.Bytes > 0);
        for (int i = 0; i < tensors.Length; i++)
        {
            Assert.NotEqual((nint)0, pointers[i]);
            Assert.Equal(pointers[i], pointers[i + tensors.Length]);
            Assert.Equal((nint)source.GetTensorDataPtr(tensors[i].Info), pointers[i]);
        }
        Assert.Equal(copies, source.TransformedWeightStats);
        Console.WriteLine($"Deferred native tensors: {tensors.Length} resolved, {copies.Tensors} transformed copies, {copies.Bytes} bytes.");
    }

    [Fact]
    public unsafe void OfficialPleRowsMatchAtEveryShardBoundary()
    {
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var loader = SafetensorsLoader.OpenDirectory(directory!);
        using var source = Qwen4SafeTensorsSource.Open(directory!);
        const string marker = ".ngram_embedding.shard_";
        var shards = loader.TensorNames.Where(n => n.Contains(marker, StringComparison.Ordinal))
            .Select(n => (Name: n, Index: int.Parse(n[(n.IndexOf(marker, StringComparison.Ordinal) + marker.Length)..^7])))
            .OrderBy(s => s.Index).ToArray();
        Assert.NotEmpty(shards);
        long start = 0;
        for (int i = 0; i < shards.Length; i++)
        {
            Assert.Equal(i, shards[i].Index);
            string name = shards[i].Name;
            int[] shape = loader.GetShape(name);
            Assert.Equal(2, shape.Length);
            Assert.True(loader.TryGetMappedPointer(name, out byte* pointer, out long bytes, out _));
            Assert.True(shape[0] > 0 && bytes % shape[0] == 0);
            int rowBytes = checked((int)(bytes / shape[0]));
            Assert.Equal(source.PleInfo.Dimensions[0], (long)shape[1]);
            foreach (int row in new[] { 0, shape[0] - 1 })
            {
                var expected = new ReadOnlySpan<byte>(pointer + (long)row * rowBytes, rowBytes);
                var actual = new ReadOnlySpan<byte>(source.GetPleRow(start + row), rowBytes);
                Assert.True(expected.SequenceEqual(actual), $"{name}: row {row}, global {start + row}");
            }
            start += shape[0];
        }
        Assert.Equal(source.PleInfo.Dimensions[1], start);
        Assert.Throws<ArgumentOutOfRangeException>(() => { source.GetPleRow(-1); });
        Assert.Throws<ArgumentOutOfRangeException>(() => { source.GetPleRow(start); });
        Console.WriteLine($"Qwen4 PLE boundaries: {shards.Length} shards, {2 * shards.Length} endpoint rows checked, {start} total rows indexed.");
    }

    [Fact]
    public unsafe void OfficialGdnQkvBlockCopyProfile()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_GDN_COPY_PROFILE") == "1",
            "Single-tensor reorder profiling requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var loader = SafetensorsLoader.OpenDirectory(directory!);
        using var source = Qwen4SafeTensorsSource.Open(directory!);
        int keys = Convert.ToInt32(source.Metadata["qwen4exp.ssm.group_count"]);
        int values = Convert.ToInt32(source.Metadata["qwen4exp.ssm.time_step_rank"]);
        int dim = Convert.ToInt32(source.Metadata["qwen4exp.ssm.state_size"]);
        Assert.True(keys > 0 && values > keys && values % keys == 0 && dim > 0);
        const string name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        Assert.True(loader.TryGetMappedPointer(name, out byte* src, out long bytes, out _));
        var tensor = source.FindTensor("blk.0.attn_qkv.weight")!.Value;
        int elementBytes = DTypeInfo.BytesPerBlock(tensor.DType);
        Assert.Equal(1, DTypeInfo.BlockSize(tensor.DType));
        int cols = loader.GetShape(name)[1], prefixRows = 2 * keys * dim, per = values / keys;
        long count = bytes / elementBytes;
        byte* reference = (byte*)NativeMemory.Alloc(checked((nuint)bytes));
        try
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            byte* actual = source.GetTensorDataPtr(tensor);
            double blockMs = timer.Elapsed.TotalMilliseconds;
            timer.Restart();
            for (long i = 0; i < count; i++)
            {
                long row = i / cols, lane = i % cols;
                long oldRow = row;
                if (row >= prefixRows)
                {
                    long head = (row - prefixRows) / dim, within = (row - prefixRows) % dim;
                    oldRow = prefixRows + ((head % keys) * per + head / keys) * dim + within;
                }
                long from = oldRow * cols + lane;
                if (elementBytes == 2) ((ushort*)reference)[i] = ((ushort*)src)[from];
                else ((uint*)reference)[i] = ((uint*)src)[from];
            }
            double scalarMs = timer.Elapsed.TotalMilliseconds;
            Assert.True(new ReadOnlySpan<byte>(reference, checked((int)bytes))
                .SequenceEqual(new ReadOnlySpan<byte>(actual, checked((int)bytes))));
            Console.WriteLine($"GDN layer 0 QKV {bytes / 1048576} MiB: block copy {blockMs:F2} ms, scalar reference {scalarMs:F2} ms; one warm-source pass each.");
        }
        finally { NativeMemory.Free(reference); }
    }

    [Fact]
    public unsafe void OfficialGdnReorderMatchesSourceHeadBlocks()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_GDN_REORDER") == "1",
            "Official checkpoint reorder verification requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var loader = SafetensorsLoader.OpenDirectory(directory!);
        using var source = Qwen4SafeTensorsSource.Open(directory!);
        int keys = Convert.ToInt32(source.Metadata["qwen4exp.ssm.group_count"]);
        int values = Convert.ToInt32(source.Metadata["qwen4exp.ssm.time_step_rank"]);
        int dim = Convert.ToInt32(source.Metadata["qwen4exp.ssm.state_size"]);
        Assert.True(keys > 0 && values > keys && values % keys == 0 && dim > 0);
        int per = values / keys;
        const string prefix = "model.language_model.layers.0.linear_attn.";
        void Rows(string original, string mapped, int skip, int lanes)
        {
            string name = prefix + original;
            Assert.True(loader.TryGetMappedPointer(name, out byte* src, out long bytes, out _));
            int[] shape = loader.GetShape(name);
            long rowBytes = bytes / shape[0];
            Assert.Equal(0, bytes % shape[0]);
            var tensor = source.FindTensor("blk.0." + mapped)!.Value;
            byte* dst = source.GetTensorDataPtr(tensor);
            for (int head = 0; head < values; head++)
            {
                int oldHead = (head % keys) * per + head / keys;
                int size = checked((int)(lanes * rowBytes));
                var expected = new ReadOnlySpan<byte>(src + (skip + oldHead * lanes) * rowBytes, size);
                var actual = new ReadOnlySpan<byte>(dst + (skip + head * lanes) * rowBytes, size);
                Assert.True(expected.SequenceEqual(actual), $"{original}, head {head}");
            }
            if (skip > 0)
                Assert.True(new ReadOnlySpan<byte>(src, checked((int)(skip * rowBytes)))
                    .SequenceEqual(new ReadOnlySpan<byte>(dst, checked((int)(skip * rowBytes)))));
        }
        int prefixRows = 2 * keys * dim;
        Rows("in_proj_qkv.weight", "attn_qkv.weight", prefixRows, dim);
        Rows("conv1d.weight", "ssm_conv1d.weight", prefixRows, dim);
        Rows("in_proj_z.weight", "attn_gate.weight", 0, dim);
        Rows("in_proj_b.weight", "ssm_beta.weight", 0, 1);
        Rows("in_proj_a.weight", "ssm_alpha.weight", 0, 1);

        Assert.True(loader.TryGetMappedPointer(prefix + "out_proj.weight", out byte* outSrc, out long outBytes, out _));
        var outTensor = source.FindTensor("blk.0.ssm_out.weight")!.Value;
        byte* outDst = source.GetTensorDataPtr(outTensor);
        int elementBytes = DTypeInfo.BytesPerBlock(outTensor.DType);
        int columns = values * dim, rowSize = checked(columns * elementBytes);
        Assert.Equal(0, outBytes % rowSize);
        for (int row = 0; row < outBytes / rowSize; row++)
            for (int head = 0; head < values; head++)
            {
                int oldHead = (head % keys) * per + head / keys;
                var expected = new ReadOnlySpan<byte>(outSrc + (long)row * rowSize + oldHead * dim * elementBytes, dim * elementBytes);
                var actual = new ReadOnlySpan<byte>(outDst + (long)row * rowSize + head * dim * elementBytes, dim * elementBytes);
                Assert.True(expected.SequenceEqual(actual), $"out_proj row {row}, head {head}");
            }
        Console.WriteLine($"Official GDN layer 0: {values} value heads, all reordered rows and output columns checked.");
    }

    [Fact]
    public unsafe void MapsShardsAndReordersGdnHeads()
    {
        string dir = Path.Combine(Path.GetTempPath(), "stingray-q4e-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            File.WriteAllText(Path.Combine(dir, "config.json"), """
            {"model_type":"qwen4_moe","image_token_id":99,"text_config":{
              "num_hidden_layers":1,"num_attention_heads":2,"head_dim":2,"linear_num_key_heads":2,
              "linear_num_value_heads":4,"linear_key_head_dim":2,"linear_value_head_dim":2,
              "ngram_size":3,"heads_per_ngram":1,"ple_embed_dim":4,"layer_types":["linear_attention"],
              "indexer_compress_ratio":4,"hidden_size":2,"vocab_size":10,"max_position_embeddings":32,
              "num_key_value_heads":1,"rms_norm_eps":0.000001,"indexer_n_heads":1,"indexer_head_dim":2,
              "indexer_budget":2,"full_attention_interval":4,"linear_conv_kernel_dim":2,"hc_count":2,
              "hc_lowrank":2,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":2,
              "shared_expert_intermediate_size":2,"rope_parameters":{"partial_rotary_factor":1,
              "rope_theta":10000,"mrope_section":[1]},"ple_layer_ids":[1],"ple_conv_kernel_size":2,
              "eos_token_id":9}}
            """);
            var tensors = new List<(string Name, string Type, int[] Shape, byte[] Data)>();
            void Add(string name, string type, int[] shape, byte[] data) => tensors.Add((name, type, shape, data));
            void Ints(string name, params long[] values) => Add(name, "I64", [values.Length], MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
            void Floats(string name, int[] shape, params float[] values) => Add(name, "F32", shape, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
            const string ple = "model.language_model.layers.0.ple.ple_embedding.";
            Ints(ple + "layer_multipliers", 1, 2, 3);
            Ints(ple + "ngram_heads_offsets", 0, 2);
            Ints(ple + "ngram_heads_vocab_sizes", 2, 2);
            Floats(ple + "ngram_embedding.shard_0.weight", [2, 2], 1, 2, 3, 4);
            Floats(ple + "ngram_embedding.shard_1.weight", [2, 2], 5, 6, 7, 8);
            const string gdn = "model.language_model.layers.0.linear_attn.";
            Floats(gdn + "dt_bias", [4], 10, 20, 30, 40);
            Floats(gdn + "norm.weight", [2], 1, 1);
            Floats(gdn + "in_proj_a.weight", [4, 2], 0, 1, 2, 3, 4, 5, 6, 7);
            Floats(gdn + "A_log", [4], 0, 1, 2, 3);
            Floats(gdn + "in_proj_z.weight", [8, 2], Enumerable.Range(0, 16).Select(i => (float)i).ToArray());
            Floats(gdn + "out_proj.weight", [2, 8], Enumerable.Range(0, 16).Select(i => (float)i).ToArray());
            Floats(gdn + "in_proj_qkv.weight", [16, 2], Enumerable.Range(0, 32).Select(i => (float)i).ToArray());
            Floats(gdn + "conv1d.weight", [16, 1, 2], Enumerable.Range(0, 32).Select(i => (float)i).ToArray());
            const string attnHc = "model.language_model.layers.0.attn_hyper_connection.";
            const string mlpHc = "model.language_model.layers.0.mlp_hyper_connection.";
            foreach (string prefix in new[] { attnHc, mlpHc })
            {
                Floats(prefix + "hc_norm.weight", [4], new float[4]);
                Floats(prefix + "input_mix_weight_down.weight", [2, 4], new float[8]);
                Floats(prefix + "input_mix_weight_up.weight", [4, 2], new float[8]);
                Floats(prefix + "block_inject_weight.weight", [2, 4], new float[8]);
            }
            const string global = "model.language_model.";
            const string hc = global + "hyper_connection_mixer.";
            Floats("lm_head.weight", [10, 2], new float[20]);
            Floats(global + "embed_tokens.weight", [10, 2], new float[20]);
            Floats(hc + "hc_norm.weight", [4], new float[4]);
            Floats(hc + "input_mix_weight_down.weight", [2, 4], new float[8]);
            Floats(hc + "input_mix_weight_up.weight", [4, 2], new float[8]);
            const string attn = "model.language_model.layers.0.self_attn.";
            Floats(attn + "q_proj.weight", [8, 2], new float[16]);
            Floats(attn + "k_proj.weight", [2, 2], new float[4]);
            Floats(attn + "v_proj.weight", [2, 2], new float[4]);
            Floats(attn + "o_proj.weight", [2, 4], new float[8]);
            Floats(attn + "q_norm.weight", [2], new float[2]);
            Floats(attn + "k_norm.weight", [2], new float[2]);
            Floats(attn + "indexer.index_qk_proj.weight", [4, 2], new float[8]);
            Floats(attn + "indexer.q_layernorm.weight", [2], new float[2]);
            Floats(attn + "indexer.k_layernorm.weight", [2], new float[2]);
            const string mlp = "model.language_model.layers.0.mlp.";
            Floats(mlp + "gate.weight", [2, 2], new float[4]);
            Floats(mlp + "experts.gate_up_proj", [2, 4, 2], new float[16]);
            Floats(mlp + "experts.down_proj", [2, 2, 2], new float[8]);
            Floats(mlp + "shared_expert_gate.weight", [1, 2], new float[2]);
            Floats(mlp + "shared_expert.gate_proj.weight", [2, 2], new float[4]);
            Floats(mlp + "shared_expert.up_proj.weight", [2, 2], new float[4]);
            Floats(mlp + "shared_expert.down_proj.weight", [2, 2], new float[4]);
            const string pleLayer = "model.language_model.layers.0.ple.";
            Floats(pleLayer + "key_proj.weight", [4, 2], new float[8]);
            Floats(pleLayer + "value_proj.weight", [2, 2], new float[4]);
            Floats(pleLayer + "norm_key.weight", [4], new float[4]);
            Floats(pleLayer + "norm_query.weight", [4], new float[4]);
            Floats(pleLayer + "norm_conv.weight", [4], new float[4]);
            Floats(pleLayer + "conv1d.weight", [4, 1, 2], new float[8]);
            void WriteTensors(string path, IEnumerable<(string Name, string Type, int[] Shape, byte[] Data)>? selected = null)
            {
                var entries = (selected ?? tensors).ToArray();
                var header = new List<string>();
                long offset = 0;
                foreach (var t in entries)
                {
                    header.Add($"\u0022{t.Name}\u0022:{{\u0022dtype\u0022:\u0022{t.Type}\u0022,\u0022shape\u0022:[{string.Join(",", t.Shape)}],\u0022data_offsets\u0022:[{offset},{offset + t.Data.Length}]}}");
                    offset += t.Data.Length;
                }
                byte[] json = Encoding.UTF8.GetBytes("{" + string.Join(",", header) + "}");
                using var file = new BinaryWriter(File.Create(path));
                file.Write((ulong)json.Length); file.Write(json);
                foreach (var t in entries) file.Write(t.Data);
            }
            WriteTensors(Path.Combine(dir, "model.safetensors"));
            var description = OpenTail.Stingray.Engine.Planning.ModelDescription.FromPackage(
                OpenTail.Stingray.Engine.Packaging.SafeTensorsModelPackage.Open(dir));
            Assert.Contains(description.PlanningFacts.PerLayerCpuWeightBytes, bytes => bytes > 0);
            Assert.All(description.PlanningFacts.PerLayerGpuWeightBytes, bytes => Assert.Equal(0L, bytes));
            Assert.Equal(0L, description.PlanningFacts.TotalGpuWeightBytes);
            using var source = Qwen4SafeTensorsSource.Open(dir);
            var deferred = Environment.GetEnvironmentVariable("STINGRAY_Q4E_SAFETENSORS_LAZY_WEIGHTS") == "1"
                ? Qwen4ExpTensorSet.Find(source, "blk.0.ssm_a")!.Value
                : new Qwen4ExpTensorRef("blk.0.ssm_a", source.FindTensor("blk.0.ssm_a")!.Value, source);
            Assert.Equal((0, 0L), source.TransformedWeightStats);
            nint firstPointer = (nint)deferred.DataPtr;
            var materialized = source.TransformedWeightStats;
            Assert.Equal(1, materialized.Tensors);
            Assert.True(materialized.Bytes > 0);
            Assert.Equal(firstPointer, (nint)deferred.DataPtr);
            var pointers = new nint[16];
            Parallel.For(0, pointers.Length, i => pointers[i] = (nint)deferred.DataPtr);
            Assert.All(pointers, p => Assert.Equal(firstPointer, p));
            Assert.Equal(materialized, source.TransformedWeightStats);
            float[] Read(string name) => MemoryMarshal.Cast<byte, float>(source.GetTensorData(source.FindTensor("blk.0." + name)!.Value)).ToArray();
            Assert.Equal(new float[] { 10, 30, 20, 40 }, Read("ssm_dt.bias"));
            Assert.Equal(new float[] { 0, 1, 4, 5, 2, 3, 6, 7 }, Read("ssm_alpha.weight"));
            Assert.Equal(new[] { -1f, -MathF.Exp(2), -MathF.Exp(1), -MathF.Exp(3) }, Read("ssm_a"));
            var copies = source.TransformedWeightStats;
            Assert.True(copies.Tensors > 0 && copies.Bytes > 0);
            Read("ssm_a"); Read("ssm_dt.bias");
            Assert.Equal(copies, source.TransformedWeightStats);
            Assert.Equal(new float[] { 0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15 }, Read("attn_gate.weight"));
            Assert.Equal(new float[] { 0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15 }, Read("ssm_out.weight"));
            Assert.Equal(Enumerable.Range(0, 16).Select(i => (float)i), Read("attn_qkv.weight").Take(16));
            Assert.Equal(new float[] { 5, 6 }, new ReadOnlySpan<float>(source.GetPleRow(2), 2).ToArray());
            Assert.Throws<ArgumentOutOfRangeException>(() => { source.GetPleRow(4); });
            string badDir = Path.Combine(dir, "empty-shard");
            Directory.CreateDirectory(badDir);
            File.Copy(Path.Combine(dir, "config.json"), Path.Combine(badDir, "config.json"));
            int shard = tensors.FindIndex(t => t.Name == ple + "ngram_embedding.shard_0.weight");
            var original = tensors[shard];
            int second = tensors.FindIndex(t => t.Name == ple + "ngram_embedding.shard_1.weight");
            var secondOriginal = tensors[second];
            string splitDir = Path.Combine(dir, "split-shard");
            Directory.CreateDirectory(splitDir);
            File.Copy(Path.Combine(dir, "config.json"), Path.Combine(splitDir, "config.json"));
            static byte[] FloatBytes(params float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            tensors[shard] = (original.Name, "F32", [1, 2], FloatBytes(1, 2));
            tensors[second] = (secondOriginal.Name, "F32", [3, 2], FloatBytes(3, 4, 5, 6, 7, 8));
            WriteTensors(Path.Combine(splitDir, "model-00001.safetensors"), tensors.Where(t => t.Name != original.Name));
            WriteTensors(Path.Combine(splitDir, "model-00002.safetensors"), [tensors[shard]]);
            using (var split = Qwen4SafeTensorsSource.Open(splitDir))
            {
                for (int row = 0; row < 4; row++)
                    Assert.Equal(new float[] { row * 2 + 1, row * 2 + 2 }, new ReadOnlySpan<float>(split.GetPleRow(row), 2).ToArray());
            }
            // Physical file order differs from logical shard order, and shard lengths differ.
            tensors[second] = (secondOriginal.Name, "F16", [3, 2], new byte[12]);
            WriteTensors(Path.Combine(splitDir, "model-00001.safetensors"), tensors.Where(t => t.Name != original.Name));
            Assert.Contains("Inconsistent PLE shard", Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(splitDir)).Message);
            tensors[second] = (ple + "ngram_embedding.shard_2.weight", "F32", [3, 2], FloatBytes(3, 4, 5, 6, 7, 8));
            WriteTensors(Path.Combine(splitDir, "model-00001.safetensors"), tensors.Where(t => t.Name != original.Name));
            Assert.Contains("Noncontiguous PLE shards", Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(splitDir)).Message);
            tensors[shard] = original;
            tensors[second] = secondOriginal;
            foreach (int[] shape in new[] { new[] { 0, 2 }, new[] { 2, 0 } })
            {
                tensors[shard] = (original.Name, original.Type, shape, []);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
            }
            tensors[shard] = original;
            int otherShard = tensors.FindIndex(t => t.Name == ple + "ngram_embedding.shard_1.weight");
            var otherOriginal = tensors[otherShard];
            // Both shards agree with each other, but disagree with the configured head width.
            tensors[shard] = (original.Name, original.Type, [2, 3], new byte[24]);
            tensors[otherShard] = (otherOriginal.Name, otherOriginal.Type, [2, 3], new byte[24]);
            WriteTensors(Path.Combine(badDir, "model.safetensors"));
            var widthError = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
            Assert.Contains("PLE shard width", widthError.Message);
            tensors[shard] = (original.Name, original.Type, [1, 2], new byte[8]);
            tensors[otherShard] = (otherOriginal.Name, otherOriginal.Type, [1, 2], new byte[8]);
            WriteTensors(Path.Combine(badDir, "model.safetensors"));
            var rangeError = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
            Assert.Contains("PLE head", rangeError.Message);
            tensors[shard] = original;
            tensors[otherShard] = otherOriginal;
            foreach (string prefix in new[] { attnHc, mlpHc })
            foreach (var (suffix, shape) in new (string, int[])[]
            {
                ("hc_norm.weight", [2]), ("input_mix_weight_down.weight", [4, 2]),
                ("input_mix_weight_up.weight", [2, 4]), ("block_inject_weight.weight", [4, 2]),
            })
            {
                int index = tensors.FindIndex(t => t.Name == prefix + suffix);
                var saved = tensors[index];
                tensors[index] = (saved.Name, saved.Type, shape, new byte[shape.Aggregate(4, (n, d) => n * d)]);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                var error = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
                Assert.Contains("Invalid hyper-connection shape", error.Message);
                tensors[index] = saved;
            }
            foreach (var (name, shape) in new (string, int[])[]
            {
                ("lm_head.weight", [9, 2]), (global + "embed_tokens.weight", [10, 3]),
                (hc + "hc_norm.weight", [2]), (hc + "input_mix_weight_down.weight", [4, 2]),
                (hc + "input_mix_weight_up.weight", [2, 4]),
            })
            {
                int index = tensors.FindIndex(t => t.Name == name);
                var saved = tensors[index];
                tensors[index] = (saved.Name, saved.Type, shape, new byte[shape.Aggregate(4, (n, d) => n * d)]);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                var error = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
                Assert.Contains("Invalid global shape", error.Message);
                tensors[index] = saved;
            }
            foreach (var (suffix, shape) in new (string, int[])[]
            {
                ("q_proj.weight", [4, 2]), ("k_proj.weight", [2, 3]), ("v_proj.weight", [1, 2]),
                ("o_proj.weight", [2, 2]), ("q_norm.weight", [1]), ("k_norm.weight", [2, 1]),
                ("indexer.index_qk_proj.weight", [5, 2]), ("indexer.q_layernorm.weight", [1]),
                ("indexer.k_layernorm.weight", [2, 1]),
            })
            {
                int index = tensors.FindIndex(t => t.Name == attn + suffix);
                var saved = tensors[index];
                tensors[index] = (saved.Name, saved.Type, shape, new byte[shape.Aggregate(4, (n, d) => n * d)]);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                var error = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
                Assert.Contains("Invalid attention shape", error.Message);
                tensors[index] = saved;
            }
            foreach (var (suffix, shape) in new (string, int[])[]
            {
                ("gate.weight", [3, 2]), ("experts.gate_up_proj", [2, 3, 2]),
                ("experts.down_proj", [1, 2, 2]), ("shared_expert_gate.weight", [2, 2]),
                ("shared_expert.gate_proj.weight", [3, 2]), ("shared_expert.up_proj.weight", [2, 3]),
                ("shared_expert.down_proj.weight", [3, 2]),
            })
            {
                int index = tensors.FindIndex(t => t.Name == mlp + suffix);
                var saved = tensors[index];
                tensors[index] = (saved.Name, saved.Type, shape, new byte[shape.Aggregate(4, (n, d) => n * d)]);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                var error = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
                Assert.Contains("Invalid MoE shape", error.Message);
                tensors[index] = saved;
            }
            foreach (var (suffix, shape) in new (string, int[])[]
            {
                ("key_proj.weight", [4, 3]), ("value_proj.weight", [2, 3]),
                ("norm_key.weight", [2]), ("norm_query.weight", [4, 1]),
                ("norm_conv.weight", [3]), ("conv1d.weight", [4, 1, 3]),
            })
            {
                int index = tensors.FindIndex(t => t.Name == pleLayer + suffix);
                var saved = tensors[index];
                tensors[index] = (saved.Name, saved.Type, shape, new byte[shape.Aggregate(4, (n, d) => n * d)]);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                var error = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
                Assert.Contains("Invalid PLE shape", error.Message);
                tensors[index] = saved;
            }
            foreach (var (suffix, shape) in new (string, int[])[]
            {
                ("in_proj_z.weight", [7, 2]), ("in_proj_qkv.weight", [15, 2]),
                ("out_proj.weight", [2, 7]), ("A_log", [3]),
                ("in_proj_z.weight", [8]), ("in_proj_qkv.weight", [16, 1, 2]),
                ("dt_bias", [4, 1]), ("conv1d.weight", [16, 2, 2]),
                ("in_proj_z.weight", [4, 2]), ("in_proj_z.weight", [8, 3]),
                ("in_proj_a.weight", [8, 2]), ("in_proj_qkv.weight", [16, 3]),
                ("out_proj.weight", [3, 8]), ("conv1d.weight", [16, 1, 3]),
                ("norm.weight", [4]), ("norm.weight", [2, 1]),
            })
            {
                int index = tensors.FindIndex(t => t.Name == gdn + suffix);
                var saved = tensors[index];
                tensors[index] = (saved.Name, saved.Type, shape, new byte[shape.Aggregate(4, (n, d) => n * d)]);
                WriteTensors(Path.Combine(badDir, "model.safetensors"));
                var error = Assert.Throws<InvalidDataException>(() => Qwen4SafeTensorsSource.Open(badDir));
                Assert.Contains("Invalid GDN shape", error.Message);
                tensors[index] = saved;
            }
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
