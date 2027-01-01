using System.Text;
using OpenTail.Stingray.Cli;

// Force UTF-8 for stdin/stdout. On Windows the console defaults to the OEM
// code page, which mangles multi-byte UTF-8 output (CJK, emoji, smart quotes)
// into '?' or replacement glyphs.
Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;

// STINGRAY_EVENTS=1: stream engine telemetry (EngineEvents) to stderr as one JSON object per line.
// STINGRAY_GC_STATS=1: print garbage-collector activity at process exit (collections per generation, bytes allocated, total pause,
// heap sizes, peak working set). Whole process incl. model load, so it is an upper bound for what GC can cost a decode loop.
bool eventsToStderr = Environment.GetEnvironmentVariable("STINGRAY_EVENTS") == "1";
bool gcStats = Environment.GetEnvironmentVariable("STINGRAY_GC_STATS") == "1";
if (eventsToStderr) OpenTail.Stingray.Core.EngineEvents.Subscribe(new StderrJsonEventSink());

// STINGRAY_TELEMETRY=1: attach an in-process listener to the engine's Meter/ActivitySource instruments and print a short
// report at exit (stderr). Off by default; needs no collector. See docs/guides/observability.md.
if (Environment.GetEnvironmentVariable("STINGRAY_TELEMETRY") == "1")
{
    var telemetry = new TelemetrySummary();
    AppDomain.CurrentDomain.ProcessExit += (_, _) =>
    {
        Console.Error.Write(telemetry.Render());
        telemetry.Dispose();
    };
}

// STINGRAY_STATS_JSON=<path>: write one versioned machine-readable result file at exit (prefill/decode tokens and
// times, load time, speculative counts). The structured alternative to regex-matching the printed lines.
string? statsJsonPath = Environment.GetEnvironmentVariable("STINGRAY_STATS_JSON");
if (!string.IsNullOrWhiteSpace(statsJsonPath))
{
    var statsSink = new RunStatsJsonSink(statsJsonPath);
    OpenTail.Stingray.Core.EngineEvents.Subscribe(statsSink);
    AppDomain.CurrentDomain.ProcessExit += (_, _) => statsSink.WriteFile();
}
if (eventsToStderr || gcStats)
    AppDomain.CurrentDomain.ProcessExit += (_, _) =>
    {
        var mem = GC.GetGCMemoryInfo();
        string sizes = $"allocated={GC.GetTotalAllocatedBytes() / 1048576.0:F1} MiB managedHeap={mem.HeapSizeBytes / 1048576.0:F0} MiB " +
                       $"gcCommitted={mem.TotalCommittedBytes / 1048576.0:F0} MiB " +
                       $"peakWorkingSet={System.Diagnostics.Process.GetCurrentProcess().PeakWorkingSet64 / 1048576.0:F0} MiB";
        double pauseMs = GC.GetTotalPauseDuration().TotalMilliseconds;
        OpenTail.Stingray.Core.EngineEvents.Emit(new(OpenTail.Stingray.Core.EngineEventKind.GcStats,
            A: GC.CollectionCount(0), B: GC.CollectionCount(1), C: GC.CollectionCount(2), Ms: pauseMs, Detail: sizes));
        if (gcStats)
            Console.Error.WriteLine($"[gc] gen0={GC.CollectionCount(0)} gen1={GC.CollectionCount(1)} gen2={GC.CollectionCount(2)} " +
                                    $"{sizes} pause={pauseMs:F0} ms");
    };

// Warn about STINGRAY_* variables the engine never reads. They are consumed ad hoc at ~141
// call sites, so a misspelling is indistinguishable from "unset" â the run silently ignores the
// user's configuration. Warn rather than fail: an unknown name may legitimately belong to a
// different OpenTail version, and refusing to start over it would be worse than the typo.
foreach (string unknown in KnownEnvironmentVariables.FindUnknown())
{
    string? suggestion = KnownEnvironmentVariables.SuggestClosest(unknown);
    Console.Error.WriteLine(suggestion is null
        ? $"warning: {unknown} is set but is not read by this build â it will have no effect."
        : $"warning: {unknown} is set but is not read by this build â did you mean {suggestion}?");
}

var app = new CommandApp<RunCommand>();
app.Configure(config =>
{
    config.SetApplicationName("stingray");
    // Report the MinVer-derived version rather than a literal. The hardcoded "0.1.0" that was
    // here never changed with the build, so `--version` was actively misleading â and build
    // identity is the first thing any bug report or support bundle needs to be right.
    // Generated from the SDK's InformationalVersion at build time, avoiding reflection metadata
    // that NativeAOT may trim from the published executable.
    config.SetApplicationVersion(StingrayBuildVersion.Value);
    config.AddCommand<ListMetadataCommand>("list-metadata")
        .WithDescription("Print all GGUF metadata key/value pairs from a model file");
    config.AddCommand<ListEnvCommand>("list-env")
        .WithDescription("Print the STINGRAY_* environment settings active in this process, flagging any the engine does not read");
    config.AddCommand<ConfigCommand>("config")
        .WithDescription("Print the recognised STINGRAY_* settings that are set, with value (redacted where sensitive), source and class (--show)");
    config.AddCommand<ShowTemplateCommand>("show-template")
        .WithDescription("Render a model's chat template against a sample conversation (or --raw for the source)");
    config.AddCommand<ListModelsCommand>("list-models")
        .WithDescription("List GGUF model files on disk, optionally opening each index (--deep)");
    config.AddCommand<ListTensorsCommand>("list-tensors")
        .WithDescription("Print the tensor index (name, dtype, shape, bytes) from a model file");
    config.AddCommand<GgufTransplantCommand>("gguf-transplant")
        .WithDescription("Build a mixed-precision GGUF by copying a base checkpoint and taking selected tensors (regex) from a donor checkpoint; verifies the result byte-for-byte");
    config.AddCommand<TelemetrySelfTestCommand>("telemetry-selftest")
        .WithDescription("Verify, without a model, that engine metrics and spans reach an in-process listener in this build (exit 0 = ok); used to check the published NativeAOT binary");
    config.AddCommand<StaticPlanCommand>("plan")
        .WithDescription("Read-only GGUF compatibility, hardware availability, and placement plan report");
    config.AddCommand<CalibrateCommand>("calibrate")
        .WithDescription("Time the expert kernels (CPU, copy, GPU) on this machine and print where expert work should run");
    config.AddCommand<InspectCommand>("inspect")
        .WithDescription("Read-only GGUF identity, compatibility, and capability report without placement planning");
    config.AddCommand<CapabilitiesCommand>("capabilities")
        .WithDescription("Show which model-package profiles, dtypes and backends are supported");
    config.AddCommand<DoctorCommand>("doctor")
        .WithDescription("Check local runtime, backends, and optionally a GGUF model without inference");
    config.AddCommand<StatusCommand>("status")
        .WithDescription("View live runtime status, throughput, KV occupancy, and queue metrics from a running server");
    config.AddCommand<InspectKvCommand>("inspect-kv")
        .WithDescription("Inspect KV cache capacity, page distribution, forking and CoW statistics");
    config.AddCommand<PerplexityCommand>("perplexity")
        .WithDescription("Teacher-forced perplexity over a text file (llama.cpp llama-perplexity analogue; CPU only). Reports mean NLL, perplexity, and position-bucket NLLs â the TurboQuant/KVarN accuracy gate (issue #180).");
    config.AddCommand<ImageCommand>("image")
        .WithDescription("Generate an image from a text prompt using a native FLUX or Z-Image-Turbo diffusion pipeline (VAE + CLIP-L + T5-XXL + DiT GGUF). See 'stingray image --help' for required model paths.");
    config.AddCommand<StudioWorkerCommand>("studio-worker")
        .WithDescription("Run a resident image pipeline over the local Studio JSON line protocol.");
    config.AddCommand<TtsCommand>("tts")
        .WithDescription("Synthesize speech audio from text with a native TTS engine (Kokoro by default; see --engine for the full list).");
    config.AddCommand<AudioCommand>("audio")
        .WithDescription("Generate music or sound from a prompt with Stable Audio 3 Small, or a song with lyrics with YuE2.");
    config.AddCommand<SttCommand>("stt")
        .WithDescription("Transcribe or translate speech audio into text and timestamps using native OpenAI Whisper.");
    config.AddCommand<DiarizeCommand>("diarize")
        .WithDescription("Find out who speaks when in a recording of up to eight people (Nemotron 3 Diarization). `stt --speakers` puts the names to the words.");
    config.AddCommand<EmbedCommand>("embed")
        .WithDescription("Generate dense semantic vector embeddings for text with pooling and Matryoshka support.");
    config.AddCommand<RerankCommand>("rerank")
        .WithDescription("Score and rerank candidate documents by relevance against a search query.");
    config.AddCommand<ChatCommand>("chat")
        .WithDescription("Interactive or single-turn chat with the recommended or specified language model");
    config.AddCommand<SpeakCommand>("speak")
        .WithDescription("Synthesize speech audio from text using the recommended or specified voice model");
    config.AddCommand<TranscribeCommand>("transcribe")
        .WithDescription("Transcribe speech audio to text using the recommended or specified Whisper model");
    config.AddCommand<SetupCommand>("setup")
        .WithDescription("Download a recommended, checksum-verified model for a task, e.g. `stingray setup chat` (chat, speak, transcribe)");
    config.AddCommand<ModelsCommand>("models")
        .WithDescription("Show which tasks have a model installed, and the command that fixes each gap");
    config.AddCommand<PullCommand>("pull")
        .WithDescription("Download a GGUF model from Hugging Face by repo id, e.g. `stingray pull -r bartowski/Qwen2.5-7B-Instruct-GGUF`");
    config.AddCommand<HashCommand>("hash")
        .WithDescription("Print a model file's SHA-256 and size (cached beside the file); the identity a golden reference pins.");
    config.AddCommand<CaptureGoldenCommand>("capture-golden")
        .WithDescription("Capture a golden reference from the vendored llama.cpp: oracle-tokenized prompt ids, greedy continuation from llama-server, model SHA-256; writes a small JSON with no machine paths. Check it later with admit-arch --golden.");
    config.AddCommand<AdmitArchCommand>("admit-arch")
        .WithDescription("Triage a GGUF whose architecture is not yet allowlisted: tokenizer/tensor inventory, a real bypassed forward-pass run, and (with --reference-tokens) a formatted ADMIT/REJECT verdict.");
    config.AddCommand<OpenTail.Stingray.Cli.Scout.ScoutCommand>("scout")
        .WithDescription("Read-only evidence dossier on a GGUF checkpoint (artifact, tensor signature, architecture resolution, blockers, resource preflight); loads no weights. Decision support, not admission.");
    config.AddCommand<GenVisionScaffoldCommand>("gen-vision-scaffold")
        .WithDescription("Print an mmproj's real tensor/metadata inventory and scaffold a new <Arch>VisionEmbedderParityTests.cs (pure C#, no Python).");
    config.AddCommand<VerifyGoldensCommand>("verify-goldens")
        .WithDescription("Run recorded golden parity references against available models and report a host baseline (or diff with --diff)");
});

return app.Run(args);
