// OpenBLAS: never use it. It must not be loaded, run, measured or enabled in OpenTail.Stingray (owner directive 2026-11-25; see CLAUDE.md). The opt-in gate in BlasInterop.cs stays as a guard.

namespace OpenTail.Stingray.Server;

/// <summary>
/// Configuration for <see cref="ServiceCollectionExtensions.AddOpenTailStingray"/>. Mirrors the
/// OpenTail.Stingray CLI surface (<c>stingray run</c>) so an operator can express any tuning
/// the CLI exposes in <c>appsettings.json</c> / <c>appsettings.Local.json</c> instead of
/// editing <c>Program.cs</c>. Fields are grouped by concern; defaults are the CLI's defaults.
///
/// <para>CLI-only flags that have no server analogue are intentionally omitted:</para>
/// <list type="bullet">
///   <item><c>--prompt</c>, <c>--system-prompt</c> — supplied per-request via the chat API</item>
///   <item><c>--single-turn</c> — server is always multi-turn</item>
///   <item><c>--no-display-prompt</c>, <c>--verbose-prompt</c>, <c>--hide-thinking</c> — terminal UX</item>
///   <item><c>--draft-model</c> — uses a CPU-only side-engine that the singleton
///     <see cref="IInferenceEngine"/> abstraction can't host; MTP speculative decoding
///     (<see cref="ServerSpecType.Mtp"/>) is the supported equivalent.</item>
/// </list>
/// </summary>
public sealed class OpenTailStingrayServerOptions
{
    /// <summary>
    /// Globally disable reasoning for every request (server-side <c>--no-thinking</c> /
    /// <c>STINGRAY_NO_THINKING</c>). For agentic clients that never send the per-request opt-out.
    /// </summary>
    public bool DisableThinking { get; set; }

    /// <summary>
    /// Globally keep prior assistant turns' reasoning in the chat-template history instead of
    /// stripping it (server-side default for the per-request <c>preserve_thinking</c> flag /
    /// <c>STINGRAY_PRESERVE_THINKING</c>). Off by default: reasoning-model chat templates (Qwen3,
    /// DeepSeek-R1, ...) are trained assuming historical assistant turns contain no reasoning, so
    /// <see cref="ChatTemplate.ScrubAssistantThinking"/> strips it unless this (or the per-request
    /// flag) says otherwise. Useful for agentic clients that never send the per-request opt-in but
    /// want the model to see its own prior reasoning across turns. <see cref="DisableThinking"/>
    /// still wins over this (and over the per-request flag): a deployment that never exposes
    /// <c>&lt;think&gt;</c> content to the model shouldn't have historical reasoning re-injected either.
    /// </summary>
    public bool PreserveThinking { get; set; }

    /// <summary>
    /// Enable schema/grammar-constrained decoding for tool-call arguments (issue #374). When on and
    /// a tool-active request is served by a family with constraint support (Gemma 4, Qwen and
    /// Qwen3-Coder, Llama-3, DeepSeek), the sampler is restricted to tokens that satisfy the supplied
    /// JSON Schema in the model's native call syntax — required keys can't be dropped, only declared
    /// keys/enum values appear, value shapes match the declared type. Default off → byte-identical to
    /// unconstrained decoding. Also turned on by the <c>STINGRAY_TOOL_GRAMMAR=1</c> environment variable.
    /// </summary>
    public bool ToolGrammar { get; set; }

    /// <summary>
    /// Stream tool-call arguments while the model writes them (OpenAI <c>tool_calls[].function.arguments</c>
    /// fragments, Anthropic <c>input_json_delta</c>), as llama-server does, instead of sending each call
    /// whole once it is complete. Applies to the XML call form (<c>&lt;function=NAME&gt;…</c>, Qwen3-Coder,
    /// Qwen3.6, Qwen4); other forms are still sent whole.
    /// <para>
    /// Default off, because it weakens owner decision D3: the call is still parsed and validated when it
    /// closes, but by then the client has already received part of it, so an invalid call shows up as a
    /// started call followed by the <c>invalid_tool_call</c> error event rather than as the error alone.
    /// The tool name is checked before anything is sent. Also turned on by
    /// <c>STINGRAY_STREAM_TOOL_ARGUMENTS=1</c>.
    /// </para>
    /// </summary>
    public bool StreamToolArguments { get; set; }

    /// <summary>
    /// Optional factory for a caller-supplied, whole-turn output constraint (issue #423) -- the
    /// output-stream sibling of <see cref="ToolGrammar"/>'s argument-scoped constraint. Invoked once
    /// per request (via <c>HttpContext.RequestServices</c>) by the chat endpoints; must return a
    /// <b>fresh</b> instance each call (an <see cref="ITokenConstraint"/> is stateful and
    /// single-request, the same contract <see cref="ChatTemplateRenderer.BuildToolArgumentConstraint"/>
    /// already has), or <c>null</c> to leave the turn unconstrained. When a tool call is also active
    /// and <see cref="ToolGrammar"/> is on, the two constraints are AND-composed (via
    /// <see cref="TokenConstraints.Combine"/>) rather than one overriding the other. A host resolves
    /// whatever it needs from the supplied <see cref="IServiceProvider"/> to build the constraint --
    /// e.g. the loaded model's vocabulary via <see cref="ChatTemplateRenderer.Grammar"/>. <c>null</c>
    /// (default) = no output-level constraint, byte-identical to the pre-#423 path.
    /// </summary>
    public Func<IServiceProvider, ITokenConstraint?>? OutputConstraintFactory { get; set; }

    // ── Model loading ────────────────────────────────────────────────────────

    /// <summary>
    /// Path to the GGUF model file. Required unless <see cref="EngineFactory"/> is supplied.
    /// Relative paths resolve against the current directory, the entry-assembly directory,
    /// and a handful of parent directories.
    /// </summary>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Optional path to a multimodal projector GGUF (mmproj-*.gguf) enabling image input
    /// (issue #253). Supported projectors include Gemma 4, Qwen4 and LFM3. Image input requires a
    /// backend whose forward pass accepts precomputed-embedding input (CPU, i.e.
    /// <see cref="NGpuLayers"/>=0, or full CUDA offload, <see cref="NGpuLayers"/>=-1 with every
    /// layer fitting VRAM). Set via this property, the <c>STINGRAY_MMPROJ</c> environment variable, or
    /// the <c>OpenTail.Stingray:MmprojPath</c> configuration key. When unset, image content blocks
    /// are rejected with a clear error.
    /// </summary>
    public string? MmprojPath { get; set; }

    /// <summary>
    /// Diffusion checkpoint for <c>POST /v1/images/generations</c> (the families are listed at <c>ServerImageGenerator</c>), loaded on the first image
    /// request and served next to the chat model. Unset: the route answers 501. Also <c>STINGRAY_IMAGE_MODEL</c>.
    /// </summary>
    public string? ImageModelPath { get; set; }

    /// <summary>Directory containing musicgen-small.safetensors and t5-base-tokenizer.json for the opt-in audio tool.</summary>
    public string? MusicGenDirectory { get; set; }

    /// <summary>Directory containing the AudioGen medium LM, codec and T5 assets for the opt-in audio tool.</summary>
    public string? AudioGenDirectory { get; set; }

    /// <summary>The Nemotron 3 Diarization <c>.gguf</c> that names the speakers for <c>speakers=true</c> on <c>/v1/audio/transcriptions</c>; null leaves that off.</summary>
    public string? SpeakerModelPath { get; set; }

    /// <summary>Optional LTX video checkpoint and its matching text encoder and tokenizer.</summary>
    public string? VideoModelPath { get; set; }
    public string? VideoTextEncoderDirectory { get; set; }
    public string? VideoTokenizerPath { get; set; }
    public string? VideoVaePath { get; set; }

    /// <summary>
    /// Where pictures are drawn: <c>Vulkan</c>, <c>Cpu</c>, or <c>Auto</c> (default): the graphics card when it has room for the checkpoint and the
    /// chat model runs on the CPU. The two then do not compete for the same cores. Also <c>STINGRAY_IMAGE_BACKEND</c>.
    /// </summary>
    public ServerBackend ImageBackend { get; set; } = ServerBackend.Auto;

    /// <summary>
    /// The checkpoint of each speech engine the server loads from a path (its checkpoint variable, see <c>ServerEnvironmentOverrides.TtsVariables</c>; features plan 8.x). Kokoro is not
    /// here: it loads its installed model from the model home.
    /// </summary>
    public Dictionary<string, string> TtsModelPaths { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// The companion path of a speech engine (its companion variable, see <c>ServerEnvironmentOverrides.TtsVariables</c>): the Parler and FishSpeech tokenizer, or the F5 vocabulary.
    /// </summary>
    public Dictionary<string, string> TtsAuxiliaryPaths { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// Optional path to a DSpark draft head — model.safetensors, or its directory with
    /// config.json alongside (docs/dspark-plan.md, PR #413 Phase 6). Set via this
    /// property or the <c>STINGRAY_DSPARK_MODEL</c> environment variable. When set, greedy
    /// no-thinking requests decode through <c>DSparkDecoder</c>; requires the single-user
    /// engine (<see cref="MaxBatchSize"/> 1) on a tap-capable dense forward pass
    /// (CPU, <see cref="NGpuLayers"/>=0, or full CUDA offload, <see cref="NGpuLayers"/>=-1 with
    /// every layer fitting VRAM).
    /// </summary>
    public string? DSparkModelPath { get; set; }

    /// <summary>
    /// Where the DSpark draft head runs: <c>auto</c> (default; the placement planner
    /// decides from VRAM/RAM headroom), <c>gpu</c>, <c>cpu</c>, or <c>off</c>. Set via
    /// this property or the <c>STINGRAY_DSPARK_PLACE</c> environment variable.
    /// </summary>
    public string? DSparkPlace { get; set; }

    /// <summary>
    /// Architecture hint used by <see cref="ChatTemplateRenderer"/> as a fallback when the
    /// model's GGUF metadata is missing <c>general.architecture</c> and no Jinja template
    /// is bundled. Defaults to <c>"qwen2"</c> (ChatML).
    /// </summary>
    public string Architecture { get; set; } = "qwen2";

    /// <summary>
    /// Optional escape hatch: build the engine programmatically instead of loading a GGUF
    /// file. When set, every other field on this options object that affects load behaviour
    /// (<see cref="Backend"/>, <see cref="NGpuLayers"/>, <see cref="TurboQuant"/>, ...) is
    /// the factory's responsibility — the built-in loader is bypassed entirely.
    /// </summary>
    public Func<IServiceProvider, LoadedEngine>? EngineFactory { get; set; }

    /// <summary>
    /// A turn gate shared by every model that competes for the same compute (docs/3-product-and-runtime/032 Phase 6, slice 5):
    /// each continuous-batching engine takes one turn per batcher iteration, so a busy model cannot starve another. <c>null</c> (the
    /// default) means no mediation: engines run independently, exactly as before. Only continuous-batching engines honour it; the
    /// single-request <c>InferenceEngine</c> does not take turns. Set <see cref="FairModelScheduling"/> instead to have the server
    /// create one shared <see cref="FairExecutionGate"/> for all <see cref="Models"/>.
    /// </summary>
    public IExecutionTurnGate? ExecutionTurnGate { get; set; }

    /// <summary>
    /// Multi-model mode only: give every entry of <see cref="Models"/> the same <see cref="FairExecutionGate"/> (one engine iteration per
    /// turn, longest waiter first). Off by default. Use it when the models share one device, since a gate serialises iterations; models
    /// on different devices gain nothing from it and should keep this off. Ignored when <see cref="ExecutionTurnGate"/> is set.
    /// </summary>
    public bool FairModelScheduling { get; set; }

    /// <summary>
    /// Multi-model residency policy (docs/3-product-and-runtime/032-multi-model-inference-runtime-plan.md).
    /// <c>null</c> (default) resolves to the <c>STINGRAY_MODEL_RESIDENCY_MODE</c> environment
    /// variable (<c>single</c> / <c>multi</c>, case-insensitive) when set, otherwise
    /// <see cref="OpenTail.Stingray.Server.ModelResidencyMode.MultiSlot"/>. This only seeds the initial value —
    /// <see cref="IModelRuntimeManager.ResidencyMode"/> can be changed at runtime without
    /// reloading any model (e.g. by OpenTail deciding to switch modes later).
    /// </summary>
    public ModelResidencyMode? ModelResidencyMode { get; set; }

    /// <summary>
    /// Enables host-memory and accelerator admission checking (<see cref="HostResourceBudget"/>) on the
    /// <see cref="IModelRuntimeManager"/> this server registers (docs/032 §"Resource admission"). The accelerator figure a candidate is judged by is the
    /// weights its execution plan places on the GPU, worked out before the load; a custom engine factory is judged as 0, because the server cannot know what it builds.
    /// <c>null</c> (default) resolves to the <c>STINGRAY_ENABLE_RESOURCE_ADMISSION</c> environment
    /// variable (<c>1</c>/<c>true</c>, case-insensitive) when set, otherwise <b>off</b>. Off means
    /// exactly today's behavior: a cold model load is never rejected or made to wait on memory
    /// pressure. Deliberately opt-in rather than a new default — flipping it on changes an
    /// existing deployment's startup behavior (a model load that always succeeded before can now
    /// throw <see cref="InsufficientResourcesException"/> on a machine sized close to the wire),
    /// so that's a decision an operator makes explicitly, not one made for them.
    /// </summary>
    public bool? EnableResourceAdmission { get; set; }

    /// <summary>
    /// Named multi-model deployment (docs/3-product-and-runtime/032-multi-model-inference-runtime-plan.md Phase 7 —
    /// "OpenTail server integration"). Empty (the default) means exactly today's single-model
    /// behavior: one engine loaded from <see cref="ModelPath"/> and the other singular loading
    /// fields above, eagerly loaded and pinned at startup — completely unchanged, byte-for-byte.
    /// A non-empty list opts into multi-model routing: each entry becomes an independently
    /// loadable/evictable <see cref="ModelRuntime"/> through <see cref="IModelRuntimeManager"/>,
    /// selected per request by matching the OpenAI/Anthropic/Responses request's <c>model</c>
    /// field against <see cref="NamedModelOptions.Alias"/> (case-insensitive). Unlike the
    /// single-model path, multi-model entries load lazily on first request and are never pinned,
    /// so normal residency/eviction/admission applies to them — matching docs/032's design
    /// premise that residency is driven by memory pressure, not a fixed deployment size. Aliases
    /// must be unique (validated when <see cref="IInferenceService"/> is first constructed, i.e. on the
    /// first request that routes by model, not at registration).
    /// </summary>
    public IReadOnlyList<NamedModelOptions> Models { get; set; } = Array.Empty<NamedModelOptions>();

    // ── Backend / hardware ───────────────────────────────────────────────────

    /// <summary>
    /// GPU backend selection. Mirrors the CLI's <c>--backend</c>. <c>Auto</c> picks CUDA when
    /// available, falls through to Vulkan, then CPU. Only consulted when
    /// <see cref="NGpuLayers"/> is non-zero.
    /// </summary>
    public ServerBackend Backend { get; set; } = ServerBackend.Auto;

    /// <summary>
    /// Number of model layers to offload to the GPU. Mirrors the CLI's <c>--n-gpu-layers</c>
    /// (<c>-g</c>): <c>0</c> = CPU only, <c>-1</c> = let TierPlanner size the split from
    /// available VRAM (every layer on the GPU only when the model fits; otherwise a partial
    /// offload), <c>N</c> = pin N layers. Default <c>0</c>.
    /// </summary>
    public int NGpuLayers { get; set; } = 0;

    /// <summary>
    /// Context size / max sequence length. <c>0</c> = chosen for the model: 32,768 for Qwen4, 8,192 for the others, never more
    /// than the model supports.
    /// Mirrors <c>--ctx-size</c>.
    /// </summary>
    public int ContextSize { get; set; } = 0;

    /// <summary>
    /// Enable TurboQuant KV-cache compression. Mirrors <c>--tq</c>. Requires head
    /// dimension ∈ {128, 256}; the loader falls back to non-TQ otherwise. The
    /// quantizer is selected by <see cref="TqMode"/>.
    /// </summary>
    public bool TurboQuant { get; set; } = false;

    /// <summary>
    /// TurboQuant quantizer for <see cref="TurboQuant"/>. Mirrors the CLI's
    /// <c>--tq-mode</c>: <c>"auto"</c> (default) picks KVarN (4-bit K / 2-bit V,
    /// issue #180) wherever the resolved forward pass supports it and falls back to
    /// Lloyd-Max 3-bit with a stderr warning elsewhere (Vulkan, partial CUDA offload,
    /// MoE-on-GPU, SnapKV); <c>"kvarn"</c> and <c>"lloydmax"</c> force a codec —
    /// forcing kvarn on an unsupported path fails model load. Lloyd-Max 3-bit is known
    /// to severely degrade quality on QK-norm models such as Qwen3 (issue #432).
    /// </summary>
    public string TqMode { get; set; } = "auto";

    /// <summary>
    /// KV-cache element type for the CUDA dense path. Mirrors the CLI's <c>--kv-type</c> /
    /// <c>STINGRAY_KV_DTYPE</c>: <c>"fp32"</c> (default), <c>"bf16"</c> (half the KV VRAM →
    /// ~2× context), or <c>"q8_0"</c> (block-quantized, ~quarter → ~4× context; restores
    /// full decode speed at very long context where bf16 spills the tied embed table). The
    /// loader forwards this to <c>STINGRAY_KV_DTYPE</c> before the forward pass is built; the
    /// value is validated then (an unrecognized string fails model load). <c>null</c>/empty
    /// leaves any externally-set <c>STINGRAY_KV_DTYPE</c> untouched. Has effect only on the
    /// CUDA dense forward pass; ignored by CPU/Vulkan and rejected with TurboQuant or an
    /// explicit SnapKV budget (issue #179).
    /// </summary>
    public string? KvType { get; set; }

    /// <summary>
    /// Minimum batch size before <see cref="OpenTail.Stingray.Cpu.SimdKernels.MinBatchForBlas"/>
    /// promotes the inner loop to OpenBLAS SGEMM. Mirrors <c>--min-batch-blas</c> /
    /// <c>STINGRAY_MIN_BATCH_BLAS</c>. <c>0</c> = leave the engine default.
    /// </summary>
    public int MinBatchBlas { get; set; } = 0;

    /// <summary>
    /// Worker threads for CPU SIMD matrix-vector kernels. <c>0</c> = one per logical
    /// processor (or <c>STINGRAY_CPU_THREADS</c> when set).
    /// Set this below the logical processor count when the server shares CPU or memory bandwidth
    /// with other work; it is applied before the model is loaded.
    /// </summary>
    public int CpuThreads { get; set; } = 0;

    // ── Concurrency ──────────────────────────────────────────────────────────

    /// <summary>
    /// Maximum concurrent decode sequences. Values &gt; 1 select
    /// <see cref="ContinuousBatchingEngine"/>; ≤ 1 selects <see cref="InferenceEngine"/>.
    /// </summary>
    public int MaxBatchSize { get; set; } = 1;

    /// <summary>
    /// Enables the in-memory named-session runtime for the built-in CPU-dense GGUF lane.
    /// Enabling this selects continuous batching even when <see cref="MaxBatchSize"/> is one,
    /// because retained session state is owned by that engine. CUDA, Vulkan, hybrid, MoE,
    /// TurboQuant, image-input, and SafeTensors loads are refused rather than silently exposing
    /// a session contract whose cache lifecycle has not been proven. The initial server seam is
    /// hot-only: callers must not advertise restart continuation until a durable lifecycle API is
    /// wired above it.
    /// </summary>
    public bool EnableSessions { get; set; }

    /// <summary>
    /// Optional directory for durable CPU-dense session snapshots. When configured with
    /// <see cref="EnableSessions"/>, each completed server turn is persisted as an atomic manifest
    /// plus verified KV packs and can be restored by a new server process using the same model.
    /// Empty (the default) keeps sessions hot-only.
    /// </summary>
    public string? SessionStorageDirectory { get; set; }

    /// <summary>
    /// Folder of saved document caches (<c>POST /v1/caches</c>): one file per saved document, holding the model state after
    /// that document, so a later chat whose prompt starts with it resumes without re-reading it. Null (the default) puts
    /// <c>_caches</c> beside <see cref="ModelPath"/>. Mirrors <c>STINGRAY_CACHE_DIR</c>.
    /// </summary>
    public string? CacheDirectory { get; set; }

    /// <summary>
    /// Folder of document collections (<c>/v1/collections</c>): one <c>.stcol</c> file per collection, holding the chunks,
    /// their embedding vectors and the embedding model they were made with. Null (the default) puts <c>_collections</c>
    /// beside <see cref="ModelPath"/>. Mirrors <c>STINGRAY_COLLECTIONS_DIR</c>.
    /// </summary>
    public string? CollectionsDirectory { get; set; }

    /// <summary>
    /// Disk budget in GiB for all saved document caches together. A save that would exceed it is refused with 507, and no
    /// other cache is deleted to make room. Mirrors <c>STINGRAY_CACHE_MAX_GB</c>.
    /// </summary>
    public double CacheMaxGb { get; set; } = 50;

    /// <summary>
    /// Load every compatible saved document cache at startup, oldest first, so a restarted server has them ready. Set to
    /// false to load them only through <c>POST /v1/caches/{name}/load</c>. Mirrors <c>STINGRAY_CACHE_AUTOLOAD</c> (<c>0</c> disables).
    /// </summary>
    public bool CacheAutoLoad { get; set; } = true;

    /// <summary>
    /// Path to a JSON file in the common MCP client shape, <c>{"mcpServers": {"name": {"command": "...", "args": [...],
    /// "env": {...}}}}</c> or <c>{"name": {"url": "http://..."}}</c>. Each entry becomes a server-side tool source whose
    /// tools a chat request can opt into (see <see cref="ServerToolsDefault"/> and the <c>stingray_tools</c> request field).
    /// Mirrors <c>STINGRAY_MCP_CONFIG</c>. Null (the default) configures no servers.
    /// </summary>
    public string? McpConfigPath { get; set; }

    /// <summary>
    /// Server-side tools offered to requests that do not say (the request field <c>stingray_tools</c> wins when present).
    /// Empty or null (the default) is off; <c>*</c> means every configured server; otherwise a comma list of server names.
    /// Mirrors <c>STINGRAY_SERVER_TOOLS</c>.
    /// </summary>
    public string? ServerToolsDefault { get; set; }

    /// <summary>
    /// Most model turns one request may take while server tools are in use. The turn that reaches this limit is returned
    /// as the model produced it, even if it still asks for a server tool. Mirrors <c>STINGRAY_TOOL_MAX_STEPS</c>.
    /// </summary>
    public int ToolMaxSteps { get; set; } = 8;

    /// <summary>
    /// Time limit for each server-tool call, in seconds (a tool such as an approval step may wait for a person). A call that
    /// exceeds it becomes an <c>Error:</c> result the model can react to. The built-in picture tools may always take 30 minutes. Mirrors <c>STINGRAY_TOOL_TIMEOUT_SECONDS</c>.
    /// </summary>
    public int ToolTimeoutSeconds { get; set; } = 120;

    /// <summary>
    /// Longest server-tool result, in characters, that goes into the model's context; a longer result is cut and marked
    /// <c>[truncated]</c>. Mirrors <c>STINGRAY_TOOL_RESULT_MAX_CHARS</c>.
    /// </summary>
    public int ToolResultMaxChars { get; set; } = 16000;

    /// <summary>
    /// Maximum number of requests allowed to wait behind the active inference batch.
    /// Together with <see cref="MaxBatchSize"/>, this bounds the server's generation
    /// work-in-flight at <c>MaxBatchSize + MaxQueuedRequests</c>; further requests receive
    /// an immediate HTTP 429 rather than consuming an unbounded number of HTTP connections
    /// and prompt buffers. Set to <c>0</c> to disable this bounded-queue policy. An explicitly
    /// configured <see cref="MaxConcurrentRequests"/> takes precedence for backward
    /// compatibility. Defaults to 16. Mirrors
    /// <c>STINGRAY_MAX_QUEUE</c>.
    /// </summary>
    public int MaxQueuedRequests { get; set; } = 16;

    /// <summary>
    /// Maximum number of generation requests allowed in flight at once before the server
    /// fast-rejects with HTTP 429 (issue #109). <c>null</c> (default) keeps the legacy
    /// behaviour: the single-user <see cref="InferenceEngine"/> serializes overlapping
    /// requests on an internal gate, so a concurrent request silently blocks for the full
    /// duration of the in-flight one — which an agentic client (e.g. Claude Code firing
    /// near-simultaneous requests) experiences as an unbounded hang. Set to <c>1</c> to make
    /// the single-user limit explicit: overlapping requests get an immediate 429 pointing at
    /// <c>STINGRAY_MAX_BATCH</c> instead of queuing. Leave unset (or use a value matching
    /// <see cref="MaxBatchSize"/>) when running <see cref="ContinuousBatchingEngine"/>, which
    /// serves concurrency itself. Mirrors <c>STINGRAY_MAX_CONCURRENT</c>.
    /// </summary>
    public int? MaxConcurrentRequests { get; set; }

    /// <summary>
    /// Prompt tokens prefilled per batcher iteration under continuous batching
    /// (issue #183 Gap 1). Active sequences advance one decode step between chunks, so
    /// a long inbound prompt no longer freezes every in-flight generation. A positive value
    /// sets the chunk; <c>0</c> and <c>-1</c> both mean automatic (currently <c>256</c>; the legacy
    /// dequant cache is dormant). The plan cannot express "chunking off" (0 is "not specified"); a very large
    /// value has that effect. Only consulted when <see cref="MaxBatchSize"/> &gt; 1. Mirrors
    /// <c>STINGRAY_PREFILL_CHUNK</c>. Until 2026-10-31 this option, and the variable, never reached the batching engine.
    /// </summary>
    public int PrefillChunkTokens { get; set; } = -1;

    /// <summary>
    /// Legacy setting for the dequant-once BLAS weight cache (issue #189). The cache is
    /// currently dormant because normal CPU prefill uses quantized kernels and does not reach
    /// the OpenBLAS route; changing this value does not alter inference math. Mirrors
    /// <c>STINGRAY_PREFILL_DEQUANT_MB</c> for configuration compatibility.
    /// </summary>
    public long? PrefillDequantCacheMb { get; set; }

    /// <summary>
    /// KV-cache memory budget in MiB gating request admission under continuous batching
    /// (issue #183 Gap 3). Each admitted sequence reserves
    /// <c>promptTokens + max_tokens</c> worth of KV; when the next request would exceed
    /// the budget it waits in the queue instead of risking memory exhaustion.
    /// <c>0</c> = auto (half of available system RAM), negative = unlimited, positive =
    /// explicit MiB. Only consulted when <see cref="MaxBatchSize"/> &gt; 1. Mirrors
    /// <c>STINGRAY_KV_BUDGET_MB</c>.
    /// </summary>
    public long KvBudgetMb { get; set; } = 0;

    /// <summary>
    /// Retained KV-prefix cache budget in MiB for CPU continuous batching. Prefixes are exact
    /// canonical token prefixes rounded down to 16-token pages, shared copy-on-write with new
    /// requests, and evicted LRU when this budget is reached. <c>0</c> disables retention,
    /// negative is unlimited. CUDA batching currently leaves this disabled because its device KV
    /// pages do not yet support safe sharing. Mirrors <c>STINGRAY_PREFIX_CACHE_MB</c>.
    /// </summary>
    /// Unset (null, the default): automatic, 256 MiB for most models and min(4 GiB, 8% of RAM) for qwen4exp, whose
    /// retained states are about 100 MB each (recurrent state), so 256 MiB held only two conversations.
    /// For qwen4exp it also applies without batching: the single-request engine keeps that many conversations, and the
    /// system prompts they share, ready to continue.
    public long? PrefixCacheMb { get; set; }

    // ── MoE expert-cache tuning ──────────────────────────────────────────────
    //
    // These knobs only have effect on Vulkan-hybrid MoE today; the engine reads them from
    // the STINGRAY_* environment, so the loader translates the options into env vars before
    // model load. CUDA-hybrid MoE drives its own SLRU and ignores these settings.

    /// <summary>
    /// Pin the top-N hottest experts per layer after warmup. <c>null</c> = disabled
    /// (frequency-aware SLRU eviction is sufficient on its own). Mirrors
    /// <c>--moe-warmpin</c> / <c>STINGRAY_MOE_WARMPIN</c>.
    /// </summary>
    public int? MoeWarmPin { get; set; }

    /// <summary>
    /// Number of expert accesses to observe before warm-pin selects the hot set. Only
    /// meaningful when <see cref="MoeWarmPin"/> is set. Mirrors <c>--moe-warmpin-after</c>.
    /// </summary>
    public long MoeWarmPinAfter { get; set; } = 0;

    /// <summary>
    /// Next-layer predictive expert prefetch on the Vulkan path. Mirrors
    /// <c>--no-moe-predict-prefetch</c> (defaulting to <c>true</c> here — set <c>false</c>
    /// to disable, equivalent to <c>STINGRAY_MOE_PREDICT_PREFETCH=0</c>).
    /// </summary>
    public bool MoePredictPrefetch { get; set; } = true;

    /// <summary>
    /// Path to write GPU expert-cache (SLRU) hit-rate stats to on process exit. Mirrors
    /// <c>--expert-stats</c> / <c>STINGRAY_EXPERT_STATS</c>.
    /// </summary>
    public string? ExpertStatsPath { get; set; }

    /// <summary>
    /// Force all routed MoE experts onto the CPU side — the engine's all-or-nothing
    /// <c>STINGRAY_CPU_MOE</c> override, read by <see cref="CudaHybridGdnForwardPass"/> and
    /// <see cref="CudaHybridForwardPass"/> at construction. Server analogue of the CLI's
    /// <c>--cpu-moe</c> (issue #80 / #93). <c>true</c> → <c>STINGRAY_CPU_MOE=1</c> (all routed
    /// experts on CPU; e.g. the <c>Qwen3.6-35B-A3B-MTP</c> hybrid only reaches its headline
    /// decode rate this way). <c>false</c> → <c>STINGRAY_CPU_MOE=0</c> (force the on-GPU SLRU
    /// expert cache). <c>null</c> (default) writes nothing, preserving the engine's VRAM-fit
    /// auto-select and any <c>STINGRAY_CPU_MOE</c> already set in the process environment. Has
    /// effect only on the CUDA hybrid MoE paths; ignored by CPU/Vulkan and non-MoE models.
    /// </summary>
    public bool? CpuMoe { get; set; }

    /// <summary>
    /// GPU op-offload of the CPU-MoE routed prefill — the engine's <c>STINGRAY_MOE_GPU_PREFILL</c>
    /// gate, read by <see cref="CudaHybridGdnForwardPass"/> at construction. Uploads each used
    /// expert's host-resident weights to the GPU for the batched prefill matmul (like llama.cpp's
    /// op-offload) instead of running the dots on the CPU. Server analogue of the CLI's
    /// <c>--gpu-moe-prefill</c>. <b>Default ON in the engine (#390).</b> <c>true</c> →
    /// <c>STINGRAY_MOE_GPU_PREFILL=1</c>; <c>false</c> → force the CPU MoE prefill; <c>null</c>
    /// (default) writes nothing, preserving the engine default and any value already in the
    /// environment. ~+28-67% prefill with decode within noise of the CPU path: the register-in-place
    /// pin mode (<c>STINGRAY_MOE_PIN_MODE</c>, default <c>register</c>) cudaHostRegisters the expert
    /// mmap pages instead of a ~14 GB copy (no RAM duplicate, no page-cache eviction), and a token
    /// gate (<c>STINGRAY_MOE_GPU_PREFILL_MIN_TOKENS</c>, default 64) keeps tiny prefills + decode on
    /// the CPU path. Argmax-stable (the GPU runs the MoE in F32), not bit-identical to the CPU path.
    /// CUDA hybrid + CPU-MoE only; auto-falls-back to the CPU path if its scratch can't allocate.
    /// </summary>
    public bool? GpuMoePrefill { get; set; }

    // ── Speculative decoding defaults ────────────────────────────────────────

    /// <summary>
    /// Speculative decoding mode. Mirrors <c>--spec-type</c>: <c>Auto</c> enables MTP when
    /// supported; <c>None</c> forces single-token; <c>Mtp</c> requires an MTP head.
    /// Applied as a per-request default when the request doesn't override.
    /// </summary>
    public ServerSpecType SpecType { get; set; } = ServerSpecType.Auto;

    /// <summary>Max draft tokens per speculative step. Mirrors <c>--spec-draft-n-max</c>.</summary>
    public int SpecDraftNMax { get; set; } = 0;

    /// <summary>Min draft tokens per speculative step. Mirrors <c>--spec-draft-n-min</c>.</summary>
    public int SpecDraftNMin { get; set; } = 0;

    /// <summary>
    /// Minimum draft probability for probabilistic accept under MTP verification. Mirrors
    /// <c>--spec-draft-p-min</c>. <c>1.0</c> = strict argmax-match (byte-identical to no-MTP).
    /// </summary>
    public float SpecDraftPMin { get; set; } = 1f;

    // ── Per-request sampling defaults ────────────────────────────────────────

    /// <summary>
    /// Sampling parameters applied when the inbound request omits them. The HTTP request
    /// fields (e.g. OpenAI <c>temperature</c>, Anthropic <c>top_p</c>) still take precedence
    /// — these are only the fallback when the client didn't say.
    /// </summary>
    public SamplingDefaults Sampling { get; set; } = new();

    /// <summary>Shallow copy used by multi-model loading (<see cref="Models"/>) to derive one
    /// per-model options instance from the shared/global settings, then override just the fields
    /// <see cref="NamedModelOptions"/> exposes — see
    /// <c>ServiceCollectionExtensions.LoadNamedModel</c>.</summary>
    internal OpenTailStingrayServerOptions Clone() => (OpenTailStingrayServerOptions)MemberwiseClone();
}

/// <summary>GPU backend selector. String values bind from <c>appsettings.json</c>.</summary>
public enum ServerBackend
{
    /// <summary>Prefer CUDA, fall through to Vulkan, then CPU.</summary>
    Auto = 0,
    /// <summary>Force CPU; ignore <see cref="OpenTailStingrayServerOptions.NGpuLayers"/>.</summary>
    Cpu = 1,
    /// <summary>Force CUDA; error if unavailable.</summary>
    Cuda = 2,
    /// <summary>Force Vulkan; error if unavailable.</summary>
    Vulkan = 3,
}

/// <summary>Speculative-decoding type. Public mirror of the engine's <c>SpecType</c>.</summary>
public enum ServerSpecType
{
    /// <summary>Engine picks: enable MTP when the model supports it and sampling is greedy.</summary>
    Auto = 0,
    /// <summary>Disable speculative decoding.</summary>
    None = 1,
    /// <summary>MTP self-speculative decoding (errors if the model has no MTP head).</summary>
    Mtp = 2,
}

/// <summary>
/// Default sampling parameters applied when the inbound HTTP request omits them.
/// Mirrors the per-request fields the CLI surfaces via <c>--temp</c> / <c>--top-k</c> / etc.
/// </summary>
public sealed class SamplingDefaults
{
    /// <summary>Temperature. <c>0</c> = greedy. Mirrors <c>--temp</c>.</summary>
    public float Temperature { get; set; } = 1f;

    /// <summary>Top-k truncation. <c>0</c> = disabled. Mirrors <c>--top-k</c>.</summary>
    public int TopK { get; set; } = 0;

    /// <summary>Top-p (nucleus) cutoff. <c>1.0</c> = disabled. Mirrors <c>--top-p</c>.</summary>
    public float TopP { get; set; } = 1f;

    /// <summary>Min-p cutoff. <c>0</c> = disabled. Mirrors <c>--min-p</c>.</summary>
    public float MinP { get; set; } = 0f;

    /// <summary>Repetition penalty. <c>1.0</c> = disabled. Mirrors <c>--rep-penalty</c>.</summary>
    public float RepetitionPenalty { get; set; } = 1f;

    /// <summary>
    /// Cap on generated tokens when the request doesn't specify <c>max_tokens</c>.
    /// Mirrors <c>--n-predict</c>.
    /// </summary>
    public int MaxNewTokens { get => _maxNewTokens ?? 512; set => _maxNewTokens = value; }
    private int? _maxNewTokens;

    /// <summary>
    /// The same cap for a Qwen4 request with thinking on, where the thinking counts towards the reply. Default 4096. Not used
    /// when <see cref="MaxNewTokens"/> was configured, or when <see cref="KeepAnswerRoom"/> is off.
    /// </summary>
    public int ThinkingMaxNewTokens { get; set; } = 4096;

    /// <summary>The cap for a request without its own; <paramref name="longThinking"/> for a model that can think past a short reply.</summary>
    internal int ReplyLengthFor(bool longThinking) =>
        longThinking && _maxNewTokens is null ? Math.Max(ThinkingMaxNewTokens, MaxNewTokens) : MaxNewTokens;

    /// <summary>
    /// Maximum reasoning tokens before the engine forces <c>&lt;/think&gt;</c>. <c>0</c> =
    /// unlimited. Mirrors <c>--max-thinking-tokens</c>.
    /// </summary>
    public int MaxThinkingTokens { get; set; } = 0;

    /// <summary>
    /// For models that can think past the end of the reply (Qwen4): when neither the request nor
    /// <see cref="MaxThinkingTokens"/> sets a limit, end the thinking early enough to leave part of <c>max_tokens</c> for the
    /// answer. Default true. A request turns it off for itself with <c>max_thinking_tokens: 0</c>.
    /// </summary>
    public bool KeepAnswerRoom { get; set; } = true;

    /// <summary>
    /// Use the model file's own sampling defaults (<c>general.sampling.*</c>, as llama.cpp does) for every value above
    /// that is still at its built-in default. Default true; false keeps the built-in values. Request fields still win.
    /// </summary>
    public bool UseModelDefaults { get; set; } = true;

    /// <summary>
    /// Replaces each value still at its built-in default with the model's, when <see cref="UseModelDefaults"/>. A value
    /// the operator configured is kept; one configured to exactly the built-in default cannot be told apart and takes the
    /// model's. Returns a description of what changed, or null when nothing did.
    /// </summary>
    public string? ApplyModelDefaults(OpenTail.Stingray.Core.ModelSamplingDefaults? model)
    {
        if (!UseModelDefaults || model is null || model.IsEmpty) return null;
        var applied = new List<string>();
        if (model.Temperature is { } t && Temperature == 1f) { Temperature = t; applied.Add(FormattableString.Invariant($"temperature {t}")); }
        if (model.TopK is { } k && TopK == 0) { TopK = k; applied.Add(FormattableString.Invariant($"top_k {k}")); }
        if (model.TopP is { } p && TopP == 1f) { TopP = p; applied.Add(FormattableString.Invariant($"top_p {p}")); }
        if (model.MinP is { } m && MinP == 0f) { MinP = m; applied.Add(FormattableString.Invariant($"min_p {m}")); }
        if (model.RepeatPenalty is { } r && RepetitionPenalty == 1f) { RepetitionPenalty = r; applied.Add(FormattableString.Invariant($"repetition penalty {r}")); }
        return applied.Count > 0 ? string.Join(", ", applied) : null;
    }

    /// <summary>
    /// Apply these defaults to a freshly-built <see cref="SamplingParams"/>. Used by the
    /// HTTP endpoints when the request omits a field. Callers pass per-request overrides
    /// after this returns.
    /// </summary>
    internal SamplingParams ToSamplingParams() => new()
    {
        Temperature       = Temperature,
        TopK              = TopK,
        TopP              = TopP,
        MinP              = MinP,
        RepetitionPenalty = RepetitionPenalty,
        MaxNewTokens      = MaxNewTokens,
        MaxThinkingTokens = MaxThinkingTokens,
    };
}

/// <summary>
/// One named model in a multi-model deployment (see
/// <see cref="OpenTailStingrayServerOptions.Models"/>). Every field besides <see cref="Alias"/>
/// and <see cref="ModelPath"/> is a per-model override — <c>null</c> inherits the corresponding
/// top-level <see cref="OpenTailStingrayServerOptions"/> value, so a deployment that only needs
/// to vary the model file itself (the common case: same backend/context/architecture across
/// models) doesn't have to repeat every knob per entry.
/// </summary>
public sealed class NamedModelOptions
{
    /// <summary>Client-facing name, e.g. <c>"sidekick"</c>/<c>"reasoner"</c>. Matched against the
    /// OpenAI/Anthropic/Responses request's <c>model</c> field, case-insensitively. Must be
    /// unique within <see cref="OpenTailStingrayServerOptions.Models"/>.</summary>
    public required string Alias { get; set; }

    /// <summary>Path to this model's GGUF file. Same resolution rules as the top-level
    /// <see cref="OpenTailStingrayServerOptions.ModelPath"/>.</summary>
    public required string ModelPath { get; set; }

    /// <summary>Per-model override of <see cref="OpenTailStingrayServerOptions.MmprojPath"/>.
    /// <c>null</c> = no image input for this model (does not inherit the top-level value, since a
    /// projector is architecture-specific and rarely shared across different models).</summary>
    public string? MmprojPath { get; set; }

    /// <summary>Per-model override of <see cref="OpenTailStingrayServerOptions.Architecture"/>.
    /// <c>null</c> = inherit the server-wide default.</summary>
    public string? Architecture { get; set; }

    /// <summary>Per-model override of <see cref="OpenTailStingrayServerOptions.Backend"/>.
    /// <c>null</c> = inherit.</summary>
    public ServerBackend? Backend { get; set; }

    /// <summary>Per-model override of <see cref="OpenTailStingrayServerOptions.NGpuLayers"/>.
    /// <c>null</c> = inherit.</summary>
    public int? NGpuLayers { get; set; }

    /// <summary>Per-model override of <see cref="OpenTailStingrayServerOptions.ContextSize"/>.
    /// <c>null</c> = inherit.</summary>
    public int? ContextSize { get; set; }

    /// <summary>
    /// Per-model escape hatch, independent of the top-level
    /// <see cref="OpenTailStingrayServerOptions.EngineFactory"/>. The top-level factory takes no
    /// model identity — it exists for the single-model case, where there's only ever one possible
    /// model to build — so it can't tell which <see cref="NamedModelOptions"/> entry a multi-model
    /// cold load is for. Set this instead when a specific named model needs custom loading (e.g. a
    /// test's fake engine); leave it <c>null</c> to use the built-in GGUF loader with this entry's
    /// <see cref="ModelPath"/>/overrides, exactly like the top-level <c>EngineFactory</c> being
    /// unset does for the single-model path.
    /// </summary>
    public Func<IServiceProvider, LoadedEngine>? EngineFactory { get; set; }
}

/// <summary>
/// Bundle returned by <see cref="OpenTailStingrayServerOptions.EngineFactory"/> and by the
/// built-in GGUF loader. Carries the engine plus the model metadata needed to render
/// chat prompts for that specific model.
/// </summary>
/// <param name="Engine">The engine instance to register as <see cref="IInferenceEngine"/>.</param>
/// <param name="Architecture">
/// Model architecture (e.g. <c>"llama"</c>, <c>"qwen2"</c>) used to pick the hardcoded
/// chat-template fallback when <paramref name="ChatTemplate"/> is null.
/// </param>
/// <param name="ChatTemplate">
/// Compiled Jinja chat template from the model's GGUF metadata, or null when the model
/// has no <c>tokenizer.chat_template</c> key.
/// </param>
/// <param name="ToolBoundaryStopTokenIds">
/// Token IDs that mark the end of the tool-call section for this model family (Gemma 4:
/// <c>&lt;|tool_response&gt;</c>), resolved from the adapter's
/// <see cref="OpenTail.Stingray.Core.IToolCallAdapter.ToolBoundaryStopMarkers"/> against the vocab.
/// The chat endpoints add these to the stop set on tool-active requests so the model halts the
/// instant it finishes its tool calls (issue #304). Null/empty when the family needs none.
/// </param>
/// <param name="Grammar">
/// Vocabulary view used to build grammar-constrained tool-call decoders (issue #374), or null when
/// the family has no constraint support. The built-in GGUF loader always supplies one; a custom
/// <see cref="OpenTailStingrayServerOptions.EngineFactory"/> may leave it null (tool-grammar then
/// unavailable for that engine).
/// </param>
/// <param name="GpuWeightBytesExact">
/// What the execution plan expects this engine to hold on an accelerator: the weights placed there plus the KV
/// cache and scratch for the configured context (<c>InferenceEngineLoader.PlannedAcceleratorBytes</c>, the same
/// figure the model manager is given before loading). A lower bound, not an exact count. Null when the plan has no
/// placement (CPU-only) — <see cref="ModelRuntime.AcceleratorResidentBytesEstimate"/> then falls back to the file-size
/// estimate. A custom <see cref="OpenTailStingrayServerOptions.EngineFactory"/> leaves this null.
/// </param>
/// <param name="LiveAcceleratorBytes">
/// What the Vulkan backend measured as device-local memory still held by this engine's buffers, read from the loaded
/// backend when the load completes (<c>InferenceEngineLoader</c>). Not the plan's figure: <see cref="GpuWeightBytesExact"/>
/// stays the planned figure that admission uses. Null when the engine is not Vulkan-resident (CPU, and CUDA, which is
/// not measured) or a custom <see cref="OpenTailStingrayServerOptions.EngineFactory"/> does not set it.
/// </param>
public sealed record LoadedEngine(
    IInferenceEngine Engine,
    string Architecture,
    OpenTail.Stingray.Core.JinjaChatTemplate? ChatTemplate,
    IReadOnlyList<int>? ToolBoundaryStopTokenIds = null,
    OpenTail.Stingray.Core.Grammar.GrammarVocabulary? Grammar = null,
    OpenTail.Stingray.Core.ITokenizer? Tokenizer = null,
    OpenTail.Stingray.Sessions.HotSessionRuntime? SessionRuntime = null,
    OpenTail.Stingray.Sessions.ColdSessionRuntime? ColdSessionRuntime = null,
    OpenTail.Stingray.Engine.CpuBatchedPrefillCapability? CpuBatchedPrefill = null,
    ServerRuntimeResolution? RuntimeResolution = null,
    long? GpuWeightBytesExact = null,
    OpenTail.Stingray.Engine.Runtime.RuntimeInstance? Instance = null,
    long? LiveAcceleratorBytes = null,
    OpenTail.Stingray.Core.ModelSamplingDefaults? ModelSampling = null);
