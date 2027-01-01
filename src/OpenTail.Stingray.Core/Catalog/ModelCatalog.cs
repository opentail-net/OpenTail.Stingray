namespace OpenTail.Stingray.Core.Catalog;

/// <summary>One file of a catalog entry: where it lives on Hugging Face and what it must hash to.</summary>
/// <param name="Repo">Hugging Face repo id, e.g. <c>Qwen/Qwen2.5-0.5B-Instruct-GGUF</c>.</param>
/// <param name="Revision">Full 40-character commit the file is pinned to, never a branch name: a floating <c>main</c> can change under a pinned SHA-256.</param>
/// <param name="RepoPath">Path of the file inside the repo (may contain folders).</param>
/// <param name="Sha256">Lower-case hex SHA-256 of the file, as the HF tree API reports it for LFS files.</param>
/// <param name="Size">Exact size in bytes.</param>
public sealed record CatalogFile(string Repo, string Revision, string RepoPath, string Sha256, long Size)
{
    /// <summary>The file's own name (the last path segment).</summary>
    public string FileName => RepoPath[(RepoPath.LastIndexOf('/') + 1)..];

    /// <summary>
    /// The model's own folder in the model home, for a model whose files have the names that every model uses (<c>config.json</c>). Its files keep their
    /// places in it. Without one a file lies in the model home itself.
    /// </summary>
    public string? Folder { get; init; }

    /// <summary>Where the file is stored in the model home, with <c>/</c> between folders.</summary>
    public string LocalPath => Folder is null ? FileName : $"{Folder}/{RepoPath}";

    /// <summary>Server root; only tests point it elsewhere.</summary>
    internal string BaseUrl { get; init; } = "https://huggingface.co";

    /// <summary>Direct download URL, at the pinned <see cref="Revision"/>.</summary>
    public string Url => $"{BaseUrl}/{Repo}/resolve/{Revision}/{RepoPath}?download=true";
}

/// <summary>
/// One ready-to-use bundle: every file a task command needs, with the evidence that it works.
/// </summary>
/// <param name="Id">Short stable id, e.g. <c>qwen2.5-0.5b</c>.</param>
/// <param name="Task">The task it serves (<see cref="ModelCatalog.Tasks"/>).</param>
/// <param name="Why">One user-level line: why pick this one.</param>
/// <param name="Files">All files of the bundle; the first one is what task commands are pointed at.</param>
/// <param name="Licence">Licence summary, with any caveat a user must read before use.</param>
/// <param name="LicenceNeedsConsent">True when the licence is not plainly permissive: setup asks even with <c>--yes</c> unless <c>--accept-licence</c> is given.</param>
/// <param name="Hardware">RAM / GPU needs.</param>
/// <param name="Speed">A measured speed note, with the machine it was measured on.</param>
/// <param name="Evidence">Where the proof that these exact files work lives (test, sample, status row).</param>
/// <param name="RunTemplate">Command that uses the bundle; <c>{0}</c> is replaced by the main file's local path.</param>
/// <param name="FamilyId">Entries sharing a family id are the same model line at different sizes or quantisations; a fallback never leaves the family.</param>
/// <param name="Qualifications">What was actually checked, structured so code can read it (the free-text <paramref name="Evidence"/> stays for humans).</param>
/// <param name="Engine">For speak entries: which synthesis engine reads the files (<c>piper</c>, <c>kokoro</c>). For transcribe entries: <c>parakeet</c>, <c>cohere</c>, or null for Whisper. Null for chat.</param>
public sealed record CatalogEntry(
    string Id,
    string Task,
    string Why,
    IReadOnlyList<CatalogFile> Files,
    string Licence,
    bool LicenceNeedsConsent,
    string Hardware,
    string Speed,
    string Evidence,
    string RunTemplate,
    string? FamilyId = null,
    IReadOnlyList<CatalogQualification>? Qualifications = null,
    string? Engine = null)
{
    /// <summary>What was qualified for this bundle (never null). Empty means unqualified: shown as such, never as known-good.</summary>
    public IReadOnlyList<CatalogQualification> Checked => Qualifications ?? [];

    /// <summary>The qualification for a backend and capability (e.g. <c>cpu</c>, <c>chat</c>), or null when none was recorded.</summary>
    public CatalogQualification? QualificationFor(string backend, string capability) =>
        Checked.FirstOrDefault(q => q.Backend.Equals(backend, StringComparison.OrdinalIgnoreCase) && q.Capability.Equals(capability, StringComparison.OrdinalIgnoreCase));

    /// <summary>Total download size in bytes.</summary>
    public long TotalSize => Files.Sum(f => f.Size);

    /// <summary>The file task commands are pointed at.</summary>
    public CatalogFile MainFile => Files[0];

    /// <summary>The run command for a bundle installed under <paramref name="home"/>.</summary>
    public string RunCommand(ModelHome home) => RunTemplate.Contains("{0}")
        ? string.Format(System.Globalization.CultureInfo.InvariantCulture, RunTemplate, Quote(home.PathOf(MainFile)))
        : RunTemplate;

    private static string Quote(string path) => path.Contains(' ') ? $"\"{path}\"" : path;
}

/// <summary>
/// The recommended model per task: a small, curated list, not the coverage list (that is
/// <c>docs/STATUS.md</c>; anything else still works through <c>pull -r</c> / <c>-m</c>).
///
/// <para>Rules for adding an entry (<c>docs/3-product-and-runtime/2026-10-09-public-developer-surface-and-front-door-plan.md (front-door design section)</c>):
/// a public source with the SHA-256 Hugging Face reports, a green status row, and a test or
/// compiled sample that ran on those exact files. One default per task (the first entry for that
/// task), at most three alternatives, each justified by a user-level reason.</para>
///
/// <para>A static C# table rather than an embedded JSON file: it needs no serializer, so it stays
/// NativeAOT/trim safe, and a typo is a compile error.</para>
/// </summary>
public static class ModelCatalog
{
    /// <summary>Tasks in display order.</summary>
    public static readonly IReadOnlyList<string> Tasks = ["chat", "speak", "transcribe"];

    /// <summary>All entries. The first entry for each task is that task's default.</summary>
    public static readonly IReadOnlyList<CatalogEntry> Entries =
    [
        // sha256 values: HF tree API lfs.oid (2026-09-28), matching the files the README quick start and
        // samples/QuickStart ran on. Revisions: the repo head on 2026-10-03; for each file the X-Linked-ETag (LFS
        // sha256) and Content-Length served at that commit were re-checked against the values here.
        new(
            Id: "qwen2.5-0.5b",
            Task: "chat",
            Why: "Small and quick; a first chat model that runs on any CPU.",
            Files:
            [
                new("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67", "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                    "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", 491_400_032),
            ],
            Licence: "Apache-2.0",
            LicenceNeedsConsent: false,
            Hardware: "about 1 GB RAM, CPU only",
            Speed: "about 62-75 tokens/s decode (128 tokens, 5 runs) on a Ryzen 7 5700G CPU (2026-10-10)",
            Evidence: "README quick start, samples/QuickStart; llama.cpp golden Exact 32/32 (2026-10-09)",
            RunTemplate: "stingray chat",
            FamilyId: "qwen2.5-instruct",
            Qualifications: [Cpu("qwen2.5-0.5b", "Exact, 32/32 tokens")]),

        new(
            Id: "qwen2.5-1.5b",
            Task: "chat",
            Why: "Better reasoning and instruction following while staying under 2 GB download.",
            Files:
            [
                new("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                    "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e", 1_117_320_736),
            ],
            Licence: "Apache-2.0",
            LicenceNeedsConsent: false,
            Hardware: "about 2.5 GiB RAM, CPU only",
            Speed: "about 33 tokens/s decode on a Ryzen 7 5700G CPU (one golden run, 2026-10-09)",
            Evidence: "llama.cpp golden NearTie 31/32 (2026-10-09); scout pretest stages 0-3 passed 2026-10-09",
            RunTemplate: "stingray chat",
            FamilyId: "qwen2.5-instruct",
            Qualifications: [Cpu("qwen2.5-1.5b", "NearTie, 31/32 tokens")]),

        new(
            Id: "qwen2.5-7b",
            Task: "chat",
            Why: "Full 7B capability for complex reasoning and coding; sharded into two files.",
            Files:
            [
                new("Qwen/Qwen2.5-7B-Instruct-GGUF", "bb5d59e06d9551d752d08b292a50eb208b07ab1f", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
                    "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db", 3_993_201_344),
                new("Qwen/Qwen2.5-7B-Instruct-GGUF", "bb5d59e06d9551d752d08b292a50eb208b07ab1f", "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
                    "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a", 689_872_288),
            ],
            Licence: "Apache-2.0",
            LicenceNeedsConsent: false,
            Hardware: "about 9 GiB RAM, CPU only",
            Speed: "about 8 tokens/s decode on a Ryzen 7 5700G CPU (one golden run, 2026-10-09)",
            Evidence: "llama.cpp golden NearTie 31/32 (2026-10-09); scout pretest stages 0-3 passed 2026-10-09",
            RunTemplate: "stingray chat",
            FamilyId: "qwen2.5-instruct",
            Qualifications: [Cpu("qwen2.5-7b", "NearTie, 31/32 tokens")]),

        new(
            Id: "kokoro-82m",
            Task: "speak",
            Why: "Small (82M parameters, 142 MB) natural US English voice under a permissive licence; the default.",
            Files:
            [
                // Both files go flat into the model home: Kokoro finds its voice as kokoro-voice-<voice>.gguf beside the model, and silently
                // falls back to a garbled placeholder style vector when that file is missing, so the bundle always carries af_heart.
                new("cstr/kokoro-82m-GGUF", "ab19534a3b5cc12bc2741478e9790eadb328654a", "kokoro-82m-q8_0.gguf",
                    "3c8b60064b287a10abd35396a59c9981675c618db8bc91bd290db63f55eb492d", 141_322_336),
                new("cstr/kokoro-voices-GGUF", "1c98db113c69e3feef9644cf0aaec5c0bea02a8e", "kokoro-voice-af_heart.gguf",
                    "14463a5a5204a16a382b2da87b4b0206fcda225b44b7c4627999eb527f49c018", 522_784),
            ],
            Licence: "Apache-2.0 (the Hexgrad Kokoro-82M weights; the two GGUF repositories above carry the same Apache-2.0 tag)",
            LicenceNeedsConsent: false,
            Hardware: "about 1.1 GB RAM, CPU only (measured peak 1.08 GB, 2026-11-05; the model is 142 MB on disk)",
            Speed: "8.9 s of audio in 9.5 s on a Ryzen 7 5700G CPU (3 runs, 2026-11-05; 1.07x real time, so slower than real time on this CPU)",
            Evidence: "KokoroRealWeightsTests ran on these exact files (2026-11-03)",
            RunTemplate: "stingray speak \"Hello from Stingray.\"",
            Engine: "kokoro"),
        new(
            Id: "piper-lessac",
            Task: "speak",
            Why: "Smaller (60 MB) and quicker than Kokoro, but the voice is research-use only.",
            Files:
            [
                new("rhasspy/piper-voices", "c10ece1aade47bb51c153c893d14e5bf8e5b7117", "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                    "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f", 63_201_294),
                // Not an LFS file; hashed from the downloaded file (2026-09-28).
                new("rhasspy/piper-voices", "c10ece1aade47bb51c153c893d14e5bf8e5b7117", "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                    "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0", 4_885),
            ],
            Licence: "RESEARCH USE ONLY for the voice: the Lessac Blizzard 2013 data it was trained on forbids commercial use "
                + "and redistribution. The Piper code is MIT. Full terms: "
                + "https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html",
            LicenceNeedsConsent: true,
            Hardware: "about 600 MB RAM, CPU only (measured peak 484-525 MB over 3 runs, 2026-11-05)",
            Speed: "2.9 s of audio in 1.1-1.35 s on a Ryzen 7 5700G CPU (2026-09-28)",
            Evidence: "README 'Speak and listen'",
            RunTemplate: "stingray speak \"Hello from Stingray.\" -m piper-lessac",
            Engine: "piper"),

        new(
            Id: "phonon-31m-en",
            Task: "speak",
            Why: "A compact English voice model that rendered a 5.6-second sample in about one second through Stingray's C# wrapper on a Ryzen 7 5700G CPU.",
            Files:
            [
                new("gradium/phonon-31m-en", "a924866d9e6e2ad91fc3c797d3ef28587f021026", "model.q8.gguf",
                    "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae", 64_512_352),
                new("gradium/phonon-31m-en", "a924866d9e6e2ad91fc3c797d3ef28587f021026", "config.json",
                    "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85", 4_634),
                new("gradium/phonon-31m-en", "a924866d9e6e2ad91fc3c797d3ef28587f021026", "tokenizer.json",
                    "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936", 277_967),
                new("gradium/phonon-31m-en", "a924866d9e6e2ad91fc3c797d3ef28587f021026", "default-voice.safetensors",
                    "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a", 256_136),
            ],
            Licence: "Apache-2.0 for Phonon 31M English weights; runtime code is MIT OR Apache-2.0",
            LicenceNeedsConsent: false,
            Hardware: "about 65 MB of Q8 weights, CPU only; process peak RAM not measured",
            Speed: "5.60 s of audio in 1.04 s total on a Ryzen 7 5700G CPU (one x86-64-v3 C# interop run, 2026-12-27)",
            Evidence: "Local Phonon C# interop smoke on the exact pinned files (2026-12-27); subjective quality review pending",
            RunTemplate: "stingray tts --text \"Hello from Stingray.\" --engine phonon --model {0}",
            Engine: "phonon"),

        new(
            Id: "whisper-base",
            Task: "transcribe",
            Why: "Accurate multilingual transcription at a small size.",
            Files:
            [
                new("ggerganov/whisper.cpp", "5359861c739e955e79d9a303bcbc70fb988958b1", "ggml-base.bin",
                    "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe", 147_951_465),
            ],
            Licence: "MIT",
            LicenceNeedsConsent: false,
            Hardware: "about 600 MB RAM, CPU only (measured peak 521-590 MB over 3 runs, 2026-11-05)",
            Speed: "a 2.9 s clip in 1.0-1.5 s on a Ryzen 7 5700G CPU (2026-09-28)",
            Evidence: "README 'Speak and listen' (word-exact round trip of the Piper sample)",
            RunTemplate: "stingray transcribe <audio.wav>"),

        // The revision is the repo head on 2026-12-22; the sha256 is that of the file the figures below were measured with.
        new(
            Id: "parakeet-v3",
            Task: "transcribe",
            Why: "Quicker on short clips and more accurate than whisper-base, in 25 European languages. It does not translate.",
            Files:
            [
                new("cstr/parakeet-tdt-0.6b-v3-GGUF", "dff69b0e675921ffd5a6133f5fbe2aac690d3ec3", "parakeet-tdt-0.6b-v3-q4_k.gguf",
                    "addef407ab841eef45739e78920fd8c00e63f78eaa823c490e600e0ab58080a1", 417_894_912),
            ],
            Licence: "CC-BY-4.0 (credit NVIDIA when you pass the model on)",
            LicenceNeedsConsent: true,
            Hardware: "about 1.2 GB RAM, CPU only (measured peak 1,190 MB, one run on a 2.4 s clip, 2026-12-22)",
            Speed: "clips of 2 to 4 s in 0.3-0.45 s, a 14 s clip in 1.6-1.8 s on a Ryzen 7 5700G CPU, 6 threads (2026-12-22)",
            Evidence: "docs/STATUS.md, Parakeet TDT 0.6B v3: 13 clips in four languages against their published text",
            RunTemplate: "stingray transcribe <audio.wav> -m parakeet-v3",
            Engine: "parakeet"),

        // The sha256 is that of the file the figures below were measured with.
        new(
            Id: "phonon-2",
            Task: "transcribe",
            Why: "English. As accurate as parakeet-v3 on our recordings or better, and it takes a list of names and terms to spell your way (--words). It does not translate.",
            Files: [new("cstr/phonon2-GGUF", "3ed3e6ad6e7ce63affffeede37328ff756efaa2f", "phonon2-q8_0.gguf", "a8c4a874195b83604ceb5d87c0e9b5ddf641ef1d5ec2d8e1ca2a040d25b2563a", 674_342_560)],
            Licence: "CC-BY-4.0 (credit Fermion Research when you pass the model on)",
            LicenceNeedsConsent: true,
            Hardware: "about 2 GB RAM, CPU only (measured peak 1.9 GB on an 11-minute recording, 2027-01-01)",
            Speed: "an 8-minute recording in 37 s and one of 11 minutes in 55 s on a Ryzen 7 5700G CPU (2027-01-01)",
            Evidence: "docs/STATUS.md, Phonon-2",
            RunTemplate: "stingray transcribe <audio.wav> -m phonon-2",
            Engine: "parakeet"),

        // The revision is the repo head on 2027-01-01; the checksums are those of the files that the tests ran on.
        new(
            Id: "cohere-transcribe-2-nano",
            Task: "transcribe",
            Why: "Fewer wrong words than parakeet-v3 and whisper-base on our 11-minute English meeting, with a time for every word. 14 languages. It does not translate.",
            Files:
            [
                CohereNano("model.safetensors", "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14", 912_147_414),
                CohereNano("config.json", "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95", 1_936),
                CohereNano("processor_config.json", "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773", 1_187),
                CohereNano("tokenizer.json", "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5", 1_816_684),
                CohereNano("alignment_tokenizer/tokenizer.json", "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587", 1_639_617),
            ],
            Licence: "Apache-2.0",
            LicenceNeedsConsent: false,
            Hardware: "about 2 GB RAM, CPU only (measured peak 1.2 GB on a 26 s clip, 1.8 GB on an 11-minute recording, 2027-01-01)",
            Speed: "a 26 s clip in 1.5 s, an 11-minute recording in 31-33 s on a Ryzen 7 5700G CPU (2027-01-01, other programs running)",
            Evidence: "docs/STATUS.md, Cohere Transcribe 2 Nano: the makers' 28 clips give exactly their text and word times",
            RunTemplate: "stingray transcribe <audio.wav> -m cohere-transcribe-2-nano",
            Qualifications: [new("cpu", "transcribe", "tests/OpenTail.Stingray.Tests.Audio/Fixtures/CohereTranscribe/reference-en.json", "Exact, 102 of 102 tokens and 62 of 62 word times on two clips", "2027-01-01", "audio.cpp 4b3ff2cc")],
            Engine: "cohere"),
    ];

    private static CatalogFile CohereNano(string path, string sha256, long size) =>
        new("CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0", path, sha256, size) { Folder = "cohere-transcribe-2-nano" };

    private static CatalogQualification Cpu(string golden, string result) => new("cpu", "chat",
        $"tests/OpenTail.Stingray.Tests.ForwardPass/Goldens/{golden}.golden.json", result, "2026-10-09", "llama-server 10306 (6b5c2efb4)");

    /// <summary>
    /// Smaller entries of the same model family that were qualified for <paramref name="backend"/> and this entry's task, largest first.
    /// A fallback never leaves the family and never offers an unqualified look-alike.
    /// </summary>
    public static IEnumerable<CatalogEntry> SmallerQualifiedAlternatives(CatalogEntry entry, string backend = "cpu") =>
        entry.FamilyId is null
            ? []
            : Entries
                .Where(e => !ReferenceEquals(e, entry) && e.Task == entry.Task && e.FamilyId == entry.FamilyId
                    && e.TotalSize < entry.TotalSize && e.QualificationFor(backend, e.Task) is not null)
                .OrderByDescending(e => e.TotalSize);

    /// <summary>Finds an entry by id, or the default entry for a task name. Case-insensitive.</summary>
    public static CatalogEntry? Find(string idOrTask)
    {
        foreach (var e in Entries)
            if (e.Id.Equals(idOrTask, StringComparison.OrdinalIgnoreCase)) return e;
        return DefaultFor(idOrTask);
    }

    /// <summary>The default entry for a task, or null for an unknown task.</summary>
    public static CatalogEntry? DefaultFor(string task)
    {
        foreach (var e in Entries)
            if (e.Task.Equals(task, StringComparison.OrdinalIgnoreCase)) return e;
        return null;
    }

    /// <summary>All entries for a task, default first.</summary>
    public static IEnumerable<CatalogEntry> ForTask(string task) =>
        Entries.Where(e => e.Task.Equals(task, StringComparison.OrdinalIgnoreCase));
}

/// <summary>
/// One scoped claim: on <paramref name="Backend"/>, for <paramref name="Capability"/>, these exact files reproduced a reference.
/// It says nothing about other backends, capabilities, contexts or prompts.
/// </summary>
/// <param name="Backend">Where it ran: <c>cpu</c>.</param>
/// <param name="Capability">What was exercised: <c>chat</c>.</param>
/// <param name="Golden">Repo-relative path of the recorded llama.cpp golden; a test fails when it is missing or pins different files.</param>
/// <param name="Result">The verdict in words, e.g. <c>Exact, 32/32 tokens</c>.</param>
/// <param name="Date">ISO date of the run.</param>
/// <param name="Engine">Reference engine and build the golden was captured with.</param>
public sealed record CatalogQualification(string Backend, string Capability, string Golden, string Result, string Date, string Engine);
