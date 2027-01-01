using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Chatterbox;
using OpenTail.Stingray.Audio.CosyVoice;
using OpenTail.Stingray.Audio.F5TTS;
using OpenTail.Stingray.Audio.FishSpeech;
using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.MeloTTS;
using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Audio.Dia;
using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Audio.OmniVoice;
using OpenTail.Stingray.Audio.MmsTts;
using OpenTail.Stingray.Audio.Orpheus;
using OpenTail.Stingray.Audio.Parler;
using OpenTail.Stingray.Audio.Piper;
using OpenTail.Stingray.Audio.QwenTTS;
using OpenTail.Stingray.Audio.VoxCpm2;
using OpenTail.Stingray.Audio.NeuTts;
using OpenTail.Stingray.Audio.NeuTtsMini;
using OpenTail.Stingray.Audio.MossTts;
using OpenTail.Stingray.Audio.HiggsAudio;
using OpenTail.Stingray.Audio.VibeVoice;
using OpenTail.Stingray.Audio.Xtts;
using OpenTail.Stingray.Audio.Phonon;
using OpenTail.Stingray.Audio.Zonos;
using OpenTail.Stingray.Audio.Supertonic;

namespace OpenTail.Stingray.Cli;

public sealed class TtsCommand : Command<TtsCommand.Settings>
{
    public sealed class Settings : CommandSettings
    {
        [CommandOption("-t|-p|--text|--prompt <TEXT>")]
        [Description("Input text to synthesize into speech audio.")]
        public string? Text { get; init; }

        [CommandOption("-e|--engine <ENGINE>")]
        [Description("TTS engine: kokoro (default), piper, phonon, f5tts, chatterbox, melo, cosyvoice, parler, qwentts, fishspeech, orpheus, mms, xtts, omnivoice, bark, dia, kyutai, voxcpm2, neutts, moss, higgs, vibevoice, zonos, supertonic, maya1, kitten, neutts-mini, kale.")]
        public string Engine { get; init; } = "kokoro";

        [CommandOption("-v|--voice <VOICE>")]
        [Description("Voice preset (e.g. af_heart, af_bella, resemble_default, EN-US, EN-BR, ZH). Default: af_heart for kokoro and default for phonon. For parler, omnivoice, voxcpm2 and maya1 the text is a description of the voice instead. For neutts a speaker, a mood or both (paul happy). For higgs a manner (whispering, elation, speed_slow). For bark en_speaker_0 to en_speaker_9. For kitten Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki or Leo (default). For neutts-mini amelia (default) or oscar. For vibevoice the first speaker's built-in voice, or random. For supertonic F1 to F5 and M1 to M5.")]
        public string? Voice { get; init; }

        [CommandOption("-s|--speed <SPEED>")]
        [Description("Speech generation speed multiplier. Default: 1.0.")]
        public float Speed { get; init; } = 1.0f;

        [CommandOption("-o|--output <PATH>")]
        [Description("Output destination path (.wav). Default: speech.wav.")]
        public string OutputPath { get; init; } = "speech.wav";

        [CommandOption("-m|--model <PATH>")]
        [Description("Custom model checkpoint path (.gguf, .onnx, or .safetensors).")]
        public string? ModelPath { get; init; }

        [CommandOption("--voices-dir <PATH>")]
        [Description("Kokoro voice directory containing .bin / .gguf voice vectors.")]
        public string? VoicesDir { get; init; }

        [CommandOption("--ref-audio <PATH>")]
        [Description("A clip (.wav) of the voice to copy (f5tts, voxcpm2, moss, higgs, vibevoice, zonos, cosyvoice, xtts, and the original chatterbox).")]
        public string? ReferenceAudioPath { get; init; }

        [CommandOption("--ref-text <TEXT>")]
        [Description("The words spoken in that clip. f5tts needs them; voxcpm2 copies more closely with them.")]
        public string? ReferenceText { get; init; }

        [CommandOption("--language <CODE>")]
        [Description("The language of the text, for the original Chatterbox: ar, da, de, el, en (default), es, fi, fr, he, hi, it, ja, ko, ms, nl, no, pl, pt, ru, sv, sw, tr or zh.")]
        public string? Language { get; init; }

        [CommandOption("--cosy-flow <PATH>")]
        [Description("CosyVoice 2 flow safetensors.")]
        public string? CosyFlowPath { get; init; }

        [CommandOption("--cosy-hift <PATH>")]
        [Description("CosyVoice 2 HiFT safetensors.")]
        public string? CosyHiftPath { get; init; }

        [CommandOption("--cosy-campplus <PATH>")]
        [Description("CosyVoice 2 speaker encoder ONNX for reference audio.")]
        public string? CosyCampplusPath { get; init; }

        [CommandOption("--cosy-speech-tokenizer <PATH>")]
        [Description("CosyVoice 2 speech tokenizer ONNX for reference audio.")]
        public string? CosySpeechTokenizerPath { get; init; }

        [CommandOption("--vocab <PATH>")]
        [Description("Custom vocabulary / token file path (F5-TTS vocab.txt).")]
        public string? VocabPath { get; init; }

        [CommandOption("--tokenizer <PATH>")]
        [Description("Companion file for engines that need one: Parler-TTS (tokenizer.json), Fish Speech (a tokenizer folder), or Dia (the DAC codec .safetensors, such as parler-tts-mini-v1.safetensors).")]
        public string? TokenizerPath { get; init; }

        [CommandOption("--nfe <NFE>")]
        [Description("Steps of the f5tts engine: 5, 6, 7, 10, 12 or 16 use its short schedules, more steps take longer. Default: 16. Also the steps of voxcpm2, default 10, of vibevoice, default 10, and of supertonic, default 8.")]
        public int? Nfe { get; init; }

        [CommandOption("--seed <N>")]
        [Description("RNG seed for engines that sample (fishspeech, parler, qwentts, xtts, mms, cosyvoice, omnivoice, bark, dia, kyutai, voxcpm2, neutts, moss, higgs, vibevoice, zonos, supertonic, piper, melo, chatterbox, orpheus, f5tts, maya1) so two runs are comparable. Default: each engine's own default (fishspeech, xtts, mms, piper, melo and chatterbox are random). Other engines ignore it.")]
        public int? Seed { get; init; }

        [CommandOption("--temperature <VALUE>")]
        [Description("Phonon flow noise variance. Zero disables noise; runtime default is 0.3.")]
        public float? Temperature { get; init; }

        [CommandOption("--duration-delta <VALUE>")]
        [Description("Phonon speaking-rate conditioning. Negative is faster, positive slower. Try -0.3 or 0.3.")]
        public float? DurationDelta { get; init; }

        [CommandOption("--phonon-cfg <VALUE>")]
        [Description("Phonon classifier-free guidance coefficient. 1 disables guidance.")]
        public float? PhononCfg { get; init; }

        [CommandOption("--phonon-chunk-tokens <N>")]
        [Description("Maximum text tokens per Phonon synthesis chunk.")]
        public int? PhononChunkTokens { get; init; }

        [CommandOption("--phonon-normalize <MODE>")]
        [Description("Phonon text normalization: en (default) or none.")]
        public string? PhononNormalize { get; init; }

        [CommandOption("--phonon-voice-file <PATH>")]
        [Description("Register a compatible Phonon voice safetensors file. Use --voice to name it.")]
        public string? PhononVoiceFile { get; init; }

        [CommandOption("--phonon-eos <VALUE>")]
        [Description("Phonon end-of-speech logit threshold.")]
        public float? PhononEos { get; init; }
        [CommandOption("--phonon-flow-steps <N>")]
        [Description("Phonon flow decoding steps, 1 to 16. Default is the checkpoint setting.")]
        public int? PhononFlowSteps { get; init; }
        [CommandOption("--phonon-min-frames <N>")]
        [Description("Ignore end-of-speech until this many frames per chunk.")]
        public int? PhononMinFrames { get; init; }
        [CommandOption("--phonon-max-frames <N>")]
        [Description("Maximum generated audio frames per chunk.")]
        public int? PhononMaxFrames { get; init; }
        [CommandOption("--phonon-no-sampling")]
        [Description("Start the Phonon flow from zero noise.")]
        public bool PhononNoSampling { get; init; }
        [CommandOption("--phonon-inline-decode")]
        [Description("Decode Phonon audio on the synthesis thread.")]
        public bool PhononInlineDecode { get; init; }

        [CommandOption("-g|--gpu|--backend <BACKEND>")]
        [Description("Compute backend: auto (default), vulkan, or cpu.")]
        public string Backend { get; init; } = "auto";
    }

    // Default checkpoint locations, searched when --model is not given. Preference order matters: for Fish Speech the
    // Q8_0 file comes first because its Fast-AR stage is essentially the original model while Q4_K_M is a materially
    // different distribution (docs/1-correctness/08, 2026-10-01).
    // The model home is where 'stingray setup' and the server keep the installed Kokoro: it is searched after the working folder.
    private static readonly ModelSearch KokoroSearch = new("Kokoro", "a Kokoro .gguf checkpoint", "models/kokoro-82m-q8_0.gguf",
        ["models/kokoro-82m-q8_0.gguf", "models/kokoro-82m.gguf",
         Path.Combine(OpenTail.Stingray.Core.Catalog.ModelHome.DefaultRoot(), "kokoro-82m-q8_0.gguf")]);
    private static readonly ModelSearch PhononSearch = new("Phonon 31M", "a Phonon model.q8.gguf checkpoint", "models/model.q8.gguf",
        ["models/model.q8.gguf", Path.Combine(OpenTail.Stingray.Core.Catalog.ModelHome.DefaultRoot(), "model.q8.gguf")]);
    private static readonly ModelSearch ChatterboxSearch = new("Chatterbox", "a Chatterbox T3 .gguf checkpoint", "models/chatterbox-turbo-t3-q4_k.gguf",
        ["models/chatterbox-turbo-t3-q4_k.gguf", "models/chatterbox-turbo-t3.gguf", "models/chatterbox_t3.gguf"]);
    private static readonly ModelSearch CosyVoiceSearch = new("CosyVoice3", "a CosyVoice .gguf checkpoint", "models/cosyvoice3/CosyVoice3-2512_F16.gguf",
        ["models/cosyvoice3/CosyVoice3-2512_F16.gguf", "models/cosyvoice3/CosyVoice3-2512.gguf"]);
    private static readonly ModelSearch ParlerSearch = new("Parler-TTS", "a Parler .safetensors or .gguf checkpoint", "models/parler-tts-mini-v1.safetensors",
        ["models/parler-tts-mini-v1.safetensors", "models/parler-tts-mini-v1-Q8_0.gguf", "models/Parler_TTS_mini.gguf"]);
    private static readonly ModelSearch QwenTtsSearch = new("Qwen-Talker", "a QwenTalker .gguf checkpoint", "models/qwen-talker-0.6b-base-Q8_0.gguf",
        ["models/qwen-talker-0.6b-base-Q8_0.gguf", "models/qwen-talker-0.6b.gguf"]);
    private static readonly ModelSearch FishSpeechSearch = new("Fish-Speech (S2-Pro)", "an s2-pro .gguf checkpoint", "models/s2-pro-q8_0.gguf",
        ["models/s2-pro-q8_0.gguf", "models/s2-pro-q4_k_m.gguf"]);
    private static readonly ModelSearch OrpheusSearch = new("Orpheus", "an Orpheus .gguf checkpoint", "models/orpheus-3b-0.1-ft.Q4_K_M.gguf",
        ["models/orpheus-3b-0.1-ft.Q4_K_M.gguf", "models/orpheus-3b.gguf"]);

    private static readonly ModelSearch Maya1Search = new("Maya1", "a Maya1 .gguf checkpoint", "models/maya1-q4_k_m.gguf",
        ["models/maya1-q4_k_m.gguf", "models/maya1/maya1-q4_k_m.gguf", "models/maya1-q8_0.gguf"]);

    private static readonly ModelSearch KaleSearch = new("Kale TTS 1 Base", "kale-tts-1-base.pth with its voices folder beside it", "models/kale-tts-1-base/kale-tts-1-base.pth",
        ["models/kale-tts-1-base/kale-tts-1-base.pth", "models/kale-tts-1-base.pth"]);
    private static readonly ModelSearch NeuTtsMiniSearch = new("NeuTTS Mini 1", "the packed NeuTTS Mini 1 .gguf checkpoint", "models/neutts-mini-1-q8_0.gguf",
        ["models/neutts-mini-1-q8_0.gguf", "models/neutts-mini-1/neutts-mini-1-q8_0.gguf"]);
    private static readonly ModelSearch KittenSearch = new("Kitten TTS Mini", "the packed Kitten TTS .gguf checkpoint", "models/kitten-tts-mini-0.8-orig.gguf",
        ["models/kitten-tts-mini-0.8-orig.gguf", "models/kitten-tts-mini-0.8/kitten-tts-mini-0.8-orig.gguf"]);
    private static readonly ModelSearch VoxCpm2Search = new("VoxCPM2", "the packed VoxCPM2 .gguf checkpoint", "models/voxcpm2-q8_0.gguf",
        ["models/voxcpm2-q8_0.gguf", "models/voxcpm2/VoxCPM2-GGUF/voxcpm2-q8_0.gguf"]);
    private static readonly ModelSearch NeuTtsSearch = new("NeuTTS", "the packed NeuTTS 2E .gguf checkpoint", "models/neutts-2e-orig.gguf",
        ["models/neutts-2e-orig.gguf", "models/neutts/NeuTTS-2E-GGUF/neutts-2e-orig.gguf"]);
    private static readonly ModelSearch MossSearch = new("MOSS-TTS-Nano", "the packed MOSS-TTS-Nano .gguf checkpoint", "models/moss-tts-nano-100m-q8_0.gguf",
        ["models/moss-tts-nano-100m-q8_0.gguf", "models/moss-tts-nano/MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf"]);
    private static readonly ModelSearch HiggsSearch = new("Higgs Audio v3 TTS", "the packed Higgs Audio .gguf checkpoint", "models/higgs-audio-v3-tts-4b-q8_0.gguf",
        ["models/higgs-audio-v3-tts-4b-q8_0.gguf", "models/higgs_audio_tts/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf"]);
    private static readonly ModelSearch VibeVoiceSearch = new("VibeVoice", "the packed VibeVoice .gguf checkpoint", "models/vibevoice-1.5b-q8_0.gguf",
        ["models/vibevoice-1.5b-q8_0.gguf", "models/vibevoice-tts/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf"]);
    private static readonly ModelSearch ZonosSearch = new("ZONOS3 Mini", "the folder of ZONOS3 Mini's .gguf files", "models/zonos3-mini/gguf",
        ["models/zonos3-mini/gguf", "models/zonos3-mini"], DirMarker: "backbone-ptq.gguf",
        Extra: "The folder must contain backbone-ptq.gguf and zac-keep2.gguf; spk-encoder.gguf is for copying a voice, and voices/ holds the ready ones.");
    private static readonly ModelSearch SupertonicSearch = new("Supertonic 3", "the packed Supertonic .gguf checkpoint", "models/supertonic-3-orig.gguf",
        ["models/supertonic-3-orig.gguf", "models/supertonic-3/supertonic-3-orig.gguf"]);
    private static readonly ModelSearch MmsTtsSearch = new("MMS-TTS", "an MMS-TTS checkpoint directory", "models/mms-tts-eng",
        ["models/mms-tts-eng"], DirMarker: "model.safetensors",
        Extra: "The directory must contain config.json/vocab.json/model.safetensors (from huggingface.co/facebook/mms-tts-<lang>).");
    private static readonly ModelSearch XttsSearch = new("XTTS-v2", "an XTTS-v2 checkpoint directory", "models/xtts-v2",
        ["models/xtts-v2"], DirMarker: "vocab.json",
        Extra: "The directory must contain vocab.json, model.pth and mel_stats.pth from huggingface.co/coqui/XTTS-v2 (or the last two converted to safetensors). XTTS-v2 also requires --ref-audio (a real voice-cloning source clip).");

    internal int ExecuteInternal(Settings s, CancellationToken cancellation = default) => Execute(s, cancellation);

    protected override int Execute(Settings s, CancellationToken cancellation)
    {
        if (string.IsNullOrWhiteSpace(s.Text))
        {
            Console.Error.WriteLine("Error: --text (-t) is required for text-to-speech generation.");
            return ExitCodes.Usage;
        }

        string? engine = TtsEngines.Canonical(s.Engine);
        if (engine is null)
        {
            Console.Error.WriteLine($"Error: unknown TTS engine '{s.Engine}'. Supported: {TtsEngines.Names}.");
            return ExitCodes.Usage;
        }

        if ((s.Temperature.HasValue || s.DurationDelta.HasValue || s.PhononCfg.HasValue || s.PhononChunkTokens.HasValue ||
             s.PhononNormalize is not null || s.PhononVoiceFile is not null || s.PhononEos.HasValue || s.PhononFlowSteps.HasValue ||
             s.PhononMinFrames.HasValue || s.PhononMaxFrames.HasValue || s.PhononNoSampling || s.PhononInlineDecode) && engine != "phonon")
        {
            Console.Error.WriteLine("Phonon controls require --engine phonon.");
            return ExitCodes.Usage;
        }
        if (s.PhononNormalize is not (null or "en" or "none"))
        {
            Console.Error.WriteLine("--phonon-normalize must be en or none.");
            return ExitCodes.Usage;
        }

        bool allowGpu = s.Backend.ToLowerInvariant() is not ("cpu" or "0");

        // Explicit opt-in only ("vulkan", not "auto") -- the CFM UNet's real, measured Vulkan
        // perf is a mixed bag (small attention-width matmuls lose to CPU, the wider FFN matmul
        // wins), so don't silently default existing users onto an unproven-net path the way
        // "auto" does for other engines' allowGpu. Left as an explicit --backend vulkan choice.
        Core.IComputeBackend? gpuBackend = null;
        if (s.Backend.ToLowerInvariant() == "vulkan")
        {
            try
            {
                gpuBackend = new Vulkan.VulkanBackend(0);
            }
            catch (Exception ex)
            {
                AnsiConsole.MarkupLine($"[yellow]Note:[/] Vulkan GPU init failed ({ex.Message}); falling back to CPU.");
            }
        }

        ITextToSpeechPipeline pipeline;
        try
        {
            pipeline = engine switch
            {
                "kokoro" => LoadKokoro(s),
                "phonon" => PhononPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(PhononSearch), s.PhononVoiceFile is null ? s.Voice ?? "default" : "default"),
                // Accept the voice's .onnx (what people naturally pass) as well as its .onnx.json
                // config, which piper-voices always ships beside it.
                "piper" => s.ModelPath is not null
                    ? PiperPipeline.FromConfigFile(
                        s.ModelPath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) && File.Exists(s.ModelPath + ".json")
                            ? s.ModelPath + ".json" : s.ModelPath)
                    : throw new ArgumentException("--model (-m) is required for the piper engine (the voice's .onnx, with its .onnx.json beside it)."),
                "f5tts" => s.ModelPath is not null
                    ? F5TtsPipeline.Load(s.ModelPath, s.VocabPath, backend: gpuBackend)
                    : throw new ArgumentException("--model (-m) is required for the f5tts engine (path to .safetensors model file)."),
                // Turbo is one .gguf file; the original (23 languages) is its maker's folder.
                "chatterbox" => ChatterboxMultilingualPipeline.LoadEither(s.ModelPath ?? ModelPathResolver.Resolve(ChatterboxSearch), gpuBackend),
                "melo" => s.ModelPath is not null
                    ? MeloPipeline.Load(s.ModelPath)
                    : throw new ArgumentException("--model (-m) is required for the melo engine (path to model file)."),
                // CosyVoice 2 has separate LLM, flow, HiFT and text tokenizer weights.
                "cosyvoice" => (s.ModelPath ?? "").EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
                    ? CosyVoice2CliPipeline.Load(s.ModelPath!, s.TokenizerPath, s.CosyFlowPath, s.CosyHiftPath,
                        s.CosyCampplusPath, s.CosySpeechTokenizerPath)
                    : CosyVoice3Pipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(CosyVoiceSearch), backend: gpuBackend),
                "parler" => ParlerFullPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(ParlerSearch), s.TokenizerPath, backend: gpuBackend),
                "qwentts" => QwenTtsPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(QwenTtsSearch)),
                "fishspeech" => FishSpeechFullPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(FishSpeechSearch), s.TokenizerPath),
                "orpheus" => OrpheusPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(OrpheusSearch), allowGpu: allowGpu, allowIntegratedGpu: !s.Backend.Equals("auto", StringComparison.OrdinalIgnoreCase)),
                "kitten" => KittenPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(KittenSearch)),
                "kale" => KokoroPipeline.LoadPyTorch(s.ModelPath ?? ModelPathResolver.Resolve(KaleSearch)),
                "neutts-mini" => NeuTtsMiniPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(NeuTtsMiniSearch)),
                "maya1" => Maya1Pipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(Maya1Search), allowGpu: allowGpu, allowIntegratedGpu: !s.Backend.Equals("auto", StringComparison.OrdinalIgnoreCase)),
                "mms" => MmsTtsPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(MmsTtsSearch)),
                "xtts" => XttsPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(XttsSearch)),
                // OmniVoice is a checkpoint folder (model.safetensors, audio_tokenizer/, tokenizer.json), so -m names the folder.
                "omnivoice" => OmniVoicePipeline.Load(s.ModelPath ?? throw new ArgumentException(
                    "--model (-m) is required for the omnivoice engine: the checkpoint folder.")),
                // Bark is the suno/bark-small folder (pytorch_model.bin and vocab.txt), so -m names the folder.
                "bark" => BarkPipeline.Load(s.ModelPath ?? throw new ArgumentException(
                    "--model (-m) is required for the bark engine: the suno/bark-small folder.")),
                // Dia is the checkpoint folder (model-0000x-of-00002.safetensors) plus its DAC codec file, which is the companion (--tokenizer).
                "dia" => DiaPipeline.Load(
                    s.ModelPath ?? throw new ArgumentException("--model (-m) is required for the dia engine: the dia-1.6b folder."),
                    s.TokenizerPath ?? throw new ArgumentException("--tokenizer is required for the dia engine: the DAC codec file (parler-tts-mini-v1.safetensors).")),
                // Kyutai is the tts-1.6b-en_fr folder (LM, Mimi, text tokenizer, and voice files under voices/).
                "kyutai" => KyutaiTtsPipeline.Load(s.ModelPath ?? throw new ArgumentException(
                    "--model (-m) is required for the kyutai engine: the kyutai/tts-1.6b-en_fr folder.")),
                "voxcpm2" => VoxCpm2Pipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(VoxCpm2Search)),
                "neutts" => NeuTtsPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(NeuTtsSearch)),
                "moss" => MossTtsPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(MossSearch)),
                "higgs" => HiggsPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(HiggsSearch)),
                "vibevoice" => VibeVoicePipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(VibeVoiceSearch)),
                "zonos" => ZonosPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(ZonosSearch)),
                "supertonic" => SupertonicPipeline.Load(s.ModelPath ?? ModelPathResolver.Resolve(SupertonicSearch)),
                _ => throw new ArgumentException($"Unknown TTS engine: '{s.Engine}'. Supported: {TtsEngines.Names}.")
            };
        }
        catch (ArgumentException ex)
        {
            // A missing/invalid model path or option is a usage problem the user can fix by changing the invocation.
            Console.Error.WriteLine($"Error initializing TTS pipeline '{s.Engine}': {ex.Message}");
            return ExitCodes.Usage;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error initializing TTS pipeline '{s.Engine}': {ex.Message}");
            return ExitCodes.Failure;
        }

        if (s.Seed is not null && !TtsEngines.HonorsSeed(engine))
            Console.Error.WriteLine($"Note: --seed has no effect on the '{engine}' engine.");

        using (pipeline)
        {
            string? phononVoice = s.Voice;
            if (pipeline is PhononPipeline phonon && s.PhononVoiceFile is { } voiceFile)
            {
                phononVoice ??= Path.GetFileNameWithoutExtension(voiceFile);
                phonon.RegisterVoice(phononVoice, voiceFile);
            }
            Console.WriteLine($"{pipeline.Architecture} Native Text-to-Speech");
            Console.WriteLine($"Voice:    {s.Voice ?? (engine == "phonon" ? "default" : "af_heart")}");
            Console.WriteLine($"Speed:    {s.Speed:F2}x");
            if (s.Seed is not null)
            {
                Console.WriteLine($"Seed:     {s.Seed}");
            }
            if (!string.IsNullOrEmpty(s.ReferenceAudioPath))
            {
                Console.WriteLine($"Ref Audio: {s.ReferenceAudioPath} (Zero-Shot Voice Cloning)");
            }
            Console.WriteLine($"Prompt:   \"{s.Text}\"");

            var sw = Stopwatch.StartNew();

            var req = new AudioGenerationRequest
            {
                Text = s.Text,
                // Qwen3-TTS uses named CustomVoice presets only when explicitly supplied. Its
                // model-provided speaker table is unrelated to the generic af_heart default.
                Voice = engine == "qwentts" && pipeline is QwenTtsPipeline { ModelType: "voice_design" }
                    ? string.Empty
                    : engine == "qwentts" ? s.Voice ?? string.Empty : engine == "phonon" ? phononVoice ?? "default" : s.Voice ?? "af_heart",
                // The voice of these four is a caption: the -v text is the instruction, not a preset name (see ParlerFullPipeline.Generate).
                // Only when -v is given: no default, so Parler is not captioned "af_heart" by accident.
                Instructions = engine is "parler" or "omnivoice" or "voxcpm2" or "maya1" ||
                    engine == "qwentts" && pipeline is QwenTtsPipeline { ModelType: "voice_design" } ? s.Voice : null,
                Speed = s.Speed,
                OutputPath = s.OutputPath,
                ReferenceAudioPath = s.ReferenceAudioPath,
                ReferenceText = s.ReferenceText,
                Language = s.Language,
                Seed = s.Seed,
                Steps = s.Nfe,
                Phonon = engine == "phonon" ? new PhononOptions
                {
                    Temperature = s.Temperature, DurationDelta = s.DurationDelta, Guidance = s.PhononCfg,
                    MaxTokensPerChunk = s.PhononChunkTokens, NormalizeText = s.PhononNormalize is null ? null : s.PhononNormalize == "en",
                    EosThreshold = s.PhononEos, FlowSteps = s.PhononFlowSteps, MinFramesBeforeEos = s.PhononMinFrames,
                    MaxAudioFrames = s.PhononMaxFrames, Sample = !s.PhononNoSampling,
                    InlineDecode = s.PhononInlineDecode,
                } : null,
            };

            AudioGenerationResult result;
            try { result = pipeline.Generate(req); }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine($"Invalid TTS request: {ex.Message}");
                return ExitCodes.Usage;
            }
            sw.Stop();

            double audioDuration = result.Duration.TotalSeconds;
            double rtf = sw.Elapsed.TotalSeconds / Math.Max(0.001, audioDuration);

            Console.WriteLine($"Generated {audioDuration:F2}s audio in {sw.Elapsed.TotalSeconds:F2}s ({rtf:F2}x RTF) -> {s.OutputPath}");
            return ExitCodes.Success;
        }
    }

    /// <summary>
    /// Real GGUF weights only -- <c>KokoroModel</c>'s parameterless/weights-null constructor is a
    /// pure procedural placeholder synth (see its own doc comment: "Supports both pure simulated/
    /// procedural evaluation and real GGUF weights"), NOT real Kokoro-82M inference. Silently
    /// falling back to it from a bare `stingray tts` invocation with no `-m` produced audible
    /// garbage noise with no error -- always require a real model path, explicit or auto-resolved.
    /// </summary>
    private static string ResolveKokoroModelPath(string? given) =>
        given is not null ? ModelPathResolver.RequireExisting("Kokoro", given) : ModelPathResolver.Resolve(KokoroSearch);

    /// <summary>
    /// Kokoro with its voice. The voice file sits beside the model, so the voices folder is the model's own folder, whether the model
    /// came from -m or from the model home (the default). Before this, a default run looked in a relative "models" folder, found no voice,
    /// and spoke with no voice style (garbled audio, found 2026-12-18 by listening check).
    /// </summary>
    private static KokoroPipeline LoadKokoro(Settings s)
    {
        string modelPath = ResolveKokoroModelPath(s.ModelPath);
        string? voicesDir = s.VoicesDir ?? Path.GetDirectoryName(modelPath);
        return new KokoroPipeline(KokoroModel.Load(modelPath, ResolveKokoroVoiceFile(voicesDir, s.Voice ?? "af_heart")));
    }

    private static string? ResolveKokoroVoicesDir(string? modelPath)
    {
        string dir = modelPath is not null ? Path.GetDirectoryName(modelPath) ?? "models" : "models";
        return Directory.Exists(dir) ? dir : null;
    }

    /// <summary>
    /// <c>KokoroWeights</c> takes a specific voice FILE path, not a directory -- passing a
    /// directory silently fails its own `File.Exists` check, so no real trained style vector ever
    /// loads and every synthesis falls back to <c>KokoroVoices</c>' procedural placeholder presets
    /// (seeded-random "calibrated initial style vectors", never trained against the real model,
    /// which produces garbled/unintelligible speech). Builds the real `kokoro-voice-{voice}.gguf`
    /// filename and warns (does not fail the whole command) if it's missing, since synthesis still
    /// works with the placeholder preset -- just not with that voice's real trained identity.
    /// </summary>
    private static string? ResolveKokoroVoiceFile(string? voicesDir, string voice)
    {
        if (voicesDir is null) return null;
        string candidate = Path.Combine(voicesDir, $"kokoro-voice-{voice}.gguf");
        if (File.Exists(candidate)) return candidate;

        Console.Error.WriteLine(
            $"Warning: no real voice file for '{voice}' at '{candidate}' -- using a procedural " +
            "placeholder style vector instead of that voice's real trained identity.");
        return null;
    }
}
