using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.CohereTranscribe;
using OpenTail.Stingray.Audio.Whisper;
using OpenTail.Stingray.Audio.VoxtralRealtime;

namespace OpenTail.Stingray.Cli;

public sealed class SttCommand : Command<SttCommand.Settings>
{
    public sealed class Settings : CommandSettings
    {
        [CommandOption("-i|--input <PATH>")]
        [Description("Input 16kHz WAV audio file path for Speech-to-Text transcription or translation.")]
        public string? InputPath { get; init; }

        [CommandOption("-l|--language <LANG>")]
        [Description("Spoken language code (e.g. en, es, fr, de, zh, ja). Default: auto/en.")]
        public string? Language { get; init; }

        [CommandOption("-t|--task <TASK>")]
        [Description("ASR task: 'transcribe' (default) or 'translate' (translate to English).")]
        public string Task { get; init; } = "transcribe";

        [CommandOption("-m|--model <VARIANT>")]
        [Description("Whisper model architecture preset: tiny (default), base, small, medium, large-v3, or turbo; or voxtral; or sensevoice / paraformer (ONNX, pass the .onnx with --model-file; its tokens file is found next to it); or parakeet (GGUF via --model-file: TDT or CTC, default parakeet-tdt-0.6b-v3-q4_k.gguf); or phonon-2 (default phonon2-q8_0.gguf); or conformer-ctc (NVIDIA's own .nemo file, default stt_en_conformer_ctc_small.nemo); or citrinet (GGUF via --model-file: default citrinet-asr-q8_0.gguf); or vibevoice (says who speaks; default vibevoice-asr-streaming-1.5b-q8_0.gguf) or vibevoice-bitnet (default vibevoice-asr-bitnet-both-q5.gguf); or cohere (the folder of Cohere Transcribe 2 via --model-file).")]
        public string Model { get; init; } = "tiny";

        [CommandOption("--model-file <PATH>")]
        [Description("Path to a whisper.cpp GGML .bin checkpoint with real weights, a voxtral model directory, a SenseVoice / Paraformer .onnx file, or the folder of a Cohere Transcribe 2 model. If omitted, searched for under ./models.")]
        public string? ModelFile { get; init; }

        [CommandOption("--no-timestamps")]
        [Description("Disable timestamp-aligned subtitle segment generation.")]
        public bool NoTimestamps { get; init; }

        [CommandOption("--vad")]
        [Description("Enable Silero VAD neural speech boundary detection and silence filtering.")]
        public bool UseVad { get; init; }

        [CommandOption("--temperature <TEMP>")]
        [Description("Decoding temperature (0.0 for greedy argmax). Default: 0.0.")]
        public float Temperature { get; init; } = 0.0f;

        [CommandOption("-o|--output <PATH>")]
        [Description("Optional output file path to write the transcribed text or subtitle segments.")]
        public string? OutputPath { get; init; }

        [CommandOption("--speakers")]
        [Description("Say who speaks each segment (A, B and so on), for up to eight people. Needs the Nemotron 3 Diarization model.")]
        public bool Speakers { get; init; }

        [CommandOption("--speakers-model <PATH>")]
        [Description("The model for --speakers, a .gguf file. If omitted, nemotron-3-diarization-bf16.gguf is searched for under ./models.")]
        public string? SpeakersModel { get; init; }

        [CommandOption("--words <WORDS>")]
        [Description("Names and terms to expect, separated by commas (up to 25), so that they are spelt as you write them. For parakeet TDT models, phonon-2 and vibevoice.")]
        public string? Words { get; init; }
    }

    internal int ExecuteInternal(Settings s, CancellationToken cancellation = default) => Execute(s, cancellation);

    protected override int Execute(Settings s, CancellationToken cancellation)
    {
        if (string.IsNullOrWhiteSpace(s.InputPath))
        {
            Console.Error.WriteLine("Error: Input audio file is required. Use -i or --input <audio.wav>.");
            return 1;
        }

        if (!File.Exists(s.InputPath))
        {
            Console.Error.WriteLine($"Error: Audio file not found: {Path.GetFullPath(s.InputPath)}");
            return 1;
        }

        if (s.Speakers && s.NoTimestamps)
        {
            Console.Error.WriteLine("Error: --speakers needs the times of the segments, so it does not go with --no-timestamps.");
            return 1;
        }
        using var diarizer = s.Speakers ? DiarizeCommand.Open(s.SpeakersModel) : null;
        if (s.Speakers && diarizer is null) return 1;

        SpeechTask task = s.Task.Equals("translate", StringComparison.OrdinalIgnoreCase)
            ? SpeechTask.Translate
            : SpeechTask.Transcribe;

        string variant = s.Model.ToLowerInvariant();
        ISpeechToTextPipeline pipeline;
        string modelTitle;
        if (s.ModelFile is not null && OpenTail.Stingray.Audio.Wav2Vec2.Wav2Vec2CtcPipeline.IsWav2Vec2CtcDirectory(s.ModelFile))
        {
            pipeline = OpenTail.Stingray.Audio.Wav2Vec2.Wav2Vec2CtcPipeline.Load(s.ModelFile);
            modelTitle = $"Wav2Vec2 CTC Native Speech-to-Text ({Path.GetFileName(Path.TrimEndingDirectorySeparator(s.ModelFile))})";
        }
        else if (variant is "sensevoice" or "paraformer")
        {
            string? onnx = s.ModelFile ?? FindModelsFile(variant == "sensevoice" ? "sensevoice-small.int8.onnx" : "paraformer-zh-small.int8.onnx");
            if (onnx is null || !File.Exists(onnx))
            {
                Console.Error.WriteLine($"Error: {variant} ONNX model not found. Pass --model-file <path-to-.onnx> (its tokens file must sit next to it).");
                return 1;
            }
            string? tokens = OpenTail.Stingray.Audio.SenseVoice.SenseVoicePipeline.ResolveTokensPath(onnx);
            if (variant == "sensevoice")
            {
                if (tokens is null)
                {
                    Console.Error.WriteLine($"Error: no tokens file next to {onnx} (expected <name>-tokens.txt or tokens.txt).");
                    return 1;
                }
                pipeline = OpenTail.Stingray.Audio.SenseVoice.SenseVoicePipeline.TryLoad(onnx, tokens)
                    ?? throw new InvalidOperationException($"Failed to load SenseVoice ONNX model: {onnx}");
                modelTitle = "SenseVoice-Small (ONNX) Speech-to-Text";
            }
            else
            {
                pipeline = OpenTail.Stingray.Audio.ParaformerOnnx.ParaformerOnnxPipeline.Load(onnx, tokens);
                modelTitle = "FunASR Paraformer (ONNX) Speech-to-Text";
            }
        }
        else if (variant is "parakeet" or "phonon-2" or "conformer-ctc")
        {
            var (title, folder, file) = variant switch
            {
                "phonon-2" => ("Phonon-2", "phonon-2", "phonon2-q8_0.gguf"),
                "conformer-ctc" => ("NVIDIA Conformer-CTC", "conformer-ctc-small", "stt_en_conformer_ctc_small.nemo"),
                _ => ("NVIDIA Parakeet", null, null),
            };
            string? gguf = s.ModelFile
                ?? (folder is not null ? FindModelsFile(Path.Combine(folder, file!)) ?? FindModelsFile(file!) ?? file : null)
                ?? FindModelsFile(Path.Combine("parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v3-q4_k.gguf"))
                ?? FindModelsFile("parakeet-tdt-0.6b-v3-q4_k.gguf")
                ?? FindModelsFile(Path.Combine("parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2-q4_k.gguf"))
                ?? FindModelsFile("parakeet-tdt-0.6b-v2-q4_k.gguf");
            if (gguf is null || !File.Exists(gguf))
            {
                Console.Error.WriteLine($"Error: {title} model not found. Pass --model-file <path-to-{file ?? "a-TDT-or-CTC-.gguf"}>.");
                return 1;
            }
            pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(gguf);
            modelTitle = $"{title} ({Path.GetFileNameWithoutExtension(gguf)}) Speech-to-Text";
        }
        else if (variant is "vibevoice" or "vibevoice-bitnet")
        {
            var (folder, file) = variant == "vibevoice"
                ? ("vibevoice-asr-streaming-1.5b", "vibevoice-asr-streaming-1.5b-q8_0.gguf")
                : ("vibevoice-asr-bitnet", "vibevoice-asr-bitnet-both-q5.gguf");
            string? gguf = s.ModelFile ?? FindModelsFile(Path.Combine(folder, file)) ?? FindModelsFile(file);
            if (gguf is null || !File.Exists(gguf))
            {
                Console.Error.WriteLine($"Error: VibeVoice ASR model not found. Pass --model-file <path-to-{file}>.");
                return 1;
            }
            pipeline = OpenTail.Stingray.Audio.VibeVoice.VibeVoiceAsrPipeline.Load(gguf);
            modelTitle = $"{pipeline.Architecture} ({Path.GetFileNameWithoutExtension(gguf)}) Speech-to-Text";
        }
        else if (variant == "citrinet")
        {
            string? gguf = s.ModelFile
                ?? FindModelsFile(Path.Combine("citrinet-asr", "Citrinet-ASR-GGUF", "citrinet-asr-q8_0.gguf"))
                ?? FindModelsFile(Path.Combine("citrinet-asr", "citrinet-asr-q8_0.gguf"))
                ?? FindModelsFile("citrinet-asr-q8_0.gguf");
            if (gguf is null || !File.Exists(gguf))
            {
                Console.Error.WriteLine("Error: Citrinet GGUF not found. Pass --model-file <path-to-citrinet-*.gguf>.");
                return 1;
            }
            pipeline = OpenTail.Stingray.Audio.Citrinet.CitrinetPipeline.Load(gguf);
            modelTitle = $"NVIDIA Citrinet ({Path.GetFileNameWithoutExtension(gguf)}) Speech-to-Text";
        }
        else if (variant == "cohere" || (s.ModelFile is not null && CohereTranscribePipeline.IsModel(s.ModelFile)))
        {
            string? model = s.ModelFile ?? FindModelsFile(Path.Combine("cohere-transcribe-2-nano", "model.safetensors")) ?? FindModelsFile(Path.Combine("stt", "cohere-transcribe-2-nano", "model.safetensors"));
            if (model is null || !CohereTranscribePipeline.IsModel(model))
            {
                Console.Error.WriteLine("Error: no Cohere Transcribe 2 model found. Run 'stingray setup cohere-transcribe-2-nano' and use 'stingray transcribe -m cohere-transcribe-2-nano', or pass its folder with --model-file.");
                return 1;
            }
            if (task == SpeechTask.Translate)
            {
                Console.Error.WriteLine("Error: Cohere Transcribe writes down what is said and does not translate. Use a Whisper model for --task translate.");
                return 1;
            }
            if (s.Language is { Length: > 0 } language && language != "auto" && !CohereTranscribePipeline.Languages.Contains(language))
            {
                Console.Error.WriteLine($"Error: Cohere Transcribe does not know the language '{language}'. It knows {string.Join(", ", CohereTranscribePipeline.Languages)}.");
                return 1;
            }
            pipeline = CohereTranscribePipeline.Load(model);
            modelTitle = "Cohere Transcribe 2 Speech-to-Text";
        }
        else if (variant.Contains("voxtral"))
        {
            string? modelPath = ResolveVoxtralPath(s.ModelFile);
            if (modelPath is null || (!File.Exists(modelPath) && !File.Exists(Path.Combine(modelPath, "model.safetensors"))))
            {
                Console.Error.WriteLine(
                    "Error: Voxtral checkpoint not found. Looked for Voxtral GGUF and SafeTensors in models/ and models/_models/. " +
                    "Pass --model-file <path-to-voxtral-gguf, dir, or model.safetensors>.");
                return 1;
            }
            pipeline = VoxtralPipeline.Load(modelPath);
            modelTitle = modelPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                ? "Voxtral-Mini-4B-Realtime Native GGUF Speech-to-Text"
                : "Voxtral-Mini-4B-Realtime Native Speech-to-Text";
        }
        else
        {
            WhisperConfig fallbackConfig = variant switch
            {
                "base" => WhisperConfig.Base,
                "small" => WhisperConfig.Small,
                "medium" => WhisperConfig.Medium,
                "large" or "large-v3" => WhisperConfig.LargeV3,
                "turbo" or "large-v3-turbo" => WhisperConfig.LargeV3Turbo,
                "distil" or "distil-large-v3" or "distil-whisper" => WhisperConfig.DistilLargeV3,
                _ => WhisperConfig.Tiny
            };

            string? modelFile = s.ModelFile ?? FindDefaultGgmlFile(variant);
            WhisperConfig config;
            if (modelFile is not null)
            {
                var wp = modelFile.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                    ? WhisperPipeline.LoadFromGguf(modelFile)
                    : WhisperPipeline.Load(modelFile);
                config = wp.Config;
                pipeline = wp;
            }
            else
            {
                Console.Error.WriteLine(
                    $"Warning: no GGML weights file found for model '{s.Model}' (looked for ggml-{variant}.bin under ./models). " +
                    "Running with untrained placeholder weights -- output will not be meaningful transcription. " +
                    "Pass --model-file <path-to-ggml-*.bin> to use a real checkpoint.");
                config = fallbackConfig;
                pipeline = new WhisperPipeline(config);
            }
            modelTitle = $"OpenAI Whisper Native Speech-to-Text ({config.AudioState}d / {config.AudioLayer}L)";
        }

        using (pipeline)
        {
        Console.WriteLine(modelTitle);
        Console.WriteLine($"Input Audio: {Path.GetFullPath(s.InputPath)}");
        Console.WriteLine($"Task:        {task}");
        Console.WriteLine($"Language:    {(string.IsNullOrEmpty(s.Language) ? "auto (en)" : s.Language)}");
        Console.WriteLine($"Timestamps:  {!s.NoTimestamps}");
        Console.WriteLine($"Silero VAD:  {s.UseVad}");

        // Load WAV audio samples
        var (samples, sampleRate, channels) = WavReader.ReadWav(s.InputPath);
        Console.WriteLine($"Loaded {samples.Length:N0} audio samples ({channels} ch @ {sampleRate}Hz, {samples.Length / (double)sampleRate:F2}s)");

        var request = new SpeechToTextRequest
        {
            AudioSamples = samples,
            SampleRate = sampleRate,
            Language = s.Language,
            Task = task,
            EnableTimestamps = !s.NoTimestamps,
            UseVad = s.UseVad,
            Temperature = s.Temperature,
            Progress = (done, total) =>
            {
                Console.Write(pipeline is OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline or CohereTranscribePipeline or OpenTail.Stingray.Audio.VibeVoice.VibeVoiceAsrPipeline
                    ? $"\rTranscribing: piece {done} of {total}..."
                    : $"\rTranscribing: token {done} (max {total})...");
            },
            ExpectedWords = s.Words?.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries) ?? [],
            Cancellation = cancellation
        };

        var sw = Stopwatch.StartNew();
        var result = pipeline.Transcribe(request);
        var segments = result.Segments;
        if (diarizer is not null) segments = SpeakerNames.Join(SpeakerNames.Name(segments, diarizer.Diarize(samples, sampleRate, cancellation)));
        sw.Stop();

        Console.WriteLine("\rProcessing complete!                ");
        Console.WriteLine();
        Console.WriteLine("--- Transcription Result ---");
        Console.WriteLine(result.Text);
        Console.WriteLine("----------------------------");

        if (segments.Count > 0)
        {
            Console.WriteLine();
            Console.WriteLine("Timestamped Segments:");
            foreach (var seg in segments)
            {
                Console.WriteLine($"  [{Clock(seg.Start)} --> {Clock(seg.End)}] {(seg.Speaker is null ? "" : seg.Speaker + ": ")}{seg.Text}");
            }
        }

        double audioDuration = result.Duration.TotalSeconds;
        double rtf = sw.Elapsed.TotalSeconds / Math.Max(0.001, audioDuration);
        Console.WriteLine();
        Console.WriteLine($"Audio duration: {audioDuration:F2}s");
        Console.WriteLine($"Inference time: {sw.Elapsed.TotalSeconds:F2}s ({1.0 / Math.Max(0.001, rtf):F1}x real-time)");

        if (!string.IsNullOrEmpty(s.OutputPath))
        {
            File.WriteAllText(s.OutputPath, diarizer is null ? result.Text : string.Concat(segments.Select(seg => $"{seg.Speaker ?? "?"}: {seg.Text}\n")));
            Console.WriteLine($"Saved output to: {Path.GetFullPath(s.OutputPath)}");
        }

        return 0;
        }
    }

    /// <summary>Minutes and seconds, with the hours in front when there are any.</summary>
    internal static string Clock(TimeSpan time) => time.ToString(time.TotalHours >= 1 ? @"h\:mm\:ss\.ff" : @"mm\:ss\.ff", System.Globalization.CultureInfo.InvariantCulture);

    private static string? FindDefaultGgmlFile(string variant)
    {
        string fileName = variant switch
        {
            "base" => "ggml-base.bin",
            "small" => "ggml-small.bin",
            "medium" => "ggml-medium.bin",
            "large" or "large-v3" => "ggml-large-v3.bin",
            "turbo" or "large-v3-turbo" => "ggml-large-v3-turbo.bin",
            "distil" or "distil-large-v3" or "distil-whisper" => "ggml-distil-large-v3.bin",
            _ => "ggml-tiny.bin"
        };

        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            string candidate = Path.Combine(dir.FullName, "models", fileName);
            if (File.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }

        return null;
    }

    /// <summary>First <paramref name="fileName"/> under ./models or ./models/_models, walking up from the current
    /// directory.</summary>
    internal static string? FindModelsFile(string fileName)
    {
        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            foreach (var sub in new[] { "models", Path.Combine("models", "_models") })
            {
                string candidate = Path.Combine(dir.FullName, sub, fileName);
                if (File.Exists(candidate)) return candidate;
            }
            dir = dir.Parent;
        }
        return null;
    }

    internal static string? ResolveVoxtralPath(string? modelFile)
    {
        if (!string.IsNullOrWhiteSpace(modelFile))
        {
            if (File.Exists(modelFile))
            {
                if (modelFile.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                    return Path.GetFullPath(modelFile);
                if (modelFile.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                    return Path.GetDirectoryName(Path.GetFullPath(modelFile));
                return Path.GetFullPath(modelFile);
            }
            if (Directory.Exists(modelFile))
                return Path.GetFullPath(modelFile);
        }

        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            string gguf1 = Path.Combine(dir.FullName, "models", "Voxtral-Mini-4B-Realtime-2602-GGUF", "voxtral-mini-4b-realtime-2602-q8_0.gguf");
            if (File.Exists(gguf1)) return gguf1;

            string gguf2 = Path.Combine(dir.FullName, "models", "_models", "voxtral-mini-4b-realtime-2602-q8_0.gguf");
            if (File.Exists(gguf2)) return gguf2;

            string candidate1 = Path.Combine(dir.FullName, "models", "_models", "voxtral-mini-realtime");
            if (Directory.Exists(candidate1) && File.Exists(Path.Combine(candidate1, "model.safetensors")))
                return candidate1;
            string candidate2 = Path.Combine(dir.FullName, "models", "voxtral-mini-realtime");
            if (Directory.Exists(candidate2) && File.Exists(Path.Combine(candidate2, "model.safetensors")))
                return candidate2;
            dir = dir.Parent;
        }

        return null;
    }
}
