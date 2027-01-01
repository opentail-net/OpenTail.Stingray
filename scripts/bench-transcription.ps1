<#
.SYNOPSIS
    Measures the speech recognisers for docs/4-performance/audio/transcription-leaderboard.md: words off, time and memory, ours and the C++ program's.

.DESCRIPTION
    Each model writes down the same recordings, first with Stingray and then with the C++ program that reads the same model, so that both meet the same
    load. The words are compared with the known text after both are written the same way: lower case, no punctuation, numbers and short forms in full,
    British and American spelling alike. Time is that of the whole program, with loading; memory is the most it held at once.

    Every result is a line in the results file (CSV), so that a run can be stopped and taken up again: what is there is not measured again without -Again.

.PARAMETER Recordings
    Folder with the recordings: <name>.wav beside <name>.txt with the words that are said.

.PARAMETER Results
    The CSV file the results are added to.

.PARAMETER Models
    Which models to measure, by the names in the table below. Default: all whose files are found.

.PARAMETER Rounds
    How often each is measured.

.EXAMPLE
    ./scripts/bench-transcription.ps1 -Recordings D:\speech -Results D:\speech\results.csv -Stingray .\stingray.exe -CrispAsr D:\crispasr.exe -AudioCpp D:\audiocpp_cli.exe -ModelFolders F:\_models\stt
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Recordings,
    [Parameter(Mandatory)][string]$Results,
    [Parameter(Mandatory)][string]$Stingray,
    [string]$CrispAsr = "",
    [string]$AudioCpp = "",
    [string[]]$ModelFolders = @("models"),
    [string[]]$Models = @(),
    [string[]]$Tests = @(),
    [int]$Rounds = 1,
    [int]$Threads = 8,
    [switch]$Again,
    [switch]$OursOnly
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

# name; our -m; our file; who has it in C++ (crisp or audio); the C++ file where it is another one; the family in audio.cpp
$table = @(
    @("whisper-tiny", "tiny", "ggml-tiny.bin", "crisp"),
    @("whisper-base", "base", "ggml-base.bin", "crisp"),
    @("whisper-small", "small", "ggml-small.bin", "crisp"),
    @("whisper-medium", "medium", "ggml-medium.bin", "crisp"),
    @("whisper-large-v3", "large-v3", "ggml-large-v3.bin", "crisp"),
    @("parakeet-ctc-0.6b", "parakeet", "parakeet-ctc-0.6b-q4_k.gguf", "crisp"),
    @("parakeet-tdt-0.6b-v2", "parakeet", "parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2-q4_k.gguf", "crisp"),
    @("parakeet-tdt-0.6b-v3", "parakeet", "parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-q4_k.gguf", "crisp"),
    @("phonon-2", "phonon-2", "phonon-2/phonon2-q8_0.gguf", "crisp"),
    @("citrinet-256", "citrinet", "citrinet-asr/Citrinet-ASR-GGUF/citrinet-asr-q8_0.gguf", "audio", "", "citrinet_asr"),
    @("conformer-ctc-small", "conformer-ctc", "conformer-ctc-small/stt_en_conformer_ctc_small.nemo", "audio", "conformer-ctc-small/audiocpp", "nemo_conformer_ctc"),
    @("cohere-2-nano", "cohere", "cohere-transcribe-2-nano/model.safetensors", "audio", "cohere-transcribe-2-nano/cohere-transcribe-2.0-nano-bf16.gguf", "cohere_asr2"),
    @("cohere-2", "cohere", "cohere-transcribe-2/model.safetensors", "audio", "cohere-transcribe-2", "cohere_asr2"),
    @("voxtral-mini-realtime", "voxtral", "voxtral-mini-realtime", "audio", "voxtral-mini-realtime", "voxtral_realtime"),
    @("vibevoice-streaming-1.5b", "vibevoice", "vibevoice-asr-streaming-1.5b/vibevoice-asr-streaming-1.5b-q8_0.gguf", "audio", "", "vibevoice_asr"),
    @("vibevoice-bitnet", "vibevoice-bitnet", "vibevoice-asr-bitnet/vibevoice-asr-bitnet-both-q5.gguf", "crisp"),
    @("sensevoice-small", "sensevoice", "sensevoice-small.int8.onnx", ""),
    @("paraformer-zh-small", "paraformer", "paraformer-zh-small.int8.onnx", "")
)

Add-Type -TypeDefinition @'
using System; using System.Collections.Generic; using System.Diagnostics; using System.Runtime.InteropServices; using System.Text; using System.Text.RegularExpressions;
public static class Board
{
    [StructLayout(LayoutKind.Sequential)] struct Counters { public uint cb, faults; public UIntPtr peak, ws, a, b, c, d, e, f; }
    [DllImport("kernel32.dll")] static extern bool K32GetProcessMemoryInfo(IntPtr h, out Counters c, uint size);
    public sealed class Run { public double Seconds, PeakGb; public int Exit; public string Out, Err; }
    public static Run Start(string exe, string[] args)
    {
        var info = new ProcessStartInfo(exe) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8 };
        foreach (var a in args) info.ArgumentList.Add(a);
        var clock = Stopwatch.StartNew(); using var p = Process.Start(info); var handle = p.SafeHandle;
        var o = p.StandardOutput.ReadToEndAsync(); var e = p.StandardError.ReadToEndAsync(); p.WaitForExit(); var seconds = clock.Elapsed.TotalSeconds;
        Counters c; K32GetProcessMemoryInfo(handle.DangerousGetHandle(), out c, (uint)Marshal.SizeOf<Counters>());
        return new Run { Seconds = seconds, PeakGb = c.peak.ToUInt64() / 1073741824.0, Exit = p.ExitCode, Out = o.Result, Err = e.Result };
    }
    static readonly string[] Ones = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".Split(' ');
    static readonly string[] Tens = "- - twenty thirty forty fifty sixty seventy eighty ninety".Split(' ');
    static string Say(long n) => n < 20 ? Ones[n] : n < 100 ? Tens[n / 10] + (n % 10 > 0 ? " " + Ones[n % 10] : "") : n < 1000 ? Ones[n / 100] + " hundred" + (n % 100 > 0 ? " " + Say(n % 100) : "")
        : n < 1000000 ? Say(n / 1000) + " thousand" + (n % 1000 > 0 ? " " + Say(n % 1000) : "") : n.ToString();
    public static string[] Words(string text)
    {
        var s = text.ToLowerInvariant().Replace('\u2019', '\'').Replace("-", " ");
        s = Regex.Replace(s, @"(?<=\d),(?=\d{3})", "");
        s = Regex.Replace(s, @"\b1[1-9]\d\d\b", m => Say(int.Parse(m.Value) / 100) + " " + (int.Parse(m.Value) % 100 == 0 ? "hundred" : Say(int.Parse(m.Value) % 100)));
        s = Regex.Replace(s, @"\d{1,6}", m => " " + Say(long.Parse(m.Value)) + " ");
        foreach (var (a, b) in new[] { (@"\bmr\b", "mister"), (@"\bmrs\b", "missus"), (@"\bdr\b", "doctor"), (@"\bst\b", "saint"), (@"\bcan't\b", "can not"), (@"\bcannot\b", "can not"), (@"\bwon't\b", "will not"),
            (@"n't\b", " not"), (@"'m\b", " am"), (@"'re\b", " are"), (@"'ll\b", " will"), (@"'ve\b", " have"), (@"&", " and ") }) s = Regex.Replace(s, a, b);
        var words = new List<string>();
        foreach (Match m in Regex.Matches(s, @"[\p{L}\p{N}]+(?:'[\p{L}\p{N}]+)*"))
        {
            // The same folding on both sides, so that colour and color, realise and realize, traveller and traveler are one word.
            var w = m.Value.Replace("ll", "l"); if (w.Length > 4) { w = w.Replace("our", "or").Replace("ise", "ize").Replace("isi", "izi"); if (w.EndsWith("tre")) w = w[..^2] + "er"; }
            words.Add(w);
        }
        return words.ToArray();
    }
    /// <summary>Words left out, put in and written wrong, in the cheapest way from one text to the other.</summary>
    public static int[] Off(string[] said, string[] written)
    {
        int n = said.Length, m = written.Length; var d = new int[n + 1, m + 1];
        for (int i = 0; i <= n; i++) d[i, 0] = i; for (int j = 0; j <= m; j++) d[0, j] = j;
        for (int i = 1; i <= n; i++) for (int j = 1; j <= m; j++) d[i, j] = Math.Min(Math.Min(d[i - 1, j], d[i, j - 1]) + 1, d[i - 1, j - 1] + (said[i - 1] == written[j - 1] ? 0 : 1));
        int left = 0, added = 0, wrong = 0;
        for (int i = n, j = m; i > 0 || j > 0;)
            if (i > 0 && j > 0 && d[i, j] == d[i - 1, j - 1] + (said[i - 1] == written[j - 1] ? 0 : 1)) { if (said[i - 1] != written[j - 1]) wrong++; i--; j--; }
            else if (i > 0 && d[i, j] == d[i - 1, j] + 1) { left++; i--; } else { added++; j--; }
        return new[] { left, added, wrong };
    }
}
'@

function Find-Model([string]$file) {
    foreach ($folder in $ModelFolders) { $path = Join-Path $folder $file; if ($file -and (Test-Path $path)) { return (Resolve-Path $path).Path } }
}
function Measure-One([string]$name, [string]$who, [string]$exe, [string[]]$arguments, [string]$test, [string]$truth, [double]$sound, [scriptblock]$textOf) {
    if (-not $Again -and (Test-Path $Results) -and @(Import-Csv $Results | Where-Object { $_.model -eq $name -and $_.who -eq $who -and $_.test -eq $test }).Count -ge $Rounds) { return }
    $run = [Board]::Start($exe, $arguments)
    $text = if ($run.Exit -eq 0) { (& $textOf $run.Out) -join " " } else { "" }
    [IO.File]::WriteAllText("$Results.$name.$who.$test.txt", $text)
    if (-not $text.Trim()) { [IO.File]::WriteAllText("$Results.$name.$who.$test.failed.txt", $run.Out + $run.Err); Write-Host ("{0,-24} {1,-6} {2,-8} NO TEXT, exit {3}" -f $name, $who, $test, $run.Exit); return }
    $said = [Board]::Words($truth); $off = [Board]::Off($said, [Board]::Words($text))
    [pscustomobject]@{ date = (Get-Date -Format "yyyy-MM-dd HH:mm"); model = $name; who = $who; test = $test; words = $said.Length; left = $off[0]; added = $off[1]; wrong = $off[2]
        seconds = [math]::Round($run.Seconds, 1); sound = [math]::Round($sound, 1); peakGb = [math]::Round($run.PeakGb, 2) } | Export-Csv $Results -Append
    Write-Host ("{0,-24} {1,-6} {2,-8} {3,4} of {4} off ({5} left out, {6} added, {7} wrong), {8:0.0} s for {9:0} s, {10:0.00} GB" -f $name, $who, $test, ($off | Measure-Object -Sum).Sum, $said.Length, $off[0], $off[1], $off[2], $run.Seconds, $sound, $run.PeakGb)
}

$ours = { param($o) ($o -split "--- Transcription Result ---")[1] -split "-{20,}" | Select-Object -First 1 }
$crisp = { param($o) ($o -replace "\[[^\]]*-->[^\]]*\]", " ") }
$audio = { param($o) [regex]::Match($o, "(?m)^text_output=(.*)$").Groups[1].Value }
$recordingsFound = Get-ChildItem $Recordings -Filter *.wav | Where-Object { (Test-Path ($_.FullName -replace "\.wav$", ".txt")) -and ($Tests.Count -eq 0 -or $Tests -contains $_.BaseName) }

for ($round = 1; $round -le $Rounds; $round++) {
    foreach ($row in $table) {
        $name, $variant, $file, $cpp, $cppFile, $family = $row
        if ($Models.Count -and $Models -notcontains $name) { continue }
        $path = Find-Model $file
        if (-not $path) { Write-Host "$name : not on this machine"; continue }
        $other = if ($cppFile) { Find-Model $cppFile } else { $path }
        foreach ($wav in $recordingsFound) {
            $truth = Get-Content ($wav.FullName -replace "\.wav$", ".txt") -Raw
            $sound = ($wav.Length - 44) / 32000.0    # 16 kHz, one channel, 16 bits
            Measure-One $name "ours" $Stingray @("stt", "-m", $variant, "--model-file", $path, "-i", $wav.FullName, "-l", "en") $wav.BaseName $truth $sound $ours
            if ($OursOnly) { continue }
            if ($cpp -eq "crisp" -and $CrispAsr) { Measure-One $name "cpp" $CrispAsr @("-m", $path, "-f", $wav.FullName, "-l", "en", "-t", "$Threads", "--gpu-backend", "cpu") $wav.BaseName $truth $sound $crisp }
            if ($cpp -eq "audio" -and $AudioCpp -and $other) { Measure-One $name "cpp" $AudioCpp (@("--task", "asr", "--family", $family, "--model", $other, "--backend", "cpu", "--threads", "$Threads", "--audio", $wav.FullName) + $(if ($family -ne "nemo_conformer_ctc") { @("--language", "en") } else { @("--model-spec-override", (Join-Path $AudioCpp "../../../model_specs/$family.json")) })) $wav.BaseName $truth $sound $audio }
        }
    }
}
