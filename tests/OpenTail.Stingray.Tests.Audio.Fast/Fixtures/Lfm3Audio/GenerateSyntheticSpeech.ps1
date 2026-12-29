# Run with Windows PowerShell 5.1. Generates a local synthetic ASR test input.
Add-Type -AssemblyName System.Speech
$speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speech.SelectVoice("Microsoft David Desktop")
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $speech.SetOutputToWaveFile((Join-Path $env:TEMP "lfm3-synthetic-asr.wav"), $format)
    $speech.Speak("The quick brown fox jumps over the lazy dog.")
}
finally {
    $speech.Dispose()
}
