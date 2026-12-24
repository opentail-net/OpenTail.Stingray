<#
.SYNOPSIS
Draws one small picture with every model of the download guide and compares each with the stored one.

.DESCRIPTION
The commands are the ones in docs/guides/download-diffusion-models.md, so this also checks the guide. Each runs at half the guide's size (-Scale) with a fixed seed. The table
gives the time with loading, the peak memory and the likeness to the stored picture in dB: an unchanged program gives about 32 or more (the stored pictures are
JPEG), and below 28 the two are worth looking at. The sheet puts the new picture (left) beside the stored one (right). Windows only. Exits with 1 when a
model fails or its picture has changed.

.EXAMPLE
scripts/check-images.ps1 -Models D:\models
.EXAMPLE
scripts/check-images.ps1 -Models D:\models -Only klein,sdxl-turbo
.EXAMPLE
scripts/check-images.ps1 -Models D:\models -Only krea -Update    # after a wanted change, once the new picture has been looked at
#>
param(
    [string]$Models = 'models',
    [string[]]$Only,
    [double]$Scale = 0.5,
    [ValidateSet('auto', 'cpu', 'vulkan')][string]$Backend = 'auto',
    [string]$OutDir = (Join-Path ([IO.Path]::GetTempPath()) 'stingray-check-images'),
    [switch]$Update
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'src/OpenTail.Stingray.Cli/bin/Release/net10.0/stingray.exe'
$stored = Join-Path $root 'docs/diffusion-samples/check'
if (-not (Test-Path $exe)) { throw 'Build it first: dotnet build src/OpenTail.Stingray.Cli -c Release' }
if (-not (Test-Path $Models)) { throw "No folder $Models" }
$Models = (Resolve-Path $Models).Path
New-Item -ItemType Directory -Force $OutDir, $stored | Out-Null
Add-Type -AssemblyName System.Drawing

function Read-Pixels([string]$path) {
    $picture = [Drawing.Bitmap]::new($path)
    try {
        $area = [Drawing.Rectangle]::new(0, 0, $picture.Width, $picture.Height)
        $data = $picture.LockBits($area, 'ReadOnly', 'Format24bppRgb')
        $bytes = [byte[]]::new($data.Stride * $picture.Height)
        [Runtime.InteropServices.Marshal]::Copy($data.Scan0, $bytes, 0, $bytes.Length)
        $picture.UnlockBits($data)
        return @{ Size = "$($picture.Width)x$($picture.Height)"; Bytes = $bytes }
    }
    finally { $picture.Dispose() }
}

function Get-Likeness([string]$first, [string]$second) {
    $a = Read-Pixels $first; $b = Read-Pixels $second
    if ($a.Size -ne $b.Size) { return 0 }
    $sum = 0.0
    for ($i = 0; $i -lt $a.Bytes.Length; $i++) { $d = [int]$a.Bytes[$i] - $b.Bytes[$i]; $sum += $d * $d }
    return $sum -eq 0 ? 99 : [Math]::Round(10 * [Math]::Log10(65025 * $a.Bytes.Length / $sum), 1)
}

function Save-Jpeg([string]$from, [string]$to) {
    $picture = [Drawing.Bitmap]::new($from)
    $codec = [Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -EQ 'image/jpeg'
    $options = [Drawing.Imaging.EncoderParameters]::new(1)
    $options.Param[0] = [Drawing.Imaging.EncoderParameter]::new([Drawing.Imaging.Encoder]::Quality, [long]92)
    $picture.Save($to, $codec, $options)
    $picture.Dispose()
}

# The commands, each with the heading it stands under. A second command under the same heading gets a number.
$commands = [Collections.Generic.List[object]]::new()
$heading = ''
foreach ($line in Get-Content (Join-Path $root 'docs/guides/download-diffusion-models.md')) {
    if ($line -match '^#{2,3} (.+)$') { $heading = ($Matches[1] -replace '[^\w. -]', '' -replace '[ .]+', '-').ToLowerInvariant().Trim('-') }
    elseif ($line -match '^stingray (image .+)$') {
        $name = $heading; $n = 1
        while ($commands.Name -contains $name) { $n++; $name = "$heading-$n" }
        $commands.Add([pscustomobject]@{ Name = $name; Arguments = @([regex]::Matches($Matches[1], '"([^"]*)"|(\S+)') | ForEach-Object { $_.Groups[1].Success ? $_.Groups[1].Value : $_.Value }) })
    }
}
# With pwsh -File, a,b arrives as one text.
$Only = @($Only -split ',' | Where-Object { $_ })
if ($Only) { $commands = @($commands | Where-Object { $name = $_.Name -replace '-'; $Only | Where-Object { $name -like "*$($_ -replace '[-. ]')*" } }) }
if ($commands.Count -eq 0) { throw 'No command in the guide matches.' }

$results = foreach ($command in $commands) {
    $picture = Join-Path $OutDir "$($command.Name).png"
    $reference = Join-Path $stored "$($command.Name).jpg"
    $result = [pscustomobject]@{ Model = $command.Name; Seconds = $null; 'Peak GB' = $null; 'Likeness dB' = $null; Result = '' }
    $arguments = [Collections.Generic.List[string]]::new(); $missing = @(); $instead = ''; $width = $height = 512
    for ($i = 0; $i -lt $command.Arguments.Count; $i++) {
        $argument = $command.Arguments[$i]
        if ($argument -eq '-W') { $i++; $width = [int]$command.Arguments[$i]; continue }
        if ($argument -eq '-H') { $i++; $height = [int]$command.Arguments[$i]; continue }
        if ($argument -eq '-o') { $i++; continue }
        if ($argument -eq '-i') {
            # The guide's own photo is not here: the stored fox stands in for it, with something to change in it.
            $arguments.AddRange([string[]]('-i', (Join-Path $stored 'flux-2-klein-4b.jpg'))); $i++; continue
        }
        if ($argument -eq '-p' -and $command.Arguments -contains '-i') { $arguments.AddRange([string[]]('-p', 'Make it night and keep the fox the same')); $i++; continue }
        if ($argument.StartsWith('models/')) {
            $path = Join-Path $Models $argument.Substring(7)
            if (-not (Test-Path $path)) {
                # In another folder, or the same GGUF in another size.
                $leaf = Split-Path $path -Leaf
                $found = @(Get-ChildItem $Models -Recurse -File -Filter $leaf)
                if ($found.Count -eq 0 -and $leaf -match '^(.+-)Q\d\w*\.gguf$') { $found = @(Get-ChildItem $Models -Recurse -File -Filter "$($Matches[1])Q*.gguf") }
                if ($found.Count -eq 1) { $path = $found[0].FullName; if ($found[0].Name -ne $leaf) { $instead = " (with $($found[0].Name))" } } else { $missing += $leaf }
            }
            $argument = $path
        }
        $arguments.Add($argument)
    }
    if ($missing) { $result.Result = 'not here: ' + ($missing -join ', '); $result; continue }
    $arguments.AddRange([string[]]('-W', [int]($width * $Scale), '-H', [int]($height * $Scale), '--seed', 42, '--backend', $Backend, '-o', $picture))
    if (Test-Path $picture) { Remove-Item $picture }

    Write-Host "$($command.Name) ..." -ForegroundColor DarkGray
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.RedirectStandardOutput = $start.RedirectStandardError = $true
    foreach ($argument in $arguments) { $start.ArgumentList.Add($argument) }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = [Diagnostics.Process]::Start($start)
    $output = $process.StandardOutput.ReadToEndAsync(); $errors = $process.StandardError.ReadToEndAsync()
    [long]$peak = 0
    while (-not $process.WaitForExit(250)) { $process.Refresh(); foreach ($now in $process.PeakWorkingSet64, $process.PeakPagedMemorySize64) { if ($now -gt $peak) { $peak = $now } } }
    $result.Seconds = [Math]::Round($clock.Elapsed.TotalSeconds, 1)
    $result.'Peak GB' = [Math]::Round($peak / 1GB, 1)
    Set-Content (Join-Path $OutDir "$($command.Name).log") ($output.Result + $errors.Result)
    if ($process.ExitCode -ne 0 -or -not (Test-Path $picture)) { $result.Result = "FAILED, see $($command.Name).log"; $result; continue }

    if ($Update) { Save-Jpeg $picture $reference; $result.Result = "stored$instead"; $result; continue }
    if (-not (Test-Path $reference)) { $result.Result = 'NOTHING STORED, use -Update'; $result; continue }
    $result.'Likeness dB' = Get-Likeness $picture $reference
    $result.Result = $result.'Likeness dB' -ge 28 ? "ok$instead" : "CHANGED, look at it$instead"
    $result
}

# The sheet: every new picture beside its stored one.
$drawn = @($results | Where-Object { Test-Path (Join-Path $OutDir "$($_.Model).png") } | Where-Object Seconds)
if ($drawn) {
    $cell = 256; $columns = [Math]::Min(3, $drawn.Count); $rows = [Math]::Ceiling($drawn.Count / $columns)
    $sheet = [Drawing.Bitmap]::new($columns * (2 * $cell + 12), $rows * ($cell + 24))
    $draw = [Drawing.Graphics]::FromImage($sheet); $font = [Drawing.Font]::new('Segoe UI', 11)
    $draw.Clear([Drawing.Color]::White)
    for ($i = 0; $i -lt $drawn.Count; $i++) {
        $x = ($i % $columns) * (2 * $cell + 12); $y = [Math]::Floor($i / $columns) * ($cell + 24)
        $draw.DrawString("$($drawn[$i].Model)  $($drawn[$i].Seconds) s  $($drawn[$i].Result)", $font, [Drawing.Brushes]::Black, $x, $y)
        $side = 0
        foreach ($path in (Join-Path $OutDir "$($drawn[$i].Model).png"), (Join-Path $stored "$($drawn[$i].Model).jpg")) {
            if (Test-Path $path) { $one = [Drawing.Image]::FromFile($path); $draw.DrawImage($one, $x + $side, $y + 22, $cell, $cell); $one.Dispose() }
            $side += $cell + 2
        }
    }
    $sheet.Save((Join-Path $OutDir 'sheet.png')); $draw.Dispose(); $sheet.Dispose()
}
$results | Format-Table -AutoSize
Write-Host "Pictures, logs and sheet.png: $OutDir"
if ($results.Result -match '^(FAILED|CHANGED|NOTHING)') { exit 1 }
