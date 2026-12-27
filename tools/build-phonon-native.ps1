param(
    [Parameter(Mandatory = $true)]
    [string]$SourcePath
)

$ErrorActionPreference = 'Stop'
$expectedRevision = 'b1826d1aeb181fc85f134d3e78409ae0fd1b9e1e'
$source = (Resolve-Path -LiteralPath $SourcePath).Path
$actualRevision = (& git -C $source rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) { throw "Could not read the Phonon source revision at $source." }
if ($actualRevision -ne $expectedRevision) {
    throw "Phonon source revision mismatch. Expected $expectedRevision, found $actualRevision."
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$nativeOutput = Join-Path $repoRoot 'src\OpenTail.Stingray.Audio\Phonon\runtimes\win-x64\native'
$oldRustFlags = $env:RUSTFLAGS
try {
    $env:RUSTFLAGS = '-C target-cpu=x86-64-v3'
    Push-Location $source
    try {
        & cargo build --release --locked -p ptts-ffi
        if ($LASTEXITCODE -ne 0) { throw "Cargo failed to build ptts-ffi with exit code $LASTEXITCODE." }
    }
    finally {
        Pop-Location
    }

    New-Item -ItemType Directory -Path $nativeOutput -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $source 'target\release\ptts_ffi.dll') -Destination (Join-Path $nativeOutput 'ptts_ffi.dll') -Force
}
finally {
    $env:RUSTFLAGS = $oldRustFlags
}
