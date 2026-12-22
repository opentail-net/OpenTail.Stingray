param(
    [string] $CorpusDirectory = 'C:\Git-Public\example\qwen4-compact-corpus',
    [string] $Model = 'C:\_models\qwen4-bartowski\Qwen4-35B-A3B-Q4_K_M.gguf',
    [int] $Tokens = 8192
)
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..\..\src\OpenTail.Stingray.Cli')).Path
$results = Join-Path $CorpusDirectory 'compact-ppl-ab.log'
$cases = @(
    @{ Label = 'Pride and Prejudice baseline'; File = 'pride-and-prejudice.txt'; Compact = '0' },
    @{ Label = 'Pride and Prejudice compact'; File = 'pride-and-prejudice.txt'; Compact = '1' },
    @{ Label = 'Frankenstein baseline'; File = 'frankenstein.txt'; Compact = '0' },
    @{ Label = 'Frankenstein compact'; File = 'frankenstein.txt'; Compact = '1' },
    @{ Label = 'Moby-Dick baseline'; File = 'moby-dick.txt'; Compact = '0' },
    @{ Label = 'Moby-Dick compact'; File = 'moby-dick.txt'; Compact = '1' }
)
$env:STINGRAY_CPU_THREADS = '12'
foreach ($case in $cases) {
    $env:STINGRAY_Q4E_QSA_COMPACT = $case.Compact
    $file = Join-Path $CorpusDirectory $case.File
    "=== $($case.Label) $(Get-Date -Format o) ===" | Tee-Object -FilePath $results -Append
    & dotnet run --project $project -c Release -f net10.0 --no-build -- perplexity `
        -m $Model -f $file -c $Tokens --batched --batch-chunk-size 512 2>&1 |
        Tee-Object -FilePath $results -Append
    if ($LASTEXITCODE -ne 0) { throw "Perplexity run failed for $($case.Label)" }
}
Get-Content $results | Select-String '^===|^tokens scored:|^mean NLL:|^elapsed:'
