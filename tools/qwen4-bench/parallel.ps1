#requires -Version 7.0
<#
.SYNOPSIS
    Time concurrent greedy requests against a running Stingray or llama.cpp server.
.DESCRIPTION
    Start a fresh server for each build with at least as many slots as prompts.
    A short warm-up runs outside the timed group. Each group sends every prompt
    concurrently. Compare builds with identical -Run, -Cases and -MaxTokens.
    Save results with Export-Csv and use -Reference on the next build to check
    exact text, prompt and completion counts, and finish reasons.
.EXAMPLE
    ./parallel.ps1 -Url http://127.0.0.1:8080 -Label before | Export-Csv before.csv
    ./parallel.ps1 -Url http://127.0.0.1:8080 -Label after -Reference before.csv
#>
param(
    [string] $Url = 'http://127.0.0.1:8080',
    [string] $Label = 'run',
    [ValidateSet('code','edit','extract','json','prose')]
    [string[]] $Cases = @('edit','extract'),
    [ValidateRange(1,4092)] [int] $MaxTokens = 300,
    [int] $Run = 1,
    [string] $Reference
)
$ErrorActionPreference = 'Stop'
$client = [Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromHours(1)
function Start-ChatRequest([string] $Prompt, [int] $Limit) {
    $body = @{
        model = 'q'; temperature = 0; max_tokens = $Limit
        messages = @(@{ role = 'user'; content = $Prompt })
        reasoning_effort = 'none'; chat_template_kwargs = @{ reasoning_effort = 'off' }
    } | ConvertTo-Json -Depth 6
    $content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    $client.PostAsync("$Url/v1/chat/completions", $content)
}
function Read-ChatResponse($Request) {
    $response = $Request.GetAwaiter().GetResult()
    try {
        $json = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        if (!$response.IsSuccessStatusCode) { throw "HTTP $([int] $response.StatusCode) $json" }
        $reply = ConvertFrom-Json -InputObject $json
        if (!$reply.choices -or !$reply.usage.completion_tokens) { throw "Invalid completion $json" }
        $reply
    } finally { $response.Dispose() }
}
try {
    $expected = if ($Reference) { Import-Csv -LiteralPath $Reference }
    $prompts = foreach ($name in $Cases) {
        "[run $Run]`n" + [IO.File]::ReadAllText((Join-Path $PSScriptRoot "prompts/$name.txt"))
    }
    [void](Read-ChatResponse (Start-ChatRequest 'Write three sentences about rivers.' 60))
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $tasks = @($prompts | ForEach-Object { Start-ChatRequest $_ $MaxTokens })
    [void][Threading.Tasks.Task]::WhenAll([Threading.Tasks.Task[]]$tasks).GetAwaiter().GetResult()
    $elapsed = $timer.Elapsed.TotalSeconds
    $replies = @($tasks | ForEach-Object { Read-ChatResponse $_ })
    $total = ($replies.usage.completion_tokens | Measure-Object -Sum).Sum
    for ($i = 0; $i -lt $Cases.Count; $i++) {
        $r = $replies[$i]
        $text = [string] $r.choices[0].message.content
        $digest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($text)))
        $row = [pscustomobject]@{
            Label = $Label; Run = $Run; Case = $Cases[$i]; Prompt = $r.usage.prompt_tokens
            Cached = [int]$r.usage.prompt_tokens_details.cached_tokens
            Written = $r.usage.completion_tokens; Finish = $r.choices[0].finish_reason
            GroupSeconds = [math]::Round($elapsed, 3); GroupTokensPerSecond = [math]::Round($total/$elapsed, 2)
            SHA256 = $digest
        }
        if ($Reference) {
            $match = @($expected | Where-Object { $_.Case -eq $row.Case -and $_.Run -eq $Run })
            if ($match.Count -ne 1) { throw "Expected one reference for $($row.Case), run $Run" }
            foreach ($field in 'Prompt','Written','Finish','SHA256') {
                if ($match[0].$field -ne $row.$field) { throw "$($row.Case) differs in $field" }
            }
        }
        $row
    }
} finally { $client.Dispose() }
