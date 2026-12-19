<#
.SYNOPSIS
  Sends the same chat requests to a running OpenAI-compatible server (Stingray or llama-server) and times them.
.DESCRIPTION
  One warm-up request, then every prompt in prompts/ per round: temperature 0, thinking off, up to -MaxTokens written. Prints the
  token counts, the wall time and a short hash of the answer, so two builds can be checked for identical text.
  Start one server at a time on a quiet machine, run builds alternately (A, B, A, B) and compare the token counts first.
.EXAMPLE
  ./compare.ps1 -Url http://127.0.0.1:5000 -Label before -Rounds 2
.EXAMPLE
  ./compare.ps1 -Url http://127.0.0.1:5000 -Label after -Conversations
#>
param(
    [string] $Url = 'http://127.0.0.1:5000',
    [string] $Label = 'run',
    [int] $Rounds = 1,
    [int] $MaxTokens = 300,
    # Two conversations with one system prompt taking turns, instead of the single prompts.
    [switch] $Conversations,
    # Exercise the 8,192-token head-history boundary (use a 12,288-token server context).
    [switch] $LongPrompt
)
$ErrorActionPreference = 'Stop'

function Send-Chat([object[]] $Messages, [int] $Limit) {
    $body = @{
        model = 'q'; messages = $Messages; temperature = 0; max_tokens = $Limit
        reasoning_effort = 'none'; chat_template_kwargs = @{ reasoning_effort = 'off' }
    } | ConvertTo-Json -Depth 6
    $clock = [Diagnostics.Stopwatch]::StartNew()
    # Bytes, not a string: Windows PowerShell 5.1 would send a string body as Latin-1.
    $reply = Invoke-RestMethod -Method Post -Uri "$Url/v1/chat/completions" -ContentType 'application/json; charset=utf-8' `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 3600
    [pscustomobject]@{
        Text = $reply.choices[0].message.content; Seconds = $clock.Elapsed.TotalSeconds
        Prompt = $reply.usage.prompt_tokens; Cached = [int]$reply.usage.prompt_tokens_details.cached_tokens; Written = $reply.usage.completion_tokens
    }
}

function Get-ShortHash([string] $Text) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { -join ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text))[0..3] | ForEach-Object { $_.ToString('x2') }) } finally { $sha.Dispose() }
}

$total = 0.0
[void](Send-Chat @(@{ role = 'user'; content = 'Write three sentences about rivers.' }) 60)

if ($LongPrompt) {
    # Only use the checked-in benchmark material. Repeat an example as background
    # to test long prefill, then ask for new code so copying cannot mask a missing head.
    $example = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'prompts/edit.txt'))
    $example = $example.Substring($example.IndexOf('public sealed class'))
    $question = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'prompts/code.txt'))
    foreach ($round in 1..$Rounds) {
        $context = "[run $round]`nReference code samples for style only.`n" + (($example + "`n`n") * 12)
        $r = Send-Chat @(@{ role = 'user'; content = "$context`nNew task`n$question" }) $MaxTokens
        if ($r.Prompt -le 8192) { throw "Only $($r.Prompt) prompt tokens. The history boundary was not exercised." }
        $total += $r.Seconds
        '{0} #{1} long {2:N2} s  prompt {3} (reused {4})  written {5}  text {6}' -f $Label, $round, $r.Seconds, $r.Prompt, $r.Cached, $r.Written, (Get-ShortHash $r.Text)
    }
}
elseif ($Conversations) {
    $system = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'prompts/handbook-system.md'))
    $questions = @{
        A = 'How much is the team plan and how many users does it allow?', 'Does it include single sign-on?', 'When is the invoice sent?'
        B = 'Where is my data stored?', 'How can I export it?', 'What is the API limit?'
    }
    $history = @{ A = @(@{ role = 'system'; content = $system }); B = @(@{ role = 'system'; content = $system }) }
    foreach ($turn in 0..2) {
        foreach ($who in 'A', 'B') {
            $history[$who] += @{ role = 'user'; content = $questions[$who][$turn] }
            $r = Send-Chat $history[$who] 80
            $history[$who] += @{ role = 'assistant'; content = $r.Text }
            $total += $r.Seconds
            '{0} {1}{2} {3,6:N1} s  prompt {4,5} (reused {5,5})  written {6,4}  text {7}' -f $Label, $who, ($turn + 1), $r.Seconds, $r.Prompt, $r.Cached, $r.Written, (Get-ShortHash $r.Text)
        }
    }
}
else {
    foreach ($round in 1..$Rounds) {
        foreach ($file in Get-ChildItem (Join-Path $PSScriptRoot 'prompts') -Filter *.txt | Sort-Object Name) {
            # The round number in front keeps a server from answering out of its prompt cache.
            $r = Send-Chat @(@{ role = 'user'; content = "[run $round]`n" + [IO.File]::ReadAllText($file.FullName) }) $MaxTokens
            $total += $r.Seconds
            '{0} #{1} {2,-8} {3,6:N1} s  prompt {4,5}  written {5,4}  text {6}' -f $Label, $round, $file.BaseName, $r.Seconds, $r.Prompt, $r.Written, (Get-ShortHash $r.Text)
        }
    }
}
'{0} total {1:N1} s' -f $Label, $total
