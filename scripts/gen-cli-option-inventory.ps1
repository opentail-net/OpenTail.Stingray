<#
.SYNOPSIS
    Regenerates the per-command option tables in docs/reference/cli-option-inventory.md from source.

.DESCRIPTION
    Scans [CommandOption(...)] / [Description(...)] pairs under src/OpenTail.Stingray.Cli and
    rewrites each "## <Command>" table. The inventory had drifted to 96 rows against 149 declared
    options, and a hand-maintained table cannot track a surface that size — the doc itself asked
    for "a checked-in generator or test-backed extraction".

    The Class column is HAND classification, so existing values are preserved by option name and
    command. New rows arrive blank for a human to fill in; that is the point of the column.

    Run it with PowerShell 7 (pwsh): Windows PowerShell orders the names differently.

.PARAMETER Check
    Do not write. Exit 1 if the file would change. For CI / a release gate.
#>
[CmdletBinding()]
param([switch]$Check)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$cliDir = Join-Path $root 'src\OpenTail.Stingray.Cli'
$docPath = Join-Path $root 'docs\reference\cli-option-inventory.md'

# Command name comes from the settings class's enclosing command type, e.g. RunCommand.Settings.
$rows = [System.Collections.Generic.List[object]]::new()
foreach ($file in Get-ChildItem -Path $cliDir -Filter *.cs -Recurse |
         Where-Object { $_.FullName -notlike '*obj*' -and $_.FullName -notlike '*bin*' }) {
    $lines = [IO.File]::ReadAllLines($file.FullName)
    # Partial-class files (RunCommand.Settings.cs) belong to their command (RunCommand).
    $command = ([IO.Path]::GetFileNameWithoutExtension($file.Name) -split '\.')[0]
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $m = [regex]::Match($lines[$i], '\[CommandOption\("([^"]+)"[^\]]*\)\]')
        if (-not $m.Success) { continue }
        # Longest alias is the readable one; Spectre lists them short-first.
        $names = $m.Groups[1].Value -split '\|'
        # @() is load-bearing: PowerShell unwraps a single-element Sort-Object result to a
        # scalar string, and [0] on a string yields its first CHARACTER — every single-alias
        # option came out named "-".
        # Of two equally long aliases the first declared one wins: Windows PowerShell sorts ties at random, which lost their Class.
        $name = @($names | Sort-Object -Property @{ Expression = { $_.Length }; Descending = $true }, @{ Expression = { [array]::IndexOf($names, $_) } })[0]
        $desc = ''
        for ($j = $i + 1; $j -lt [Math]::Min($i + 4, $lines.Count); $j++) {
            if ($lines[$j] -notmatch '\[Description\(') { continue }
            # The attribute may be a single-line literal ([Description("...")]) or a
            # multi-line concatenation ([Description("..." +\n    "..." +\n    "...")]) --
            # accumulate lines until one closes the attribute, then pull out every
            # double-quoted segment (handles \" escapes) and join them. This also covers
            # the single-line case: one quoted segment, joined with nothing else.
            $descLines = [System.Collections.Generic.List[string]]::new()
            $k = $j
            while ($k -lt $lines.Count) {
                $descLines.Add($lines[$k])
                if ($lines[$k] -match '\)\]\s*$') { break }
                $k++
            }
            $joined = [string]::Join("`n", $descLines)
            $parts = [regex]::Matches($joined, '"((?:[^"\\]|\\.)*)"') | ForEach-Object { $_.Groups[1].Value }
            $desc = [string]::Join('', $parts)
            break
        }
        $desc = $desc -replace '\\"', '"' -replace '\|', '\|'
        $rows.Add([pscustomobject]@{ Command = $command; Name = $name; Description = $desc })
    }
}

# Preserve hand-written Class values, keyed on command + option name.
$existing = @{}
$doc = [IO.File]::ReadAllText($docPath) # not Get-Content: Windows PowerShell reads UTF-8 without a mark as ANSI
$currentCmd = ''
foreach ($line in ($doc -split "`r?`n")) {
    if ($line -match '^##\s+(\S+)') { $currentCmd = $Matches[1]; continue }
    $r = [regex]::Match($line, '^\|\s*`([^`]+)`\s*\|([^|]*)\|')
    if ($r.Success) { $existing["$currentCmd|$($r.Groups[1].Value)"] = $r.Groups[2].Value.Trim() }
}

$sb = [System.Text.StringBuilder]::new()
foreach ($group in $rows | Group-Object Command | Sort-Object Name) {
    [void]$sb.AppendLine("## $($group.Name)")
    [void]$sb.AppendLine()
    [void]$sb.AppendLine('| Option | Class | Description |')
    [void]$sb.AppendLine('|---|---|---|')
    foreach ($row in $group.Group | Sort-Object -Property Name -Unique) {
        $cls = $existing["$($group.Name)|$($row.Name)"]
        [void]$sb.AppendLine("| ``$($row.Name)`` | $cls | $($row.Description) |")
    }
    [void]$sb.AppendLine()
}

Write-Host "options found: $($rows.Count) across $(($rows | Group-Object Command).Count) command files"
# Compare on normalised line endings — a CRLF/LF difference is not staleness, and comparing raw
# text made -Check report stale immediately after a successful regeneration.
$normalise = { param($t) ($t -replace "`r`n", "`n").TrimEnd() }
$expected = & $normalise $sb.ToString()
$actual   = & $normalise $doc

# The doc is a hand-written preamble followed by the generated per-command tables, which start at the first
# command heading. The preamble also declares the option and command-file counts (test-guarded), so those are
# refreshed here too: nobody has to merge a separate generated file by hand.
$groups = @($rows | Group-Object Command | Sort-Object Name)
$firstHeading = "## $($groups[0].Name)"
$tableStart = $doc.IndexOf($firstHeading, [StringComparison]::Ordinal)
if ($tableStart -lt 0) { throw "could not find '$firstHeading' in $docPath; the doc layout changed" }
$preamble = $doc.Substring(0, $tableStart)
$countSentence = "**$($rows.Count) option declarations** across $($groups.Count) command files"
$countPattern = '\*\*\d+ option declarations\*\* across \d+ command files'

if ($Check) {
    $tablesCurrent = $actual.Contains($expected)
    $countCurrent = $preamble.Contains($countSentence)
    if (-not $tablesCurrent -or -not $countCurrent) {
        Write-Host "cli-option-inventory.md is stale (tables current: $tablesCurrent, count sentence current: $countCurrent) - run scripts/gen-cli-option-inventory.ps1"
        exit 1
    }
    Write-Host 'tables and count are current.'
    exit 0
}

$eol = if ($doc.Contains("`r`n")) { "`r`n" } else { "`n" }
$newPreamble = [regex]::Replace($preamble, $countPattern, $countSentence)
$newTables = ($sb.ToString() -replace "`r?`n", $eol)
[IO.File]::WriteAllText($docPath, $newPreamble + $newTables)
Write-Host "updated docs/reference/cli-option-inventory.md in place ($($rows.Count) options, $($groups.Count) commands)"
