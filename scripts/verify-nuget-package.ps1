[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+([-.][0-9A-Za-z.-]+)?$')]
    [string] $PackageVersion,
    [ValidateSet('Debug', 'Release')]
    [string] $Configuration = 'Release',
    [string] $OutputDirectory,
    [switch] $SkipTests
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$packageProjects = @(
    @{ Id = 'OpenTail.Stingray'; Project = 'src\OpenTail.Stingray\OpenTail.Stingray.csproj' },
    @{ Id = 'OpenTail.Stingray.Server'; Project = 'src\OpenTail.Stingray.Server\OpenTail.Stingray.Server.csproj' },
    @{ Id = 'OpenTail.Stingray.Cli'; Project = 'src\OpenTail.Stingray.Cli\OpenTail.Stingray.Cli.csproj' }
)
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $projectRoot 'artifacts\nuget'
}
else {
    $OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory, $projectRoot)
}
$packagePaths = @{}
foreach ($package in $packageProjects) {
    $packagePaths[$package.Id] = Join-Path $OutputDirectory "$($package.Id).$PackageVersion.nupkg"
}
$smokeRoot = Join-Path ([IO.Path]::GetTempPath()) ("opentail-nuget-smoke-" + [guid]::NewGuid().ToString('N'))
$serverSmokeRoot = Join-Path ([IO.Path]::GetTempPath()) ("opentail-server-smoke-" + [guid]::NewGuid().ToString('N'))
$cliSmokeRoot = Join-Path ([IO.Path]::GetTempPath()) ("opentail-cli-smoke-" + [guid]::NewGuid().ToString('N'))
$smokeRoot11 = Join-Path ([IO.Path]::GetTempPath()) ("opentail-nuget-smoke-net11-" + [guid]::NewGuid().ToString('N'))
$serverSmokeRoot11 = Join-Path ([IO.Path]::GetTempPath()) ("opentail-server-smoke-net11-" + [guid]::NewGuid().ToString('N'))

try {
    $versionLine = Select-String -LiteralPath (Join-Path $projectRoot 'Directory.Build.props') -Pattern '<Version>([^<]+)</Version>' | Select-Object -First 1
    if ($null -eq $versionLine -or $versionLine.Matches.Count -eq 0) {
        throw 'Could not find the release <Version> in Directory.Build.props.'
    }
    $sourceVersion = $versionLine.Matches[0].Groups[1].Value
    if ($sourceVersion -ne $PackageVersion) {
        throw "PackageVersion '$PackageVersion' does not match Directory.Build.props version '$sourceVersion'."
    }

    if (-not $SkipTests) {
        # Match the hosted release gate. Sessions/ForwardPass/Server each split into a `.Fast`
        # project (no real model/GPU device -- the bulk of each suite's coverage) and a
        # plain-named heavy project (real model, skipped by default via STINGRAY_RUN_HEAVY_TESTS).
        # Only the `.Fast` siblings run here: on a machine with no models/ (or with
        # STINGRAY_RUN_HEAVY_TESTS unset), every test in the heavy projects would skip, and
        # Microsoft.Testing.Platform treats an all-skipped run as a failure (exit 8, "Zero tests
        # ran") regardless of --minimum-expected-tests. Run the heavy projects separately with
        # STINGRAY_RUN_HEAVY_TESTS=1 on a model-provisioned machine if you need that coverage too.
        $releaseTestProjects = @(
            'tests\OpenTail.Stingray.Tests.Core\OpenTail.Stingray.Tests.Core.csproj',
            'tests\OpenTail.Stingray.Tests.Pipeline\OpenTail.Stingray.Tests.Pipeline.csproj',
            'tests\OpenTail.Stingray.Tests.Server.Fast\OpenTail.Stingray.Tests.Server.Fast.csproj',
            'tests\OpenTail.Stingray.Tests.TurboQuant\OpenTail.Stingray.Tests.TurboQuant.csproj',
            'tests\OpenTail.Stingray.Tests.Cli\OpenTail.Stingray.Tests.Cli.csproj',
            'tests\OpenTail.Stingray.Tests.Sessions.Fast\OpenTail.Stingray.Tests.Sessions.Fast.csproj',
            'tests\OpenTail.Stingray.Tests.Vision\OpenTail.Stingray.Tests.Vision.csproj',
            # Largest suite, and it was missing here for the same reason it was missing from CI:
            # it carries most of the CPU inference, batching, KV-cache and quantisation-parity
            # coverage, so a release could be validated without it ever running.
            'tests\OpenTail.Stingray.Tests.ForwardPass.Fast\OpenTail.Stingray.Tests.ForwardPass.Fast.csproj'
        )
        foreach ($testProject in $releaseTestProjects) {
            & dotnet test (Join-Path $projectRoot $testProject) -c $Configuration --verbosity minimal -- --minimum-expected-tests 1
            if ($LASTEXITCODE -ne 0) { throw "Managed release test failed: $testProject" }
        }
    }

    New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
    foreach ($package in $packageProjects) {
        & dotnet pack (Join-Path $projectRoot $package.Project) -c $Configuration --no-restore -o $OutputDirectory
        if ($LASTEXITCODE -ne 0) { throw "dotnet pack failed: $($package.Id)" }
        if (-not (Test-Path -LiteralPath $packagePaths[$package.Id])) {
            throw "Expected package was not produced: $($packagePaths[$package.Id])"
        }
    }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $requiredEntriesByPackage = @{
        'OpenTail.Stingray' = @('README.md', 'THIRD_PARTY_NOTICES.md', 'lib/net10.0/OpenTail.Stingray.Core.dll', 'lib/net10.0/OpenTail.Stingray.Cpu.dll', 'lib/net10.0/OpenTail.Stingray.Engine.dll', 'lib/net10.0/OpenTail.Stingray.Vulkan.dll', 'lib/net10.0/OpenTail.Stingray.Cuda.dll')
        'OpenTail.Stingray.Server' = @('README.md', 'THIRD_PARTY_NOTICES.md', 'lib/net10.0/OpenTail.Stingray.Server.dll')
        'OpenTail.Stingray.Cli' = @('README.md', 'THIRD_PARTY_NOTICES.md', 'tools/net10.0/any/stingray.dll')
    }
    # The net11.0 checks follow the projects: they run only while the packages target net11.0 (commented out of the
    # project files on 2026-12-16). Read as XML so the commented-out value does not count.
    $net11Flags = @($packageProjects | ForEach-Object {
        $projectXml = [xml](Get-Content -Raw -LiteralPath (Join-Path $projectRoot $_.Project))
        $frameworks = @($projectXml.SelectNodes('/Project/PropertyGroup/TargetFrameworks') | ForEach-Object { $_.InnerText -split ';' })
        if ($frameworks -notcontains 'net10.0') { throw "$($_.Id) does not target net10.0; found: $($frameworks -join ', ')" }
        $frameworks -contains 'net11.0'
    })
    if (@($net11Flags | Select-Object -Unique).Count -ne 1) { throw 'Some packages target net11.0 and some do not.' }
    $targetsNet11 = $net11Flags[0]
    Write-Host "Packages target net11.0: $targetsNet11"
    # When both are targeted, require the net11.0 entry for every net10.0 entry.
    if ($targetsNet11) { foreach ($key in @($requiredEntriesByPackage.Keys)) {
        $base = @($requiredEntriesByPackage[$key])
        $requiredEntriesByPackage[$key] = @($base) + @($base | Where-Object { $_ -like '*net10.0*' } | ForEach-Object { $_ -replace 'net10\.0', 'net11.0' })
    } }
    foreach ($package in $packageProjects) {
        $archive = [IO.Compression.ZipFile]::OpenRead($packagePaths[$package.Id])
        try {
            $entries = @($archive.Entries.FullName)
            $missing = @($requiredEntriesByPackage[$package.Id] | Where-Object { $_ -notin $entries })
            if ($missing.Count -gt 0) { throw "$($package.Id) is missing required entries: $($missing -join ', ')" }
        }
        finally { $archive.Dispose() }
    }

    New-Item -ItemType Directory -Path $smokeRoot | Out-Null
    & dotnet new console --framework net10.0 --output $smokeRoot --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the local-consumer smoke project.' }
    $smokeProject = (Get-ChildItem -LiteralPath $smokeRoot -Filter '*.csproj' -File | Select-Object -First 1).FullName
    if ([string]::IsNullOrEmpty($smokeProject)) { throw 'The local-consumer project file was not created.' }
    & dotnet add $smokeProject package OpenTail.Stingray --version $PackageVersion --source $OutputDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Local-consumer package restore failed.' }
    @'
using OpenTail.Stingray.Core;
Console.WriteLine(typeof(GgufModel).Assembly.GetName().Name);
'@ | Set-Content -NoNewline (Join-Path $smokeRoot 'Program.cs')
    & dotnet run --project $smokeProject -c $Configuration --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'Local-consumer package execution failed.' }

    # Server is a library intended for an ASP.NET Core host, so compile a clean Web SDK consumer
    # rather than attempting to run it without a model. This catches a broken framework-reference
    # or transitive package contract that a contents-only ZIP inspection cannot see.
    & dotnet new web --framework net10.0 --output $serverSmokeRoot --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the local server-consumer smoke project.' }
    $serverSmokeProject = (Get-ChildItem -LiteralPath $serverSmokeRoot -Filter '*.csproj' -File | Select-Object -First 1).FullName
    if ([string]::IsNullOrEmpty($serverSmokeProject)) { throw 'The local server-consumer project file was not created.' }
    & dotnet add $serverSmokeProject package OpenTail.Stingray.Server --version $PackageVersion --source $OutputDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Local server-consumer package restore failed.' }
    @'
using OpenTail.Stingray.Server;

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddOpenTailStingray(options => options.ModelPath = "model.gguf");
var app = builder.Build();
app.MapOpenTailStingray();
'@ | Set-Content -NoNewline (Join-Path $serverSmokeRoot 'Program.cs')
    & dotnet build $serverSmokeProject -c $Configuration --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'Local server-consumer package compilation failed.' }

    # Same two consumers against net11.0 (the net11.0 builds of the packages).
    if ($targetsNet11) {
    New-Item -ItemType Directory -Path $smokeRoot11 | Out-Null
    & dotnet new console --framework net11.0 --output $smokeRoot11 --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the net11.0 local-consumer smoke project.' }
    $smokeProject11 = (Get-ChildItem -LiteralPath $smokeRoot11 -Filter '*.csproj' -File | Select-Object -First 1).FullName
    if ([string]::IsNullOrEmpty($smokeProject11)) { throw 'The net11.0 local-consumer project file was not created.' }
    & dotnet add $smokeProject11 package OpenTail.Stingray --version $PackageVersion --source $OutputDirectory
    if ($LASTEXITCODE -ne 0) { throw 'net11.0 local-consumer package restore failed.' }
    @'
using OpenTail.Stingray.Core;
Console.WriteLine(typeof(GgufModel).Assembly.GetName().Name);
'@ | Set-Content -NoNewline (Join-Path $smokeRoot11 'Program.cs')
    & dotnet run --project $smokeProject11 -c $Configuration --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'net11.0 local-consumer package execution failed.' }
    & dotnet new web --framework net11.0 --output $serverSmokeRoot11 --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the net11.0 server-consumer smoke project.' }
    $serverSmokeProject11 = (Get-ChildItem -LiteralPath $serverSmokeRoot11 -Filter '*.csproj' -File | Select-Object -First 1).FullName
    if ([string]::IsNullOrEmpty($serverSmokeProject11)) { throw 'The net11.0 server-consumer project file was not created.' }
    & dotnet add $serverSmokeProject11 package OpenTail.Stingray.Server --version $PackageVersion --source $OutputDirectory
    if ($LASTEXITCODE -ne 0) { throw 'net11.0 server-consumer package restore failed.' }
    @'
using OpenTail.Stingray.Server;

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddOpenTailStingray(options => options.ModelPath = "model.gguf");
var app = builder.Build();
app.MapOpenTailStingray();
'@ | Set-Content -NoNewline (Join-Path $serverSmokeRoot11 'Program.cs')
    & dotnet build $serverSmokeProject11 -c $Configuration --no-restore
    if ($LASTEXITCODE -ne 0) { throw 'net11.0 server-consumer package compilation failed.' }
    }

    & dotnet tool install --tool-path $cliSmokeRoot OpenTail.Stingray.Cli --version $PackageVersion --add-source $OutputDirectory
    if ($LASTEXITCODE -ne 0) { throw 'CLI package installation from the local source failed.' }
    $cliCommand = Join-Path $cliSmokeRoot $(if ($IsWindows) { 'stingray.exe' } else { 'stingray' })
    & $cliCommand --version
    if ($LASTEXITCODE -ne 0) { throw 'CLI package did not execute its version command.' }
    Write-Host "NuGet package smoke test passed: $($packagePaths.Values -join ', ')"
}
finally {
    if (Test-Path -LiteralPath $smokeRoot) { Remove-Item -LiteralPath $smokeRoot -Recurse -Force }
    if (Test-Path -LiteralPath $serverSmokeRoot) { Remove-Item -LiteralPath $serverSmokeRoot -Recurse -Force }
    if (Test-Path -LiteralPath $cliSmokeRoot) { Remove-Item -LiteralPath $cliSmokeRoot -Recurse -Force }
    if (Test-Path -LiteralPath $smokeRoot11) { Remove-Item -LiteralPath $smokeRoot11 -Recurse -Force }
    if (Test-Path -LiteralPath $serverSmokeRoot11) { Remove-Item -LiteralPath $serverSmokeRoot11 -Recurse -Force }
}
