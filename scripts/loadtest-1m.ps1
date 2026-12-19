<#
.SYNOPSIS
Runs the 1,000,000-request end-to-end HTTP load test against a local rembg server.

.DESCRIPTION
Builds rembg-cli and rembg-loadtest in release mode, starts the HTTP server
against a tiny real ONNX model (u2net_custom), runs rembg-loadtest with real
HTTP multipart requests, and saves the JSON report to loadtest-1m-report.json.

.PARAMETER ModelPath
Path to a tiny real ONNX model file implementing the u2net_custom contract
(float32 input [1,3,320,320], float32 output [1,1,320,320]). If omitted, the
script checks $env:REMBG_TINY_MODEL and then tests\fixtures\onnx\tiny_u2net.onnx.

.PARAMETER HomeDir
Optional isolated REMBG_HOME directory. Defaults to a unique temporary
directory under $env:TEMP (rembg-loadtest-<guid>).

.EXAMPLE
.\scripts\loadtest-1m.ps1 -ModelPath C:\models\tiny.onnx

.EXAMPLE
.\scripts\loadtest-1m.ps1 -Requests 1000000 -Concurrency 64 -Port 7000
#>
[CmdletBinding()]
param(
    [int]$Requests = 1000000,
    [int]$Concurrency = 64,
    [int]$Port = 7000,
    [int]$Warmup = 100,
    [int]$ProgressEvery = 100000,
    [int]$TimeoutSecs = 120,
    [int]$ServerStartTimeoutSecs = 60,
    [string]$ModelPath = "",
    [string]$ReportPath = "",
    [string]$TargetDir = "",
    [string]$HomeDir = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

if ($Requests -lt 1) { throw "-Requests must be at least 1." }
if ($Concurrency -lt 1) { throw "-Concurrency must be at least 1." }
if ($Port -lt 1 -or $Port -gt 65535) { throw "-Port must be between 1 and 65535." }

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($repoRoot)) {
    $repoRoot = (Get-Location).Path
}

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:CARGO_TARGET_DIR)) {
        $TargetDir = $env:CARGO_TARGET_DIR
    } else {
        $TargetDir = Join-Path $repoRoot "target"
    }
}
if (-not [System.IO.Path]::IsPathRooted($TargetDir)) {
    $TargetDir = Join-Path $repoRoot $TargetDir
}
$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)

if ([string]::IsNullOrWhiteSpace($ReportPath)) {
    $ReportPath = Join-Path $repoRoot "loadtest-1m-report.json"
} elseif (-not [System.IO.Path]::IsPathRooted($ReportPath)) {
    $ReportPath = Join-Path $repoRoot $ReportPath
}
$ReportPath = [System.IO.Path]::GetFullPath($ReportPath)
$reportParent = Split-Path -Parent $ReportPath
if (-not [string]::IsNullOrWhiteSpace($reportParent) -and -not (Test-Path -LiteralPath $reportParent)) {
    New-Item -ItemType Directory -Path $reportParent -Force | Out-Null
}

# Locate the tiny real ONNX model.
$tinySource = $null
if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
        throw "Tiny ONNX model not found at -ModelPath '$ModelPath'."
    }
    $tinySource = (Resolve-Path -LiteralPath $ModelPath).Path
} elseif (-not [string]::IsNullOrWhiteSpace($env:REMBG_TINY_MODEL)) {
    if (-not (Test-Path -LiteralPath $env:REMBG_TINY_MODEL -PathType Leaf)) {
        throw "REMBG_TINY_MODEL points to a missing file: '$($env:REMBG_TINY_MODEL)'."
    }
    $tinySource = (Resolve-Path -LiteralPath $env:REMBG_TINY_MODEL).Path
} else {
    $fixture = Join-Path $repoRoot "tests\fixtures\onnx\tiny_u2net.onnx"
    if (Test-Path -LiteralPath $fixture -PathType Leaf) {
        $tinySource = (Resolve-Path -LiteralPath $fixture).Path
    }
}
if ($null -eq $tinySource) {
    throw ("No tiny ONNX model found. Provide -ModelPath <path>, set REMBG_TINY_MODEL, " +
        "or use tests\fixtures\onnx\tiny_u2net.onnx. " +
        "The model must accept float32 input [1,3,320,320] and return float32 [1,1,320,320] " +
        "(the u2net_custom contract). See docs\LOAD_TESTING.md for details.")
}

$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if ($null -eq $cargo) {
    throw "cargo was not found on PATH. Install Rust (https://rustup.rs) and retry."
}

if (-not $SkipBuild) {
    Write-Host "[loadtest] Building release binaries (rembg-cli, rembg-loadtest)..."
    Push-Location -Path $repoRoot
    try {
        # Native tools write progress to stderr. Under Windows PowerShell 5.1,
        # redirected stderr becomes an error record that terminates the script
        # when $ErrorActionPreference is Stop, so scope Continue around the
        # native invocation and check the exit code explicitly.
        $previousErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & cargo build --release -p rembg-cli -p rembg-loadtest --locked --target-dir $TargetDir
            $buildExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }
        if ($buildExitCode -ne 0) {
            throw "cargo build failed with exit code $buildExitCode."
        }
    } finally {
        Pop-Location
    }
}

$releaseDir = Join-Path $TargetDir "release"
$rembgExe = Join-Path $releaseDir "rembg.exe"
$loadtestExe = Join-Path $releaseDir "rembg-loadtest.exe"
if (-not (Test-Path -LiteralPath $rembgExe -PathType Leaf)) {
    throw "Server binary not found: $rembgExe (build with: cargo build --release -p rembg-cli -p rembg-loadtest --locked)."
}
if (-not (Test-Path -LiteralPath $loadtestExe -PathType Leaf)) {
    throw "Load-test binary not found: $loadtestExe (build with: cargo build --release -p rembg-cli -p rembg-loadtest --locked)."
}

# Prepare an isolated REMBG_HOME with the tiny model inside the models root.
if ([string]::IsNullOrWhiteSpace($HomeDir)) {
    $tempRoot = $env:TEMP
    if ([string]::IsNullOrWhiteSpace($tempRoot)) {
        $tempRoot = [System.IO.Path]::GetTempPath()
    }
    $loadtestHome = Join-Path $tempRoot ("rembg-loadtest-" + [System.Guid]::NewGuid().ToString("N"))
} else {
    if (-not [System.IO.Path]::IsPathRooted($HomeDir)) {
        $HomeDir = Join-Path $repoRoot $HomeDir
    }
    $loadtestHome = [System.IO.Path]::GetFullPath($HomeDir)
}
$modelDir = Join-Path (Join-Path $loadtestHome "models") "u2net_custom"
if (-not (Test-Path -LiteralPath $modelDir)) {
    New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
}
$modelDest = Join-Path $modelDir "tiny.onnx"
if ($tinySource -ne $modelDest) {
    Copy-Item -LiteralPath $tinySource -Destination $modelDest -Force
}
Write-Host "[loadtest] Using isolated REMBG_HOME: $loadtestHome"

$serverOutLog = Join-Path $loadtestHome "server.stdout.log"
$serverErrLog = Join-Path $loadtestHome "server.stderr.log"

$oldRembgHome = $env:REMBG_HOME
$oldU2netHome = $env:U2NET_HOME
$serverProcess = $null
$loadtestExit = 1
$passed = $false

try {
    $env:REMBG_HOME = $loadtestHome
    # REMBG_HOME should be authoritative for this isolated run.
    Remove-Item Env:U2NET_HOME -ErrorAction SilentlyContinue

    if (Test-Path -LiteralPath $ReportPath) {
        Remove-Item -LiteralPath $ReportPath -Force
    }
    if (Test-Path -LiteralPath $serverOutLog) {
        Remove-Item -LiteralPath $serverOutLog -Force
    }
    if (Test-Path -LiteralPath $serverErrLog) {
        Remove-Item -LiteralPath $serverErrLog -Force
    }

    $serverArgs = @(
        "s",
        "--host", "127.0.0.1",
        "--port", "$Port",
        "--no-ui",
        "--max-sessions", "4",
        "--log_level", "warn"
    )
    Write-Host "[loadtest] Starting server on http://127.0.0.1:$Port ..."
    $serverProcess = Start-Process -FilePath $rembgExe -ArgumentList $serverArgs -WorkingDirectory $repoRoot -PassThru -NoNewWindow -RedirectStandardOutput $serverOutLog -RedirectStandardError $serverErrLog

    $healthUrls = @(
        "http://127.0.0.1:$Port/healthz"
    )
    $ready = $false
    $deadline = (Get-Date).AddSeconds($ServerStartTimeoutSecs)
    while ((Get-Date) -lt $deadline) {
        if ($serverProcess.HasExited) {
            $errTail = ""
            if (Test-Path -LiteralPath $serverErrLog) {
                $errTail = (Get-Content -LiteralPath $serverErrLog -Tail 20 -ErrorAction SilentlyContinue) -join [Environment]::NewLine
            }
            throw "rembg server exited early with code $($serverProcess.ExitCode). Server stderr:`n$errTail"
        }
        foreach ($healthUrl in $healthUrls) {
            try {
                $response = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2
                if ($response.StatusCode -eq 200) {
                    $ready = $true
                    break
                }
            } catch {
                # Server not ready yet.
            }
        }
        if ($ready) {
            break
        }
        Start-Sleep -Milliseconds 250
    }
    if (-not $ready) {
        throw "rembg server did not become ready within $ServerStartTimeoutSecs seconds (tried /healthz)."
    }
    Write-Host "[loadtest] Server is ready."

    $extrasJson = (@{ model_path = $modelDest } | ConvertTo-Json -Compress)
    $extrasEncoded = [System.Uri]::EscapeDataString($extrasJson)
    $endpoint = "http://127.0.0.1:$Port/api/remove"

    $loadtestArgs = @(
        "--url", $endpoint,
        "--requests", "$Requests",
        "--concurrency", "$Concurrency",
        "--generate-image",
        "--model", "u2net_custom",
        "--query", "extras=$extrasEncoded",
        "--warmup", "$Warmup",
        "--progress-every", "$ProgressEvery",
        "--timeout-secs", "$TimeoutSecs",
        "--output", $ReportPath
    )

    Write-Host ("[loadtest] Running {0:N0} real HTTP requests with concurrency {1} against {2}" -f $Requests, $Concurrency, $endpoint)
    Write-Host "[loadtest] Expected runtime depends on CPU and concurrency. The tiny model still runs real image decode, ONNX inference, and PNG encode work, so 1,000,000 requests typically takes minutes to tens of minutes."
    # rembg-loadtest writes progress and status to stderr; keep stderr output
    # from becoming a terminating error when the caller redirects 2>&1 under
    # Windows PowerShell 5.1, and check the native exit code explicitly.
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $loadtestExe @loadtestArgs
        $loadtestExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    $serverAlive = -not $serverProcess.HasExited
    if (-not $serverAlive) {
        $errTail = ""
        if (Test-Path -LiteralPath $serverErrLog) {
            $errTail = (Get-Content -LiteralPath $serverErrLog -Tail 20 -ErrorAction SilentlyContinue) -join [Environment]::NewLine
        }
        Write-Host "[loadtest] Server exited during the load test with code $($serverProcess.ExitCode). Server stderr:`n$errTail"
    }

    $failureTotal = -1
    if (Test-Path -LiteralPath $ReportPath -PathType Leaf) {
        try {
            $report = Get-Content -LiteralPath $ReportPath -Raw | ConvertFrom-Json
            $failureTotal = 0
            if ($null -ne $report.failures) {
                foreach ($property in $report.failures.PSObject.Properties) {
                    $failureTotal += [int64]$property.Value
                }
            }
            if (($loadtestExit -eq 0) -and $serverAlive -and ($report.requested -eq $Requests) -and ($report.completed -eq $Requests) -and ($report.successes -eq $Requests) -and ($failureTotal -eq 0)) {
                $passed = $true
            }
            Write-Host ("[loadtest] Report: completed={0}/{1} requested={2} successes={3} failures={4} elapsed={5}s rps={6}" -f $report.completed, $report.requested, $Requests, $report.successes, $failureTotal, $report.elapsed_secs, $report.requests_per_sec)
        } catch {
            Write-Host "[loadtest] Failed to parse report ${ReportPath}: $($_.Exception.Message)"
        }
    } else {
        Write-Host "[loadtest] Report file was not created: $ReportPath"
    }

    if ($passed) {
        Write-Host "[loadtest] PASS: $Requests real HTTP requests completed with zero failures. Report: $ReportPath"
        Write-Host "[loadtest] Server logs: $serverOutLog and $serverErrLog"
    } else {
        Write-Host "[loadtest] FAIL: exit code $loadtestExit, serverAlive=$serverAlive, report: $ReportPath"
        Write-Host "[loadtest] Server logs: $serverOutLog and $serverErrLog"
    }
} finally {
    if ($null -ne $serverProcess) {
        try {
            if (-not $serverProcess.HasExited) {
                Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
                $serverProcess.WaitForExit(5000) | Out-Null
            }
        } catch {
            # Best-effort cleanup.
        }
    }
    if ($null -eq $oldRembgHome) {
        Remove-Item Env:REMBG_HOME -ErrorAction SilentlyContinue
    } else {
        $env:REMBG_HOME = $oldRembgHome
    }
    if ($null -eq $oldU2netHome) {
        Remove-Item Env:U2NET_HOME -ErrorAction SilentlyContinue
    } else {
        $env:U2NET_HOME = $oldU2netHome
    }
}

if ($passed) {
    exit 0
} else {
    exit 1
}
