<#
.SYNOPSIS
    Launches the VerbaDiei backend and frontend and opens the app in your browser.
#>
[CmdletBinding()]
param(
    [switch]$Reload,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$RootDir = $PSScriptRoot
$FrontendDir = Join-Path $RootDir "frontend"
$BackendUrl = "http://127.0.0.1:8000"
$FrontendUrl = "http://127.0.0.1:5173"

function Stop-ProcessTree {
    param([System.Diagnostics.Process]$Process)
    if ($null -ne $Process -and -not $Process.HasExited) {
        & taskkill /PID $Process.Id /T /F 2>$null | Out-Null
    }
}

function Wait-HttpReady {
    param(
        [string]$Url,
        [System.Diagnostics.Process]$Process,
        [string]$Name,
        [int]$TimeoutSeconds = 30
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            throw "$Name exited unexpectedly (exit code $($Process.ExitCode))."
        }
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 400) {
                return
            }
        } catch {
            Start-Sleep -Milliseconds 300
        }
    }
    throw "Timed out waiting for $Name at $Url."
}

$backendProc = $null
$frontendProc = $null

try {
    if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
        Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
        Push-Location $FrontendDir
        try {
            & npm.cmd install
            if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
        } finally {
            Pop-Location
        }
    }

    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($null -ne $uvCmd) {
        $backendExe = $uvCmd.Source
        $backendArgs = @("run", "python", "scripts/run_dev.py", "--host", "127.0.0.1", "--port", "8000")
    } else {
        $venvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
        if (-not (Test-Path $venvPython)) {
            throw "Could not find 'uv' on PATH or a local .venv Python interpreter."
        }
        $backendExe = $venvPython
        $backendArgs = @("scripts/run_dev.py", "--host", "127.0.0.1", "--port", "8000")
    }
    if ($Reload) {
        $backendArgs += "--reload"
    }

    Write-Host "Starting backend ($BackendUrl)..." -ForegroundColor Cyan
    $backendProc = Start-Process -FilePath $backendExe -ArgumentList $backendArgs -WorkingDirectory $RootDir -NoNewWindow -PassThru

    Write-Host "Starting frontend ($FrontendUrl)..." -ForegroundColor Cyan
    $frontendProc = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "5173", "--strictPort") -WorkingDirectory $FrontendDir -NoNewWindow -PassThru

    Wait-HttpReady -Url "$BackendUrl/api/health" -Process $backendProc -Name "Backend"
    Wait-HttpReady -Url $FrontendUrl -Process $frontendProc -Name "Frontend"

    Write-Host ""
    Write-Host "VerbaDiei is ready at $FrontendUrl" -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor DarkGray
    Write-Host ""

    if (-not $NoBrowser) {
        Start-Process $FrontendUrl
    }

    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
} finally {
    Write-Host ""
    Write-Host "Stopping VerbaDiei servers..." -ForegroundColor Yellow
    Stop-ProcessTree -Process $frontendProc
    Stop-ProcessTree -Process $backendProc
}
