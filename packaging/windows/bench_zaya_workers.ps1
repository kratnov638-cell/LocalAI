[CmdletBinding()]
param(
    [string]$ModelPath = 'C:\LLM\zaya1-8b-coder-q6_k.gguf',
    [int[]]$WorkerCounts = @(1, 2, 4, 8, 16, 24, 32, 48, 64, 80)
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ReleaseRoot = Split-Path -Parent $PSScriptRoot
$Bench = Join-Path $ReleaseRoot 'build\localai-native-bench.exe'
$Engine = Join-Path $ReleaseRoot 'build\localai-engine.exe'
$NativeDll = Join-Path $ReleaseRoot 'engine\native_quant_v6.dll'

foreach ($Path in @($Bench, $Engine, $NativeDll, $ModelPath)) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Required benchmark file was not found: $Path"
    }
}

$PreviousDll = $env:LOCALAI_NATIVE_QUANT_DLL
$PreviousThreads = $env:LOCALAI_CPU_THREADS
try {
    $env:LOCALAI_NATIVE_QUANT_DLL = $NativeDll
    Remove-Item Env:LOCALAI_CPU_THREADS -ErrorAction SilentlyContinue
    Write-Host '=== VERIFIED ENGINE TOPOLOGY ===' -ForegroundColor Cyan
    $HardwareText = & $Engine hardware
    if ($LASTEXITCODE -ne 0) { throw 'The packaged engine hardware check failed.' }
    $Hardware = $HardwareText | ConvertFrom-Json
    $Hardware | ConvertTo-Json -Depth 6
    if ($Hardware.native_dll_version -ne 'v6' -or -not $Hardware.native_enabled) {
        throw "Native v6 is not active: $($Hardware.native_status)"
    }

    Write-Host "`n=== ZAYA Q6_K MATVEC WORKER SWEEP ===" -ForegroundColor Cyan
    Write-Host 'Each worker count runs in a fresh process so the native pool starts cleanly.'
    $RequestedWorkerCounts = @($WorkerCounts | Where-Object { $_ -ge 1 -and $_ -le [int]$Hardware.native_max_threads } | Select-Object -Unique)
    if ($RequestedWorkerCounts.Count -eq 0) {
        throw "No requested worker count is within native capacity 1..$($Hardware.native_max_threads)."
    }
    Write-Host ("Testing worker counts: {0}" -f ($RequestedWorkerCounts -join ', '))
    foreach ($Threads in $RequestedWorkerCounts) {
        Write-Host "`n--- requested workers: $Threads ---" -ForegroundColor Yellow
        $env:LOCALAI_CPU_THREADS = [string]$Threads
        & $Bench $ModelPath $Threads
        if ($LASTEXITCODE -ne 0) { throw "Native benchmark failed for $Threads workers." }
    }
}
finally {
    if ($null -eq $PreviousDll) { Remove-Item Env:LOCALAI_NATIVE_QUANT_DLL -ErrorAction SilentlyContinue }
    else { $env:LOCALAI_NATIVE_QUANT_DLL = $PreviousDll }
    if ($null -eq $PreviousThreads) { Remove-Item Env:LOCALAI_CPU_THREADS -ErrorAction SilentlyContinue }
    else { $env:LOCALAI_CPU_THREADS = $PreviousThreads }
}
