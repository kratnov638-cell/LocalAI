[CmdletBinding()]
param(
    [string]$VisualStudioPath,
    [string]$OutputPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $PSScriptRoot 'native_quant_v7.cpp'
$BuildDirectory = Join-Path $ProjectRoot '.build\native-quant-v7'
if (-not $OutputPath) { $OutputPath = Join-Path $PSScriptRoot 'native_quant_v7.dll' }
$OutputPath = [IO.Path]::GetFullPath($OutputPath)
$OutputLeaf = (Split-Path -Leaf $OutputPath).ToLowerInvariant()
if ($OutputLeaf.EndsWith('.gguf') -or $OutputLeaf.EndsWith('.safetensors')) {
    throw "Refusing to write a build output over a model weight file: $OutputPath"
}
$ProtectedModelRoots = @('C:\LLM')
if ($env:LOCALAI_MODELS_DIR) { $ProtectedModelRoots += $env:LOCALAI_MODELS_DIR }
foreach ($Root in $ProtectedModelRoots) {
    $NormRoot = ([IO.Path]::GetFullPath($Root)).TrimEnd('\') + '\'
    if (($OutputPath + '\').StartsWith($NormRoot, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to write build output inside protected model directory '$Root': $OutputPath"
    }
}

if (-not $VisualStudioPath) {
    $VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $VsWhere -PathType Leaf) {
        $VisualStudioPath = (& $VsWhere -latest -products '*' -property installationPath | Select-Object -First 1)
    }
}
if (-not $VisualStudioPath) { throw 'Visual Studio installation was not found. Supply -VisualStudioPath.' }

$VcVars = Join-Path $VisualStudioPath 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path -LiteralPath $VcVars -PathType Leaf)) { throw "MSVC x64 environment script is missing: $VcVars" }
if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) { throw "Native v7 source is missing: $Source" }
New-Item -ItemType Directory -Force -Path $BuildDirectory, (Split-Path -Parent $OutputPath) | Out-Null
$ObjectPrefix = Join-Path $BuildDirectory 'native_quant_v7'
$ImportLibrary = Join-Path $BuildDirectory 'native_quant_v7.lib'
$Pdb = Join-Path $BuildDirectory 'native_quant_v7.pdb'
$StagingDll = Join-Path $BuildDirectory 'native_quant_v7_staging.dll'
$Command = 'call "{0}" >nul && cl.exe /nologo /std:c++17 /O2 /arch:AVX2 /EHsc /MD /LD /Fo"{1}.obj" /Fd"{2}" "{3}" /link /OUT:"{4}" /IMPLIB:"{5}"' -f $VcVars, $ObjectPrefix, $Pdb, $Source, $StagingDll, $ImportLibrary

Push-Location $BuildDirectory
try {
    & $env:ComSpec /d /s /c $Command
    if ($LASTEXITCODE -ne 0) { throw "MSVC failed to build native_quant_v7.dll (exit $LASTEXITCODE)." }
}
finally { Pop-Location }

$Dumpbin = Join-Path $VisualStudioPath 'VC\Tools\MSVC'
$Dumpbin = Get-ChildItem -LiteralPath $Dumpbin -Directory | Sort-Object Name -Descending | Select-Object -First 1
$Dumpbin = Join-Path $Dumpbin.FullName 'bin\Hostx64\x64\dumpbin.exe'
if (-not (Test-Path -LiteralPath $Dumpbin -PathType Leaf)) {
    throw 'dumpbin.exe is required to validate native_quant_v7.dll exports before publishing.'
}
$ExportOutput = & $Dumpbin /nologo /exports $StagingDll
if ($LASTEXITCODE -ne 0) { throw 'dumpbin failed to inspect native_quant_v7.dll exports.' }
$ExportText = $ExportOutput -join "`n"
$RequiredExports = @(
    'localai_q4_0_matvec', 'localai_q8_0_matvec', 'localai_q4k_matvec', 'localai_q5k_matvec', 'localai_q6k_matvec',
    'localai_q4_0_matmul', 'localai_q8_0_matmul', 'localai_q4k_matmul', 'localai_q5k_matmul', 'localai_q6k_matmul',
    'localai_q4_0_matvec_many', 'localai_q8_0_matvec_many', 'localai_q4k_matvec_many', 'localai_q5k_matvec_many', 'localai_q6k_matvec_many',
    'localai_v7_abi_version',
    'localai_native_max_threads', 'localai_v6_max_threads', 'localai_v6_processor_groups',
    'localai_v6_affinity_attempted', 'localai_v6_affinity_succeeded', 'localai_v6_affinity_failed',
    'localai_native_affinity_failures', 'localai_v6_matvec_pool_workers', 'localai_v6_matmul_pool_workers'
)
foreach ($Name in $RequiredExports) {
    if ($ExportText -notmatch "(?m)\s$([regex]::Escape($Name))\s*$") {
        throw "native_quant_v7.dll is missing required export $Name."
    }
}
if (-not [string]::Equals($StagingDll, $OutputPath, [StringComparison]::OrdinalIgnoreCase)) {
    Copy-Item -LiteralPath $StagingDll -Destination $OutputPath -Force
}
$ExportOutput

Write-Host "Built native v7 DLL: $OutputPath" -ForegroundColor Green
