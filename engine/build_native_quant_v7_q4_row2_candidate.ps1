[CmdletBinding()]
param([string]$VisualStudioPath)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $PSScriptRoot 'native_quant_v7_q4_row2_candidate.cpp'
$BuildDirectory = Join-Path $ProjectRoot 'build\candidates\q4_row2'
$OutputPath = Join-Path $BuildDirectory 'native_quant_v7_q4_row2.dll'
$ObjectPath = Join-Path $BuildDirectory 'native_quant_v7_q4_row2_candidate.obj'
$PdbPath = Join-Path $BuildDirectory 'native_quant_v7_q4_row2_candidate.pdb'
$LinkPdbPath = Join-Path $BuildDirectory 'native_quant_v7_q4_row2_link.pdb'
$AsmPath = Join-Path $BuildDirectory 'native_quant_v7_q4_row2_candidate.asm'
$ImportLibrary = Join-Path $BuildDirectory 'native_quant_v7_q4_row2.lib'

if (-not $VisualStudioPath) {
    $VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $VsWhere -PathType Leaf) {
        $VisualStudioPath = (& $VsWhere -latest -products '*' -property installationPath | Select-Object -First 1)
    }
}
if (-not $VisualStudioPath) { throw 'Visual Studio installation was not found.' }
$VcVars = Join-Path $VisualStudioPath 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path -LiteralPath $VcVars -PathType Leaf)) { throw "Missing MSVC environment: $VcVars" }
if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) { throw "Missing candidate source: $Source" }
New-Item -ItemType Directory -Force -Path $BuildDirectory | Out-Null

$Command = 'call "{0}" >nul && cl.exe /nologo /std:c++17 /O2 /arch:AVX2 /EHsc /MD /LD /Zi /FAcs /Fa"{1}" /Fo"{2}" /Fd"{3}" "{4}" /link /DEBUG /OUT:"{5}" /IMPLIB:"{6}" /PDB:"{7}"' -f $VcVars, $AsmPath, $ObjectPath, $PdbPath, $Source, $OutputPath, $ImportLibrary, $LinkPdbPath
Push-Location $BuildDirectory
try {
    & $env:ComSpec /d /s /c $Command
    if ($LASTEXITCODE -ne 0) { throw "Q4 row2 candidate MSVC build failed (exit $LASTEXITCODE)." }
}
finally { Pop-Location }

$MsvcRoot = Join-Path $VisualStudioPath 'VC\Tools\MSVC'
$Msvc = Get-ChildItem -LiteralPath $MsvcRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
$Dumpbin = Join-Path $Msvc.FullName 'bin\Hostx64\x64\dumpbin.exe'
$Exports = & $Dumpbin /nologo /exports $OutputPath
if ($LASTEXITCODE -ne 0) { throw 'dumpbin failed to inspect Q4 row2 candidate exports.' }
$ExportText = $Exports -join "`n"
$Required = @(
    'localai_q4_0_matvec', 'localai_q8_0_matvec', 'localai_q4k_matvec', 'localai_q5k_matvec', 'localai_q6k_matvec',
    'localai_q4_0_matmul', 'localai_q8_0_matmul', 'localai_q4k_matmul', 'localai_q5k_matmul', 'localai_q6k_matmul',
    'localai_q4_0_matvec_many', 'localai_q8_0_matvec_many', 'localai_q4k_matvec_many', 'localai_q5k_matvec_many', 'localai_q6k_matvec_many',
    'localai_v7_abi_version', 'localai_native_max_threads', 'localai_v6_max_threads', 'localai_v6_processor_groups',
    'localai_v6_affinity_attempted', 'localai_v6_affinity_succeeded', 'localai_v6_affinity_failed',
    'localai_native_affinity_failures', 'localai_v6_matvec_pool_workers', 'localai_v6_matmul_pool_workers'
)
foreach ($Name in $Required) {
    if ($ExportText -notmatch "(?m)\s$([regex]::Escape($Name))(?:\s|$)") { throw "Candidate missing required v7 export: $Name" }
}

Write-Host "Built isolated Q4_K row2 candidate: $OutputPath" -ForegroundColor Green
Write-Host "Object: $ObjectPath"
Write-Host "Compiler PDB: $PdbPath"
Write-Host "Link PDB: $LinkPdbPath"
Write-Host "Import library: $ImportLibrary"
Write-Host "Assembly listing: $AsmPath"
