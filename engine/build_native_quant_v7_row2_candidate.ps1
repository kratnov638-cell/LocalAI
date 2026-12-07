[CmdletBinding()]
param([string]$VisualStudioPath)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $PSScriptRoot 'native_quant_v7_row2_candidate.cpp'
$BuildDirectory = Join-Path $ProjectRoot 'build\candidates'
$OutputPath = Join-Path $BuildDirectory 'native_quant_v7_row2.dll'
$ObjectPath = Join-Path $BuildDirectory 'native_quant_v7_row2_candidate.obj'
$PdbPath = Join-Path $BuildDirectory 'native_quant_v7_row2_candidate.pdb'
$ImportLibrary = Join-Path $BuildDirectory 'native_quant_v7_row2_candidate.lib'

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

$Command = 'call "{0}" >nul && cl.exe /nologo /std:c++17 /O2 /arch:AVX2 /EHsc /MD /LD /Fo"{1}" /Fd"{2}" "{3}" /link /OUT:"{4}" /IMPLIB:"{5}"' -f $VcVars, $ObjectPath, $PdbPath, $Source, $OutputPath, $ImportLibrary
Push-Location $BuildDirectory
try {
    & $env:ComSpec /d /s /c $Command
    if ($LASTEXITCODE -ne 0) { throw "Candidate MSVC build failed (exit $LASTEXITCODE)." }
}
finally { Pop-Location }

$MsvcRoot = Join-Path $VisualStudioPath 'VC\Tools\MSVC'
$Msvc = Get-ChildItem -LiteralPath $MsvcRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
$Dumpbin = Join-Path $Msvc.FullName 'bin\Hostx64\x64\dumpbin.exe'
$Exports = & $Dumpbin /nologo /exports $OutputPath
if ($LASTEXITCODE -ne 0) { throw 'dumpbin failed to inspect candidate exports.' }
$ExportText = $Exports -join "`n"
$Required = @('localai_q6k_matvec', 'localai_v7_abi_version', 'localai_q6k_matmul', 'localai_q6k_matvec_many', 'localai_native_max_threads')
foreach ($Name in $Required) {
    if ($ExportText -notmatch "(?m)\s$([regex]::Escape($Name))\s*$") { throw "Candidate missing required v7 export: $Name" }
}
Write-Host "Built isolated opt-in candidate: $OutputPath"
Write-Host "Object: $ObjectPath"
Write-Host "PDB: $PdbPath"
Write-Host "Import library: $ImportLibrary"
