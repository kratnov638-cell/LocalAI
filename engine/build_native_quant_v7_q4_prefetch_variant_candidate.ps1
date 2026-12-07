[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('prefetch1', 'prefetch4')]
    [string]$Variant,
    [string]$VisualStudioPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $PSScriptRoot "native_quant_v7_q4_${Variant}_candidate.cpp"
$BaselineDll = Join-Path $PSScriptRoot 'native_quant_v7.dll'
$BuildDirectory = Join-Path $ProjectRoot "build\candidates\q4_${Variant}"
$OutputPath = Join-Path $BuildDirectory "native_quant_v7_q4_${Variant}.dll"
$ObjectPath = Join-Path $BuildDirectory "native_quant_v7_q4_${Variant}_candidate.obj"
$PdbPath = Join-Path $BuildDirectory "native_quant_v7_q4_${Variant}_candidate.pdb"
$LinkPdbPath = Join-Path $BuildDirectory "native_quant_v7_q4_${Variant}_link.pdb"
$AsmPath = Join-Path $BuildDirectory "native_quant_v7_q4_${Variant}_candidate.asm"
$ImportLibrary = Join-Path $BuildDirectory "native_quant_v7_q4_${Variant}.lib"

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
if (-not (Test-Path -LiteralPath $BaselineDll -PathType Leaf)) { throw "Missing baseline DLL: $BaselineDll" }

$ExpectedDistance = if ($Variant -eq 'prefetch1') { 1 } else { 4 }
$SourceText = Get-Content -LiteralPath $Source -Raw
if ($SourceText -notmatch "constexpr int prefetch_distance_blocks = $ExpectedDistance;") {
    throw "Source does not contain the expected prefetch distance $ExpectedDistance."
}

New-Item -ItemType Directory -Force -Path $BuildDirectory | Out-Null
$Command = 'call "{0}" >nul && cl.exe /nologo /std:c++17 /O2 /arch:AVX2 /EHsc /MD /LD /Zi /FAcs /Fa"{1}" /Fo"{2}" /Fd"{3}" "{4}" /link /DEBUG /OUT:"{5}" /IMPLIB:"{6}" /PDB:"{7}"' -f $VcVars, $AsmPath, $ObjectPath, $PdbPath, $Source, $OutputPath, $ImportLibrary, $LinkPdbPath
Push-Location $BuildDirectory
try {
    & $env:ComSpec /d /s /c $Command
    if ($LASTEXITCODE -ne 0) { throw "Q4 prefetch $Variant MSVC build failed (exit $LASTEXITCODE)." }
}
finally { Pop-Location }

$MsvcRoot = Join-Path $VisualStudioPath 'VC\Tools\MSVC'
$Msvc = Get-ChildItem -LiteralPath $MsvcRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
$Dumpbin = Join-Path $Msvc.FullName 'bin\Hostx64\x64\dumpbin.exe'
$BaselineExports = & $Dumpbin /nologo /exports $BaselineDll
if ($LASTEXITCODE -ne 0) { throw 'dumpbin failed to inspect baseline v7 exports.' }
$CandidateExports = & $Dumpbin /nologo /exports $OutputPath
if ($LASTEXITCODE -ne 0) { throw "dumpbin failed to inspect $Variant exports." }
$BaselineExports | Set-Content -LiteralPath (Join-Path $BuildDirectory 'baseline_exports.txt') -Encoding ASCII
$CandidateExports | Set-Content -LiteralPath (Join-Path $BuildDirectory 'candidate_exports.txt') -Encoding ASCII

$NamePattern = '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)(?:\s*=.*)?\s*$'
$BaselineNames = @($BaselineExports | ForEach-Object { if ($_ -match $NamePattern) { $Matches[1] } } | Sort-Object -Unique)
$CandidateNames = @($CandidateExports | ForEach-Object { if ($_ -match $NamePattern) { $Matches[1] } } | Sort-Object -Unique)
if (($BaselineNames -join "`n") -cne ($CandidateNames -join "`n")) {
    throw "Candidate export set differs from baseline. Baseline=$($BaselineNames.Count), candidate=$($CandidateNames.Count)."
}
if ($CandidateNames.Count -ne 25) { throw "Expected 25 named exports, found $($CandidateNames.Count)." }
if ($CandidateNames -notcontains 'localai_v7_abi_version') { throw 'Candidate missing localai_v7_abi_version export.' }

Write-Host "Built isolated Q4_K prefetch $Variant candidate: $OutputPath" -ForegroundColor Green
Write-Host "ABI marker export and all $($CandidateNames.Count) baseline exports preserved."
Write-Host "Object: $ObjectPath"
Write-Host "Compiler PDB: $PdbPath"
Write-Host "Link PDB: $LinkPdbPath"
Write-Host "Import library: $ImportLibrary"
Write-Host "Assembly listing: $AsmPath"
