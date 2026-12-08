[CmdletBinding()]
param(
    [string]$VisualStudioPath,
    [string]$OutputPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $PSScriptRoot 'native_quant_v8_lowbit.cpp'
$V7Source = Join-Path $PSScriptRoot 'native_quant_v7.cpp'
$BuildDirectory = Join-Path $ProjectRoot '.build\native-quant-v8-lowbit'
if (-not $OutputPath) { $OutputPath = Join-Path $BuildDirectory 'native_quant_v8_lowbit_candidate.dll' }
$OutputPath = [IO.Path]::GetFullPath($OutputPath)

function Resolve-CanonicalPath([string]$Candidate) {
    $Full = [IO.Path]::GetFullPath($Candidate)
    if (Test-Path -LiteralPath $Full) {
        $Item = Get-Item -LiteralPath $Full -Force
        if ($Item.LinkType -and $Item.Target) {
            $Target = $Item.Target | Select-Object -First 1
            if (-not [IO.Path]::IsPathRooted($Target)) {
                $Target = Join-Path (Split-Path -Parent $Full) $Target
            }
            return [IO.Path]::GetFullPath($Target)
        }
        return $Item.FullName
    }
    $Parent = Split-Path -Parent $Full
    if ($Parent -and (Test-Path -LiteralPath $Parent)) {
        $ParentItem = Get-Item -LiteralPath $Parent -Force
        $ResolvedParent = $ParentItem.FullName
        if ($ParentItem.LinkType -and $ParentItem.Target) {
            $Target = $ParentItem.Target | Select-Object -First 1
            if (-not [IO.Path]::IsPathRooted($Target)) {
                $Target = Join-Path (Split-Path -Parent $ParentItem.FullName) $Target
            }
            $ResolvedParent = [IO.Path]::GetFullPath($Target)
        }
        return Join-Path $ResolvedParent (Split-Path -Leaf $Full)
    }
    return $Full
}

$ResolvedOutput = Resolve-CanonicalPath $OutputPath
$OutputLeaf = (Split-Path -Leaf $ResolvedOutput).ToLowerInvariant()
$ProtectedNames = @('native_quant.dll', 'native_quant_v5.dll', 'native_quant_v6.dll', 'native_quant_v7.dll')
if ($ProtectedNames -contains $OutputLeaf) {
    throw "Refusing to overwrite protected production native DLL name: $ResolvedOutput"
}
if ($OutputLeaf.EndsWith('.gguf') -or $OutputLeaf.EndsWith('.safetensors')) {
    throw "Refusing to write a build output over a model weight file: $ResolvedOutput"
}
$ProtectedModelRoots = @('C:\LLM')
if ($env:LOCALAI_MODELS_DIR) { $ProtectedModelRoots += $env:LOCALAI_MODELS_DIR }
foreach ($Root in $ProtectedModelRoots) {
    $NormRoot = ([IO.Path]::GetFullPath($Root)).TrimEnd('\') + '\'
    if (($ResolvedOutput + '\').StartsWith($NormRoot, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to write build output inside protected model directory '$Root': $ResolvedOutput"
    }
}
foreach ($ProdName in $ProtectedNames) {
    $ProdPath = Resolve-CanonicalPath (Join-Path $PSScriptRoot $ProdName)
    if ([string]::Equals($ResolvedOutput, $ProdPath, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to overwrite production DLL path: $ProdPath"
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
if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) { throw "Native v8 source is missing: $Source" }
if (-not (Test-Path -LiteralPath $V7Source -PathType Leaf)) { throw "Native v7 include source is missing: $V7Source" }
New-Item -ItemType Directory -Force -Path $BuildDirectory, (Split-Path -Parent $OutputPath) | Out-Null
$Object = Join-Path $BuildDirectory 'native_quant_v8_lowbit.obj'
$Pdb = Join-Path $BuildDirectory 'native_quant_v8_lowbit.pdb'
$ImpLib = Join-Path $BuildDirectory 'native_quant_v8_lowbit.lib'
$StagingDll = Join-Path $BuildDirectory 'native_quant_v8_lowbit_staging.dll'
$Command = 'call "{0}" >nul && cl.exe /nologo /std:c++17 /O2 /arch:AVX2 /fp:strict /EHsc /MD /LD /Fo"{1}" /Fd"{2}" "{3}" /link /IMPLIB:"{4}" /OUT:"{5}"' -f $VcVars, $Object, $Pdb, $Source, $ImpLib, $StagingDll

Push-Location $BuildDirectory
try {
    & $env:ComSpec /d /s /c $Command
    if ($LASTEXITCODE -ne 0) { throw "MSVC failed to build native low-bit v8 candidate (exit $LASTEXITCODE)." }
}
finally { Pop-Location }

$DumpbinRoot = Join-Path $VisualStudioPath 'VC\Tools\MSVC'
$DumpbinVersion = Get-ChildItem -LiteralPath $DumpbinRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
$Dumpbin = Join-Path $DumpbinVersion.FullName 'bin\Hostx64\x64\dumpbin.exe'
if (-not (Test-Path -LiteralPath $Dumpbin -PathType Leaf)) { throw 'dumpbin.exe is required to validate candidate exports.' }
$ExportOutput = & $Dumpbin /nologo /exports $StagingDll
if ($LASTEXITCODE -ne 0) { throw 'dumpbin failed to inspect native v8 candidate exports.' }
$ExportText = $ExportOutput -join "`n"
$RequiredExports = @(
    'localai_v8_abi_version',
    'localai_affine3_32_planar_matvec',
    'localai_affine4_64_matvec',
    'localai_q8_0_q15_matvec',
    'localai_qwen35_ssm_update_f32_v1',
    'localai_q4k_q15_matvec_v8',
    'localai_q6k_matmul_many_v8', 'localai_q8_0_matmul_many_v8',
    'localai_q6k_matmul_many_k2_v8', 'localai_q8_0_matmul_many_k2_v8',
    'localai_q4_0_matvec', 'localai_q8_0_matvec', 'localai_q4k_matvec', 'localai_q5k_matvec', 'localai_q6k_matvec',
    'localai_q4_0_matmul', 'localai_q8_0_matmul', 'localai_q4k_matmul', 'localai_q5k_matmul', 'localai_q6k_matmul',
    'localai_q4_0_matvec_many', 'localai_q8_0_matvec_many', 'localai_q4k_matvec_many', 'localai_q5k_matvec_many', 'localai_q6k_matvec_many',
    'localai_v7_abi_version'
)
foreach ($Name in $RequiredExports) {
    if ($ExportText -notmatch "(?m)\s$([regex]::Escape($Name))\s*$") {
        throw "native_quant_v8_lowbit candidate is missing required export $Name."
    }
}
if (-not [string]::Equals($StagingDll, $OutputPath, [StringComparison]::OrdinalIgnoreCase)) {
    Copy-Item -LiteralPath $StagingDll -Destination $OutputPath -Force
}
$ExportOutput
Write-Host "Built isolated native low-bit v8 candidate: $OutputPath" -ForegroundColor Green
