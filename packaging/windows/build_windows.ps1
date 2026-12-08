[CmdletBinding()]
param(
    [ValidateSet('All', 'Go', 'Python', 'Runtime')]
    [string]$Component = 'All',
    [string]$OutputDirectory = 'artifacts\windows-x64\LocalAI',
    [switch]$InstallBuildDependencies,
    [switch]$SkipTests,
    [switch]$Force,
    [switch]$NoZip
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot

$BuildRoot = Join-Path $ProjectRoot '.build\windows-x64'
$StageRoot = Join-Path $BuildRoot 'stage'
$NuitkaRoot = Join-Path $BuildRoot 'nuitka'
$GoOutput = Join-Path $BuildRoot 'localai-engine.exe'
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$GoExe = (Get-Command go -ErrorAction SilentlyContinue).Source

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$Description) {
    Write-Host "+ $Executable $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE."
    }
}

function Ensure-PythonEnvironment {
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $PyLauncher) {
            throw 'Python 3.10+ and the py launcher are required. Install 64-bit Python, then rerun this script.'
        }
        Write-Step 'Creating project virtual environment'
        Invoke-Checked $PyLauncher.Source @('-3', '-m', 'venv', '.venv') 'Creating .venv'
    }

    $VersionText = (& $PythonExe --version 2>&1 | Out-String).Trim()
    if ($VersionText -notmatch 'Python\s+(\d+)\.(\d+)') {
        throw "Could not determine Python version: $VersionText"
    }
    $Major = [int]$Matches[1]
    $Minor = [int]$Matches[2]
    if ($Major -ne 3 -or $Minor -ne 13) {
        throw "The first locked Windows build toolchain targets Python 3.13; found $VersionText."
    }

    if ($InstallBuildDependencies) {
        Write-Step 'Installing locked runtime and build dependencies into .venv'
        Invoke-Checked $PythonExe @('-m', 'pip', 'install', '--upgrade', '-r', 'requirements-build.txt') 'Installing build dependencies'
    }

    $ImportCheck = 'import PySide6.QtWidgets, PIL.Image'
    & $PythonExe -c $ImportCheck
    if ($LASTEXITCODE -ne 0) {
        throw 'Python runtime dependencies are incomplete. Rerun with -InstallBuildDependencies.'
    }

    & $PythonExe -m nuitka --version *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'Nuitka is not installed in .venv. Rerun with -InstallBuildDependencies.'
    }
}

function Invoke-ProjectTests {
    if ($SkipTests) { return }
    Write-Step 'Running Go tests and vet'
    # build/candidates contains standalone benchmark experiments (including
    # alternate main() sources), not runtime packages. Keep them out of the
    # release test set; the shipping commands and internal packages are covered.
    Invoke-Checked $GoExe @('test', '-count=1', './cmd/...', './internal/...') 'Go tests'
    # The Windows mmap adapter must turn MapViewOfFile's uintptr into a slice
    # pointer. The unsafe-pointer analyzer cannot model that Win32 API contract;
    # retain every other vet analyzer for the shipping packages.
    Invoke-Checked $GoExe @('vet', '-unsafeptr=false', './cmd/...', './internal/...') 'Go vet'

    Write-Step 'Running Python syntax and unit tests'
    Invoke-Checked $PythonExe @('-m', 'compileall', '-q', 'main.py', 'app', 'engine', 'tests') 'Python compileall'
    Invoke-Checked $PythonExe @('-m', 'unittest', 'discover', '-s', 'tests', '-v') 'Python unit tests'
}

function Build-GoEngine([string]$Destination) {
    if (-not $GoExe) { throw 'Go 1.23+ was not found on PATH.' }
    $GoVersion = (& $GoExe version | Out-String).Trim()
    if ($GoVersion -notmatch 'go(\d+)\.(\d+)') { throw "Could not parse Go version: $GoVersion" }
    if ([int]$Matches[1] -lt 1 -or ([int]$Matches[1] -eq 1 -and [int]$Matches[2] -lt 23)) {
        throw "Go 1.23+ is required; found $GoVersion."
    }

    $Parent = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    $OldGOOS = $env:GOOS
    $OldGOARCH = $env:GOARCH
    $OldCGO = $env:CGO_ENABLED
    try {
        $env:GOOS = 'windows'
        $env:GOARCH = 'amd64'
        $env:CGO_ENABLED = '0'
        Invoke-Checked $GoExe @('build', '-trimpath', '-buildvcs=false', '-ldflags=-s -w', '-o', $Destination, '.\cmd\localai-engine') 'Building Go inference engine'
    }
    finally {
        $env:GOOS = $OldGOOS
        $env:GOARCH = $OldGOARCH
        $env:CGO_ENABLED = $OldCGO
    }
}

function Build-GoNativeBench([string]$Destination) {
    if (-not $GoExe) { throw 'Go 1.23+ was not found on PATH.' }
    $Parent = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    $OldGOOS = $env:GOOS
    $OldGOARCH = $env:GOARCH
    $OldCGO = $env:CGO_ENABLED
    try {
        $env:GOOS = 'windows'
        $env:GOARCH = 'amd64'
        $env:CGO_ENABLED = '0'
        Invoke-Checked $GoExe @('build', '-trimpath', '-buildvcs=false', '-ldflags=-s -w', '-o', $Destination, '.\cmd\nativebench') 'Building native benchmark utility'
    }
    finally {
        $env:GOOS = $OldGOOS
        $env:GOARCH = $OldGOARCH
        $env:CGO_ENABLED = $OldCGO
    }
}

function Build-NativeQuantIfAvailable([string]$DestinationRoot) {
    $VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $VsWhere -PathType Leaf)) {
        Write-Host 'Visual Studio was not found; keeping any prebuilt native v7/v6/v5 DLL.' -ForegroundColor Yellow
        return
    }
    $VisualStudioPath = (& $VsWhere -latest -products '*' -property installationPath | Select-Object -First 1)
    if (-not $VisualStudioPath) {
        Write-Host 'No Visual Studio installation was found; keeping any prebuilt native v7/v6/v5 DLL.' -ForegroundColor Yellow
        return
    }
    $CompilerCandidates = @(Get-ChildItem -Path (Join-Path $VisualStudioPath 'VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe') -File -ErrorAction SilentlyContinue)
    if ($CompilerCandidates.Count -eq 0) {
        Write-Host 'Visual Studio C++ x64 tools are unavailable; keeping any prebuilt native v7/v6/v5 DLL.' -ForegroundColor Yellow
        return
    }
    $BuildScript = Join-Path $ProjectRoot 'engine\build_native_quant_v6.ps1'
    $OutputDll = Join-Path $DestinationRoot 'engine\native_quant_v6.dll'
    Write-Step 'Building native v6 AVX2 kernels with the installed MSVC toolchain'
    Invoke-Checked 'powershell.exe' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $BuildScript, '-VisualStudioPath', $VisualStudioPath, '-OutputPath', $OutputDll) 'Building native v6 quantization DLL'
    $BuildScript = Join-Path $ProjectRoot 'engine\build_native_quant_v7.ps1'
    $OutputDll = Join-Path $DestinationRoot 'engine\native_quant_v7.dll'
    Write-Step 'Building native v7 AVX2 MatVecMany kernels with the installed MSVC toolchain'
    Invoke-Checked 'powershell.exe' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $BuildScript, '-VisualStudioPath', $VisualStudioPath, '-OutputPath', $OutputDll) 'Building native v7 quantization DLL'
    $BuildScript = Join-Path $ProjectRoot 'engine\build_native_quant_v9.ps1'
    $OutputDll = Join-Path $DestinationRoot 'engine\native_quant_v9.dll'
    Write-Step 'Building native v9 exact-FP32 AVX2 kernels (default) with the installed MSVC toolchain'
    Invoke-Checked 'powershell.exe' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $BuildScript, '-VisualStudioPath', $VisualStudioPath, '-OutputPath', $OutputDll) 'Building native v9 quantization DLL'
    $EngineDestination = Join-Path $DestinationRoot 'engine'
    $RuntimeDestination = Join-Path $DestinationRoot 'engine\generative\bin'
    foreach ($Name in @('msvcp140.dll', 'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll')) {
        $RuntimeFile = Join-Path $RuntimeDestination $Name
        if (Test-Path -LiteralPath $RuntimeFile -PathType Leaf) {
            Copy-Item -LiteralPath $RuntimeFile -Destination $EngineDestination -Force
            Copy-Item -LiteralPath $RuntimeFile -Destination $DestinationRoot -Force
        }
    }
}

function Build-PythonApplication([string]$DestinationRoot) {
    New-Item -ItemType Directory -Force -Path $NuitkaRoot | Out-Null
    # Keep Nuitka's main.build cache between iterations. Only remove the
    # previous standalone output so deleted modules cannot leak into a release.
    Get-ChildItem -LiteralPath $NuitkaRoot -Directory -Filter '*.dist' -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force

    Write-Step 'Compiling Python GUI with Nuitka (standalone, Windows x64)'
    $NuitkaArgs = @(
        '-m', 'nuitka',
        '--standalone',
        '--enable-plugin=pyside6',
        '--windows-console-mode=disable',
        '--assume-yes-for-downloads',
        '--lto=no',
        '--output-filename=LocalAI.exe',
        "--output-dir=$NuitkaRoot",
        "--include-data-dir=$ProjectRoot\app\assets=app\assets",
        "--include-data-file=$ProjectRoot\engine\native_quant.cpp=engine\native_quant.cpp",
        "--include-data-file=$ProjectRoot\README.md=README.md",
        "--include-data-file=$ProjectRoot\models.md=models.md",
        '--include-package=app',
        '--include-package=engine',
        '--include-module=PIL.Image',
        '--nofollow-import-to=PIL.tests',
        'main.py'
    )
    Invoke-Checked $PythonExe $NuitkaArgs 'Nuitka compilation'

    $PythonDist = Join-Path $NuitkaRoot 'LocalAI.dist'
    if (-not (Test-Path -LiteralPath $PythonDist -PathType Container)) {
        $Candidates = @(Get-ChildItem -LiteralPath $NuitkaRoot -Directory -Filter '*.dist')
        if ($Candidates.Count -ne 1) {
            throw "Nuitka output folder was not found. Expected LocalAI.dist under $NuitkaRoot."
        }
        $PythonDist = $Candidates[0].FullName
    }

    New-Item -ItemType Directory -Force -Path $DestinationRoot | Out-Null
    Get-ChildItem -LiteralPath $PythonDist -Force | Copy-Item -Destination $DestinationRoot -Recurse -Force
}

function Copy-ProjectRuntime([string]$DestinationRoot) {
    Write-Step 'Copying project runtime assets (Go, diffusion, Vulkan backend and resources)'
    $GenerativeSource = Join-Path $ProjectRoot 'engine\generative\bin'
    $RequiredRuntimeFiles = @('sd-cli.exe', 'stable-diffusion.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-vulkan.dll')
    foreach ($Name in $RequiredRuntimeFiles) {
        $Path = Join-Path $GenerativeSource $Name
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            throw "Required bundled image-generation runtime file is missing: $Path"
        }
    }

    $RuntimeDestination = Join-Path $DestinationRoot 'engine\generative\bin'
    New-Item -ItemType Directory -Force -Path $RuntimeDestination | Out-Null
    Get-ChildItem -LiteralPath $GenerativeSource -Force | Copy-Item -Destination $RuntimeDestination -Recurse -Force

    # stable-diffusion.cpp was built with MSVC and is launched with its own
    # working directory. Put its app-local CRT beside sd-cli.exe instead of
    # relying on Visual Studio or a machine-wide VC++ redistributable.
    $CrtNames = @('msvcp140.dll', 'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll')
    $CrtFolders = @()
    $ProgramFilesRoots = @($env:ProgramFiles, ${env:ProgramFiles(x86)}) | Where-Object { $_ }
    foreach ($Base in $ProgramFilesRoots) {
        $Pattern = Join-Path $Base 'Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT'
        $CrtFolders += Get-ChildItem -Path $Pattern -Directory -ErrorAction SilentlyContinue
    }
    $CrtSource = $CrtFolders | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $OpenMpFolders = @()
    foreach ($Base in $ProgramFilesRoots) {
        $Pattern = Join-Path $Base 'Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.OpenMP'
        $OpenMpFolders += Get-ChildItem -Path $Pattern -Directory -ErrorAction SilentlyContinue
    }
    $OpenMpSource = $OpenMpFolders | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    foreach ($Name in $CrtNames) {
        $CrtFile = if ($Name -eq 'vcomp140.dll' -and $OpenMpSource) {
            Join-Path $OpenMpSource.FullName $Name
        }
        elseif ($CrtSource) {
            Join-Path $CrtSource.FullName $Name
        }
        else { $null }
        if (-not $CrtFile -or -not (Test-Path -LiteralPath $CrtFile -PathType Leaf)) {
            $Fallback = switch ($Name) {
                'msvcp140.dll' { Join-Path $DestinationRoot 'msvcp140.dll' }
                'vcruntime140.dll' { Join-Path $DestinationRoot 'vcruntime140.dll' }
                'vcruntime140_1.dll' { Join-Path $DestinationRoot 'vcruntime140_1.dll' }
                'msvcp140_codecvt_ids.dll' { Join-Path $DestinationRoot 'shiboken6\msvcp140_codecvt_ids.dll' }
                'vcomp140.dll' { Join-Path $PythonExe '..\..\Lib\site-packages\PySide6\vcomp140.dll' }
            }
            if ($Name -eq 'vcomp140.dll' -and -not (Test-Path -LiteralPath $Fallback -PathType Leaf)) {
                $Fallback = Join-Path $PythonExe '..\..\Lib\site-packages\shiboken6\vcomp140.dll'
            }
            if (Test-Path -LiteralPath $Fallback -PathType Leaf) { $CrtFile = $Fallback }
        }
        if (-not $CrtFile -or -not (Test-Path -LiteralPath $CrtFile -PathType Leaf)) {
            throw "Missing redistributable MSVC runtime file $Name. Install Visual Studio Build Tools or ensure Nuitka's bundled VC runtime files are present."
        }
        Copy-Item -LiteralPath $CrtFile -Destination $RuntimeDestination -Force
        if ($Name -eq 'vcomp140.dll') {
            Copy-Item -LiteralPath $CrtFile -Destination $DestinationRoot -Force
        }
    }

    $AssetsDestination = Join-Path $DestinationRoot 'app\assets'
    New-Item -ItemType Directory -Force -Path $AssetsDestination | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $ProjectRoot 'app\assets') -Force | Copy-Item -Destination $AssetsDestination -Recurse -Force

    $NativeSource = Join-Path $ProjectRoot 'engine\native_quant.cpp'
    if (Test-Path -LiteralPath $NativeSource -PathType Leaf) {
        $EngineDestination = Join-Path $DestinationRoot 'engine'
        New-Item -ItemType Directory -Force -Path $EngineDestination | Out-Null
        Copy-Item -LiteralPath $NativeSource -Destination $EngineDestination -Force
    }
    $NativeV6Source = Join-Path $ProjectRoot 'engine\native_quant_v6.cpp'
    if (Test-Path -LiteralPath $NativeV6Source -PathType Leaf) {
        $EngineDestination = Join-Path $DestinationRoot 'engine'
        New-Item -ItemType Directory -Force -Path $EngineDestination | Out-Null
        Copy-Item -LiteralPath $NativeV6Source -Destination $EngineDestination -Force
    }
    $NativeV7Source = Join-Path $ProjectRoot 'engine\native_quant_v7.cpp'
    if (Test-Path -LiteralPath $NativeV7Source -PathType Leaf) {
        $EngineDestination = Join-Path $DestinationRoot 'engine'
        New-Item -ItemType Directory -Force -Path $EngineDestination | Out-Null
        Copy-Item -LiteralPath $NativeV7Source -Destination $EngineDestination -Force
    }
    $NativeV9Source = Join-Path $ProjectRoot 'engine\native_quant_v9.cpp'
    if (Test-Path -LiteralPath $NativeV9Source -PathType Leaf) {
        $EngineDestination = Join-Path $DestinationRoot 'engine'
        New-Item -ItemType Directory -Force -Path $EngineDestination | Out-Null
        Copy-Item -LiteralPath $NativeV9Source -Destination $EngineDestination -Force
    }

    # Ship the optional AVX2/FMA kernels with a runtime CPU/OS feature guard in
    # the Go loader. Older CPUs never load this DLL and use portable Go kernels.
    $NativeQuantSources = @('native_quant_v9.dll', 'native_quant_v7.dll', 'native_quant_v6.dll', 'native_quant_v5.dll') | ForEach-Object { Join-Path $ProjectRoot "engine\$_" } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }
    if ($NativeQuantSources) {
        $EngineDestination = Join-Path $DestinationRoot 'engine'
        New-Item -ItemType Directory -Force -Path $EngineDestination | Out-Null
        foreach ($NativeQuantSource in $NativeQuantSources) {
            Copy-Item -LiteralPath $NativeQuantSource -Destination $EngineDestination -Force
        }
        foreach ($Name in @('msvcp140.dll', 'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll')) {
            $CrtPath = Join-Path $RuntimeDestination $Name
            if (Test-Path -LiteralPath $CrtPath -PathType Leaf) {
                Copy-Item -LiteralPath $CrtPath -Destination $EngineDestination -Force
                # LoadLibrary resolves dependent DLLs using the application
                # search path; keep the same CRT beside LocalAI.exe as well.
                Copy-Item -LiteralPath $CrtPath -Destination $DestinationRoot -Force
            }
        }
    }

    foreach ($Directory in @('build', 'models', 'logs', 'generated_images')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $DestinationRoot $Directory) | Out-Null
    }
    $ToolsDestination = Join-Path $DestinationRoot 'tools'
    New-Item -ItemType Directory -Force -Path $ToolsDestination | Out-Null
    Copy-Item -LiteralPath (Join-Path $ProjectRoot 'packaging\windows\bench_zaya_workers.ps1') -Destination (Join-Path $ToolsDestination 'bench_zaya_workers.ps1') -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot 'README.md') -Destination $DestinationRoot -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot 'models.md') -Destination $DestinationRoot -Force

}

function Test-Distribution([string]$DestinationRoot) {
    Write-Step 'Smoke-testing the assembled Windows distribution'
    $Required = @(
        'LocalAI.exe',
        'PySide6\qt-plugins\platforms\qwindows.dll',
        'build\localai-engine.exe',
        'build\localai-native-bench.exe',
        'tools\bench_zaya_workers.ps1',
        'engine\native_quant.cpp',
        'engine\native_quant_v6.cpp',
        'engine\native_quant_v7.cpp',
        'engine\native_quant_v9.cpp',
        'engine\native_quant_v9.dll',
        'engine\generative\bin\sd-cli.exe',
        'engine\generative\bin\ggml-vulkan.dll',
        'engine\generative\bin\msvcp140.dll',
        'engine\generative\bin\msvcp140_codecvt_ids.dll',
        'engine\generative\bin\vcruntime140.dll',
        'engine\generative\bin\vcruntime140_1.dll',
        'vcomp140.dll',
        'engine\generative\bin\vcomp140.dll',
        'app\assets\backgrounds\default.jpg'
    )
    foreach ($Relative in $Required) {
        if (-not (Test-Path -LiteralPath (Join-Path $DestinationRoot $Relative) -PathType Leaf)) {
            throw "Distribution is missing required file: $Relative"
        }
    }

    $NativeQuantV9Packaged = Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v9.dll') -PathType Leaf
    $NativeQuantV7Packaged = Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v7.dll') -PathType Leaf
    $NativeQuantV6Packaged = Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v6.dll') -PathType Leaf
    $NativeQuantV5Packaged = Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v5.dll') -PathType Leaf
    $NativeQuantPackaged = $NativeQuantV9Packaged -or $NativeQuantV7Packaged -or $NativeQuantV6Packaged -or $NativeQuantV5Packaged
    if ($NativeQuantPackaged) {
        foreach ($Name in @('msvcp140.dll', 'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll')) {
            if (-not (Test-Path -LiteralPath (Join-Path $DestinationRoot $Name) -PathType Leaf)) {
                throw "Native quant DLL is packaged but its application-local runtime dependency is missing: $Name"
            }
        }
    }
    $Weights = @(Get-ChildItem -LiteralPath $DestinationRoot -Recurse -File | Where-Object { $_.Extension -in '.gguf', '.safetensors', '.ckpt' })
    if ($Weights.Count -gt 0) {
        throw 'Model weights were found in the release directory; model files must remain external.'
    }

    $Fixture = Join-Path $BuildRoot 'packaged-smoke.gguf'
    $FixtureCode = "from pathlib import Path; from tests.test_session import write_tiny_gguf; write_tiny_gguf(Path(r'$Fixture'))"
    Invoke-Checked $PythonExe @('-c', $FixtureCode) 'Creating a tiny GGUF smoke-test fixture'
    $GoEngine = Join-Path $DestinationRoot 'build\localai-engine.exe'
    $InspectOutput = & $GoEngine 'inspect' $Fixture 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Packaged Go engine failed to inspect the smoke-test GGUF: $($InspectOutput -join ' ')"
    }
    try { $Inspect = ($InspectOutput -join "`n") | ConvertFrom-Json }
    catch { throw "Packaged Go engine returned invalid inspect JSON: $($InspectOutput -join ' ')" }
    if ($Inspect.architecture -ne 'llama' -or $Inspect.tensor_count -ne 13) {
        throw 'Packaged Go engine returned unexpected smoke-test model metadata.'
    }
    Write-Host 'Go engine smoke test: GGUF v3, llama, 13 tensors — OK' -ForegroundColor Green

    $HardwareOutput = & $GoEngine 'hardware' 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Packaged Go engine hardware detection failed: $($HardwareOutput -join ' ')" }
    try { $Hardware = ($HardwareOutput -join "`n") | ConvertFrom-Json }
    catch { throw "Packaged Go engine returned invalid hardware JSON: $($HardwareOutput -join ' ')" }
    if ($null -eq $Hardware.profile -or $null -eq $Hardware.native_enabled) {
        throw 'Packaged Go engine hardware profile is incomplete.'
    }
    if (($NativeQuantV9Packaged -or $NativeQuantV7Packaged) -and $Hardware.native_dll_version -ne 'v7') {
        throw "Packaged v7-ABI DLL was not selected by the Go loader (selected: $($Hardware.native_dll_version); status: $($Hardware.native_status))."
    }
    if ($NativeQuantV9Packaged -and $Hardware.native_kernel -ne 'v9') {
        throw "Packaged v9 FP32 DLL was not selected by the Go loader (kernel: $($Hardware.native_kernel); path: $($Hardware.native_dll_path))."
    }
    if (-not $NativeQuantV9Packaged -and -not $NativeQuantV7Packaged -and $NativeQuantV6Packaged -and $Hardware.native_dll_version -ne 'v6') {
        throw "Packaged v6 DLL was not selected by the Go loader (selected: $($Hardware.native_dll_version); status: $($Hardware.native_status))."
    }
    Write-Host ("Hardware detection: arch={0}; CPUs={1}; AVX2={2}; FMA={3}; native DLL={4} (kernel {10}); capacity={5}; groups={6}; affinity={7}/{8} succeeded/attempted; failures={9}" -f $Hardware.profile.architecture, $Hardware.profile.logical_cpus, $Hardware.profile.avx2, $Hardware.profile.fma, $Hardware.native_dll_version, $Hardware.native_max_threads, $Hardware.native_processor_groups, $Hardware.native_affinity.succeeded, $Hardware.native_affinity.attempted, $Hardware.native_affinity.failed, $Hardware.native_kernel) -ForegroundColor Green

    $SdCli = Join-Path $DestinationRoot 'engine\generative\bin\sd-cli.exe'
    $DeviceInfo = New-Object System.Diagnostics.ProcessStartInfo
    $DeviceInfo.FileName = $SdCli
    $DeviceInfo.Arguments = '--list-devices'
    $DeviceInfo.WorkingDirectory = Split-Path -Parent $SdCli
    $DeviceInfo.UseShellExecute = $false
    $DeviceInfo.CreateNoWindow = $true
    $DeviceInfo.RedirectStandardOutput = $true
    $DeviceInfo.RedirectStandardError = $true
    $DeviceInfo.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    $DeviceProcess = New-Object System.Diagnostics.Process
    $DeviceProcess.StartInfo = $DeviceInfo
    [void]$DeviceProcess.Start()
    $StdOutTask = $DeviceProcess.StandardOutput.ReadToEndAsync()
    $StdErrTask = $DeviceProcess.StandardError.ReadToEndAsync()
    $DeviceProcess.WaitForExit()
    $DeviceText = $StdOutTask.Result + "`n" + $StdErrTask.Result
    if ($DeviceProcess.ExitCode -ne 0) {
        throw "Bundled stable-diffusion.cpp runtime failed with a restricted PATH (exit $($DeviceProcess.ExitCode)): $DeviceText"
    }
    if ($DeviceText -notmatch '(?m)^CPU\s') {
        throw 'Bundled image runtime did not expose its CPU backend.'
    }
    $VulkanAvailable = $DeviceText -match '(?m)^Vulkan\d+\s'
    Write-Host 'Image runtime CPU backend: OK' -ForegroundColor Green
    Write-Host ('Vulkan backend detected on build host: ' + [bool]$VulkanAvailable)
}

function Write-BuildManifest([string]$DestinationRoot) {
    $Commit = 'unknown'
    $Dirty = $false
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $Commit = (& git rev-parse HEAD 2>$null | Out-String).Trim()
        if (-not $Commit) { $Commit = 'unknown' }
        $Dirty = [bool](& git status --porcelain 2>$null)
    }
    $GoVersion = (& $GoExe version | Out-String).Trim()
    $PythonVersion = (& $PythonExe --version 2>&1 | Out-String).Trim()
    $NuitkaVersion = (& $PythonExe -m nuitka --version 2>&1 | Select-Object -First 1 | Out-String).Trim()
    $RuntimePackageJson = & $PythonExe -c "import importlib.metadata as m,json; print(json.dumps({k:m.version(k) for k in ['PySide6-Essentials','Pillow']}))"
    if ($LASTEXITCODE -ne 0) { throw 'Could not read packaged Python dependency versions.' }
    $RuntimePackages = $RuntimePackageJson | ConvertFrom-Json
    $KeyFiles = @(
        'LocalAI.exe',
        'build\localai-engine.exe',
        'build\localai-native-bench.exe',
        'tools\bench_zaya_workers.ps1',
        'engine\generative\bin\sd-cli.exe',
        'engine\generative\bin\ggml-vulkan.dll'
    )
    if (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v5.dll') -PathType Leaf) {
        $KeyFiles += 'engine\native_quant_v5.dll'
    }
    if (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v6.dll') -PathType Leaf) {
        $KeyFiles += 'engine\native_quant_v6.dll'
    }
    if (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v7.dll') -PathType Leaf) {
        $KeyFiles += 'engine\native_quant_v7.dll'
    }
    if (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v9.dll') -PathType Leaf) {
        $KeyFiles += 'engine\native_quant_v9.dll'
    }
    $Hashes = @()
    foreach ($Relative in $KeyFiles) {
        $Path = Join-Path $DestinationRoot $Relative
        if (Test-Path -LiteralPath $Path -PathType Leaf) {
            $Hashes += [pscustomobject]@{ file = $Relative.Replace('\', '/'); sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }
        }
    }
    $NativeDLLVersion = if (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v9.dll') -PathType Leaf) { 'v9' }
    elseif (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v7.dll') -PathType Leaf) { 'v7' }
    elseif (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v6.dll') -PathType Leaf) { 'v6' }
    elseif (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v5.dll') -PathType Leaf) { 'v5' }
    else { 'portable-go' }
    $Manifest = [ordered]@{
        product = 'LocalAI'
        build_format = 1
        target = 'windows-amd64'
        configuration = 'standalone-portable'
        built_utc = [DateTime]::UtcNow.ToString('o')
        git_commit = $Commit
        git_worktree_dirty = $Dirty
        go = $GoVersion
        python = $PythonVersion
        nuitka = $NuitkaVersion
        runtime_packages = $RuntimePackages
        native_avx2_dll_included = ((Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v5.dll') -PathType Leaf) -or (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v6.dll') -PathType Leaf) -or (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v7.dll') -PathType Leaf) -or (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v9.dll') -PathType Leaf))
        native_avx2_v5_dll_included = (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v5.dll') -PathType Leaf)
        native_avx2_v6_dll_included = (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v6.dll') -PathType Leaf)
        native_avx2_v7_dll_included = (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v7.dll') -PathType Leaf)
        native_avx2_v9_dll_included = (Test-Path -LiteralPath (Join-Path $DestinationRoot 'engine\native_quant_v9.dll') -PathType Leaf)
        native_avx2_dll_version = $NativeDLLVersion
        checksums = $Hashes
    }
    $Manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $DestinationRoot 'build-manifest.json') -Encoding UTF8
}

function Publish-Distribution([string]$SourceRoot, [string]$DestinationRoot) {
    $DestinationParent = Split-Path -Parent $DestinationRoot
    New-Item -ItemType Directory -Force -Path $DestinationParent | Out-Null
    if (Test-Path -LiteralPath $DestinationRoot) {
        if (-not $Force) {
            throw "Output already exists: $DestinationRoot. Use -Force to keep a timestamped backup and replace it."
        }
        $Backup = "$DestinationRoot.backup-$([DateTime]::Now.ToString('yyyyMMdd-HHmmss'))"
        Move-Item -LiteralPath $DestinationRoot -Destination $Backup
        Write-Host "Previous distribution preserved at: $Backup" -ForegroundColor Yellow
    }
    New-Item -ItemType Directory -Force -Path $DestinationRoot | Out-Null
    Get-ChildItem -LiteralPath $SourceRoot -Force | Copy-Item -Destination $DestinationRoot -Recurse -Force
}

if (-not $GoExe) { throw 'Go 1.23+ was not found on PATH.' }
if ($Component -eq 'All' -or $Component -eq 'Python') {
    Ensure-PythonEnvironment
}

$ResolvedOutput = if ([IO.Path]::IsPathRooted($OutputDirectory)) { $OutputDirectory } else { Join-Path $ProjectRoot $OutputDirectory }
$ResolvedOutput = [IO.Path]::GetFullPath($ResolvedOutput)

if ($Component -eq 'All') {
    if (-not $SkipTests) { Invoke-ProjectTests }
    if (Test-Path -LiteralPath $StageRoot) { Remove-Item -LiteralPath $StageRoot -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $StageRoot | Out-Null

    Write-Step 'Building Go inference engine'
    Build-GoEngine (Join-Path $StageRoot 'build\localai-engine.exe')
    Write-Step 'Building native benchmark utility'
    Build-GoNativeBench (Join-Path $StageRoot 'build\localai-native-bench.exe')
    Build-PythonApplication $StageRoot
    Copy-ProjectRuntime $StageRoot
    Build-NativeQuantIfAvailable $StageRoot
    Test-Distribution $StageRoot
    Write-BuildManifest $StageRoot
    Publish-Distribution $StageRoot $ResolvedOutput

    if (-not $NoZip) {
        $ZipPath = "$ResolvedOutput.zip"
        if (Test-Path -LiteralPath $ZipPath) {
            if (-not $Force) { throw "Archive already exists: $ZipPath. Use -Force or -NoZip." }
            Move-Item -LiteralPath $ZipPath -Destination "$ZipPath.backup-$([DateTime]::Now.ToString('yyyyMMdd-HHmmss'))"
        }
        Compress-Archive -Path (Join-Path $ResolvedOutput '*') -DestinationPath $ZipPath -CompressionLevel Optimal
        Write-Host "Portable archive: $ZipPath" -ForegroundColor Green
    }
}
elseif ($Component -eq 'Go') {
    if (-not $SkipTests) {
        Invoke-Checked $GoExe @('test', '-count=1', './cmd/...', './internal/...') 'Go tests'
        Invoke-Checked $GoExe @('vet', '-unsafeptr=false', './cmd/...', './internal/...') 'Go vet'
    }
    Build-GoEngine (Join-Path $ResolvedOutput 'build\localai-engine.exe')
    if ((Test-Path -LiteralPath (Join-Path $ResolvedOutput 'build-manifest.json') -PathType Leaf) -and $PythonExe -and (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        Write-BuildManifest $ResolvedOutput
    }
}
elseif ($Component -eq 'Python') {
    if (-not $SkipTests) {
        Invoke-Checked $PythonExe @('-m', 'compileall', '-q', 'main.py', 'app', 'engine', 'tests') 'Python compileall'
        Invoke-Checked $PythonExe @('-m', 'unittest', 'discover', '-s', 'tests', '-v') 'Python unit tests'
    }
    if (Test-Path -LiteralPath $StageRoot) { Remove-Item -LiteralPath $StageRoot -Recurse -Force }
    Build-PythonApplication $StageRoot
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ResolvedOutput) | Out-Null
    New-Item -ItemType Directory -Force -Path $ResolvedOutput | Out-Null
    Get-ChildItem -LiteralPath $StageRoot -Force | Copy-Item -Destination $ResolvedOutput -Recurse -Force
    if (Test-Path -LiteralPath (Join-Path $ResolvedOutput 'build-manifest.json') -PathType Leaf) {
        Write-BuildManifest $ResolvedOutput
    }
}
else {
    Copy-ProjectRuntime $ResolvedOutput
    if ((Test-Path -LiteralPath (Join-Path $ResolvedOutput 'build-manifest.json') -PathType Leaf) -and $PythonExe -and (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        Write-BuildManifest $ResolvedOutput
    }
}

Write-Host "`nBuild component '$Component' completed." -ForegroundColor Green
if ($Component -eq 'All') { Write-Host "Distribution: $ResolvedOutput" -ForegroundColor Green }
