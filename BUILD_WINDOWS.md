# Windows x64 build

This is the Windows packaging pipeline for LocalAI. It is intentionally split into independently buildable components because the application is expected to change frequently.

## What the first build produces

- `LocalAI.exe` — Python/PySide6 desktop application compiled by Nuitka in standalone mode.
- `build/localai-engine.exe` — the project-owned Go text-inference engine.
- `engine/native_quant_v7.dll` — optional MSVC AVX2/FMA kernels with batched MatVec (MatVecMany) for Qwen3.5 prefill. The release build compiles it automatically when Visual Studio C++ tools are installed.
- `engine/native_quant_v6.dll` — preserved compatibility fallback with the original AVX2/FMA MatVec and MatMul ABI.
- `engine/generative/bin/` — the currently bundled `stable-diffusion.cpp` Windows runtime, including its CPU and Vulkan backend DLLs.
- `app/assets/` — application resources.
- `models.md`, `README.md`, and `build-manifest.json`.
- Empty `models/`, `logs/`, and `generated_images/` directories. Model weights are never copied into the release.

The first release is a portable Windows x64 folder plus a ZIP archive. It does not create an installer yet; installer generation can be added as a separate packaging component without changing the compiler steps.

## Build host requirements

- Windows 10/11 x64.
- Go 1.23 or newer.
- 64-bit Python 3.13 (the first build lock is intentionally exact).
- Internet access only for the first dependency installation.
- Enough free disk space for the virtual environment, Nuitka build tree, and standalone output.

The build script creates `.venv` if it is missing. On the first build, pass `-InstallBuildDependencies`; the script installs the locked dependencies and then continues with the full tested build and publication:

```powershell
Set-Location C:\LocalAI
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -InstallBuildDependencies
```

`-ExecutionPolicy Bypass` applies only to this PowerShell process; it does not change the machine's execution policy.

To rebuild only the native v7 DLL during development (v6 is left untouched):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\engine\build_native_quant_v7.ps1
```

Output:

```text
artifacts\windows-x64\LocalAI\
artifacts\windows-x64\LocalAI.zip
```

If the output folder already exists, the script refuses to overwrite it. Pass `-Force` to preserve the old folder/archive under a timestamped backup before replacing it.

## Rebuilding one component during development

After the first full build, the component commands update only the selected part of an existing distribution. They are intended for development iterations; run `-Component All` again before making a release so the folder, manifest, smoke tests, and ZIP are rebuilt together.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Component Go
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Component Python
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Component Runtime
```

Use `-SkipTests` only for a quick inner development loop. A release build (`-Component All`) runs Go tests, `go vet`, Python bytecode compilation, and Python unit tests unless `-SkipTests` is explicitly supplied.

## Important first-version limitations

1. The repository currently contains the compiled `stable-diffusion.cpp` runtime, not its C++ source tree. The build pipeline therefore preserves and packages the existing runtime; it does not pretend to rebuild it from source. Its build provenance is recorded in `engine/generative/bin/build-info.txt`.
2. The build copies the required app-local MSVC runtime DLLs beside `sd-cli.exe`, including the OpenMP runtime `vcomp140.dll`; `vcomp140.dll` is also placed beside `LocalAI.exe` for GUI-side native dependencies. The diffusion runtime does not rely on Visual Studio being installed on the target PC. Windows system runtime components and a GPU's Vulkan driver are still provided by Windows/its device driver.
3. The optional AVX2/FMA `engine/native_quant_v7.dll` is built from the standalone `engine/native_quant_v7.cpp` during a full release build when Visual Studio's x64 C++ tools are installed. It preserves the v6 MatVec/MatMul ABI and adds `MatVecMany` exports that quantize each prompt activation exactly as the original MatVec path does, then process multiple rows behind one native pool dispatch. The Qwen3.5 path uses it for prefill only; token-by-token decode and unsupported formats retain the established path. The separate `engine/native_quant_v6.dll` and `engine/native_quant_v6.cpp` remain intact as a fallback. V6/v7 enumerate processors the engine can assign across Windows processor groups and pin native workers only on multi-group systems; on single-group systems Windows scheduling is unchanged. Failed affinity assignments are counted and affected threads continue without pinning. `LOCALAI_CPU_THREADS` can lower the native worker count but cannot exceed verified process topology. The loader prefers v7, then v6, then v5, then portable Go kernels, after checking AVX, AVX2, FMA, and OS-enabled vector state. Required MSVC runtime files are copied beside the native DLLs. The current validation host exposes one processor group with eight CPUs; runtime validation on the target 64+16 dual-Xeon system remains pending.
4. The Python application no longer contains a numerical inference fallback. GGUF tensor math and dequantization are performed by Go; Python only reads GGUF metadata and tensor descriptors. NumPy, Numba, and llvmlite are therefore not required by the runtime, tests, or release build.
5. Vulkan execution also requires a compatible Vulkan-capable GPU and its installed driver. The bundled `ggml-vulkan.dll` is the application backend, not a replacement for the GPU driver or Vulkan loader.
6. The first target is Windows x64. ARM64 Windows and other operating systems require their own builds.
7. A successful build does not yet prove the application works on a clean Windows computer. Before calling the first release portable, test the output on a separate Windows 10/11 x64 installation without Python, Go, Visual Studio, or the Vulkan SDK installed. A GPU driver is needed only for Vulkan tests; CPU mode must remain usable without it.

## Design rules for future updates

- Keep compiler/build logic in `packaging/windows/build_windows.ps1`; add new components as separate functions and `-Component` values.
- Keep runtime dependencies in `requirements.txt`, and build-only tools in `requirements-build.txt`.
- Do not place model weights, user settings, logs, or generated images in the distributable build tree.
- Keep Go, Python, and diffusion build steps independently runnable.
- Record new external binary provenance and versions in the runtime's build-info file and release manifest.
- Do not replace a working release in place without preserving a backup.
