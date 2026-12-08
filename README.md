# LocalAI

**LocalAI is an experimental Windows-focused desktop application for local GGUF text chat and local image generation.** It is an independent project and is not affiliated with, derived from, or endorsed by [`mudler/LocalAI`](https://github.com/mudler/LocalAI); the projects share a name only.

The text-inference runtime is implemented in Go. The Python/PySide6 application provides the desktop interface, starts and communicates with the Go process, reads GGUF metadata for the UI, and integrates the separate image-generation runtime. Python is not a text-inference backend and there is no Python inference fallback.

Model weights are not included and are never downloaded automatically.

## Features

- Desktop chat with local `.gguf` language models and real-time token streaming.
- Project-owned Go runtime for GGUF loading, full-model RAM residency, tokenization, model execution, sampling, and generation.
- Lossless multi-turn Prefix KV + SSM/CCA state caching (including `<think>` checkpointing for Qwen3.5/3.8 and ZAYA) so follow-up chat turns avoid recomputing the shared conversation prefix.
- Explicit architecture dispatch validated before loading model weights into RAM; unsupported architectures fail fast instead of being silently treated as another family.
- Portable Go tensor operations, a Go AVX2 SSM kernel (`internal/experimental/ssmavx2`), and Windows x64 AVX2/FMA native kernels (`v9` exact-FP32 `Q4_K`/`Q5_K` default, with `v7`/`v6`/`v5` fallbacks).
- Runtime CPU/OS feature detection, Windows processor-topology diagnostics, and Win32 `KILL_ON_JOB_CLOSE` Job Object cleanup so `localai-engine.exe` cannot remain orphaned in RAM.
- Local image generation via bundled `stable-diffusion.cpp` (`sd-cli.exe`):
  - **Anima / Anima Turbo** (e.g. `anima-turbo-v1.2.safetensors` with Qwen3 0.6B + Qwen Image VAE).
  - **FLUX.3 Image Klein** distilled GGUF pipeline.
  - **SDXL** full `.safetensors`/`.ckpt` checkpoints or standalone diffusion `.gguf` with companion files.
- Optional AMD Vulkan execution for diffusion and VAE stages (with non-blocking async startup detection); text encoders remain on CPU in this mode.
- Stop generation, sampling controls, random-by-default image seeds, model-named output files, RU/EN language selection, and runtime logs in the desktop application.

The Go text engine does **not** use `llama.cpp`/`ggml`, `transformers`, PyTorch, or ONNX Runtime. The bundled `stable-diffusion.cpp` runtime is a separate image-generation component and does not perform language-model inference.

This is an experimental local desktop inference project, not an inference server, OpenAI-compatible API, or drop-in replacement for mature runtimes.

## Runtime architecture

```text
run.bat
  ├─ build/update build/localai-engine.exe (Go, when Go is installed)
  ├─ prepare .venv and Python UI dependencies
  └─ launch main.py
       ├─ PySide6 desktop UI (live streamed chat + Image Generation + Console/Logs)
       ├─ engine/session.py
       │    └─ engine/go_bridge.py (Win32 Job Object + JSONL transport)
       │         └─ persistent Go JSONL process (build/localai-engine.exe)
       │              ├─ GGUF reader (RAM-resident buffer) and BPE tokenizer
       │              ├─ architecture-specific model + multi-turn prefix cache
       │              └─ Go kernels (incl. AVX2 SSM) + native AVX2/FMA DLL (v9 default)
       └─ engine/generative/ (Anima / FLUX.3 / SDXL adapter)
            └─ bundled stable-diffusion.cpp sd-cli.exe
```

The text path is mandatory Go inference: `engine/session.py` owns the session, `engine/go_bridge.py` manages the Go subprocess, and `build/localai-engine.exe` performs model loading and generation. `engine/gguf_parser.py` is a metadata/tensor-descriptor reader for UI and discovery tasks; it does not decode weights or execute model layers.

Image generation is independent of the Go text engine. It is implemented by `engine/generative/` and the bundled runtime in `engine/generative/bin/`.

## Text model support

The Go engine has source-level implementations for these GGUF architecture keys:

| GGUF architecture | Implementation | Scope |
|---|---|---|
| `llama` | Dense transformer (`internal/model/dense.go`, `dense_prefill.go`) | Batched prefill, reusable scratch buffers, prefix KV cache |
| `mistral` | Dense transformer | Batched prefill, `[INST]` chat template, prefix KV cache |
| `qwen2` | Dense transformer | Batched prefill, prefix KV cache |
| `qwen3` | Dense transformer | Batched prefill, prefix KV cache; distinct from hybrid `qwen35` |
| `qwen35`, `qwen3.5` | Hybrid attention/SSM (`internal/model/qwen35.go`) | Go AVX2 SSM kernel, batched `MatVecMany` prefill, prefix KV+SSM cache |
| `zaya` | Dedicated ZAYA implementation (`internal/model/zaya.go`) | Narrow support for legacy ZAYA1 8B Coder dimensions; prefix KV+CCA cache |

Architecture support is determined by GGUF metadata, tensor names/shapes, tokenizer data, and supported tensor encodings—not by the filename or marketing name. In particular, there is no separate `qwen38` dispatch key; Qwen3.8 checkpoints using the `qwen35` architecture run through the `Qwen35` implementation.

The current Go GGUF tensor path recognizes F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and Q6_K. Native acceleration covers `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`; see [models.md](models.md) for the exact matrix and validation caveats.

Production `bridge.Serve` validates architecture and tokenizer metadata first, checks available physical RAM (preserving at least 4 GiB or 1/16 of total RAM), and loads the complete GGUF file into process RAM before reporting `ready` so inference never falls back to disk paging reads.

## Windows quick start

### Requirements

- Windows 10/11 x64 is the primary supported desktop target.
- 64-bit Python 3.10+ with the `py` launcher for first-time virtual-environment creation (Python 3.13 is required for standalone Nuitka release packaging).
- Go 1.23+ to build the mandatory text-inference executable.
- For native AVX2/FMA acceleration: a compatible x64 CPU/OS. The packaged `v9`/`v7`/`v6` DLLs are built with the MSVC toolchain; the release script compiles them when Visual Studio C++ x64 tools are available.
- For image Vulkan mode: a Vulkan-capable GPU and its Windows driver. CPU image generation remains available.

### Launch from source

1. Clone or extract the repository.
2. Install Go 1.23+ and 64-bit Python.
3. Put compatible `.gguf` chat models (or image-generation model folders) in `C:\LLM` (if that directory exists) or in the repository's `models/` folder. You can also select a model from the UI.
4. Run `run.bat` from the repository root.

`run.bat` builds `build\localai-engine.exe` whenever Go is available. If Go is not installed, it requires an existing engine executable and will not update it. The launcher creates `.venv` if needed, installs `requirements.txt` only when the PySide6/Pillow import check fails, and starts the desktop UI.

The default model directory is `C:\LLM` when it exists; otherwise it is the repository's `models/` directory. Set `LOCALAI_MODELS_DIR` to override it.

### Manual development launch

```powershell
Set-Location C:\LocalAI
go build -o build\localai-engine.exe .\cmd\localai-engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The Go executable must be present before chat inference can start. Do not replace it with a Python inference package: no such fallback exists in this project.

## CPU and native acceleration

The Go engine detects CPU features and usable Windows processor topology at runtime. On supported Windows x64 systems it loads project-owned AVX2/FMA native kernels in priority order:

**`v9` (exact-FP32 `Q4_K`/`Q5_K` + tiled `MatVecMany`) → `v7` → `v6` → `v5` → portable Go kernels**

- **`native_quant_v9.dll` (default):** implements ABI v7 plus `localai_v9_fp32_abi_version() == 9`. It computes `FP32 × Q4_K` and `FP32 × Q5_K` directly in AVX2+FMA without Q8 activation quantization (eliminating the `v7` Q4_K zero-point cancellation error, reducing `Qwen3.8-9B` `Q4_K` RMSE from `~3.7e-3` to `~1.6e-7`), uses 2-row `row2` decode tiling, 4-token register-tiled `matvec_many` prefill (`0 ULP` bitwise parity with single-vector `MatVec`), AVX2 `int16` activation quantization for `Q6_K`/`Q4_0`, and hybrid atomic spin-wait worker pools.
- **`native_quant_v7.dll` / `v6.dll` / `v5.dll`:** retained as intact fallbacks.

Environment controls:
- `LOCALAI_DISABLE_NATIVE=1` — disable native DLL loading and use portable Go kernels.
- `LOCALAI_NATIVE_QUANT_DLL=<path>` — load an explicit native DLL path (takes precedence over auto-discovery).
- `LOCALAI_CPU_THREADS=<n>` — cap the worker thread limit.
- `LOCALAI_DISABLE_PREFIX_CACHE=1` — disable multi-turn prefix KV/SSM/CCA caching.

The runtime logs hardware information and generation diagnostics to `logs/localai.log` and the in-app **Console / Logs** tab. Run hardware diagnostics from the repository root with:

```powershell
.\build\localai-engine.exe hardware
```

`hardware` reports both `"native_dll_version"` (ABI level, `"v7"` for `v9`/`v7`), `"native_kernel"` (`"v9"`, `"v7"`, `"v6"`, `"v5"`, or `"unavailable"`), and `"native_dll_path"`.

## Image generation

Open the **Image Generation** tab and select a local image model. The application locates the bundled `engine/generative/bin/sd-cli.exe` automatically; users do not need to configure an external executable.

Generated images are saved under `generated_images/` using the format `<model_name>_<YYYYMMDD_HHMMSS>_<4digits>.png` (for example, `anima-turbo-v1.2_20261208_220145_4821.png`). The default `Seed` is `-1` (a fresh random positive seed on every run, logged to Console / Logs for reproducibility).

Supported image architectures are:

- **Anima / Anima Turbo** — standalone `.safetensors`/`.gguf` diffusion model (e.g. `anima-turbo-v1.2.safetensors`) with a Qwen3 0.6B text encoder (`qwen_3_06b_base.safetensors`) and Qwen Image VAE (`qwen_image_vae.safetensors`).
- **FLUX.3 Image Klein** — distilled GGUF pipeline requiring a Qwen3-VL 4B GGUF text encoder and a FLUX.2-family VAE (`ae.safetensors`).
- **SDXL** — full `.safetensors`/`.ckpt` checkpoints, or a standalone SDXL diffusion `.gguf` plus CLIP-L, CLIP-G, and VAE companion files.

CPU is the default backend. When **AMD Vulkan (GPU + CPU)** is enabled and a Vulkan device is detected, diffusion and VAE stages run on Vulkan while text encoders remain on CPU. Anima and FLUX.3 use CPU weight offload, runtime auto-fit, VAE tiling, and a `2.7 GiB` Vulkan budget suitable for 4 GB GPUs (tested at `512×512` on an AMD RX 6400 4 GB); SDXL uses `3.2 GiB`.

See [models.md](models.md) for exact model files, companion-file locations, environment overrides, and troubleshooting. Image-generation model support does not imply image or video input support in text chat.

## Build a portable Windows release

The full packaging pipeline creates a portable Windows x64 folder and ZIP archive. It requires Go 1.23+, 64-bit Python 3.13, Nuitka, and the locked build dependencies (`requirements-build.txt`). On a first build, install dependencies and build everything:

```powershell
Set-Location C:\LocalAI
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -InstallBuildDependencies
```

To rebuild an existing distribution and preserve the previous output under a timestamped backup:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Force
```

For fast incremental component rebuilds (automatically updating `build-manifest.json`):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Component Go
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Component Python
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Component Runtime
```

The default output paths are:

```text
artifacts\windows-x64\LocalAI\
artifacts\windows-x64\LocalAI.zip
```

The release script runs Go tests and vet, Python syntax compilation and unit tests, builds the Go engine and benchmark binary, compiles the standalone Nuitka GUI (`LocalAI.exe`), copies the bundled `stable-diffusion.cpp` runtime, compiles native `v6`/`v7`/`v9` AVX2 DLLs when Visual Studio MSVC x64 tools are available (validating all exports via `dumpbin /exports`), smoke-tests the assembled distribution (`inspect`, `hardware` verifying `native_kernel == v9`, and `sd-cli --list-devices`), and writes `build-manifest.json`. See [BUILD_WINDOWS.md](BUILD_WINDOWS.md) for details.

## Tests

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m compileall -q main.py app engine tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
go test -count=1 ./cmd/... ./internal/...
go vet -unsafeptr=false ./cmd/... ./internal/...
```

Unit tests cover GGUF parsing, tokenization, Go AVX2 SSM parity, multi-turn prefix caching, native `v9` `0 ULP` `MatVec`/`MatVecMany` parity and numerical accuracy, JSONL bridge lifecycle/reset, live Qt `QThread` streaming, and Anima/FLUX.3/SDXL image discovery. They do not replace testing new checkpoints or real-hardware performance measurements on multi-socket servers.

## Current limitations

- Text chat is limited to the architecture keys and tensor encodings listed above; arbitrary GGUF models are not supported.
- Real-GGUF `Q5_K` coverage is currently validated via synthetic tests because no `Q5_K` checkpoint is in the local test inventory.
- The ZAYA implementation accepts the legacy ZAYA1 8B Coder shape; it is not general MoE support.
- Qwen3.5 vision-tagged checkpoints are text-only in this application. Chat image input, video input, and general multimodal inference are not implemented.
- IQ quantization families and other unlisted GGML tensor types are not supported by the current Go tensor path.
- Cross-processor-group (>64 CPU) NUMA affinity has been implemented in `v6`/`v7`/`v9` and `hwprofile`, but still requires live validation on a multi-group Xeon host.
- Image generation is limited to Anima/Anima Turbo, FLUX.3 Image Klein, and SDXL.
- Vulkan requires a compatible device and driver; actual performance and resolution limits depend on the GPU, driver, model, and available memory.

## Project layout

```text
LocalAI/
├── app/
│   ├── window.py              # PySide6 main chat window, live streaming & logs
│   └── image_generation.py    # Anima / FLUX.3 / SDXL desktop UI tab
├── engine/
│   ├── session.py             # UI-facing Go inference session
│   ├── go_bridge.py           # Go subprocess, Win32 Job Object & JSONL adapter
│   ├── gguf_parser.py         # Metadata-only GGUF reader for the UI
│   ├── native_quant_v9.cpp    # Default exact-FP32 AVX2+FMA native kernels
│   ├── build_native_quant_v9.ps1
│   └── generative/            # Anima / FLUX.3 / SDXL integration & sd-cli.exe
├── cmd/localai-engine/        # Go executable entry point
├── internal/
│   ├── bridge/                # Persistent JSONL service, RAM preload & dispatch
│   ├── experimental/ssmavx2/  # Go Plan 9 AVX2 SSM update kernel
│   ├── gguf/                  # GGUF reader, RAM residency & tensor operations
│   ├── hwprofile/             # CPU/RAM/topology detection
│   ├── model/                 # Dense, Qwen35, ZAYA & multi-turn prefix cache
│   ├── nativequant/           # Windows x64 native DLL loader (v9/v7/v6/v5)
│   └── tokenizer/             # Go BPE tokenizer
├── packaging/windows/         # Portable Windows x64 release pipeline
├── tests/                     # Python unit & Qt integration tests
├── models.md                  # Model files, layouts, and runtime notes
├── BUILD_WINDOWS.md           # Windows packaging guide
├── run.bat                    # Windows build-and-launch entry point
└── main.py                    # Python desktop application entry point
```

## Git and model files

Model weights, virtual environments, build outputs, native build artifacts, logs, and generated images are local data and should not be committed. `generated_images/`, `.build/`, `artifacts/`, and the model directories are ignored by Git. Model weights remain subject to their own licenses; check the upstream terms before downloading or redistributing them.

## License

See the repository license file for the application and bundled components. Model weights and third-party runtimes may have separate licenses and terms.
