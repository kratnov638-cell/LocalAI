# LocalAI

**LocalAI is an experimental Windows-focused desktop application for local GGUF text chat and local image generation.** It is an independent project and is not affiliated with, derived from, or endorsed by [`mudler/LocalAI`](https://github.com/mudler/LocalAI); the projects share a name only.

The text-inference runtime is implemented in Go. The Python/PySide6 application provides the desktop interface, starts and communicates with the Go process, reads GGUF metadata for the UI, and integrates the separate image-generation runtime. Python is not a text-inference backend and there is no Python inference fallback.

Model weights are not included and are never downloaded automatically.

## Features

- Desktop chat with local `.gguf` language models.
- Project-owned Go runtime for GGUF loading, tokenization, model execution, sampling, and generation.
- Explicit architecture dispatch; unsupported model architectures fail instead of being silently treated as another family.
- Portable Go tensor operations plus optional Windows x64 AVX2/FMA native kernels.
- Runtime CPU/OS feature detection and Windows processor-topology diagnostics.
- SDXL image generation from full `.safetensors`/`.ckpt` checkpoints or a standalone diffusion `.gguf` with companion files.
- Experimental FLUX.3 Image Klein text-to-image support.
- Optional AMD Vulkan execution for diffusion and VAE stages; text encoders remain on CPU in this mode.
- Stop generation, sampling controls, language selection, and runtime logs in the desktop application.

The Go text engine does **not** use `llama.cpp`/`ggml`, `transformers`, PyTorch, or ONNX Runtime. The bundled `stable-diffusion.cpp` runtime is a separate image-generation component and does not perform language-model inference.

This is an experimental local desktop inference project, not an inference server, OpenAI-compatible API, or drop-in replacement for mature runtimes.

## Runtime architecture

```text
run.bat
  ├─ build/update build/localai-engine.exe (Go, when Go is installed)
  ├─ prepare .venv and Python UI dependencies
  └─ launch main.py
       ├─ PySide6 desktop UI
       ├─ engine/session.py
       │    └─ engine/go_bridge.py
       │         └─ persistent Go JSONL process
       │              ├─ GGUF reader and tokenizer
       │              ├─ architecture-specific model implementation
       │              └─ Go kernels + optional native AVX2/FMA DLL
       └─ image-generation adapter
            └─ bundled stable-diffusion.cpp sd-cli
```

The text path is mandatory Go inference: `engine/session.py` owns the session, `engine/go_bridge.py` manages the Go subprocess, and `build/localai-engine.exe` performs model loading and generation. `engine/gguf_parser.py` is a metadata/tensor-descriptor reader for UI and discovery tasks; it does not decode weights or execute model layers.

Image generation is independent of the Go text engine. It is implemented by `engine/generative/` and the bundled runtime in `engine/generative/bin/`.

## Text model support

The Go engine has source-level implementations for these GGUF architecture keys:

| GGUF architecture | Implementation | Scope |
|---|---|---|
| `llama` | Dense transformer (`internal/model/dense.go`) | Implemented; exact checkpoint and tensor encodings must still be compatible |
| `mistral` | Dense transformer | Implemented path; model-specific features require validation |
| `qwen2` | Dense transformer | Implemented |
| `qwen3` | Dense transformer | Implemented; distinct from the hybrid `qwen35` path |
| `qwen35`, `qwen3.5` | Hybrid attention/SSM (`internal/model/qwen35.go`) | Implemented; numerical and checkpoint-specific validation is still required |
| `zaya` | Dedicated ZAYA implementation | Narrow support for the legacy ZAYA1 8B Coder dimensions; other shapes are rejected |

Architecture support is determined by GGUF metadata, tensor names/shapes, tokenizer data, and supported tensor encodings—not by the filename or marketing name. In particular, there is no separate `qwen38` dispatch key. Qwen3.8-related tests exercise the Qwen35 implementation; this does not establish compatibility with every Qwen3.8 checkpoint.

The current Go GGUF tensor path recognizes F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and Q6_K. Native acceleration covers only a subset; see [models.md](models.md) for the exact matrix and validation caveats.

A model loading successfully or passing unit tests does not prove faithful output for every prompt, context length, or checkpoint revision. Qwen3.8 Q4_K numerical parity remains an open validation issue; do not treat the experimental Q15 implementation as a production default.

## Windows quick start

### Requirements

- Windows 10/11 x64 is the primary supported desktop target.
- 64-bit Python 3.10+ with the `py` launcher for first-time virtual-environment creation.
- Go 1.23+ to build the mandatory text-inference executable.
- For optional native AVX2/FMA acceleration: a compatible x64 CPU/OS. The packaged v6/v7 DLLs are built with the MSVC toolchain; the release build compiles them when Visual Studio C++ tools are available.
- For image Vulkan mode: a Vulkan-capable GPU and its Windows driver. CPU image generation remains available.

### Launch from source

1. Clone or extract the repository.
2. Install Go 1.23+ and 64-bit Python.
3. Put a compatible language-model `.gguf` in `C:\LLM` (if that directory exists) or in the repository's `models/` folder. You can also select a model from the UI.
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

The Go engine detects CPU features and usable Windows processor topology at runtime. On supported Windows x64 systems it can load project-owned AVX2/FMA native kernels. The loader preference is **v7 → v6 → v5 → portable Go kernels**; v7 adds a batched MatVec path for eligible prompt-prefill operations. The selected DLL and hardware profile are reported in the runtime diagnostics.

Native acceleration requires AVX/AVX2/FMA support with the required OS-enabled vector state. If native loading is unavailable or disabled, supported operations use portable Go implementations. `LOCALAI_DISABLE_NATIVE=1` disables native kernels. `LOCALAI_NATIVE_QUANT_DLL` can specify an explicit DLL path. `LOCALAI_CPU_THREADS` can lower the worker limit; it cannot exceed the capacity reported by the selected native DLL and detected topology.

The runtime logs hardware information and generation diagnostics to `logs/localai.log`; the application also exposes a Console / Logs tab. The Go engine provides a hardware diagnostic command:

```powershell
.\build\localai-engine.exe hardware
```

The reported processor count is based on the CPUs available to the process, not simply the number printed on a CPU product page. Multi-processor-group behavior should be validated on the actual target machine before making performance claims.

## Image generation

Open the **Image generation** tab and select a local image model. The application locates the bundled `engine/generative/bin/sd-cli.exe`; users do not need to configure an external executable. Generated images are saved under `generated_images/`.

Supported image architectures are:

- **SDXL** — full `.safetensors`/`.ckpt` checkpoints, or a standalone SDXL diffusion `.gguf` plus CLIP-L, CLIP-G, and VAE companion files.
- **FLUX.3 Image Klein** — experimental distilled GGUF pipeline requiring a Qwen3-VL 4B GGUF text encoder and a FLUX.2-family VAE.

CPU is the default backend. When AMD Vulkan is enabled and a Vulkan device is detected, diffusion and VAE stages run on Vulkan while text encoders remain on CPU. This is pipeline-stage placement, not CPU/GPU layer splitting inside one diffusion graph. FLUX.3 uses additional CPU weight offload, runtime auto-fit, and VAE tiling; its tested 4 GB GPU configuration uses a lower Vulkan memory budget than SDXL.

See [models.md](models.md) for exact model files, download sources, companion-file locations, environment overrides, and troubleshooting. Image-generation model support does not imply image or video input support in the text chat.

## Build a portable Windows release

The full packaging pipeline creates a portable Windows x64 folder and ZIP archive. It requires Go 1.23+, 64-bit Python 3.13, Nuitka, and the locked build dependencies. On a first build, install dependencies and build everything:

```powershell
Set-Location C:\LocalAI
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -InstallBuildDependencies
```

To rebuild an existing distribution and preserve the previous output under a timestamped backup:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1 -Force
```

The default output paths are:

```text
artifacts\windows-x64\LocalAI\
artifacts\windows-x64\LocalAI.zip
```

The release script runs Go tests and vet, Python syntax compilation and unit tests, builds the Go engine and Nuitka GUI, copies the bundled image runtime, builds native v6/v7 kernels when the required MSVC tools are available, smoke-tests the assembled distribution, and writes `build-manifest.json`. Use `-SkipTests` only for an intentional development iteration. See [BUILD_WINDOWS.md](BUILD_WINDOWS.md) for component builds and packaging details.

The bundled `stable-diffusion.cpp` executable is a prebuilt runtime; this repository's Windows packaging step copies it rather than rebuilding its C++ source tree.

## Tests

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m compileall -q main.py app engine tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
go test -count=1 ./cmd/... ./internal/...
go vet -unsafeptr=false ./cmd/... ./internal/...
```

Unit tests include synthetic GGUF fixtures and integration checks. They do not replace testing the exact model file, numerical parity checks, long-context generation, or real-hardware performance measurements.

## Current limitations

- Text chat is limited to the architecture keys and tensor encodings listed above; arbitrary GGUF models are not supported.
- Qwen3.8 does not have a separate architecture dispatcher. Its relationship to the Qwen35 implementation must be established from the actual GGUF metadata and validated checkpoint by checkpoint.
- Numerical parity for the native Q4_K path has known issues in Qwen3.8 calibration tests. Experimental Q15 work is not wired into the production loader and is not a supported default.
- The ZAYA implementation accepts a narrow legacy ZAYA1 8B Coder shape; it is not general MoE support.
- Qwen3.5 vision-tagged checkpoints are text-only in this application. Chat image input, video input, and general multimodal inference are not implemented.
- IQ quantization families and other unlisted GGML tensor types are not supported by the current Go tensor path.
- Image generation is limited to SDXL and experimental FLUX.3 Image Klein. It does not provide general support for other diffusion architectures.
- Vulkan requires a compatible device and driver; actual performance and resolution limits depend on the GPU, driver, model, and available memory.
- The project is experimental. Successful loading and unit tests do not guarantee output quality, long-context stability, or performance parity with established inference engines.

## Project layout

```text
LocalAI/
├── app/                       # PySide6 desktop UI
├── engine/
│   ├── session.py             # UI-facing Go inference session
│   ├── go_bridge.py           # Go subprocess / JSONL adapter
│   ├── gguf_parser.py         # Metadata-only GGUF reader for the UI
│   └── generative/            # SDXL / FLUX.3 integration and bundled runtime
├── cmd/localai-engine/        # Go executable entry point
├── internal/
│   ├── bridge/                # Persistent JSONL service and dispatch
│   ├── gguf/                  # GGUF reader and tensor operations
│   ├── model/                 # Go model implementations
│   ├── nativequant/            # Optional native-kernel loader
│   └── tokenizer/              # Go tokenizer
├── packaging/windows/        # Portable Windows release pipeline
├── tests/                     # Python integration/unit tests
├── models.md                  # Model files, links, and runtime notes
├── BUILD_WINDOWS.md           # Windows packaging guide
├── run.bat                    # Windows build-and-launch entry point
└── main.py                    # Python desktop application entry point
```

## Git and model files

Model weights, virtual environments, build outputs, native build artifacts, logs, and generated images are local data and should not be committed. `generated_images/` and the model directories are ignored by Git. Model weights remain subject to their own licenses; check the upstream terms before downloading or redistributing them.

## License

See the repository license file for the application and bundled components. Model weights and third-party runtimes may have separate licenses and terms.