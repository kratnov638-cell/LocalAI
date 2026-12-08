# LocalAI Models

This guide describes the model files, directory layouts, and runtime constraints for the current LocalAI source tree. It separates **text chat models** (loaded by the project-owned Go engine) from **image-generation models** (run by the bundled `stable-diffusion.cpp` runtime).

Model weights are not included in the repository or portable release and are not downloaded automatically. Check each upstream model's license, access requirements, and exact file revision before downloading. File sizes are approximate; Hugging Face may show decimal GB while Windows reports binary GiB.

## 1. Model directories and discovery

The default model directory is:

1. `C:\LLM`, if that directory exists;
2. otherwise, the repository's `models/` directory.

Set `LOCALAI_MODELS_DIR` to use another directory. Chat GGUF files are discovered from the configured model directory; image model discovery also checks immediate child folders (such as `anima-turbo-v1.2/` or `flux3-image-klein-Q3_K/`) and companion-file locations described below.

Suggested layout:

```text
C:\LLM\
├── model-q4_K.gguf                         # example chat model (Llama 3 8B)
├── Qwen3.8-9B-Q4_K_M.gguf                  # example chat model (Qwen35 hybrid)
├── zaya1-8b-coder-q6_k.gguf                # example chat model (ZAYA1 8B Coder)
├── anima-turbo-v1.2/
│   ├── anima-turbo-v1.2.safetensors
│   ├── qwen_3_06b_base.safetensors
│   └── qwen_image_vae.safetensors
├── flux3-image-klein-Q3_K/
│   ├── flux3-image-klein-Q3_K.gguf
│   ├── Qwen3VL-4B-Instruct-Q4_K_M.gguf
│   └── ae.safetensors
├── sd_xl_base_1.0.safetensors              # full SDXL checkpoint (optional)
└── sdxl-components/
    ├── clip/
    │   ├── sdxl_clip_l.safetensors
    │   └── sdxl_clip_g.safetensors
    └── vae/
        └── sdxl_vae.safetensors
```

Keep files from different model families separate. A text encoder, CLIP, or VAE file is not interchangeable merely because its filename looks similar.

## 2. Text chat models (Go inference)

Text models are selected in the main chat interface. They require a compatible `.gguf` file. Anima/SDXL/FLUX diffusion weights, CLIP files, and VAE files are not chat models.

### Architecture support

The current source dispatches these GGUF `general.architecture` values:

| GGUF architecture | Go implementation | Support scope |
|---|---|---|
| `llama` | `internal/model/dense.go`, `dense_prefill.go` | Dense transformer with batched prefill and prefix KV cache |
| `mistral` | `internal/model/dense.go`, `dense_prefill.go` | Dense transformer with `[INST]` chat template and prefix KV cache |
| `qwen2` | `internal/model/dense.go`, `dense_prefill.go` | Dense transformer with batched prefill and prefix KV cache |
| `qwen3` | `internal/model/dense.go`, `dense_prefill.go` | Dense transformer with batched prefill and prefix KV cache |
| `qwen35`, `qwen3.5` | `internal/model/qwen35.go`, `qwen35_ssm_pool.go` | Hybrid attention + Go AVX2 SSM/recurrent path, batched `MatVecMany` prefill, prefix KV+SSM cache |
| `zaya` | `internal/model/zaya.go` | Narrow legacy ZAYA1 8B Coder implementation with prefix KV+CCA cache |

`zaya` is not a general MoE implementation. Its constructor validates a specific legacy shape: 80 layers, model dimension 2048, 8 attention heads, 2 KV heads, head dimension 128, RoPE dimension 64, 16 experts, and expert FFN dimension 256. Other ZAYA shapes are rejected.

### RAM residency and multi-turn prefix cache

- **Full-GGUF RAM residency:** Production `bridge.Serve` validates tokenizer and architecture metadata first, checks available physical RAM (`GlobalMemoryStatusEx`, reserving at least 4 GiB or 1/16 of total RAM), and reads the entire GGUF into a process-owned Go RAM buffer before emitting `ready`. Insufficient RAM returns a clear load error rather than silently paging from disk.
- **Multi-turn prefix caching:** `internal/model/prefix_cache.go` retains KV and recurrent SSM/CCA states across turns (including a recurrent checkpoint right before trailing `<think>` blocks so stripping historical `<think>...</think>` blocks on Turn 2+ still hits the cache with `0 ULP` drift). Clicking **New chat** sends a `"reset"` command to clear cached state. Set `LOCALAI_DISABLE_PREFIX_CACHE=1` to disable caching for diagnostics.

### Qwen3.5 / Qwen3.8 naming and numerical accuracy

There is no independent `qwen38` dispatch key in the bridge; Qwen3.8 checkpoints declaring `general.architecture = qwen35` execute through `internal/model/qwen35.go`.

- **Resolved `Q4_K`/`Q5_K` accuracy in `v9`:** Earlier `native_quant_v7.dll` quantized `Q4_K`/`Q5_K` activations to `Q8` while subtracting unquantized FP32 subgroup sums for `dmin * mn`, causing measurable error (`RMSE ~ 0.0037` on `Qwen3.8-9B` `blk.0.ffn_gate.weight`). The current default **`engine/native_quant_v9.dll`** computes `FP32 × Q4_K` and `FP32 × Q5_K` directly in AVX2+FMA with exact FP32 subgroup sums, reducing `blk.0.ffn_gate.weight` RMSE to **`1.6e-7`** (`>23,000×` more accurate than `v7`) while keeping `0 ULP` bitwise parity between `MatVec` and `MatVecManyInto` (`TestQwen35RealPrefillMatchesTokenwise`: `max_abs_logit_error = 0`).
- Legacy `v7`/`v6`/`v5` DLLs remain packaged as fallbacks. Earlier experimental `v8` Q15 code remains isolated/opt-in and is not loaded by default.

### Local test checkpoint names

These are example filenames observed in the project's local test inventory, not canonical upstream filenames:

| Local filename | Intended family | Notes |
|---|---|---|
| `model-q4_K.gguf` | Saiga / Llama 3 8B, Q4_K_M | Dense Llama path; verified with `v9` and prefix KV cache |
| `model-q8_0.gguf` | Saiga / Llama 3 8B, Q8_0 | Dense Llama path; validate the exact file |
| `Qwen3.8-9B-Q4_K_M.gguf` | Qwen3.8 / Qwen3.5 9B, Q4_K_M | Hybrid `qwen35` path; verified with `v9` exact FP32 `Q4_K`, Go AVX2 SSM, and multi-turn prefix cache |
| `Qwen3.5-9B-abliterated-vision-Q4_K_M.gguf` | Vision-tagged Qwen3.5 9B | Text-only in this application; image/video input is not implemented |
| `zaya1-8b-coder-q6_k.gguf` | Legacy ZAYA1 8B Coder, Q6_K | Only the narrow ZAYA shape described above is supported |

Download links for locally renamed files are intentionally omitted: the filename alone does not identify the original author, exact revision, or quantization build.

### GGML tensor encodings

The Go GGUF tensor path currently recognizes the following block types:

| GGML type ID | Encoding | Elements per block | Bytes per block | Portable Go path | Production native (`v9`/`v7`) |
|---:|---|---:|---:|---|---|
| 0 | F32 | 1 | 4 | Yes | No |
| 1 | F16 | 1 | 2 | Yes | No |
| 2 | Q4_0 | 32 | 18 | Yes | Yes (`MatVec`, `MatMul`, `MatVecMany`) |
| 3 | Q4_1 | 32 | 20 | Yes | No |
| 6 | Q5_0 | 32 | 22 | Yes | No |
| 7 | Q5_1 | 32 | 24 | Yes | No |
| 8 | Q8_0 | 32 | 34 | Yes | Yes (`MatVec`, `MatMul`, `MatVecMany`) |
| 12 | Q4_K | 256 | 144 | Yes | Yes (exact FP32 in `v9`) |
| 13 | Q5_K | 256 | 176 | Yes | Yes (exact FP32 in `v9`) |
| 14 | Q6_K | 256 | 210 | Yes | Yes (AVX2 `int16` in `v9`) |

Other GGML types, including IQ variants, Q2_K, Q3_K, Q8_K, and BF16, are not supported by the current Go tensor path.

### Native acceleration

- On supported Windows x64 CPUs, `internal/nativequant` checks OS-enabled AVX/AVX2/FMA support and selects **`v9 → v7 → v6 → v5 → portable Go`**.
- `native_quant_v9.dll` exports ABI v7 (`localai_v7_abi_version() == 7`) plus `localai_v9_fp32_abi_version() == 9`. `localai-engine.exe hardware` reports `"native_dll_version": "v7"` and `"native_kernel": "v9"`.
- `LOCALAI_DISABLE_NATIVE=1` disables native kernels. `LOCALAI_NATIVE_QUANT_DLL` specifies an explicit DLL path. `LOCALAI_CPU_THREADS` caps the native worker count.

## 3. Image-generation models

Image generation is a separate subsystem powered by the bundled `engine/generative/bin/sd-cli.exe` (`stable-diffusion.cpp`). Users do not need to download or select the executable. Supported architectures are **`anima`**, **`flux3`**, and **`sdxl`**.

Generated images are saved to `generated_images/` as `<model_name>_<YYYYMMDD_HHMMSS>_<4digits>.png`. Default `Seed` is `-1` (random positive seed per run).

### 3.1. Anima / Anima Turbo (`anima-turbo-v1.2`)

Anima uses a standalone diffusion `.safetensors` (or `.gguf`) checkpoint paired with a Qwen3 0.6B text encoder and Qwen Image VAE. LocalAI inspects the `.safetensors` header tensor names (`llm_adapter.embed.weight` + `x_embedder.proj.1.weight`) to distinguish Anima diffusion models from SDXL checkpoints and rejects companion files if selected directly.

Required files:

| File | Purpose | Approximate size |
|---|---|---:|
| `anima-turbo-v1.2.safetensors` | Main Anima diffusion model | 3.90 GiB (4.18 GB) |
| `qwen_3_06b_base.safetensors` | Qwen3 0.6B base text encoder (`--llm`) | 1.11 GiB (1.19 GB) |
| `qwen_image_vae.safetensors` | Qwen Image / Wan VAE (`--vae`) | 242 MiB (254 MB) |

#### Runtime behavior and limits

- **Anima Turbo defaults:** `--cfg-scale 1.0 --sampling-method euler --scheduler simple`. The UI automatically sets `Steps = 8` (editable, e.g. `4–12`) and disables the negative-prompt field for Turbo models (`CFG 1.0`). Non-turbo Anima checkpoints use `--cfg-scale 4.0` and keep negative prompt enabled.
- **CPU mode:** runs all stages on CPU.
- **AMD Vulkan + CPU mode:** places diffusion and VAE on `vulkan0` with `--max-vram vulkan0=2.7 --auto-fit on --offload-to-cpu --vae-tiling`, while Qwen3 0.6B runs on CPU. Verified on an AMD RX 6400 4 GB at `512×512` (`~3.65 s/step`, `~31 s` total for 4 steps).
- Companion discovery searches the selected model's folder, `C:\LLM` (or `LOCALAI_MODELS_DIR`), `models/`, and `engine/generative/models/`. Explicit overrides:

```powershell
$env:LOCALAI_ANIMA_LLM = 'C:\LLM\anima-turbo-v1.2\qwen_3_06b_base.safetensors'
$env:LOCALAI_ANIMA_VAE = 'C:\LLM\anima-turbo-v1.2\qwen_image_vae.safetensors'
```

### 3.2. FLUX.3 Image Klein (experimental)

The tested distilled Klein configuration uses a diffusion GGUF, a Qwen3-VL 4B text encoder GGUF, and a FLUX.2-family VAE. The published diffusion GGUF may not contain `general.architecture`; the image integration recognizes it from its tensor names.

Required files:

| File | Purpose | Approximate size |
|---|---|---:|
| `flux3-image-klein-Q3_K.gguf` | Main diffusion model | 2.5–2.8 GB |
| `Qwen3VL-4B-Instruct-Q4_K_M.gguf` | Qwen3-VL 4B text encoder | 2.5 GB |
| `ae.safetensors` | FLUX.2-family VAE | 336 MB |

Download sources:

1. **Diffusion GGUF:** [FLUX.3 Image Klein GGUF repository](https://huggingface.co/leejet/flux-3-image-klein-GGUF/tree/main).
2. **Text encoder:** [Qwen3-VL 4B Q4_K_M direct download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf) and [repository page](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF).
3. **VAE:** [FLUX.2-dev `ae.safetensors`](https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/ae.safetensors) (gated Hugging Face repository; sign in and accept Black Forest Labs license terms).

Implementation reference: [stable-diffusion.cpp FLUX.3 documentation](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/flux3.md).

#### Runtime behavior and limits

- Distilled Klein uses 16 Euler steps and CFG 1.0 (UI locks steps to 16 and disables negative prompt).
- With AMD Vulkan enabled, diffusion and VAE run on `vulkan0` (`--max-vram vulkan0=2.7 --auto-fit on --offload-to-cpu --vae-tiling`) and Qwen3-VL remains on CPU.
- Explicit overrides:

```powershell
$env:LOCALAI_FLUX3_LLM = 'C:\LLM\flux3-image-klein-Q3_K\Qwen3VL-4B-Instruct-Q4_K_M.gguf'
$env:LOCALAI_FLUX3_VAE = 'C:\LLM\flux3-image-klein-Q3_K\ae.safetensors'
```

### 3.3. SDXL full checkpoint (`.safetensors` / `.ckpt`)

A full SDXL checkpoint contains the required pipeline components; separate CLIP and VAE files are not required.

| File | Approximate size |
|---|---:|
| `sd_xl_base_1.0.safetensors` | 6.94 GB |

Download: [Official Stability AI SDXL Base 1.0 checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/sd_xl_base_1.0.safetensors). LocalAI passes full SDXL checkpoints to `sd-cli.exe` via `--model`.

### 3.4. SDXL standalone diffusion GGUF

A standalone SDXL diffusion GGUF contains the UNet only and requires three compatible companion files:

| File | Purpose | Approximate size |
|---|---|---:|
| `sdxl_base_1.0_Q4_K_S.gguf` | Diffusion/UNet | Depends on quantization |
| `sdxl_clip_l.safetensors` | CLIP-L | 247 MB |
| `sdxl_clip_g.safetensors` | CLIP-G | 1.39 GB |
| `sdxl_vae.safetensors` | VAE | 167 MB |

Companion downloads: [CLIP-L](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/clip/sdxl_clip_l.safetensors), [CLIP-G](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/clip/sdxl_clip_g.safetensors), [VAE](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/vae/sdxl_vae.safetensors) ([SDXL-GGUF repository](https://huggingface.co/HyperX-Sentience/SDXL-GGUF)).

Explicit overrides:

```powershell
$env:LOCALAI_SDXL_CLIP_L = 'C:\LLM\sdxl-components\clip\sdxl_clip_l.safetensors'
$env:LOCALAI_SDXL_CLIP_G = 'C:\LLM\sdxl-components\clip\sdxl_clip_g.safetensors'
$env:LOCALAI_SDXL_VAE   = 'C:\LLM\sdxl-components\vae\sdxl_vae.safetensors'
```

SDXL retains editable steps and negative prompt and uses a `3.2 GiB` Vulkan budget.

## 4. CPU and AMD Vulkan modes

The image-generation backend is CPU by default. When **AMD Vulkan (GPU + CPU)** is enabled, stage placement is:

| Mode | Diffusion | Text encoder(s) | VAE | Vulkan VRAM budget |
|---|---|---|---|---:|
| CPU | CPU | CPU | CPU | N/A |
| AMD Vulkan + CPU (Anima / Anima Turbo) | Vulkan | CPU (Qwen3 0.6B) | Vulkan (tiled) | 2.7 GiB + offload |
| AMD Vulkan + CPU (FLUX.3 Klein) | Vulkan | CPU (Qwen3-VL 4B) | Vulkan (tiled) | 2.7 GiB + offload |
| AMD Vulkan + CPU (SDXL) | Vulkan | CPU (CLIP-L/G) | Vulkan | 3.2 GiB |

Check detected devices from the repository root:

```powershell
.\engine\generative\bin\sd-cli.exe --list-devices
```

The bundled runtime includes `ggml-vulkan.dll`. If Vulkan is unavailable or generation fails, turn off the AMD Vulkan option and retry in CPU mode.

## 5. Troubleshooting

### Chat model does not load

1. Confirm that the file is a complete GGUF and that its extension is not duplicated (for example, `.gguf.gguf`).
2. Confirm that enough physical RAM is available (model size + at least 4 GiB reserve).
3. Inspect the actual metadata and tensor types with:

   ```powershell
   .\build\localai-engine.exe inspect 'C:\LLM\your-model.gguf'
   .\build\localai-engine.exe validate 'C:\LLM\your-model.gguf'
   ```

4. Check `logs/localai.log` and the **Console / Logs** tab for the exact loading error.

### Anima model or companions are not found

1. Select the main diffusion file (`anima-turbo-v1.2.safetensors`), not `qwen_3_06b_base.safetensors` or `qwen_image_vae.safetensors`.
2. Ensure all three files are in the same folder (e.g. `C:\LLM\anima-turbo-v1.2\`), or set `LOCALAI_ANIMA_LLM` and `LOCALAI_ANIMA_VAE`.
3. Do not substitute an SDXL or FLUX VAE for `qwen_image_vae.safetensors`.

### FLUX.3 model or companions are not found

1. Check that the three required files are complete and in the same model folder, or set `LOCALAI_FLUX3_LLM` and `LOCALAI_FLUX3_VAE`.
2. Confirm that the VAE is the FLUX.2-family `ae.safetensors`, not an SDXL or Qwen Image VAE.
3. Confirm that the text encoder is the Qwen3-VL 4B GGUF, not a regular chat Qwen checkpoint or an `mmproj` file.

### SDXL standalone GGUF reports missing components

1. Confirm that CLIP-L, CLIP-G, and VAE files are present.
2. Keep the files in the suggested `sdxl-components` layout or set the three `LOCALAI_SDXL_*` variables.
3. Do not mix SDXL components with Anima or FLUX files.

### Vulkan generation fails

1. Run `.\engine\generative\bin\sd-cli.exe --list-devices` and confirm that a Vulkan device is listed.
2. Update/check the GPU driver and confirm that the packaged runtime has its Vulkan DLLs.
3. Retry with AMD Vulkan disabled to distinguish a model/setup issue from a GPU backend or memory issue.
4. Lower the resolution if the model exceeds available GPU memory/workspace. A successful `512×512` run on a 4 GB GPU does not guarantee `1024×1024`.

## 6. Validation guidance

For a new text checkpoint, validate the exact file and quantization with:

1. GGUF architecture, tensor names/shapes, and type IDs;
2. tokenizer and chat-template behavior;
3. portable Go versus native `v9` kernel numerical comparisons;
4. greedy token parity and multi-turn prefix cache parity;
5. prefill, decode, KV/SSM state, cancellation/reset, and sampling tests;
6. real-hardware quality and performance measurements.

For image models, verify the exact diffusion checkpoint and all companion files, then test CPU and Vulkan separately at the intended resolution. Record GPU model, driver, memory budget, steps, sampler, CFG, and output dimensions when reporting results.

## 7. General notes

- Never mix text encoder, CLIP, VAE, or diffusion files from different model families.
- Do not rename files merely to change their apparent format; the runtime inspects the actual file headers/contents.
- Keep model weights outside the source-code directory where practical. Model directories and `generated_images/` are local data and are excluded from Git.
- Review the license of every model and quantized checkpoint before downloading or redistributing it.
