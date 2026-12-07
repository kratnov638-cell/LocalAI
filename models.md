# LocalAI Models

This guide describes the model files and runtime constraints for the current LocalAI source tree. It separates **text chat models** (loaded by the project-owned Go engine) from **image-generation models** (run by the bundled `stable-diffusion.cpp` runtime).

Model weights are not included in the repository or portable release and are not downloaded automatically. Check each upstream model's license, access requirements, and exact file revision before downloading. File sizes are approximate; Hugging Face may show decimal GB while Windows reports binary GiB.

## 1. Model directories and discovery

The default model directory is:

1. `C:\LLM`, if that directory exists;
2. otherwise, the repository's `models/` directory.

Set `LOCALAI_MODELS_DIR` to use another directory. Chat GGUF files are discovered from the configured model directory; image model discovery also checks the selected model's companion-file locations described below.

Suggested layout:

```text
C:\LLM\
├── model-q4_K.gguf                         # example chat model
├── Qwen3.5-9B-Q4_K_M.gguf                  # example chat model
├── sd_xl_base_1.0.safetensors              # full SDXL checkpoint (optional)
├── sdxl-components/
│   ├── clip/
│   │   ├── sdxl_clip_l.safetensors
│   │   └── sdxl_clip_g.safetensors
│   └── vae/
│       └── sdxl_vae.safetensors
└── flux3-image-klein-Q3_K/
    ├── flux3-image-klein-Q3_K.gguf
    ├── Qwen3VL-4B-Instruct-Q4_K_M.gguf
    └── ae.safetensors
```

Keep files from different model families separate. A CLIP or VAE file is not interchangeable merely because its filename looks similar.

## 2. Text chat models (Go inference)

Text models are selected in the main chat interface. They require a compatible `.gguf` file. SDXL/FLUX diffusion weights, CLIP files, and VAE files are not chat models.

### Architecture support

The current source dispatches these GGUF `general.architecture` values:

| GGUF architecture | Go implementation | Support scope |
|---|---|---|
| `llama` | `internal/model/dense.go` | Dense transformer implementation |
| `mistral` | `internal/model/dense.go` | Dense path; validate model-specific metadata/features |
| `qwen2` | `internal/model/dense.go` | Dense transformer implementation |
| `qwen3` | `internal/model/dense.go` | Dense transformer implementation |
| `qwen35`, `qwen3.5` | `internal/model/qwen35.go` | Hybrid attention + SSM/recurrent implementation |
| `zaya` | `internal/model/zaya.go` | Narrow legacy ZAYA1 8B Coder implementation |

`zaya` is not a general MoE implementation. Its constructor validates a specific legacy shape: 80 layers, model dimension 2048, 8 attention heads, 2 KV heads, head dimension 128, RoPE dimension 64, 16 experts, and expert FFN dimension 256. Other ZAYA shapes are rejected.

### Qwen3.5 / Qwen3.8 naming and validation

There is no independent `qwen38` dispatch key in the current bridge. Qwen3.8-related test and calibration code exercises the Qwen35 implementation; that is not proof that every checkpoint marketed as Qwen3.8 is compatible. Inspect the actual GGUF metadata and validate the exact file.

**Important numerical caveat:** Qwen3.8 Q4_K calibration tests found a substantial numerical discrepancy in the production native v7 Q4_K path, including a greedy-generation divergence in a tested prompt. The Q8_0 native calibration results were much closer in the tested windows, but those limited tests do not prove universal correctness. Experimental Q15 Q4_K work remains outside the production loader and is not a supported default. Do not interpret a successful model load as proof of numerical parity or answer quality.

### Local test checkpoint names

These are example filenames observed in the project's local test inventory, not canonical upstream filenames:

| Local filename | Intended family | Notes |
|---|---|---|
| `model-q4_K.gguf` | Saiga / Llama 3 8B, Q4_K | Dense Llama path; validate the exact file |
| `model-q8_0.gguf` | Saiga / Llama 3 8B, Q8_0 | Dense Llama path; validate the exact file |
| `Qwen3.5-9B-Q4_K_M.gguf` | Qwen3.5 9B | Uses the Qwen35 implementation; checkpoint-specific numerical validation remains important |
| `Qwen3.5-9B-abliterated-vision-Q4_K_M.gguf` | Vision-tagged Qwen3.5 9B | Text-only in this application; image/video input is not implemented |
| `zaya1-8b-coder-q6_k.gguf` | Legacy ZAYA1 8B Coder | Only the narrow ZAYA shape described above is supported; Russian output quality can be inconsistent |

Download links for these locally renamed files are intentionally omitted: the filename alone does not identify the original author, exact revision, or quantization build. Use the exact source page supplied with your checkpoint rather than choosing a similarly named file at random.

### GGML tensor encodings

The Go GGUF tensor path currently recognizes the following block types:

| GGML type ID | Encoding | Elements per block | Bytes per block | Portable Go path | Production native MatVec/MatMul |
|---:|---|---:|---:|---|---|
| 0 | F32 | 1 | 4 | Yes | No |
| 1 | F16 | 1 | 2 | Yes | No |
| 2 | Q4_0 | 32 | 18 | Yes | Yes |
| 3 | Q4_1 | 32 | 20 | Yes | No |
| 6 | Q5_0 | 32 | 22 | Yes | No |
| 7 | Q5_1 | 32 | 24 | Yes | No |
| 8 | Q8_0 | 32 | 34 | Yes | Yes |
| 12 | Q4_K | 256 | 144 | Yes | Yes |
| 13 | Q5_K | 256 | 176 | Yes | Yes |
| 14 | Q6_K | 256 | 210 | Yes | Yes |

Other GGML types, including IQ variants, Q2_K, Q3_K, Q8_K, and BF16, are not part of the current Go block-layout switch and are not supported by the current tensor path.

### Native acceleration

- Production native MatVec/MatMul is implemented for Q4_0, Q8_0, Q4_K, Q5_K, and Q6_K.
- Native v7 additionally exposes MatVecMany for those same encodings, allowing batched processing of eligible multi-token projections during prefill.
- F32, F16, Q4_1, Q5_0, and Q5_1 use the portable Go path in the current production nativequant API.
- On supported Windows x64 CPUs, the loader checks OS-enabled AVX/AVX2/FMA support and prefers v7, then v6, then v5. If no compatible native library is available, portable Go kernels remain the fallback.
- `LOCALAI_DISABLE_NATIVE=1` disables native kernels. `LOCALAI_NATIVE_QUANT_DLL` specifies an explicit DLL path. `LOCALAI_CPU_THREADS` can reduce the native worker count.
- Experimental Q15 Q4_K code is not part of the production loader or the supported release configuration.

## 3. Image-generation models

Image generation is a separate subsystem. The application uses the bundled `engine/generative/bin/sd-cli.exe`; users do not need to download or select the executable. The image model picker supports the `sdxl` and `flux3` architectures described below.

### 3.1. FLUX.3 Image Klein (experimental)

The tested distilled Klein configuration uses a diffusion GGUF, a Qwen3-VL 4B text encoder GGUF, and a FLUX.2-family VAE. The published diffusion GGUF may not contain `general.architecture`; the image integration recognizes it from its tensor names.

Required files:

| File | Purpose | Approximate size |
|---|---|---:|
| `flux3-image-klein-Q3_K.gguf` | Main diffusion model | 2.5–2.8 GB |
| `Qwen3VL-4B-Instruct-Q4_K_M.gguf` | Qwen3-VL 4B text encoder | 2.5 GB |
| `ae.safetensors` | FLUX.2-family VAE | 336 MB |

Download sources:

1. **Diffusion GGUF:** [FLUX.3 Image Klein GGUF repository](https://huggingface.co/leejet/flux-3-image-klein-GGUF/tree/main). Choose the exact `flux3-image-klein-Q3_K.gguf` file for the configuration described here; do not substitute Base or another quantization without checking compatibility.
2. **Text encoder:** [Qwen3-VL 4B Q4_K_M direct download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf) and [repository page](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF).
3. **VAE:** [FLUX.2-dev `ae.safetensors`](https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/ae.safetensors). This is a gated Hugging Face repository; sign in and accept the applicable Black Forest Labs license terms. Do not attempt to bypass access controls.

Implementation reference: [stable-diffusion.cpp FLUX.3 documentation](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/flux3.md).

Not required for the current text-to-image path: separate CLIP-L/CLIP-G, T5XXL, `mmproj`, or Prompt Upsampler files. The Qwen3-VL file here is an image-generation text encoder; it does not add image input to chat.

#### Runtime behavior and limits

- The standard distilled Klein configuration is 16 Euler steps and CFG 1.0. The UI fixes the step count and disables the negative-prompt field for this model.
- CPU mode runs the pipeline on CPU.
- With AMD Vulkan enabled, diffusion and VAE are assigned to `vulkan0`; Qwen3-VL remains on CPU.
- The Vulkan path uses CPU weight offload, runtime auto-fit, and VAE tiling. The FLUX.3 Vulkan memory budget is 2.7 GiB in the current integration.
- The 2.7 GiB setting completed a local 512×512 RX 6400 4 GB test; this is a single smoke-test result, not a performance or resolution guarantee.
- Vulkan mode assigns separate pipeline stages to devices. It does not split the same diffusion layer graph across CPU and GPU.
- Higher resolutions can exceed the available memory/workspace on a 4 GB card. The 512×512 result should not be interpreted as evidence that 1024×1024 works on the same hardware.

The application searches for the Qwen3-VL GGUF and VAE in the selected model's directory, the configured model directory, the repository `models/` directory, and `engine/generative/models/`. You can override discovery with:

```powershell
$env:LOCALAI_FLUX3_LLM = 'C:\LLM\flux3-image-klein-Q3_K\Qwen3VL-4B-Instruct-Q4_K_M.gguf'
$env:LOCALAI_FLUX3_VAE = 'C:\LLM\flux3-image-klein-Q3_K\ae.safetensors'
```

### 3.2. SDXL full checkpoint (`.safetensors` / `.ckpt`)

A full SDXL checkpoint is the simplest SDXL setup because the checkpoint contains the required pipeline components. Separate CLIP and VAE files are not required for this path.

Example file:

| File | Approximate size |
|---|---:|
| `sd_xl_base_1.0.safetensors` | 6.94 GB |

Download: [Official Stability AI SDXL Base 1.0 checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/sd_xl_base_1.0.safetensors). A copy is also listed by [HyperX-Sentience/SDXL-GGUF](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/blob/main/sd_xl_base_1.0.safetensors).

Select the full checkpoint in the Image generation tab. LocalAI passes it to `stable-diffusion.cpp` through `--model`. Do not rename a standalone diffusion GGUF to `.safetensors`; the two formats use different loading paths.

### 3.3. SDXL standalone diffusion GGUF

A standalone SDXL diffusion GGUF contains the diffusion/UNet component only. It requires three compatible companion files:

| File | Purpose | Approximate size |
|---|---|---:|
| `sdxl_base_1.0_Q4_K_S.gguf` | Diffusion/UNet | Depends on quantization |
| `sdxl_clip_l.safetensors` | CLIP-L | 247 MB |
| `sdxl_clip_g.safetensors` | CLIP-G | 1.39 GB |
| `sdxl_vae.safetensors` | VAE | 167 MB |

Companion downloads from the tested repository:

- [CLIP-L](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/clip/sdxl_clip_l.safetensors)
- [CLIP-G](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/clip/sdxl_clip_g.safetensors)
- [VAE](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/vae/sdxl_vae.safetensors)
- [SDXL-GGUF repository](https://huggingface.co/HyperX-Sentience/SDXL-GGUF)

Suggested layout:

```text
C:\LLM\sdxl-components\
├── clip\
│   ├── sdxl_clip_l.safetensors
│   └── sdxl_clip_g.safetensors
└── vae\
    └── sdxl_vae.safetensors
```

The integration searches the selected model's directory, the configured model directory, the repository `models/` directory, and `engine/generative/models/`. Set explicit paths if automatic discovery is ambiguous:

```powershell
$env:LOCALAI_SDXL_CLIP_L = 'C:\LLM\sdxl-components\clip\sdxl_clip_l.safetensors'
$env:LOCALAI_SDXL_CLIP_G = 'C:\LLM\sdxl-components\clip\sdxl_clip_g.safetensors'
$env:LOCALAI_SDXL_VAE   = 'C:\LLM\sdxl-components\vae\sdxl_vae.safetensors'
```

SDXL retains the regular steps and negative-prompt controls. Its current Vulkan memory budget is 3.2 GiB; this is separate from the lower FLUX.3 budget.

## 4. CPU and AMD Vulkan modes

The image-generation backend is CPU by default. When AMD Vulkan is enabled, the current stage placement is:

| Mode | Diffusion | Text encoder(s) | VAE |
|---|---|---|---|
| CPU | CPU | CPU | CPU |
| AMD Vulkan + CPU (SDXL) | Vulkan | CPU | Vulkan |
| AMD Vulkan + CPU (FLUX.3 Klein) | Vulkan | CPU | Vulkan |

The bundled runtime must expose a Vulkan device, and a compatible GPU driver must be installed. Check detected devices from the repository root:

```powershell
.\engine\generative\bin\sd-cli.exe --list-devices
```

A Vulkan SDK installation alone does not make an arbitrary `sd-cli.exe` binary Vulkan-enabled. The current bundled runtime includes `ggml-vulkan.dll`. If Vulkan is unavailable or generation fails, turn off the AMD Vulkan option and retry in CPU mode. CPU mode may be substantially slower.

Do not assume the same resolution or VRAM budget works for SDXL and FLUX.3. The current integration uses 3.2 GiB for SDXL and 2.7 GiB for FLUX.3 Klein.

## 5. Troubleshooting

### Chat model does not load

1. Confirm that the file is a complete GGUF and that its extension is not duplicated (for example, `.gguf.gguf`).
2. Inspect the actual metadata and tensor types; the filename does not determine compatibility.
3. Confirm that `general.architecture` is one of the implemented keys and that all tensor types are listed in the GGML table above.
4. Run the Go engine's inspection and validation commands from the repository root:

   ```powershell
   .\build\localai-engine.exe inspect 'C:\LLM\your-model.gguf'
   .\build\localai-engine.exe validate 'C:\LLM\your-model.gguf'
   ```

5. Check `logs/localai.log` and the Console / Logs tab for the exact loading error.

### FLUX.3 model or companions are not found

1. Check that the three required files are complete and in the same model folder, or set `LOCALAI_FLUX3_LLM` and `LOCALAI_FLUX3_VAE`.
2. Confirm that the VAE is the FLUX.2-family `ae.safetensors`, not an SDXL VAE.
3. Confirm that the text encoder is the Qwen3-VL 4B GGUF, not a regular chat Qwen checkpoint or an `mmproj` file.
4. If the VAE download is blocked, check Hugging Face sign-in and the gated repository's license/access requirements.

### SDXL standalone GGUF reports missing components

1. Confirm that CLIP-L, CLIP-G, and VAE files are present.
2. Keep the files in the suggested `sdxl-components` layout or set the three `LOCALAI_SDXL_*` variables.
3. Do not mix SDXL components with FLUX files.

### Vulkan generation fails

1. Run `sd-cli.exe --list-devices` and confirm that a Vulkan device is listed.
2. Update/check the GPU driver and confirm that the packaged runtime has its Vulkan DLLs.
3. Retry with AMD Vulkan disabled to distinguish a model/setup issue from a GPU backend or memory issue.
4. Lower the resolution if the model exceeds available GPU memory/workspace. A successful 512×512 FLUX.3 run does not establish 1024×1024 support on a 4 GB GPU.

## 6. Validation guidance

A model should not be called fully supported merely because its GGUF metadata can be read or its constructor succeeds. For a new text checkpoint, validate the exact file and quantization with:

1. GGUF architecture, tensor names/shapes, and type IDs;
2. tokenizer and chat-template behavior;
3. portable Go versus native kernel numerical comparisons;
4. greedy token parity over representative prompts and decode lengths;
5. prefill, decode, KV/SSM state, cancellation/reset, and sampling tests;
6. real-hardware quality and performance measurements.

For image models, verify the exact diffusion checkpoint and all companion files, then test CPU and Vulkan separately at the intended resolution. Record GPU model, driver, memory budget, steps, sampler, CFG, and output dimensions when reporting results.

## 7. General notes

- Never mix CLIP, VAE, or diffusion files from different model families.
- Do not use an SDXL VAE with FLUX.3 or a FLUX VAE with SDXL.
- Do not rename files merely to change their apparent format; the runtime reads the actual file contents.
- Keep model weights outside the source-code directory where practical. Model directories and generated images are local data and are excluded from Git.
- Review the license of every model and quantized checkpoint before downloading or redistributing it.