# LocalAI Models: Files, Downloads, and Runtime Notes

This document describes the models supported by the current LocalAI build, with a focus on image generation through `stable-diffusion.cpp`. Model weights are not bundled with the application and are not downloaded automatically.

> **Important:** Before downloading, review the license and access requirements on each model repository. File sizes are approximate: Hugging Face may display decimal GB, while Windows reports binary GiB.

## 1. Where to Store Model Files

By default, the application uses `C:\LLM` if that directory exists. Otherwise, it uses the `models` directory in the project root. Set the `LOCALAI_MODELS_DIR` environment variable to use a different directory.

A convenient directory layout is:

```text
C:\LLM\
├── flux3-image-klein-Q3_K_gguf\
│   ├── flux3-image-klein-Q3_K.gguf
│   ├── Qwen3VL-4B-Instruct-Q4_K_M.gguf
│   └── ae.safetensors
├── sdxl-components\
│   ├── clip\
│   │   ├── sdxl_clip_l.safetensors
│   │   └── sdxl_clip_g.safetensors
│   └── vae\
│       └── sdxl_vae.safetensors
├── sd_xl_base_1.0.safetensors
├── model-q4_K.gguf
└── ... other language GGUF models
```

The three required FLUX.3 files must be in the same directory or supplied through environment variables (see below). For SDXL components, the application searches the selected model's directory, the model root, `models/`, and `engine/generative/models/`.

---

## 2. Image Generation Models

### 2.1. FLUX.3 Image Klein Q3_K

**Status:** Experimental support.

FLUX.3 Klein is the primary tested option for the AMD RX 6400 4 GB configuration used with LocalAI. It is a distilled model; the standard launch configuration uses 16 Euler steps and CFG 1.0.

Exactly **three files** are required:

| File | Purpose | Approximate size |
|---|---|---:|
| `flux3-image-klein-Q3_K.gguf` | Main diffusion model | 2.5–2.8 GB |
| `Qwen3VL-4B-Instruct-Q4_K_M.gguf` | Qwen3-VL 4B text encoder | 2.5 GB |
| `ae.safetensors` | VAE from the FLUX.2 family | 336 MB |

Download links:

1. **Diffusion GGUF Q3_K:** [FLUX.3 Image Klein GGUF repository on Hugging Face](https://huggingface.co/leejet/flux-3-image-klein-GGUF/tree/main). Select the exact file `flux3-image-klein-Q3_K.gguf`, not Base, Q4, Q6, or Q8.
2. **Qwen3-VL 4B Q4_K_M:** [Direct download of `Qwen3VL-4B-Instruct-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf). See also the [repository page](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF).
3. **VAE:** [FLUX.2-dev — `ae.safetensors`](https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/ae.safetensors). This is a gated repository: sign in to Hugging Face and accept Black Forest Labs' FLUX Non-Commercial License terms. Do not attempt to bypass the access restriction.

Implementation documentation: [stable-diffusion.cpp — FLUX.3](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/flux3.md).

**Not required:** separate CLIP-L/CLIP-G files, T5XXL, `mmproj`, or a Prompt Upsampler. Do not download FLUX.3 Base instead of Klein: Base has different recommended settings and requirements.

#### Runtime Settings and Limitations

- **CPU:** The Qwen3-VL text encoder runs on the CPU.
- **AMD Vulkan:** The diffusion model and VAE are assigned to `vulkan0`; Qwen3-VL remains on the CPU.
- For FLUX.3 on GPUs with 4 GB VRAM, the runtime uses `--offload-to-cpu`, `--auto-fit on`, and `--vae-tiling`.
- The RX 6400 has a separate Vulkan memory budget of **2.7 GiB**. Do not raise it to the SDXL value of 3.2 GiB: in the tested configuration, that caused insufficient working memory.
- Standard Klein settings: **16 steps, Euler sampler, CFG 1.0**. The step count is fixed in the UI and the negative prompt is disabled.
- In CPU-only mode, Vulkan is not used and generation can be significantly slower.
- The "Vulkan + CPU" mode distributes pipeline stages between devices; it does not run the same diffusion layers on the CPU and GPU simultaneously.

Tested configuration: RX 6400 4 GB, 512×512, 16 steps, seed 42. The test generation took approximately 94 seconds. This is a single local test result, not a speed guarantee.

#### Troubleshooting Checklist

1. Check the exact names of all three files and make sure they do not have duplicate extensions such as `.gguf.gguf`.
2. Make sure the VAE is `ae.safetensors` from FLUX.2/FLUX.3, not an SDXL VAE.
3. Make sure the Qwen file is the Qwen3-VL 4B GGUF text encoder, not a regular text-only Qwen model or an `mmproj` file.
4. If the VAE download is unavailable, check gated-repository access and license acceptance in your Hugging Face account.
5. If Vulkan is not detected, run `engine\generative\bin\sd-cli.exe --list-devices`, check the AMD driver, and verify that the runtime includes the Vulkan backend. To test CPU mode, turn off the AMD Vulkan setting in the application.

### 2.2. SDXL — Full `.safetensors` Checkpoint

This is the simplest way to use SDXL: a single full checkpoint already contains the required pipeline components. Separate CLIP and VAE files are **not required**.

| File | Size |
|---|---:|
| `sd_xl_base_1.0.safetensors` | About 6.94 GB |

Download: [Official Stability AI — SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/sd_xl_base_1.0.safetensors). A copy is also available from [HyperX-Sentience/SDXL-GGUF](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/blob/main/sd_xl_base_1.0.safetensors).

Select this `.safetensors` file in the UI. LocalAI passes it to the runtime through `--model`. Do not rename a standalone SDXL diffusion GGUF to `.safetensors`: it is a different format and uses a different integration path.

### 2.3. SDXL — Standalone Diffusion GGUF

If you use a standalone GGUF model, such as `sdxl_base_1.0_Q4_K_S.gguf`, it contains only the diffusion/UNet component. **Three additional files** are required:

| File | Purpose | Approximate size |
|---|---|---:|
| `sdxl_base_1.0_Q4_K_S.gguf` | Diffusion/UNet model | Depends on quantization |
| `sdxl_clip_l.safetensors` | CLIP-L | 247 MB |
| `sdxl_clip_g.safetensors` | CLIP-G | 1.39 GB |
| `sdxl_vae.safetensors` | VAE | 167 MB |

Companion files from the tested set:

- [CLIP-L — direct download](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/clip/sdxl_clip_l.safetensors)
- [CLIP-G — direct download](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/clip/sdxl_clip_g.safetensors)
- [VAE — direct download](https://huggingface.co/HyperX-Sentience/SDXL-GGUF/resolve/main/vae/sdxl_vae.safetensors)
- [SDXL-GGUF repository](https://huggingface.co/HyperX-Sentience/SDXL-GGUF)

The recommended layout is `C:\LLM\sdxl-components\clip\` for the two CLIP files and `C:\LLM\sdxl-components\vae\` for the VAE. You can also store the components beside the GGUF model or in one of LocalAI's standard search directories.

If automatic discovery selects the wrong files, or if your components are stored in non-standard locations, set their full paths through environment variables:

```powershell
$env:LOCALAI_SDXL_CLIP_L = 'C:\LLM\sdxl-components\clip\sdxl_clip_l.safetensors'
$env:LOCALAI_SDXL_CLIP_G = 'C:\LLM\sdxl-components\clip\sdxl_clip_g.safetensors'
$env:LOCALAI_SDXL_VAE   = 'C:\LLM\sdxl-components\vae\sdxl_vae.safetensors'
```

Unlike FLUX.3, SDXL retains the regular step-count and negative-prompt settings. The current SDXL Vulkan memory budget is **3.2 GiB**. Do not change SDXL settings when tuning FLUX.3.

---

## 3. Language GGUF Models (Chat)

Text models are selected in the main chat interface, not in the Image generation tab. Each requires one compatible `.gguf` file; CLIP, VAE, and diffusion models are unrelated to chat inference.

Current local test filenames listed in the project README:

| Local filename | Family / purpose | Implementation status |
|---|---|---|
| `model-q4_K.gguf` | Saiga / Llama 3 8B, Q4_K | Text generation supported |
| `model-q8_0.gguf` | Saiga / Llama 3 8B, Q8_0 | Text generation supported |
| `Qwen3.5-9B-Q4_K_M.gguf` | Qwen3.5 9B | Text implementation; numerical accuracy requires further validation |
| `Qwen3.5-9B-abliterated-vision-Q4_K_M.gguf` | Qwen3.5 9B vision-tagged | Text only; image/video processing is not implemented |
| `zaya1-8b-coder-q6_k.gguf` | ZAYA1 8B Coder, Q6_K | Text generation supported; Russian output quality may be inconsistent |

The project has dedicated implementations for these architectures: Llama (including the supported Mistral path), Qwen2, Qwen3, Qwen3.5, and ZAYA. Compatibility depends on the GGUF architecture metadata and tensor types, not just the filename. An arbitrary GGUF file is not guaranteed to run.

**Download links for these locally renamed checkpoints are intentionally not listed here:** a local filename alone is not enough to reliably identify the original author, exact revision, and quantization. Do not download a random model with a similar name. Use the source page supplied by the author of your specific model build, and check its license.

### Qwen3-VL in FLUX.3 Is a Separate Component

The `Qwen3VL-4B-Instruct-Q4_K_M.gguf` file in the FLUX.3 section is used as the **image-generation text encoder**. It does not replace a chat model and does not add visual input support to LocalAI chat. The current text-to-image pipeline does not require an `mmproj` file.

---

## 4. Runtime and Vulkan

Image generation uses the runtime already bundled with the project at `engine/generative/bin/sd-cli.exe`. Users do not need to select the executable manually. In this build, the runtime was compiled with Vulkan support:

- `GGML_VULKAN=ON`
- Vulkan SDK used for the build: `1.4.363.0`
- `stable-diffusion.cpp` source revision: commit `77b72a2`

To check available devices in PowerShell (from the project root):

```powershell
.\engine\generative\bin\sd-cli.exe --list-devices
```

If the output lists `Vulkan0` with AMD Radeon RX 6400, the runtime can see the GPU. Having Vulkan installed in Windows or having the SDK installed does not by itself mean that a particular `sd-cli.exe` binary was built with Vulkan support.

### How CPU / AMD Vulkan Mode Works

| Mode | Diffusion | Text encoder | VAE |
|---|---|---|---|
| CPU | CPU | CPU | CPU |
| AMD Vulkan + CPU (SDXL) | Vulkan | CPU | Vulkan |
| AMD Vulkan + CPU (FLUX.3) | Vulkan | CPU | Vulkan |

If VRAM is insufficient, turn Vulkan off and retry on the CPU. Lowering the image resolution also reduces memory pressure. Do not run multiple heavy image generations simultaneously on a 4 GB GPU.

---

## 5. Post-Installation Checks

1. Make sure each file has downloaded completely and is not only a few kilobytes in size (an HTML error page can sometimes be saved instead of the actual model weights).
2. Verify the filename and extension against the tables above.
3. Open LocalAI and go to the **Image generation** tab.
4. Select the required diffusion model. On first launch, FLUX.3 may be discovered automatically if it is in the model root or one of its immediate subdirectories.
5. For the RX 6400, enable **AMD Vulkan (GPU + CPU)**. For troubleshooting, you can test CPU-only mode first.
6. After generation, make sure the image appears in `generated_images/` and can be opened.

If generation fails, open the Console / Logs tab. The launch command and `sd-cli` messages are written to the log. First look for missing-component messages, Vulkan device errors, VRAM errors, and model-weight loading failures.

## 6. General Notes

- Avoid mixing CLIP, VAE, and diffusion GGUF files from different model families: matching filenames do not imply compatibility.
- Do not use an SDXL VAE with FLUX.3, or a FLUX VAE with SDXL.
- Do not rename files just to make their extensions match. The actual file format is determined by its contents, not its name.
- Keep model weights outside the source-code directory. Model directories and generated images are excluded from Git.
- Before redistributing model weights, check the license of each model and any additional terms for its quantized version.
