# Stable Diffusion Text-to-Image Generation Pipeline

> Generate images from text descriptions using Stable Diffusion with optional high-resolution upscaling — a clean, modular implementation of the AUTOMATIC1111 WebUI's txt2img workflow.

## Overview

### What is this?

This project implements the complete text-to-image generation pipeline from the [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui). It takes a text description of an image (a "prompt") and produces a generated image using a Stable Diffusion model. An optional two-pass "high-resolution fix" can upscale the result for sharper detail at larger sizes.

### Why use this?

The AUTOMATIC1111 WebUI is a large, monolithic application with a Gradio UI, extension system, and hundreds of features. This project extracts **just the core txt2img pipeline** into a clean, modular codebase that you can:

- **Study** to understand how Stable Diffusion text-to-image generation works end-to-end
- **Integrate** into your own applications without the full WebUI overhead
- **Extend** with custom samplers, post-processing, or prompt handling

### When to use this?

Use this workflow when you:

- Have a text description of an image you want to generate
- Have access to a Stable Diffusion checkpoint (SD 1.x, SD 2.x, or compatible)
- Want programmatic control over the generation pipeline (not a UI)
- Need to understand the internals of txt2img generation

**Example use cases:**

- Batch-generating images from a list of prompts
- Building a custom image generation service
- Learning how Stable Diffusion's denoising, CFG, and VAE decoding work together
- Prototyping prompt engineering workflows

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with 4+ GB VRAM (or CPU with 16+ GB RAM)
- ~4 GB disk space for the Stable Diffusion v1.5 model weights (downloaded automatically)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-automatic1111-stable-diffusion-webui-text-to-image-generation.git
cd workflow-automatic1111-stable-diffusion-webui-text-to-image-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate an image from a text prompt
python scripts/generate.py --prompt "a cat sitting on a windowsill, oil painting style"

# Use a config file for all parameters
python scripts/generate.py --config config/default.yaml

# Generate with more steps and higher guidance
python scripts/generate.py \
  --prompt "a futuristic city at sunset, highly detailed, 8k" \
  --negative-prompt "blurry, low quality" \
  --steps 30 \
  --cfg-scale 9.0

# Enable high-resolution fix for sharper output
python scripts/generate.py \
  --prompt "portrait of a woman, photorealistic" \
  --enable-hr \
  --hr-scale 2.0 \
  --hr-denoising 0.6

# Test prompt parsing without generating
python scripts/parse_prompt.py "(masterpiece:1.2), best quality, (vibrant colors)"
```

---

## Project Structure

```
workflow-automatic1111-stable-diffusion-webui-text-to-image-generation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml             # Default generation parameters
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # Main pipeline orchestrator
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── parser.py            # Prompt attention syntax parser
│   │   └── encoder.py           # CLIP text encoding with weights
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py            # Checkpoint and VAE loading
│   ├── sampling/
│   │   ├── __init__.py
│   │   ├── noise.py             # Noise initialization and schedulers
│   │   ├── sampler.py           # CFG-guided denoising loop
│   │   └── hires.py             # High-resolution fix processor
│   └── postprocessing/
│       ├── __init__.py
│       ├── decoder.py           # VAE latent-to-image decoding
│       └── saver.py             # Image saving with metadata
├── scripts/
│   ├── generate.py              # Main generation entry point
│   └── parse_prompt.py          # Prompt parsing utility
├── tests/
│   └── test_prompt_parser.py    # Parser unit tests
└── .gitignore
```

**Why this structure?** This is an inference/generation workflow, so the code is organized by pipeline stage rather than by layer type. Each subdirectory under `src/` corresponds to a distinct phase of the generation process: prompt handling, model management, diffusion sampling, and output post-processing. This makes it straightforward to understand the data flow and modify individual stages independently.

---

## Configuration

Generation parameters can be set via CLI arguments, a YAML config file, or both (CLI overrides config). See `config/default.yaml` for the full set of options.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `prompt` | Text describing the desired image | (required) |
| `negative_prompt` | Text describing what to avoid | `""` |
| `sampler` | Denoising algorithm | `DPM++ 2M Karras` |
| `steps` | Number of denoising iterations | `20` |
| `cfg_scale` | Prompt adherence strength (1.0–30.0) | `7.0` |
| `width` / `height` | Output dimensions (divisible by 8) | `512` / `512` |
| `seed` | Random seed (-1 = random) | `-1` |
| `enable_hr` | Two-pass high-res generation | `false` |
| `hr_scale` | High-res upscale factor | `2.0` |
| `hr_denoising_strength` | How much to re-denoise in HR pass (0.0–1.0) | `0.7` |

### Available Samplers

| Sampler | Description |
|---------|-------------|
| `Euler` | Simple first-order Euler method |
| `Euler a` | Euler with ancestral sampling (more variation) |
| `DPM++ 2M` | DPM-Solver++ 2nd order multistep |
| `DPM++ 2M Karras` | DPM++ 2M with Karras noise schedule |
| `DPM++ 2M SDE` | DPM++ 2M with stochastic differential equations |
| `DPM++ 2M SDE Karras` | DPM++ 2M SDE with Karras schedule |
| `DDIM` | Denoising Diffusion Implicit Models |
| `PNDM` | Pseudo Numerical Diffusion Models |

---

## Detailed Usage

### Step-by-Step Pipeline

The generation pipeline follows 7 steps, matching the AUTOMATIC1111 WebUI's internal flow:

1. **Prompt Composition** — Parse the prompt string, extracting attention weights from syntax like `(important:1.3)` and `[minor]`
2. **Parameter Configuration** — Assemble all generation settings (dimensions, steps, CFG scale, seed)
3. **Model Loading** — Load the Stable Diffusion checkpoint (UNet, CLIP text encoder, VAE) onto the GPU
4. **Prompt Encoding** — Convert text prompts into CLIP conditioning tensors, respecting attention weights and multi-chunk encoding for long prompts
5. **Latent Sampling** — Initialize random noise from the seed and iteratively denoise it using Classifier-Free Guidance (CFG)
6. **High-Resolution Fix** *(optional)* — Upscale the first-pass result and re-denoise at higher resolution
7. **VAE Decoding & Saving** — Decode the latent tensor into a pixel image through the VAE and save with embedded metadata

### Programmatic Usage

```python
import torch
from src.pipeline import Txt2ImgPipeline, GenerationParams

# Initialize pipeline
pipeline = Txt2ImgPipeline(
    model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
    dtype=torch.float16,
    device="cuda",
)
pipeline.load_model()

# Configure generation
params = GenerationParams(
    prompt="a beautiful mountain landscape at golden hour",
    negative_prompt="blurry, low quality",
    steps=25,
    cfg_scale=7.5,
    width=512,
    height=512,
    seed=42,
)

# Generate
result = pipeline.generate(params)
print(f"Generated {len(result.images)} images")
print(f"Seeds: {result.seeds}")
print(f"Saved to: {result.saved_paths}")
```

### Prompt Attention Syntax

The prompt parser supports the same syntax as the AUTOMATIC1111 WebUI:

| Syntax | Effect | Example |
|--------|--------|---------|
| `(text)` | Increase weight by 1.1x | `(sharp details)` |
| `((text))` | Increase weight by 1.21x | `((very important))` |
| `(text:1.5)` | Set weight to 1.5 | `(masterpiece:1.4)` |
| `[text]` | Decrease weight by 1/1.1 | `[blurry background]` |
| `\(` `\)` | Literal parentheses | `\(smile\)` |
| `BREAK` | Force new CLIP chunk | `first part BREAK second part` |

### Advanced Options

```bash
# Use a specific model
python scripts/generate.py --model "stabilityai/stable-diffusion-2-1" --prompt "..."

# CPU-only generation
python scripts/generate.py --device cpu --dtype float32 --prompt "..."

# Custom output settings
python scripts/generate.py \
  --prompt "landscape" \
  --output-dir my_images \
  --format jpg \
  --no-metadata

# Multiple images
python scripts/generate.py \
  --prompt "abstract art" \
  --batch-size 4 \
  --seed 12345
```

---

## Development

### Running Tests

```bash
python tests/test_prompt_parser.py
```

### Code Style

The codebase uses:
- Type hints on all function signatures
- Google-style docstrings with Args/Returns sections
- `logging` module for all status output
- `pathlib.Path` for file operations

---

## References

- [AUTOMATIC1111/stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) — Original WebUI implementation
- [AUTOMATIC1111 WebUI Wiki](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki) — Feature documentation
- [Stable Diffusion Paper](https://arxiv.org/abs/2112.10752) — Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models"
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — Ho & Salimans
- [HuggingFace Diffusers](https://huggingface.co/docs/diffusers) — Diffusers library documentation

---

## License

This project is provided for educational and research purposes. The original AUTOMATIC1111 Stable Diffusion WebUI is licensed under the [GNU AGPL v3.0](https://github.com/AUTOMATIC1111/stable-diffusion-webui/blob/master/LICENSE.txt). Model weights are subject to their own licenses (e.g., the [CreativeML Open RAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) license for Stable Diffusion v1.5).
