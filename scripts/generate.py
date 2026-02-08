#!/usr/bin/env python3
"""
Text-to-image generation script.

Generate images from text prompts using Stable Diffusion with optional
high-resolution upscaling.

Usage:
    python scripts/generate.py --prompt "a cat sitting on a windowsill"
    python scripts/generate.py --config config/default.yaml
    python scripts/generate.py --prompt "sunset over ocean" --steps 30 --cfg-scale 9
    python scripts/generate.py --prompt "portrait" --enable-hr --hr-scale 2.0
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import GenerationParams, Txt2ImgPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model settings
    parser.add_argument(
        "--model",
        type=str,
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
        help="HuggingFace model ID or local checkpoint path",
    )
    parser.add_argument(
        "--vae",
        type=str,
        default=None,
        help="Optional external VAE path",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Model precision (default: float16)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Compute device: cuda, cpu, mps (default: cuda)",
    )

    # Prompt settings
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Positive prompt describing the desired image",
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="",
        help="Negative prompt describing undesired content",
    )

    # Sampling settings
    parser.add_argument(
        "--sampler",
        type=str,
        default="DPM++ 2M Karras",
        help="Sampler name (default: DPM++ 2M Karras)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of denoising steps (default: 20)",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=7.0,
        help="Classifier-Free Guidance scale (default: 7.0)",
    )

    # Image settings
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Output width in pixels, must be divisible by 8 (default: 512)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Output height in pixels, must be divisible by 8 (default: 512)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of images per batch (default: 1)",
    )
    parser.add_argument(
        "--batch-count",
        type=int,
        default=1,
        help="Number of batches to generate (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="Random seed, -1 for random (default: -1)",
    )

    # High-resolution fix
    parser.add_argument(
        "--enable-hr",
        action="store_true",
        help="Enable high-resolution fix (two-pass generation)",
    )
    parser.add_argument(
        "--hr-scale",
        type=float,
        default=2.0,
        help="High-res upscale factor (default: 2.0)",
    )
    parser.add_argument(
        "--hr-upscaler",
        type=str,
        default="Latent",
        help="High-res upscaler method (default: Latent)",
    )
    parser.add_argument(
        "--hr-steps",
        type=int,
        default=0,
        help="High-res pass steps, 0 = same as first pass (default: 0)",
    )
    parser.add_argument(
        "--hr-denoising",
        type=float,
        default=0.7,
        help="High-res denoising strength (default: 0.7)",
    )

    # Output settings
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory (default: outputs)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "jpg", "webp"],
        help="Output image format (default: png)",
    )
    parser.add_argument(
        "--no-metadata",
        action="store_true",
        help="Do not embed generation parameters in output images",
    )

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (CLI args override config values)",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load generation parameters from a YAML config file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_params(args: argparse.Namespace) -> GenerationParams:
    """Build GenerationParams from CLI arguments, optionally layered on config."""
    params = GenerationParams()

    # Load config file as base if provided
    if args.config:
        config = load_config(args.config)

        model_cfg = config.get("model", {})
        prompt_cfg = config.get("prompt", {})
        sampling_cfg = config.get("sampling", {})
        image_cfg = config.get("image", {})
        hires_cfg = config.get("hires_fix", {})
        output_cfg = config.get("output", {})

        params.prompt = prompt_cfg.get("positive", "")
        params.negative_prompt = prompt_cfg.get("negative", "")
        params.sampler = sampling_cfg.get("sampler", "DPM++ 2M Karras")
        params.steps = sampling_cfg.get("steps", 20)
        params.cfg_scale = sampling_cfg.get("cfg_scale", 7.0)
        params.width = image_cfg.get("width", 512)
        params.height = image_cfg.get("height", 512)
        params.batch_size = image_cfg.get("batch_size", 1)
        params.batch_count = image_cfg.get("batch_count", 1)
        params.seed = image_cfg.get("seed", -1)
        params.enable_hr = hires_cfg.get("enabled", False)
        params.hr_scale = hires_cfg.get("scale", 2.0)
        params.hr_upscaler = hires_cfg.get("upscaler", "Latent")
        params.hr_steps = hires_cfg.get("steps", 0)
        params.hr_denoising_strength = hires_cfg.get(
            "denoising_strength", 0.7
        )
        params.output_dir = output_cfg.get("directory", "outputs")
        params.output_format = output_cfg.get("format", "png")
        params.save_metadata = output_cfg.get("save_metadata", True)
        params.filename_pattern = output_cfg.get(
            "filename_pattern", "[seed]-[sampler]-[steps]"
        )

    # CLI arguments override config values
    if args.prompt:
        params.prompt = args.prompt
    if args.negative_prompt:
        params.negative_prompt = args.negative_prompt
    if args.sampler != "DPM++ 2M Karras" or not args.config:
        params.sampler = args.sampler
    if args.steps != 20 or not args.config:
        params.steps = args.steps
    if args.cfg_scale != 7.0 or not args.config:
        params.cfg_scale = args.cfg_scale
    if args.width != 512 or not args.config:
        params.width = args.width
    if args.height != 512 or not args.config:
        params.height = args.height
    if args.batch_size != 1 or not args.config:
        params.batch_size = args.batch_size
    if args.batch_count != 1 or not args.config:
        params.batch_count = args.batch_count
    if args.seed != -1 or not args.config:
        params.seed = args.seed
    if args.enable_hr:
        params.enable_hr = True
    if args.hr_scale != 2.0 or not args.config:
        params.hr_scale = args.hr_scale
    if args.hr_upscaler != "Latent" or not args.config:
        params.hr_upscaler = args.hr_upscaler
    if args.hr_steps != 0 or not args.config:
        params.hr_steps = args.hr_steps
    if args.hr_denoising != 0.7 or not args.config:
        params.hr_denoising_strength = args.hr_denoising
    if args.output_dir != "outputs" or not args.config:
        params.output_dir = args.output_dir
    if args.format != "png" or not args.config:
        params.output_format = args.format
    if args.no_metadata:
        params.save_metadata = False

    return params


def main() -> None:
    args = parse_args()
    params = build_params(args)

    if not params.prompt:
        logger.error("No prompt specified. Use --prompt or --config.")
        sys.exit(1)

    # Resolve model and dtype from args
    import torch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    model_id = args.model
    if args.config:
        config = load_config(args.config)
        model_cfg = config.get("model", {})
        model_id = model_cfg.get("checkpoint", model_id)
    dtype = dtype_map[args.dtype]

    # Initialize and run pipeline
    pipeline = Txt2ImgPipeline(
        model_id=model_id,
        dtype=dtype,
        device=args.device,
        vae_path=args.vae,
    )

    logger.info("Loading model...")
    pipeline.load_model()

    logger.info("Starting generation...")
    result = pipeline.generate(params)

    # Print results
    print(f"\nGenerated {len(result.images)} image(s):")
    for i, (seed, path) in enumerate(
        zip(result.seeds, result.saved_paths)
    ):
        print(f"  [{i+1}] seed={seed} -> {path}")


if __name__ == "__main__":
    main()
