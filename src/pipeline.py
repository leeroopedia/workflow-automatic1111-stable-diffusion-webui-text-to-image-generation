"""
Text-to-image generation pipeline orchestrator.

Coordinates all pipeline stages: model loading, prompt encoding, latent
sampling, optional high-resolution fix, and post-processing. This is the
main entry point for programmatic usage.

Reference: modules/processing.py (process_images) and modules/txt2img.py
in AUTOMATIC1111/stable-diffusion-webui
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

from src.models.loader import ModelLoader
from src.postprocessing.decoder import LatentDecoder
from src.postprocessing.saver import ImageSaver
from src.prompts.encoder import PromptEncoder
from src.sampling.hires import HiResProcessor
from src.sampling.noise import create_random_latents, get_noise_scheduler
from src.sampling.sampler import DiffusionSampler

logger = logging.getLogger(__name__)


@dataclass
class GenerationParams:
    """
    All parameters needed for a text-to-image generation run.

    Mirrors the parameters available in the AUTOMATIC1111 WebUI's txt2img tab.
    """

    # Prompts
    prompt: str = ""
    negative_prompt: str = ""

    # Sampling
    sampler: str = "DPM++ 2M Karras"
    steps: int = 20
    cfg_scale: float = 7.0

    # Image dimensions
    width: int = 512
    height: int = 512
    batch_size: int = 1
    batch_count: int = 1

    # Seed
    seed: int = -1

    # High-resolution fix
    enable_hr: bool = False
    hr_scale: float = 2.0
    hr_upscaler: str = "Latent"
    hr_steps: int = 0
    hr_denoising_strength: float = 0.7
    hr_prompt: str = ""
    hr_negative_prompt: str = ""

    # Output
    output_dir: str = "outputs"
    output_format: str = "png"
    save_metadata: bool = True
    filename_pattern: str = "[seed]-[sampler]-[steps]"


@dataclass
class GenerationResult:
    """Result of a text-to-image generation run."""

    images: list[Image.Image] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    saved_paths: list[Path] = field(default_factory=list)
    infotext: str = ""


class Txt2ImgPipeline:
    """
    Complete text-to-image generation pipeline.

    Orchestrates the seven-step workflow:
      1. Prompt parsing and encoding
      2. Parameter configuration
      3. Model and VAE loading
      4. CLIP conditioning
      5. Latent initialization and sampling
      6. High-resolution fix (optional)
      7. VAE decoding and post-processing

    Args:
        model_id: HuggingFace model ID or local checkpoint path.
        dtype: Model precision (``torch.float16``, ``torch.float32``).
        device: Target compute device.
        vae_path: Optional external VAE path.
    """

    def __init__(
        self,
        model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        vae_path: Optional[str] = None,
    ) -> None:
        self.model_loader = ModelLoader(
            model_id=model_id,
            dtype=dtype,
            device=device,
            vae_path=vae_path,
        )
        self.device = torch.device(device)
        self.dtype = dtype

        # Components initialized after model load
        self._prompt_encoder: Optional[PromptEncoder] = None
        self._decoder: Optional[LatentDecoder] = None
        self._hires_processor: Optional[HiResProcessor] = None

    def load_model(self) -> None:
        """Load the Stable Diffusion model and initialize pipeline components."""
        self.model_loader.load()

        self._prompt_encoder = PromptEncoder(
            tokenizer=self.model_loader.tokenizer,
            text_encoder=self.model_loader.text_encoder,
            device=self.device,
        )

        self._decoder = LatentDecoder(
            vae=self.model_loader.vae,
            device=self.device,
            dtype=self.dtype,
        )

        self._hires_processor = HiResProcessor(
            vae=self.model_loader.vae,
            vae_scale_factor=self.model_loader.vae_scale_factor,
            device=self.device,
            dtype=self.dtype,
        )

        logger.info("Pipeline initialized and ready")

    def generate(self, params: GenerationParams) -> GenerationResult:
        """
        Run the full text-to-image generation pipeline.

        Args:
            params: Generation parameters controlling all aspects of the
                pipeline (prompts, sampling, dimensions, etc.).

        Returns:
            GenerationResult containing generated images, seeds, and
            saved file paths.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if not self.model_loader.is_loaded:
            raise RuntimeError(
                "Model not loaded. Call load_model() first."
            )

        result = GenerationResult()
        saver = ImageSaver(
            output_dir=params.output_dir,
            format=params.output_format,
            save_metadata=params.save_metadata,
            filename_pattern=params.filename_pattern,
        )

        # Step 1-2: Validate and log parameters
        self._validate_params(params)
        logger.info(
            "Generating: prompt='%s', %dx%d, steps=%d, cfg=%.1f, seed=%d",
            params.prompt[:60] + ("..." if len(params.prompt) > 60 else ""),
            params.width,
            params.height,
            params.steps,
            params.cfg_scale,
            params.seed,
        )

        # Step 3: Prompt encoding
        logger.info("Step 1/4: Encoding prompts...")
        pos_cond, neg_cond = self._prompt_encoder.encode_prompts(
            positive_prompt=params.prompt,
            negative_prompt=params.negative_prompt,
        )

        # Create noise scheduler
        scheduler = get_noise_scheduler(
            params.sampler,
            self.model_loader.unet.scheduler.config
            if hasattr(self.model_loader.unet, "scheduler")
            else {},
        )

        sampler = DiffusionSampler(
            unet=self.model_loader.unet,
            scheduler=scheduler,
            device=self.device,
        )

        # Iterate over batches
        for batch_idx in range(params.batch_count):
            logger.info(
                "Batch %d/%d", batch_idx + 1, params.batch_count
            )

            # Step 4: Latent initialization
            latent_h = params.height // self.model_loader.vae_scale_factor
            latent_w = params.width // self.model_loader.vae_scale_factor
            batch_seed = (
                params.seed + batch_idx * params.batch_size
                if params.seed != -1
                else -1
            )

            latents, actual_seed = create_random_latents(
                batch_size=params.batch_size,
                channels=self.model_loader.latent_channels,
                height=latent_h,
                width=latent_w,
                seed=batch_seed,
                device=self.device,
                dtype=self.dtype,
            )

            # Step 5: Sampling (first pass)
            logger.info("Step 2/4: Sampling (%d steps)...", params.steps)
            latents = sampler.sample(
                latents=latents,
                positive_conditioning=pos_cond,
                negative_conditioning=neg_cond,
                num_steps=params.steps,
                cfg_scale=params.cfg_scale,
            )

            # Step 6: High-resolution fix (optional)
            if params.enable_hr:
                logger.info("Step 3/4: High-resolution fix...")
                latents = self._apply_hires_fix(
                    latents=latents,
                    params=params,
                    sampler=sampler,
                    pos_cond=pos_cond,
                    neg_cond=neg_cond,
                )

            # Step 7: VAE decoding
            logger.info(
                "Step %s/4: Decoding latents...",
                "4" if params.enable_hr else "3",
            )
            images = self._decoder.decode(latents)

            # Save images
            for i, image in enumerate(images):
                img_seed = actual_seed + i

                filepath = saver.save(
                    image=image,
                    seed=img_seed,
                    prompt=params.prompt,
                    negative_prompt=params.negative_prompt,
                    sampler=params.sampler,
                    steps=params.steps,
                    cfg_scale=params.cfg_scale,
                    width=image.width,
                    height=image.height,
                    model_name=self.model_loader.model_id,
                    extra_params=(
                        {
                            "Hires upscaler": params.hr_upscaler,
                            "Hires upscale": params.hr_scale,
                            "Hires steps": params.hr_steps or params.steps,
                            "Denoising strength": params.hr_denoising_strength,
                        }
                        if params.enable_hr
                        else None
                    ),
                )

                result.images.append(image)
                result.seeds.append(img_seed)
                result.saved_paths.append(filepath)

        logger.info(
            "Generation complete: %d images saved to %s",
            len(result.images),
            params.output_dir,
        )
        return result

    def _apply_hires_fix(
        self,
        latents: torch.Tensor,
        params: GenerationParams,
        sampler: DiffusionSampler,
        pos_cond: torch.Tensor,
        neg_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the high-resolution fix second pass."""
        target_w, target_h = self._hires_processor.compute_target_size(
            base_width=params.width,
            base_height=params.height,
            scale=params.hr_scale,
        )

        logger.info(
            "HR fix: %dx%d -> %dx%d (upscaler=%s, denoising=%.2f)",
            params.width,
            params.height,
            target_w,
            target_h,
            params.hr_upscaler,
            params.hr_denoising_strength,
        )

        # Upscale latents
        upscaled_latents = self._hires_processor.upscale_latents(
            latents=latents,
            target_width=target_w,
            target_height=target_h,
            upscaler=params.hr_upscaler,
        )

        # Optionally re-encode prompts for HR pass
        if params.hr_prompt:
            hr_pos_cond, _ = self._prompt_encoder.encode_prompts(
                params.hr_prompt,
                params.hr_negative_prompt or params.negative_prompt,
            )
        else:
            hr_pos_cond = pos_cond

        hr_neg_cond = neg_cond

        # Generate noise for img2img pass
        noise, _ = create_random_latents(
            batch_size=upscaled_latents.shape[0],
            channels=upscaled_latents.shape[1],
            height=upscaled_latents.shape[2],
            width=upscaled_latents.shape[3],
            seed=params.seed,
            device=self.device,
            dtype=self.dtype,
        )

        # Run img2img denoising
        hr_steps = params.hr_steps if params.hr_steps > 0 else params.steps
        denoised = sampler.sample_img2img(
            latents=upscaled_latents,
            noise=noise,
            positive_conditioning=hr_pos_cond,
            negative_conditioning=hr_neg_cond,
            num_steps=hr_steps,
            denoising_strength=params.hr_denoising_strength,
            cfg_scale=params.cfg_scale,
        )

        return denoised

    @staticmethod
    def _validate_params(params: GenerationParams) -> None:
        """Validate generation parameters."""
        if not params.prompt:
            raise ValueError("Prompt cannot be empty")
        if params.width % 8 != 0 or params.height % 8 != 0:
            raise ValueError(
                f"Dimensions must be divisible by 8, got "
                f"{params.width}x{params.height}"
            )
        if params.cfg_scale < 1.0:
            logger.warning(
                "CFG scale %.1f is below 1.0; output may lack coherence",
                params.cfg_scale,
            )
        if params.steps < 1:
            raise ValueError(f"Steps must be >= 1, got {params.steps}")
