"""
High-resolution fix (hires fix) processor for two-pass generation.

Implements the AUTOMATIC1111 WebUI's high-resolution fix, which:
  1. Generates an image at a lower resolution
  2. Upscales the result using a selected method
  3. Re-denoises the upscaled image at the target resolution

This avoids composition artifacts that occur when generating directly at
high resolutions with Stable Diffusion.

Reference: modules/processing.py (sample_hr_pass) in
AUTOMATIC1111/stable-diffusion-webui
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

# Available latent-space upscaling modes
LATENT_UPSCALE_MODES = {
    "Latent": {"mode": "bilinear", "antialias": False},
    "Latent (antialiased)": {"mode": "bilinear", "antialias": True},
    "Latent (bicubic)": {"mode": "bicubic", "antialias": False},
    "Latent (bicubic antialiased)": {"mode": "bicubic", "antialias": True},
    "Latent (nearest)": {"mode": "nearest", "antialias": False},
    "Latent (nearest-exact)": {"mode": "nearest-exact", "antialias": False},
}

# Pixel-space upscaling methods
PIXEL_UPSCALE_MODES = {
    "Lanczos": Image.LANCZOS,
    "Nearest": Image.NEAREST,
    "Bilinear": Image.BILINEAR,
    "Bicubic": Image.BICUBIC,
}


class HiResProcessor:
    """
    Processes the high-resolution fix pass for text-to-image generation.

    The hires fix works in two stages:
      1. Upscale the first-pass latents (or decoded images) to the target size
      2. Apply a second denoising pass at the higher resolution

    Args:
        vae: The VAE model for encoding/decoding between pixel and latent space.
        vae_scale_factor: Spatial downsampling factor of the VAE (typically 8).
        device: Torch device.
        dtype: Tensor data type.
    """

    def __init__(
        self,
        vae: torch.nn.Module,
        vae_scale_factor: int = 8,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.vae = vae
        self.vae_scale_factor = vae_scale_factor
        self.device = device
        self.dtype = dtype

    def compute_target_size(
        self,
        base_width: int,
        base_height: int,
        scale: float = 2.0,
        target_width: int = 0,
        target_height: int = 0,
    ) -> tuple[int, int]:
        """
        Compute the target resolution for the high-res pass.

        If explicit target dimensions are provided, they take precedence
        over the scale factor. All dimensions are rounded to multiples
        of the VAE scale factor.

        Args:
            base_width: First-pass pixel width.
            base_height: First-pass pixel height.
            scale: Upscale multiplier (used if target dims are 0).
            target_width: Explicit target width (0 = use scale).
            target_height: Explicit target height (0 = use scale).

        Returns:
            Tuple of ``(target_width, target_height)``, rounded to
            multiples of ``vae_scale_factor``.
        """
        if target_width == 0 and target_height == 0:
            w = int(base_width * scale)
            h = int(base_height * scale)
        elif target_width == 0:
            h = target_height
            w = int(base_width * (target_height / base_height))
        elif target_height == 0:
            w = target_width
            h = int(base_height * (target_width / base_width))
        else:
            w = target_width
            h = target_height

        # Round to multiples of vae_scale_factor
        w = (w // self.vae_scale_factor) * self.vae_scale_factor
        h = (h // self.vae_scale_factor) * self.vae_scale_factor

        return w, h

    @torch.no_grad()
    def upscale_latents(
        self,
        latents: torch.Tensor,
        target_width: int,
        target_height: int,
        upscaler: str = "Latent",
    ) -> torch.Tensor:
        """
        Upscale latent tensors to the target resolution.

        For latent-space upscalers, the interpolation happens directly on
        the latent tensor. For pixel-space upscalers, the latents are first
        decoded to images, upscaled, and re-encoded.

        Args:
            latents: First-pass latent tensor of shape
                ``(batch, channels, h, w)``.
            target_width: Target pixel width.
            target_height: Target pixel height.
            upscaler: Upscaling method name.

        Returns:
            Upscaled latent tensor at the target resolution.
        """
        target_h = target_height // self.vae_scale_factor
        target_w = target_width // self.vae_scale_factor

        if upscaler in LATENT_UPSCALE_MODES:
            # Direct latent-space interpolation
            mode_config = LATENT_UPSCALE_MODES[upscaler]
            upscaled = F.interpolate(
                latents,
                size=(target_h, target_w),
                mode=mode_config["mode"],
                antialias=mode_config.get("antialias", False),
            )
            logger.info(
                "Upscaled latents: %s -> %s (method=%s)",
                list(latents.shape[2:]),
                list(upscaled.shape[2:]),
                upscaler,
            )
            return upscaled

        if upscaler in PIXEL_UPSCALE_MODES:
            # Decode -> upscale pixels -> re-encode
            images = self._decode_latents(latents)
            resample = PIXEL_UPSCALE_MODES[upscaler]
            upscaled_images = [
                img.resize((target_width, target_height), resample)
                for img in images
            ]
            upscaled_latents = self._encode_images(upscaled_images)
            logger.info(
                "Upscaled via pixels: %dx%d -> %dx%d (method=%s)",
                images[0].width,
                images[0].height,
                target_width,
                target_height,
                upscaler,
            )
            return upscaled_latents

        # Fallback to bilinear latent interpolation
        logger.warning(
            "Unknown upscaler '%s', falling back to bilinear", upscaler
        )
        return F.interpolate(
            latents, size=(target_h, target_w), mode="bilinear"
        )

    def _decode_latents(self, latents: torch.Tensor) -> list[Image.Image]:
        """Decode latent tensors to PIL images through the VAE."""
        import numpy as np

        # VAE scaling factor (standard for SD 1.x)
        latents = latents / self.vae.config.scaling_factor
        images_tensor = self.vae.decode(latents).sample
        images_tensor = (images_tensor / 2 + 0.5).clamp(0, 1)

        # Convert to PIL
        images = []
        for img_tensor in images_tensor:
            img_np = img_tensor.cpu().permute(1, 2, 0).float().numpy()
            img_np = (img_np * 255).round().astype(np.uint8)
            images.append(Image.fromarray(img_np))

        return images

    def _encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Encode PIL images to latent tensors through the VAE."""
        import numpy as np

        latents_list = []
        for img in images:
            img_np = np.array(img).astype(np.float32) / 255.0
            img_tensor = (
                torch.from_numpy(img_np)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device, dtype=self.dtype)
            )
            img_tensor = 2.0 * img_tensor - 1.0

            latent = self.vae.encode(img_tensor).latent_dist.sample()
            latent = latent * self.vae.config.scaling_factor
            latents_list.append(latent)

        return torch.cat(latents_list, dim=0)
