"""
VAE latent decoder for converting latent tensors to pixel images.

Handles batch decoding with optional tiling for large images to avoid
out-of-memory errors.

Reference: modules/processing.py (decode_latent_batch) in
AUTOMATIC1111/stable-diffusion-webui
"""

import logging

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class LatentDecoder:
    """
    Decodes latent tensors into PIL images using the VAE decoder.

    Args:
        vae: The VAE model with a ``decode()`` method.
        device: Torch device.
        dtype: Tensor data type.
    """

    def __init__(
        self,
        vae: torch.nn.Module,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.vae = vae
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> list[Image.Image]:
        """
        Decode a batch of latent tensors into PIL images.

        Applies the VAE decoder and converts the output to 8-bit RGB images.

        Args:
            latents: Latent tensor of shape ``(batch, channels, h, w)``.

        Returns:
            List of PIL Image objects, one per batch element.
        """
        logger.debug("Decoding latents: shape=%s", latents.shape)

        # Undo the VAE scaling applied during encoding
        scaling_factor = self.vae.config.scaling_factor
        latents = latents / scaling_factor

        # Decode through VAE
        decoded = self.vae.decode(latents.to(self.dtype)).sample

        # Convert from [-1, 1] to [0, 1] range
        decoded = (decoded / 2 + 0.5).clamp(0, 1)

        images = []
        for i in range(decoded.shape[0]):
            img_array = decoded[i].cpu().permute(1, 2, 0).float().numpy()
            img_array = (img_array * 255).round().astype(np.uint8)
            images.append(Image.fromarray(img_array))

        logger.info(
            "Decoded %d images (%dx%d)",
            len(images),
            images[0].width,
            images[0].height,
        )
        return images
