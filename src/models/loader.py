"""
Stable Diffusion model loader and manager.

Handles loading checkpoints, VAE models, and managing model state on the
appropriate device. Supports HuggingFace model IDs and local file paths.

Reference: modules/sd_models.py and modules/sd_vae.py in
AUTOMATIC1111/stable-diffusion-webui
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from diffusers import (
    AutoencoderKL,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Loads and manages Stable Diffusion model components.

    Separates the pipeline into individual components (UNet, VAE, CLIP) so
    they can be used independently in the generation workflow.

    Args:
        model_id: HuggingFace model ID or local path to a diffusers-format
            checkpoint directory.
        dtype: Torch dtype for model weights (e.g., ``torch.float16``).
        device: Target device (e.g., ``"cuda"``, ``"cpu"``).
        vae_path: Optional path to an external VAE to override the
            checkpoint's built-in VAE.
    """

    def __init__(
        self,
        model_id: str,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        vae_path: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.dtype = dtype
        self.device = torch.device(device)
        self.vae_path = vae_path

        self.tokenizer: Optional[CLIPTokenizer] = None
        self.text_encoder: Optional[CLIPTextModel] = None
        self.unet: Optional[UNet2DConditionModel] = None
        self.vae: Optional[AutoencoderKL] = None
        self._loaded = False

    def load(self) -> None:
        """
        Load all model components into memory.

        Loads the tokenizer, text encoder, UNet, and VAE from the specified
        model checkpoint. If a separate VAE path is provided, it overrides
        the checkpoint's VAE.

        Raises:
            RuntimeError: If the model cannot be loaded from the given path.
        """
        logger.info("Loading model: %s", self.model_id)

        # Load the full pipeline to extract components
        pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        self.tokenizer = pipe.tokenizer
        self.text_encoder = pipe.text_encoder.to(self.device)
        self.unet = pipe.unet.to(self.device)

        # Load external VAE if specified, otherwise use the pipeline's VAE
        if self.vae_path:
            logger.info("Loading external VAE: %s", self.vae_path)
            self.vae = AutoencoderKL.from_pretrained(
                self.vae_path, torch_dtype=self.dtype
            ).to(self.device)
        else:
            self.vae = pipe.vae.to(self.device)

        # Set all models to evaluation mode
        self.text_encoder.eval()
        self.unet.eval()
        self.vae.eval()

        self._loaded = True
        logger.info(
            "Model loaded successfully (dtype=%s, device=%s)",
            self.dtype,
            self.device,
        )

    def unload(self) -> None:
        """Release model components from memory."""
        self.tokenizer = None
        self.text_encoder = None
        self.unet = None
        self.vae = None
        self._loaded = False

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info("Model unloaded")

    @property
    def is_loaded(self) -> bool:
        """Whether all model components are loaded and ready."""
        return self._loaded

    @property
    def latent_channels(self) -> int:
        """Number of channels in the latent space (typically 4 for SD 1.x)."""
        if self.unet is None:
            return 4
        return self.unet.config.in_channels

    @property
    def vae_scale_factor(self) -> int:
        """
        Spatial downsampling factor of the VAE (typically 8 for SD 1.x).

        A 512x512 pixel image becomes a 64x64 latent tensor.
        """
        if self.vae is None:
            return 8
        return 2 ** (len(self.vae.config.block_out_channels) - 1)
