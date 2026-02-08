"""
Noise initialization and scheduler utilities for diffusion sampling.

Provides random latent generation with seed control and noise schedule
selection matching the AUTOMATIC1111 WebUI's options.

Reference: modules/rng.py, modules/sd_schedulers.py in
AUTOMATIC1111/stable-diffusion-webui
"""

import logging
from typing import Optional

import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    PNDMScheduler,
)

logger = logging.getLogger(__name__)

# Mapping of user-facing sampler names to diffusers scheduler classes and config
SCHEDULER_MAP: dict[str, tuple[type, dict]] = {
    "Euler": (EulerDiscreteScheduler, {}),
    "Euler a": (
        EulerAncestralDiscreteScheduler,
        {},
    ),
    "DPM++ 2M": (
        DPMSolverMultistepScheduler,
        {"algorithm_type": "dpmsolver++", "solver_order": 2},
    ),
    "DPM++ 2M Karras": (
        DPMSolverMultistepScheduler,
        {
            "algorithm_type": "dpmsolver++",
            "solver_order": 2,
            "use_karras_sigmas": True,
        },
    ),
    "DPM++ 2M SDE": (
        DPMSolverMultistepScheduler,
        {
            "algorithm_type": "sde-dpmsolver++",
            "solver_order": 2,
        },
    ),
    "DPM++ 2M SDE Karras": (
        DPMSolverMultistepScheduler,
        {
            "algorithm_type": "sde-dpmsolver++",
            "solver_order": 2,
            "use_karras_sigmas": True,
        },
    ),
    "DDIM": (DDIMScheduler, {}),
    "PNDM": (PNDMScheduler, {}),
}


def get_noise_scheduler(
    sampler_name: str, model_config: dict
) -> object:
    """
    Create a noise scheduler matching the requested sampler name.

    Args:
        sampler_name: User-facing sampler name (e.g., ``"DPM++ 2M Karras"``).
        model_config: Scheduler configuration from the model's
            ``scheduler.config`` dict.

    Returns:
        A diffusers scheduler instance configured for the requested sampler.

    Raises:
        ValueError: If the sampler name is not recognized.
    """
    if sampler_name not in SCHEDULER_MAP:
        available = ", ".join(sorted(SCHEDULER_MAP.keys()))
        raise ValueError(
            f"Unknown sampler '{sampler_name}'. Available: {available}"
        )

    scheduler_class, extra_config = SCHEDULER_MAP[sampler_name]

    # Merge model defaults with sampler-specific overrides
    config = dict(model_config)
    config.update(extra_config)

    scheduler = scheduler_class.from_config(config)
    logger.info(
        "Created scheduler: %s (%s)",
        sampler_name,
        scheduler_class.__name__,
    )
    return scheduler


def create_random_latents(
    batch_size: int,
    channels: int,
    height: int,
    width: int,
    seed: int = -1,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, int]:
    """
    Generate random latent noise tensors with seed control.

    Latent dimensions are the pixel dimensions divided by the VAE scale
    factor (typically 8). The caller should pass already-scaled dimensions.

    Args:
        batch_size: Number of images in the batch.
        channels: Number of latent channels (typically 4).
        height: Latent height (pixel height / vae_scale_factor).
        width: Latent width (pixel width / vae_scale_factor).
        seed: Random seed. Use -1 for a random seed.
        device: Target device for the tensor.
        dtype: Tensor data type.

    Returns:
        Tuple of ``(latent_tensor, actual_seed)`` where ``actual_seed`` is
        the seed that was used (useful when seed=-1).
    """
    if seed == -1:
        seed = torch.randint(0, 2**32 - 1, (1,)).item()

    generator = torch.Generator(device="cpu").manual_seed(seed)

    latents = torch.randn(
        (batch_size, channels, height, width),
        generator=generator,
        dtype=dtype,
        device="cpu",
    )

    if device is not None:
        latents = latents.to(device)

    logger.debug(
        "Created random latents: shape=%s, seed=%d", latents.shape, seed
    )
    return latents, seed
