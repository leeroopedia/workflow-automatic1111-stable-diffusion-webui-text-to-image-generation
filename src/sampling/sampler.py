"""
Diffusion sampler implementing Classifier-Free Guidance (CFG) denoising.

Orchestrates the iterative denoising loop that transforms random noise into
a coherent latent representation guided by CLIP conditioning tensors.

Reference: modules/sd_samplers_kdiffusion.py and
modules/sd_samplers_cfg_denoiser.py in AUTOMATIC1111/stable-diffusion-webui
"""

import logging
from typing import Callable, Optional

import torch
from diffusers import SchedulerMixin
from tqdm import tqdm

logger = logging.getLogger(__name__)


class DiffusionSampler:
    """
    Performs the diffusion sampling loop with Classifier-Free Guidance.

    In CFG, the model predicts noise for both the conditioned (positive prompt)
    and unconditioned (negative prompt) inputs. The final prediction is:

        ``prediction = uncond + cfg_scale * (cond - uncond)``

    Higher ``cfg_scale`` values increase adherence to the prompt at the
    potential cost of image diversity and quality.

    Args:
        unet: The UNet denoising model.
        scheduler: A diffusers noise scheduler.
        device: Torch device for computation.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler: SchedulerMixin,
        device: torch.device,
    ) -> None:
        self.unet = unet
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(
        self,
        latents: torch.Tensor,
        positive_conditioning: torch.Tensor,
        negative_conditioning: torch.Tensor,
        num_steps: int = 20,
        cfg_scale: float = 7.0,
        callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        """
        Run the full denoising sampling loop (txt2img first pass).

        Args:
            latents: Initial noise tensor of shape
                ``(batch, channels, height, width)``.
            positive_conditioning: Positive prompt embeddings of shape
                ``(1, seq_len, hidden_dim)``.
            negative_conditioning: Negative prompt embeddings of shape
                ``(1, seq_len, hidden_dim)``.
            num_steps: Number of denoising steps.
            cfg_scale: Classifier-Free Guidance scale.
            callback: Optional function called after each step with
                ``(step_index, total_steps, current_latents)``.

        Returns:
            Denoised latent tensor ready for VAE decoding.
        """
        self.scheduler.set_timesteps(num_steps, device=self.device)
        timesteps = self.scheduler.timesteps

        # Scale initial noise by the scheduler's initial sigma
        latents = latents * self.scheduler.init_noise_sigma

        # Expand conditioning for the batch
        batch_size = latents.shape[0]
        pos_cond = positive_conditioning.expand(batch_size, -1, -1)
        neg_cond = negative_conditioning.expand(batch_size, -1, -1)

        logger.info(
            "Starting sampling: %d steps, cfg_scale=%.1f",
            num_steps,
            cfg_scale,
        )

        for i, t in enumerate(tqdm(timesteps, desc="Sampling", leave=False)):
            latents = self._denoise_step(
                latents, t, pos_cond, neg_cond, cfg_scale
            )

            if callback is not None:
                callback(i, len(timesteps), latents)

        return latents

    @torch.no_grad()
    def sample_img2img(
        self,
        latents: torch.Tensor,
        noise: torch.Tensor,
        positive_conditioning: torch.Tensor,
        negative_conditioning: torch.Tensor,
        num_steps: int = 20,
        denoising_strength: float = 0.75,
        cfg_scale: float = 7.0,
        callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        """
        Run the img2img denoising loop (used by high-resolution fix).

        Adds noise to the input latents according to ``denoising_strength``
        and then denoises for a subset of the total steps.

        Args:
            latents: Input latent tensor (e.g., upscaled first-pass result).
            noise: Random noise tensor matching latents shape.
            positive_conditioning: Positive prompt embeddings.
            negative_conditioning: Negative prompt embeddings.
            num_steps: Total number of denoising steps.
            denoising_strength: Fraction of steps to actually denoise
                (0.0 = no change, 1.0 = full denoising from noise).
            cfg_scale: Classifier-Free Guidance scale.
            callback: Optional step callback.

        Returns:
            Denoised latent tensor.
        """
        self.scheduler.set_timesteps(num_steps, device=self.device)
        timesteps = self.scheduler.timesteps

        # Determine how many steps to skip based on denoising strength
        t_start = max(int(num_steps * (1 - denoising_strength)), 1)
        timesteps = timesteps[t_start:]

        if len(timesteps) == 0:
            return latents

        # Add noise at the starting timestep
        latents = self.scheduler.add_noise(latents, noise, timesteps[:1])

        batch_size = latents.shape[0]
        pos_cond = positive_conditioning.expand(batch_size, -1, -1)
        neg_cond = negative_conditioning.expand(batch_size, -1, -1)

        logger.info(
            "Starting img2img sampling: %d/%d steps, denoising=%.2f",
            len(timesteps),
            num_steps,
            denoising_strength,
        )

        for i, t in enumerate(
            tqdm(timesteps, desc="HR Sampling", leave=False)
        ):
            latents = self._denoise_step(
                latents, t, pos_cond, neg_cond, cfg_scale
            )

            if callback is not None:
                callback(i, len(timesteps), latents)

        return latents

    def _denoise_step(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        pos_cond: torch.Tensor,
        neg_cond: torch.Tensor,
        cfg_scale: float,
    ) -> torch.Tensor:
        """
        Perform a single CFG-guided denoising step.

        Runs the UNet twice (once for positive conditioning, once for
        negative conditioning) and combines the predictions using CFG.

        Args:
            latents: Current latent tensor.
            timestep: Current timestep value.
            pos_cond: Positive conditioning embeddings.
            neg_cond: Negative conditioning embeddings.
            cfg_scale: CFG guidance scale.

        Returns:
            Updated latent tensor after one denoising step.
        """
        # Scale model input (required by some schedulers)
        latent_model_input = self.scheduler.scale_model_input(latents, timestep)

        # Concatenate for batch CFG: [negative, positive]
        latent_input = torch.cat([latent_model_input] * 2)
        conditioning = torch.cat([neg_cond, pos_cond])
        timestep_input = torch.cat([timestep.unsqueeze(0)] * 2 * latents.shape[0])

        # UNet forward pass
        noise_pred = self.unet(
            latent_input,
            timestep_input[:latent_input.shape[0]],
            encoder_hidden_states=conditioning,
        ).sample

        # Split predictions and apply CFG
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + cfg_scale * (
            noise_pred_cond - noise_pred_uncond
        )

        # Scheduler step
        latents = self.scheduler.step(
            noise_pred, timestep, latents
        ).prev_sample

        return latents
