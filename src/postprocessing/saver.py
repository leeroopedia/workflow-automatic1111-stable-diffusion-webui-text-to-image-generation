"""
Image saver with generation metadata embedding.

Saves generated images with full generation parameters (infotext) embedded
in the file metadata, enabling exact reproduction of generation settings.

Reference: modules/images.py (save_image) in
AUTOMATIC1111/stable-diffusion-webui
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image
from PIL.PngImagePlugin import PngInfo

logger = logging.getLogger(__name__)


class ImageSaver:
    """
    Saves generated images with embedded generation metadata.

    Supports PNG (with text chunks), JPEG, and WebP output formats.
    Generation parameters are embedded so the image can be dragged back
    into the WebUI to reproduce the exact settings.

    Args:
        output_dir: Base directory for saved images.
        format: Image file format (``"png"``, ``"jpg"``, ``"webp"``).
        save_metadata: Whether to embed generation parameters.
        filename_pattern: Pattern for filenames. Supported tokens:
            ``[seed]``, ``[sampler]``, ``[steps]``, ``[cfg]``,
            ``[width]``, ``[height]``, ``[date]``, ``[time]``.
    """

    def __init__(
        self,
        output_dir: str = "outputs",
        format: str = "png",
        save_metadata: bool = True,
        filename_pattern: str = "[seed]-[sampler]-[steps]",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.format = format.lower().strip(".")
        self.save_metadata = save_metadata
        self.filename_pattern = filename_pattern

    def save(
        self,
        image: Image.Image,
        seed: int,
        prompt: str,
        negative_prompt: str = "",
        sampler: str = "",
        steps: int = 0,
        cfg_scale: float = 7.0,
        width: int = 0,
        height: int = 0,
        model_name: str = "",
        extra_params: Optional[dict] = None,
    ) -> Path:
        """
        Save an image with generation metadata.

        Args:
            image: The PIL image to save.
            seed: Random seed used for generation.
            prompt: Positive prompt text.
            negative_prompt: Negative prompt text.
            sampler: Sampler name.
            steps: Number of denoising steps.
            cfg_scale: CFG guidance scale.
            width: Image pixel width.
            height: Image pixel height.
            model_name: Model checkpoint name.
            extra_params: Additional parameters to include in metadata.

        Returns:
            Path to the saved image file.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Build filename from pattern
        filename = self._build_filename(
            seed=seed,
            sampler=sampler,
            steps=steps,
            cfg_scale=cfg_scale,
            width=width or image.width,
            height=height or image.height,
        )

        filepath = self.output_dir / f"{filename}.{self.format}"

        # Avoid overwriting existing files
        counter = 1
        while filepath.exists():
            filepath = self.output_dir / f"{filename}_{counter}.{self.format}"
            counter += 1

        # Build infotext metadata string
        infotext = self._build_infotext(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            sampler=sampler,
            steps=steps,
            cfg_scale=cfg_scale,
            width=width or image.width,
            height=height or image.height,
            model_name=model_name,
            extra_params=extra_params,
        )

        # Save with format-specific metadata handling
        if self.format == "png" and self.save_metadata:
            pnginfo = PngInfo()
            pnginfo.add_text("parameters", infotext)
            image.save(filepath, pnginfo=pnginfo)
        elif self.format in ("jpg", "jpeg"):
            image.save(filepath, quality=95)
        elif self.format == "webp":
            image.save(filepath, quality=95)
        else:
            image.save(filepath)

        logger.info("Saved image: %s", filepath)
        return filepath

    def _build_filename(
        self,
        seed: int,
        sampler: str,
        steps: int,
        cfg_scale: float,
        width: int,
        height: int,
    ) -> str:
        """Build a filename from the pattern and generation parameters."""
        now = datetime.now()
        replacements = {
            "[seed]": str(seed),
            "[sampler]": sampler.replace(" ", "_"),
            "[steps]": str(steps),
            "[cfg]": f"{cfg_scale:.1f}",
            "[width]": str(width),
            "[height]": str(height),
            "[date]": now.strftime("%Y-%m-%d"),
            "[time]": now.strftime("%H%M%S"),
        }

        filename = self.filename_pattern
        for token, value in replacements.items():
            filename = filename.replace(token, value)

        # Sanitize filename
        filename = "".join(
            c if c.isalnum() or c in "-_." else "_" for c in filename
        )
        return filename

    @staticmethod
    def _build_infotext(
        prompt: str,
        negative_prompt: str,
        seed: int,
        sampler: str,
        steps: int,
        cfg_scale: float,
        width: int,
        height: int,
        model_name: str = "",
        extra_params: Optional[dict] = None,
    ) -> str:
        """
        Build the generation parameters infotext string.

        This format matches the AUTOMATIC1111 WebUI's infotext format,
        enabling images to be read back by the WebUI or other tools.

        Args:
            prompt: Positive prompt.
            negative_prompt: Negative prompt.
            seed: Random seed.
            sampler: Sampler name.
            steps: Denoising steps.
            cfg_scale: CFG scale.
            width: Image width.
            height: Image height.
            model_name: Model name.
            extra_params: Additional key-value pairs.

        Returns:
            Formatted infotext string.
        """
        lines = [prompt]

        if negative_prompt:
            lines.append(f"Negative prompt: {negative_prompt}")

        params = [
            f"Steps: {steps}",
            f"Sampler: {sampler}",
            f"CFG scale: {cfg_scale}",
            f"Seed: {seed}",
            f"Size: {width}x{height}",
        ]

        if model_name:
            params.append(f"Model: {model_name}")

        if extra_params:
            for key, value in extra_params.items():
                params.append(f"{key}: {value}")

        lines.append(", ".join(params))
        return "\n".join(lines)
