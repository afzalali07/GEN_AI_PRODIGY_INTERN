"""Shared Stable Diffusion pipeline loading, aspect-ratio presets, and grid utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    StableDiffusionPipeline,
)
from PIL import Image, ImageDraw, ImageFont

DEFAULT_MODEL_ID = "segmind/tiny-sd"

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, watermark, text, signature, "
    "overexposed, underexposed, artifacts, ugly"
)

# Dimensions are multiples of 8 (required by Stable Diffusion's 8x VAE compression).
ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "1:1": (512, 512),
    "16:9": (640, 360),
    "9:16": (360, 640),
    "4:3": (512, 384),
    "3:4": (384, 512),
}

SCHEDULERS = {
    "dpm++": DPMSolverMultistepScheduler,
    "euler": EulerDiscreteScheduler,
    "ddim": DDIMScheduler,
}


def resolve_dimensions(
    aspect_ratio: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> Tuple[int, int]:
    """Resolve and validate (width, height) as multiples of 8."""
    if aspect_ratio is not None:
        if aspect_ratio not in ASPECT_RATIOS:
            valid = ", ".join(ASPECT_RATIOS)
            raise ValueError(f"Unknown aspect ratio '{aspect_ratio}'. Choose from: {valid}")
        w, h = ASPECT_RATIOS[aspect_ratio]
    else:
        w = width or 512
        h = height or 512

    if w % 8 != 0 or h % 8 != 0:
        raise ValueError(f"Width ({w}) and height ({h}) must both be multiples of 8.")
    return w, h


def load_sd_pipeline(
    model_id: str = DEFAULT_MODEL_ID,
    scheduler_name: str = "dpm++",
    disable_safety_checker: bool = False,
) -> Tuple[StableDiffusionPipeline, torch.device]:
    """Load a pre-trained Stable Diffusion pipeline with cache-first resolution."""
    if scheduler_name not in SCHEDULERS:
        valid = ", ".join(SCHEDULERS)
        raise ValueError(f"Unknown scheduler '{scheduler_name}'. Choose from: {valid}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    is_local_dir = Path(model_id).is_dir()

    kwargs = {"dtype": dtype}
    if disable_safety_checker:
        kwargs["safety_checker"] = None
        kwargs["requires_safety_checker"] = False

    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            local_files_only=True,
            **kwargs,
        )
    except OSError:
        if is_local_dir:
            raise
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            local_files_only=False,
            **kwargs,
        )

    scheduler_cls = SCHEDULERS[scheduler_name]
    pipe.scheduler = scheduler_cls.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    return pipe, device


def generate_image(
    pipe: StableDiffusionPipeline,
    device: torch.device,
    prompt: str,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    width: int = 512,
    height: int = 512,
    num_inference_steps: int = 18,
    guidance_scale: float = 7.5,
    seed: int = 42,
) -> Image.Image:
    """Generate a single image deterministically from a text prompt."""
    generator = torch.Generator(device=device.type).manual_seed(seed)
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    return result.images[0]


def create_labeled_grid(
    images: Sequence[Image.Image],
    labels: Sequence[str],
    cols: int = 2,
    padding: int = 16,
    header_height: int = 34,
) -> Image.Image:
    """Arrange images of possibly varying sizes into a clean labeled contact sheet."""
    if len(images) != len(labels):
        raise ValueError("images and labels must have the same length.")
    if not images:
        raise ValueError("At least one image is required to create a grid.")

    cell_w = max(img.width for img in images)
    cell_h = max(img.height for img in images) + header_height
    rows = (len(images) + cols - 1) // cols

    canvas_w = cols * cell_w + (cols + 1) * padding
    canvas_h = rows * cell_h + (rows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (img, label) in enumerate(zip(images, labels)):
        row = idx // cols
        col = idx % cols
        x0 = padding + col * (cell_w + padding)
        y0 = padding + row * (cell_h + padding)

        draw.text((x0 + 4, y0 + 8), label, fill=(235, 240, 248), font=font)
        img_x = x0 + (cell_w - img.width) // 2
        img_y = y0 + header_height + (cell_h - header_height - img.height) // 2
        canvas.paste(img, (img_x, img_y))

    return canvas
