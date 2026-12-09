"""CLI tool for generating images from text prompts with pre-trained Stable Diffusion."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pipeline_utils import (
    ASPECT_RATIOS,
    DEFAULT_MODEL_ID,
    DEFAULT_NEGATIVE_PROMPT,
    SCHEDULERS,
    generate_image,
    load_sd_pipeline,
    resolve_dimensions,
)

TASK_DIR = Path(__file__).resolve().parent.parent


def run_cli(args: argparse.Namespace) -> None:
    """Generate one or more images from a prompt and save to disk."""
    width, height = resolve_dimensions(
        aspect_ratio=args.aspect_ratio,
        width=args.width,
        height=args.height,
    )
    pipe, device = load_sd_pipeline(
        model_id=args.model,
        scheduler_name=args.scheduler,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(args.num_images):
        cur_seed = args.seed + idx
        t0 = time.time()
        img = generate_image(
            pipe=pipe,
            device=device,
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            width=width,
            height=height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=cur_seed,
        )
        elapsed = time.time() - t0
        suffix = f"_{idx + 1}" if args.num_images > 1 else ""
        out_path = args.out_dir / f"{args.name}{suffix}.png"
        img.save(out_path)
        print(
            f"Saved {out_path} ({width}x{height}, steps={args.steps}, "
            f"cfg={args.guidance_scale}, seed={cur_seed}, time={elapsed:.1f}s)"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text-to-image generation with Stable Diffusion.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="A serene futuristic observatory perched above misty alpine mountains at golden hour, cinematic lighting, digital art",
    )
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--scheduler", type=str, default="dpm++", choices=list(SCHEDULERS.keys()))
    parser.add_argument("--aspect-ratio", type=str, default="1:1", choices=list(ASPECT_RATIOS.keys()))
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--steps", type=int, default=18)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--name", type=str, default="generated")
    parser.add_argument("--out-dir", type=Path, default=TASK_DIR / "outputs")
    return parser.parse_args()


if __name__ == "__main__":
    run_cli(parse_args())
