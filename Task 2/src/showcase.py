"""Generate Task 2 showcase images, aspect-ratio comparison, and CFG scale comparison."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

from pipeline_utils import (
    ASPECT_RATIOS,
    DEFAULT_MODEL_ID,
    DEFAULT_NEGATIVE_PROMPT,
    create_labeled_grid,
    generate_image,
    load_sd_pipeline,
)

TASK_DIR = Path(__file__).resolve().parent.parent

SHOWCASE_PROMPTS: List[Dict[str, object]] = [
    {
        "slug": "observatory_sunset",
        "title": "Alpine Observatory",
        "prompt": (
            "A futuristic brass and glass astronomical observatory perched on a misty mountain peak "
            "at sunset, warm golden light, dramatic clouds, highly detailed concept art"
        ),
        "seed": 42,
    },
    {
        "slug": "cyberpunk_rain_alley",
        "title": "Neon Rain Street",
        "prompt": (
            "Cyberpunk Tokyo alley at night in light rain, glowing cyan and magenta neon reflections "
            "on wet cobblestones, atmospheric mist, ultra detailed digital painting"
        ),
        "seed": 108,
    },
    {
        "slug": "botanical_conservatory",
        "title": "Clockwork Conservatory",
        "prompt": (
            "Victorian glass botanical conservatory filled with glowing bioluminescent ferns and "
            "copper clockwork irrigation pipes, morning sunbeams, photorealistic editorial art"
        ),
        "seed": 256,
    },
    {
        "slug": "astronaut_coral_planet",
        "title": "Bioluminescent Exoplanet",
        "prompt": (
            "Lone astronaut standing on an alien shoreline beside glowing turquoise coral formations "
            "under a ringed gas giant sky, sci-fi matte painting, crisp details"
        ),
        "seed": 512,
    },
]


def run_showcase(args: argparse.Namespace) -> None:
    """Run showcase prompt generation, aspect-ratio study, and CFG guidance comparison."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pipe, device = load_sd_pipeline(model_id=args.model, scheduler_name=args.scheduler)

    metadata: Dict[str, object] = {
        "model": args.model,
        "scheduler": args.scheduler,
        "device": str(device),
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "showcase": [],
        "aspect_ratios": [],
        "guidance_sweep": [],
    }

    # 1. Showcase gallery (4 distinct prompts at 1:1 512x512)
    showcase_imgs = []
    showcase_labels = []
    for item in SHOWCASE_PROMPTS:
        t0 = time.time()
        img = generate_image(
            pipe=pipe,
            device=device,
            prompt=str(item["prompt"]),
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            width=512,
            height=512,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=int(item["seed"]),
        )
        elapsed = round(time.time() - t0, 2)
        out_path = args.out_dir / f"{item['slug']}.png"
        img.save(out_path)
        showcase_imgs.append(img)
        showcase_labels.append(f"{item['title']} (seed={item['seed']})")
        metadata["showcase"].append(
            {
                "slug": item["slug"],
                "file": out_path.name,
                "prompt": item["prompt"],
                "seed": item["seed"],
                "width": 512,
                "height": 512,
                "seconds": elapsed,
            }
        )
        print(f"[Showcase] Saved {out_path.name} in {elapsed:.1f}s")

    gallery_grid = create_labeled_grid(showcase_imgs, showcase_labels, cols=2)
    gallery_grid.save(args.out_dir / "showcase_grid.png")

    # 2. Varying aspect ratios comparison (1:1, 16:9, 9:16) inspired by E-DALL-E
    ar_prompt = (
        "Misty emerald valley with a wooden lighthouse beside a mirror-calm alpine lake, "
        "dawn mist, cinematic landscape painting"
    )
    ar_imgs = []
    ar_labels = []
    for ar_name in ("1:1", "16:9", "9:16"):
        w, h = ASPECT_RATIOS[ar_name]
        t0 = time.time()
        img = generate_image(
            pipe=pipe,
            device=device,
            prompt=ar_prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            width=w,
            height=h,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=77,
        )
        elapsed = round(time.time() - t0, 2)
        safe_ar = ar_name.replace(":", "x")
        out_path = args.out_dir / f"aspect_{safe_ar}.png"
        img.save(out_path)
        ar_imgs.append(img)
        ar_labels.append(f"Aspect {ar_name} ({w}x{h})")
        metadata["aspect_ratios"].append(
            {
                "aspect_ratio": ar_name,
                "file": out_path.name,
                "width": w,
                "height": h,
                "seed": 77,
                "seconds": elapsed,
            }
        )
        print(f"[Aspect {ar_name}] Saved {out_path.name} ({w}x{h}) in {elapsed:.1f}s")

    ar_grid = create_labeled_grid(ar_imgs, ar_labels, cols=3)
    ar_grid.save(args.out_dir / "aspect_ratio_comparison.png")

    # 3. Classifier-Free Guidance (CFG) scale comparison (3.0 vs 7.5 vs 12.0)
    cfg_prompt = "A mechanical brass owl perched on stacked antique leather books, warm studio lighting"
    cfg_imgs = []
    cfg_labels = []
    for cfg in (3.0, 7.5, 12.0):
        t0 = time.time()
        img = generate_image(
            pipe=pipe,
            device=device,
            prompt=cfg_prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            width=512,
            height=512,
            num_inference_steps=args.steps,
            guidance_scale=cfg,
            seed=99,
        )
        elapsed = round(time.time() - t0, 2)
        cfg_imgs.append(img)
        cfg_labels.append(f"CFG guidance_scale={cfg}")
        metadata["guidance_sweep"].append(
            {"guidance_scale": cfg, "seed": 99, "seconds": elapsed}
        )
        print(f"[CFG {cfg}] Generated in {elapsed:.1f}s")

    cfg_grid = create_labeled_grid(cfg_imgs, cfg_labels, cols=3)
    cfg_grid.save(args.out_dir / "guidance_scale_comparison.png")

    meta_path = args.out_dir / "generation_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved grids and metadata to {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Task 2 showcase gallery and comparisons.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--scheduler", type=str, default="dpm++")
    parser.add_argument("--steps", type=int, default=18)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--out-dir", type=Path, default=TASK_DIR / "outputs")
    return parser.parse_args()


if __name__ == "__main__":
    run_showcase(parse_args())
