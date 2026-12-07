"""Batch prompt runner for generating and saving formatted GPT-2 outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from generate import DECODING_STRATEGIES, DEFAULT_MODEL_DIR, generate_text
from model_utils import load_gpt2

PRESET_PROMPTS: List[str] = [
    "[Entry #120 | Sector: Lunar Transit Basin]\nObservation:",
    "[Entry #121 | Sector: Verdigris Sounding Station]\nObservation:",
    "[Entry #122 | Sector: Pale Horizon Windmill]\nObservation:",
]


def load_prompts(prompt_file: Path | None) -> List[str]:
    """Load newline-separated prompts from a file, or return built-in presets."""
    if prompt_file is None:
        return PRESET_PROMPTS
    blocks = [b.strip() for b in prompt_file.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    if not blocks:
        raise ValueError(f"No prompts found in {prompt_file}")
    return blocks


def run_batch(args: argparse.Namespace) -> None:
    """Generate continuations for a batch of prompts using a chosen decoding strategy."""
    model_source = args.model
    if model_source == "finetuned":
        model_source = str(DEFAULT_MODEL_DIR if DEFAULT_MODEL_DIR.exists() else "gpt2")

    tokenizer, model, device = load_gpt2(model_source)
    prompts = load_prompts(args.prompts_file)

    sections: List[str] = [
        f"# Batch Generation Output ({DECODING_STRATEGIES[args.strategy]['label']})",
        "",
    ]

    for idx, prompt in enumerate(prompts, start=1):
        generated = generate_text(
            model,
            tokenizer,
            device,
            prompt=prompt,
            strategy=args.strategy,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed + idx,
        )
        sections.append(f"## Sample {idx}")
        sections.append("```text")
        sections.append(generated)
        sections.append("```")
        sections.append("")

    report = "\n".join(sections)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote {len(prompts)} generated samples to {args.out}")
    else:
        print(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch text generation across preset prompts.")
    parser.add_argument("--model", type=str, default="finetuned")
    parser.add_argument(
        "--strategy",
        type=str,
        default="top_p",
        choices=list(DECODING_STRATEGIES.keys()),
    )
    parser.add_argument("--prompts-file", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=95)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_batch(parse_args())
