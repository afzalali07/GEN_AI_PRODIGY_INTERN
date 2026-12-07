"""Text generation utilities showcasing Hugging Face decoding strategies."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, set_seed

from model_utils import load_gpt2

TASK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = TASK_DIR / "models" / "gpt2-finetuned"

# Decoding configurations inspired by https://huggingface.co/blog/how-to-generate
DECODING_STRATEGIES: Dict[str, Dict[str, Any]] = {
    "greedy": {
        "label": "Greedy Search",
        "description": "Always picks the single highest-probability next token.",
        "params": {
            "do_sample": False,
        },
    },
    "beam": {
        "label": "Beam Search (beams=5, no_repeat_ngram=2)",
        "description": "Tracks top-5 hypotheses and blocks 2-gram loops.",
        "params": {
            "do_sample": False,
            "num_beams": 5,
            "no_repeat_ngram_size": 2,
            "early_stopping": True,
        },
    },
    "top_k": {
        "label": "Top-K Sampling (k=50, temp=0.8)",
        "description": "Samples among the 50 most likely next tokens.",
        "params": {
            "do_sample": True,
            "top_k": 50,
            "top_p": 1.0,
            "temperature": 0.8,
        },
    },
    "top_p": {
        "label": "Top-P Nucleus Sampling (p=0.92, temp=0.8)",
        "description": "Samples from the smallest token set covering 92% probability mass.",
        "params": {
            "do_sample": True,
            "top_k": 0,
            "top_p": 0.92,
            "temperature": 0.8,
        },
    },
    "combined": {
        "label": "Top-K + Top-P + Temperature + Mild Repetition Penalty",
        "description": "Balanced creative yet coherent decoding (k=50, p=0.92, T=0.75).",
        "params": {
            "do_sample": True,
            "top_k": 50,
            "top_p": 0.92,
            "temperature": 0.75,
            "repetition_penalty": 1.05,
        },
    },
}


@torch.no_grad()
def generate_text(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    device: torch.device,
    prompt: str,
    strategy: str = "combined",
    max_new_tokens: int = 90,
    seed: int = 42,
) -> str:
    """Generate coherent continuation for a prompt using a named decoding strategy."""
    if strategy not in DECODING_STRATEGIES:
        valid = ", ".join(DECODING_STRATEGIES)
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {valid}")

    set_seed(seed)
    model.eval()

    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        **DECODING_STRATEGIES[strategy]["params"],
    }

    output_ids = model.generate(**encoded, **gen_kwargs)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def run_cli(args: argparse.Namespace) -> None:
    """Run text generation from CLI arguments."""
    model_source = args.model
    if model_source == "finetuned":
        model_source = str(DEFAULT_MODEL_DIR if DEFAULT_MODEL_DIR.exists() else "gpt2")

    tokenizer, model, device = load_gpt2(model_source)

    if args.interactive:
        print(f"Loaded model from '{model_source}' on {device}. Type 'quit' to exit.\n")
        while True:
            prompt = input("Prompt> ").strip()
            if prompt.lower() in {"quit", "exit"}:
                break
            if not prompt:
                continue
            text = generate_text(
                model,
                tokenizer,
                device,
                prompt=prompt,
                strategy=args.strategy,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
            print(f"\n[{DECODING_STRATEGIES[args.strategy]['label']}]\n{text}\n" + "-" * 60)
        return

    strategies_to_run = list(DECODING_STRATEGIES) if args.strategy == "all" else [args.strategy]
    for strat in strategies_to_run:
        text = generate_text(
            model,
            tokenizer,
            device,
            prompt=args.prompt,
            strategy=strat,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        print(f"=== {DECODING_STRATEGIES[strat]['label']} ===")
        print(text)
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with GPT-2 decoding strategies.")
    parser.add_argument(
        "--model",
        type=str,
        default="finetuned",
        help="Path to fine-tuned model directory, 'finetuned', or HF model id like 'gpt2'.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="[Entry #116 | Sector: Eclipse Observatory]\nObservation:",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="combined",
        choices=[*DECODING_STRATEGIES.keys(), "all"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interactive", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_cli(parse_args())
