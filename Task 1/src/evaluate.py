"""Evaluate Base GPT-2 vs. Fine-Tuned GPT-2 across perplexity and decoding methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from torch.utils.data import DataLoader

from dataset import StructuredCorpusDataset
from generate import DECODING_STRATEGIES, generate_text
from model_utils import evaluate_perplexity, load_gpt2

TASK_DIR = Path(__file__).resolve().parent.parent

DEFAULT_PROMPTS: List[str] = [
    "[Entry #116 | Sector: Eclipse Observatory]\nObservation:",
    "[Entry #117 | Sector: Sapphire Tidal Lock]\nObservation:",
    "[Entry #118 | Sector: Clockwork Greenhouse]\nObservation:",
]


def evaluate_and_compare(args: argparse.Namespace) -> None:
    """Compare perplexity and decoding outputs between base GPT-2 and fine-tuned GPT-2."""
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_tok, base_model, device = load_gpt2(args.base_model)
    ft_tok, ft_model, _ = load_gpt2(args.finetuned_dir, device=device)

    val_dataset = StructuredCorpusDataset(args.val_file, ft_tok, max_length=args.max_length)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    base_loss, base_ppl = evaluate_perplexity(base_model, val_loader, device)
    ft_loss, ft_ppl = evaluate_perplexity(ft_model, val_loader, device)

    ppl_reduction_pct = ((base_ppl - ft_ppl) / base_ppl) * 100.0 if base_ppl > 0 else 0.0

    eval_summary: Dict[str, object] = {
        "val_entries": len(val_dataset),
        "base_model": args.base_model,
        "finetuned_dir": str(args.finetuned_dir),
        "base_val_loss": round(base_loss, 4),
        "base_val_perplexity": round(base_ppl, 2),
        "finetuned_val_loss": round(ft_loss, 4),
        "finetuned_val_perplexity": round(ft_ppl, 2),
        "perplexity_reduction_percent": round(ppl_reduction_pct, 2),
        "samples": [],
    }

    md_lines: List[str] = [
        "# GPT-2 Fine-Tuning & Decoding Comparison Report",
        "",
        "## 1. Validation Perplexity (Base vs. Fine-Tuned)",
        "",
        "| Model | Validation Loss | Validation Perplexity |",
        "| --- | ---: | ---: |",
        f"| Base `{args.base_model}` | {base_loss:.4f} | {base_ppl:.2f} |",
        f"| Fine-Tuned `gpt2-finetuned` | {ft_loss:.4f} | {ft_ppl:.2f} |",
        "",
        f"**Perplexity Reduction:** `{ppl_reduction_pct:.2f}%` on {len(val_dataset)} held-out validation entries.",
        "",
        "## 2. Decoding Strategies Comparison",
        "",
    ]

    for idx, prompt in enumerate(DEFAULT_PROMPTS, start=1):
        md_lines.append(f"### Prompt {idx}")
        md_lines.append("```text")
        md_lines.append(prompt)
        md_lines.append("```")
        md_lines.append("")

        base_combined = generate_text(
            base_model,
            base_tok,
            device,
            prompt=prompt,
            strategy="combined",
            max_new_tokens=args.max_new_tokens,
            seed=args.seed + idx,
        )
        md_lines.append("#### Base GPT-2 (Combined Top-K + Top-P)")
        md_lines.append("```text")
        md_lines.append(base_combined)
        md_lines.append("```")
        md_lines.append("")

        strategy_outputs: Dict[str, str] = {"base_combined": base_combined}
        for strat_key, strat_meta in DECODING_STRATEGIES.items():
            ft_out = generate_text(
                ft_model,
                ft_tok,
                device,
                prompt=prompt,
                strategy=strat_key,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + idx,
            )
            strategy_outputs[strat_key] = ft_out
            md_lines.append(f"#### Fine-Tuned GPT-2 — {strat_meta['label']}")
            md_lines.append("```text")
            md_lines.append(ft_out)
            md_lines.append("```")
            md_lines.append("")

        eval_summary["samples"].append({"prompt": prompt, "outputs": strategy_outputs})

    report_path = args.output_dir / "decoding_comparison.md"
    summary_path = args.output_dir / "eval_summary.json"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    summary_path.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

    print(f"Base GPT-2      -> val_loss={base_loss:.4f}, val_ppl={base_ppl:.2f}")
    print(f"Fine-Tuned GPT2 -> val_loss={ft_loss:.4f}, val_ppl={ft_ppl:.2f} (-{ppl_reduction_pct:.2f}% PPL)")
    print(f"Wrote comparison report to: {report_path}")
    print(f"Wrote evaluation JSON to:   {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate base vs fine-tuned GPT-2.")
    parser.add_argument("--base-model", type=str, default="gpt2")
    parser.add_argument("--finetuned-dir", type=Path, default=TASK_DIR / "models" / "gpt2-finetuned")
    parser.add_argument("--val-file", type=Path, default=TASK_DIR / "data" / "val_corpus.txt")
    parser.add_argument("--output-dir", type=Path, default=TASK_DIR / "outputs")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate_and_compare(parse_args())
