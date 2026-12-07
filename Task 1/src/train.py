"""Fine-tune GPT-2 on the custom structured corpus."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from dataset import StructuredCorpusDataset
from model_utils import evaluate_perplexity, load_gpt2

TASK_DIR = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW optimizer excluding bias and LayerNorm weights from decay."""
    no_decay = ("bias", "ln_1.weight", "ln_2.weight", "ln_f.weight")
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def train(args: argparse.Namespace) -> Dict[str, object]:
    """Run GPT-2 fine-tuning and save best checkpoint and training metrics."""
    set_seed(args.seed)
    tokenizer, model, device = load_gpt2(args.base_model)

    train_dataset = StructuredCorpusDataset(args.train_file, tokenizer, max_length=args.max_length)
    val_dataset = StructuredCorpusDataset(args.val_file, tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    base_val_loss, base_val_ppl = evaluate_perplexity(model, val_loader, device)
    print(
        f"[Epoch 0/{args.epochs}] Baseline (pre-training) | "
        f"val_loss={base_val_loss:.4f} | val_ppl={base_val_ppl:.2f}"
    )

    history: List[Dict[str, float]] = [
        {
            "epoch": 0,
            "train_loss": float("nan"),
            "val_loss": round(base_val_loss, 4),
            "val_perplexity": round(base_val_ppl, 2),
        }
    ]

    best_val_loss = base_val_loss
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_file.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        epoch_start = time.time()

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_ppl = evaluate_perplexity(model, val_loader, device)
        elapsed = time.time() - epoch_start

        print(
            f"[Epoch {epoch}/{args.epochs}] train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | time={elapsed:.1f}s"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "train_perplexity": round(math.exp(min(avg_train_loss, 20.0)), 2),
                "val_loss": round(val_loss, 4),
                "val_perplexity": round(val_ppl, 2),
                "epoch_seconds": round(elapsed, 2),
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)

    total_time = time.time() - start_time
    final_val_loss, final_val_ppl = evaluate_perplexity(model, val_loader, device)

    summary = {
        "base_model": args.base_model,
        "device": str(device),
        "train_entries": len(train_dataset),
        "val_entries": len(val_dataset),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "seed": args.seed,
        "baseline_val_loss": round(base_val_loss, 4),
        "baseline_val_perplexity": round(base_val_ppl, 2),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_perplexity": round(math.exp(min(best_val_loss, 20.0)), 2),
        "final_val_loss": round(final_val_loss, 4),
        "final_val_perplexity": round(final_val_ppl, 2),
        "total_training_seconds": round(total_time, 2),
        "history": history,
    }
    args.metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved best fine-tuned model to: {args.output_dir}")
    print(f"Saved training metrics to: {args.metrics_file}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 on a custom text corpus.")
    parser.add_argument("--base-model", type=str, default="gpt2")
    parser.add_argument("--train-file", type=Path, default=TASK_DIR / "data" / "train_corpus.txt")
    parser.add_argument("--val-file", type=Path, default=TASK_DIR / "data" / "val_corpus.txt")
    parser.add_argument("--output-dir", type=Path, default=TASK_DIR / "models" / "gpt2-finetuned")
    parser.add_argument("--metrics-file", type=Path, default=TASK_DIR / "outputs" / "training_metrics.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
