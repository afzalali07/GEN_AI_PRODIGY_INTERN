"""Shared model loading and perplexity evaluation utilities for GPT-2."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def load_gpt2(
    model_source: str | Path = "gpt2",
    device: torch.device | None = None,
) -> Tuple[GPT2Tokenizer, GPT2LMHeadModel, torch.device]:
    """Load GPT-2 tokenizer and LM head model from a local folder or HF Hub cache."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    source_str = str(model_source)
    is_local_dir = Path(source_str).is_dir()

    try:
        # Prefer local directory or already-cached HF weights to avoid network retries.
        tokenizer = GPT2Tokenizer.from_pretrained(source_str, local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained(source_str, local_files_only=True)
    except OSError:
        if is_local_dir:
            raise
        tokenizer = GPT2Tokenizer.from_pretrained(source_str, local_files_only=False)
        model = GPT2LMHeadModel.from_pretrained(source_str, local_files_only=False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
    model.to(device)
    return tokenizer, model, device


@torch.no_grad()
def evaluate_perplexity(
    model: GPT2LMHeadModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute token-weighted average cross-entropy loss and perplexity."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        # GPT2LMHeadModel computes mean loss over shifted non-ignored (-100) tokens.
        active_tokens = (labels[:, 1:] != -100).sum().item()
        if active_tokens > 0:
            total_nll += outputs.loss.item() * active_tokens
            total_tokens += active_tokens

    avg_loss = total_nll / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 20.0))
    return avg_loss, perplexity
