"""Custom corpus dataset builder for GPT-2 causal language modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer


def parse_entries(corpus_path: Path) -> List[str]:
    """Split a text corpus into non-empty entries separated by blank lines."""
    raw_text = corpus_path.read_text(encoding="utf-8").strip()
    entries = [block.strip() for block in raw_text.split("\n\n") if block.strip()]
    if not entries:
        raise ValueError(f"No entries found in corpus: {corpus_path}")
    return entries


class StructuredCorpusDataset(Dataset):
    """Encodes each corpus entry with an EOS boundary for GPT-2 fine-tuning."""

    def __init__(
        self,
        corpus_path: Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 128,
    ) -> None:
        self.entries = parse_entries(corpus_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples: List[Dict[str, torch.Tensor]] = []

        eos_text = tokenizer.eos_token or "<|endoftext|>"
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        for entry in self.entries:
            encoded = tokenizer(
                f"{entry}{eos_text}",
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)

            labels = input_ids.clone()
            # Mask out padding tokens so loss is only computed on actual text + EOS.
            labels[attention_mask == 0] = -100
            if pad_id == tokenizer.eos_token_id:
                # Keep the very first EOS token (end of entry) in loss, mask subsequent pads.
                non_pad_len = int(attention_mask.sum().item())
                if non_pad_len < max_length:
                    labels[non_pad_len:] = -100

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]
