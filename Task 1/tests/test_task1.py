"""Unit tests for Task 1 corpus parsing, dataset masking, and decoding configs."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from typing import Dict, List

import torch

TASK_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = TASK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import StructuredCorpusDataset, parse_entries  # noqa: E402
from generate import DECODING_STRATEGIES, generate_text  # noqa: E402


class DummyTokenizer:
    """Lightweight deterministic tokenizer mock for offline dataset tests."""

    eos_token = "<|endoftext|>"
    eos_token_id = 50256
    pad_token_id = 50256

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 32,
        padding: str = "max_length",
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        words: List[str] = text.split()
        ids = [min(len(w) + 10, 50000) for w in words]
        if text.endswith(self.eos_token):
            ids[-1] = self.eos_token_id

        if truncation:
            ids = ids[:max_length]
        mask = [1] * len(ids)

        if padding == "max_length" and len(ids) < max_length:
            pad_len = max_length - len(ids)
            ids.extend([self.pad_token_id] * pad_len)
            mask.extend([0] * pad_len)

        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
        }


class TestTask1CorpusAndDataset(unittest.TestCase):
    """Verify corpus integrity and StructuredCorpusDataset label masking."""

    ENTRY_HEADER_RE = re.compile(r"^\[Entry #\d{3} \| Sector: .+\]$")

    def test_train_and_val_entry_counts_and_format(self) -> None:
        train_entries = parse_entries(TASK_DIR / "data" / "train_corpus.txt")
        val_entries = parse_entries(TASK_DIR / "data" / "val_corpus.txt")

        self.assertEqual(len(train_entries), 100)
        self.assertEqual(len(val_entries), 15)

        for entry in train_entries + val_entries:
            lines = entry.splitlines()
            self.assertEqual(len(lines), 3, f"Expected 3 lines in entry: {entry}")
            self.assertRegex(lines[0], self.ENTRY_HEADER_RE)
            self.assertTrue(lines[1].startswith("Observation: "))
            self.assertTrue(lines[2].startswith("Reflection: "))

    def test_dataset_masks_padding_tokens_only(self) -> None:
        tok = DummyTokenizer()
        ds = StructuredCorpusDataset(
            TASK_DIR / "data" / "val_corpus.txt",
            tokenizer=tok,  # type: ignore[arg-type]
            max_length=64,
        )
        self.assertEqual(len(ds), 15)
        sample = ds[0]
        self.assertEqual(tuple(sample["input_ids"].shape), (64,))
        self.assertEqual(tuple(sample["attention_mask"].shape), (64,))
        self.assertEqual(tuple(sample["labels"].shape), (64,))

        pad_positions = sample["attention_mask"] == 0
        active_positions = sample["attention_mask"] == 1
        self.assertTrue(torch.all(sample["labels"][pad_positions] == -100))
        self.assertTrue(torch.all(sample["labels"][active_positions] != -100))


class TestDecodingStrategies(unittest.TestCase):
    """Validate decoding configuration registry and error handling."""

    def test_expected_strategies_exist(self) -> None:
        expected = {"greedy", "beam", "top_k", "top_p", "combined"}
        self.assertEqual(set(DECODING_STRATEGIES.keys()), expected)
        for name, cfg in DECODING_STRATEGIES.items():
            self.assertIn("label", cfg, msg=name)
            self.assertIn("params", cfg, msg=name)
            self.assertIn("do_sample", cfg["params"], msg=name)

    def test_invalid_strategy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_text(
                model=None,  # type: ignore[arg-type]
                tokenizer=None,  # type: ignore[arg-type]
                device=torch.device("cpu"),
                prompt="Test",
                strategy="nonexistent",
            )


if __name__ == "__main__":
    unittest.main()
