"""Unit tests for Task 2 aspect-ratio resolution, scheduler registry, and grid builder."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image

TASK_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = TASK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import ASPECT_RATIOS, SCHEDULERS, create_labeled_grid, resolve_dimensions  # noqa: E402


class TestPipelineUtils(unittest.TestCase):
    """Validate dimension presets, error checks, and PIL contact-sheet creation."""

    def test_aspect_ratios_are_multiples_of_eight(self) -> None:
        for ratio, (w, h) in ASPECT_RATIOS.items():
            self.assertEqual(w % 8, 0, msg=f"{ratio} width {w} not divisible by 8")
            self.assertEqual(h % 8, 0, msg=f"{ratio} height {h} not divisible by 8")
            self.assertEqual(resolve_dimensions(aspect_ratio=ratio), (w, h))

    def test_invalid_dimensions_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_dimensions(aspect_ratio="21:9")
        with self.assertRaises(ValueError):
            resolve_dimensions(width=510, height=512)

    def test_scheduler_registry(self) -> None:
        self.assertEqual(set(SCHEDULERS.keys()), {"dpm++", "euler", "ddim"})

    def test_create_labeled_grid_dimensions(self) -> None:
        imgs = [
            Image.new("RGB", (64, 64), color=(255, 0, 0)),
            Image.new("RGB", (128, 64), color=(0, 255, 0)),
        ]
        grid = create_labeled_grid(imgs, ["A", "B"], cols=2, padding=10, header_height=20)
        self.assertEqual(grid.width, 2 * 128 + 3 * 10)
        self.assertEqual(grid.height, (64 + 20) + 2 * 10)


if __name__ == "__main__":
    unittest.main()
