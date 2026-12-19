from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bert_exp.config import BERT_ROOT, load_config
from bert_exp.pairing import build_pairs


class PublicPipelineTest(unittest.TestCase):
    def test_config_is_repository_relative(self) -> None:
        config = load_config("configs/text_pair_plus_single_distill_4class.yaml")
        self.assertEqual(BERT_ROOT.name, "throat_portfolio")
        self.assertEqual(config["data"]["manifest"], "data/splits_4class.csv")

    def test_pair_mining_keeps_same_site_different_label_groups(self) -> None:
        rows = [
            {"sample_id": "a1", "label_id": "1", "location": "咽部", "image_description": "平滑"},
            {"sample_id": "a2", "label_id": "2", "location": "咽部", "image_description": "粗糙"},
            {"sample_id": "b1", "label_id": "3", "location": "喉部", "image_description": "光滑"},
            {"sample_id": "b2", "label_id": "4", "location": "喉部", "image_description": "溃疡"},
        ]
        locations = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (4, 1))
        descriptions = np.eye(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp_dir:
            pairs = build_pairs(
                rows,
                locations,
                descriptions,
                Path(temp_dir) / "pairs.csv",
                "synthetic",
                seed=42,
            )
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all({item["label_a"], item["label_b"]} in ({"1", "2"}, {"3", "4"}) for item in pairs))


if __name__ == "__main__":
    unittest.main()

