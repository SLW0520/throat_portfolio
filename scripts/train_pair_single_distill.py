#!/usr/bin/env python3
from __future__ import annotations

import _bootstrap  # noqa: F401

from bert_exp.config import load_config
from bert_exp.train import run_pair_plus_single_distillation


if __name__ == "__main__":
    output = run_pair_plus_single_distillation(
        load_config("configs/text_pair_plus_single_distill_4class.yaml")
    )
    print(f"Experiment completed: {output}")
