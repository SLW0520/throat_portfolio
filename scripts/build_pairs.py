#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from bert_exp.config import BERT_ROOT
from bert_exp.pairing import prepare_pairs_from_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BERT contrast pairs")
    parser.add_argument("--model", default="bert-base-chinese")
    parser.add_argument("--manifest", default="data/splits_4class.csv")
    parser.add_argument("--output", default=None)
    parser.add_argument("--cache-path", default="data/cache/bert_embeddings_train.npz")
    parser.add_argument(
        "--strategy",
        choices=("farthest", "random", "same_group_global_random"),
        default="farthest",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--location-top-k", type=int, default=20)
    parser.add_argument("--location-min-similarity", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    output = (
        BERT_ROOT / "data" / f"train_pairs_{args.strategy}_seed{args.seed}.csv"
        if args.output is None
        else (BERT_ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output))
    )
    pairs = prepare_pairs_from_manifest(
        BERT_ROOT / args.manifest if not Path(args.manifest).is_absolute() else Path(args.manifest),
        output,
        BERT_ROOT / args.cache_path if not Path(args.cache_path).is_absolute() else Path(args.cache_path),
        args.model,
        args.seed,
        args.location_top_k,
        args.location_min_similarity,
        args.batch_size,
        args.max_length,
        args.strategy,
        args.rebuild_cache,
    )
    print(f"Wrote {len(pairs)} pairs to {output}")


if __name__ == "__main__":
    main()
