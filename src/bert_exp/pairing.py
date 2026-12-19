from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .data import PAIR_GROUPS, read_csv_rows


EMBEDDING_VERSION = "mean_pool_center_l2_v1"


def _content_hash(rows: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["sample_id"]):
        digest.update(row["sample_id"].encode())
        digest.update(row["label_id"].encode())
        digest.update(row["location"].encode("utf-8"))
        digest.update(row["image_description"].encode("utf-8"))
    return digest.hexdigest()


def _mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    import torch

    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)


def encode_texts(
    texts: list[str],
    model_name_or_path: str,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install torch and transformers before building BERT pairs") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            pooled = _mean_pool(outputs.last_hidden_state, batch["attention_mask"])
            chunks.append(pooled.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _center_and_normalize(embeddings: np.ndarray) -> np.ndarray:
    centered = embeddings.astype(np.float32) - embeddings.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.clip(norms, 1e-12, None)


def build_embedding_cache(
    rows: list[dict[str, str]],
    model_name_or_path: str,
    cache_path: Path,
    batch_size: int = 16,
    max_length: int = 512,
    rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    content_hash = _content_hash(rows)
    metadata_path = cache_path.with_suffix(".json")
    if cache_path.is_file() and metadata_path.is_file() and not rebuild:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("content_hash") != content_hash:
            raise RuntimeError("BERT input data changed; rerun with --rebuild-cache")
        if metadata.get("model_name_or_path") != model_name_or_path:
            raise RuntimeError("BERT model changed; rerun with --rebuild-cache")
        if metadata.get("embedding_version") != EMBEDDING_VERSION:
            raise RuntimeError("BERT embedding processing changed; rerun with --rebuild-cache")
        cached = np.load(cache_path)
        expected_ids = np.asarray([row["sample_id"] for row in rows])
        if not np.array_equal(cached["sample_ids"], expected_ids):
            raise RuntimeError("BERT cache sample order does not match the current manifest")
        return cached["location_embeddings"], cached["description_embeddings"]

    location_texts = [row["location"] for row in rows]
    description_texts = [row["image_description"] for row in rows]
    location_embeddings = _center_and_normalize(
        encode_texts(location_texts, model_name_or_path, batch_size, max_length)
    )
    description_embeddings = _center_and_normalize(
        encode_texts(description_texts, model_name_or_path, batch_size, max_length)
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        sample_ids=np.asarray([row["sample_id"] for row in rows]),
        location_embeddings=location_embeddings,
        description_embeddings=description_embeddings,
    )
    metadata_path.write_text(
        json.dumps(
            {
                "model_name_or_path": model_name_or_path,
                "embedding_version": EMBEDDING_VERSION,
                "content_hash": content_hash,
                "row_count": len(rows),
                "max_length": max_length,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return location_embeddings, description_embeddings


def _choose_candidate(
    anchor_index: int,
    candidate_indices: list[int],
    location_embeddings: np.ndarray,
    description_embeddings: np.ndarray,
    reuse_counts: Counter[int],
    reuse_cap: int,
    location_top_k: int,
    location_min_similarity: float,
    unused_candidates: set[int],
    remaining_anchors: int,
    rng: random.Random,
    strategy: str,
) -> tuple[int, float, float]:
    available = [index for index in candidate_indices if reuse_counts[index] < reuse_cap]
    if not available:
        raise RuntimeError("No candidate remains under the configured reuse cap")
    # Reserve the remaining unused minority examples until each has appeared once.
    if remaining_anchors <= len(unused_candidates):
        available = [index for index in available if index in unused_candidates]
    if strategy == "same_group_global_random":
        candidate_index = rng.choice(available)
        location_score = float(
            location_embeddings[candidate_index] @ location_embeddings[anchor_index]
        )
        description_score = float(
            description_embeddings[candidate_index] @ description_embeddings[anchor_index]
        )
        return candidate_index, location_score, description_score
    location_scores = location_embeddings[available] @ location_embeddings[anchor_index]
    location_filtered = [
        (index, score)
        for index, score in zip(available, location_scores.tolist())
        if score >= location_min_similarity
    ]
    if location_filtered:
        available, location_scores = zip(*location_filtered)
        available = list(available)
        location_scores = np.asarray(location_scores, dtype=np.float32)
    elif remaining_anchors <= len(unused_candidates):
        # Coverage is a hard invariant. If the corpus has no unused candidate above the
        # soft location threshold, use the nearest unused candidate and record its score.
        available = [index for index in available if index in unused_candidates]
        location_scores = location_embeddings[available] @ location_embeddings[anchor_index]
    else:
        # The cap/coverage invariant is more important than the soft location filter once
        # every minority item has already been used. Choose the nearest available location.
        available = list(available)
        location_scores = location_embeddings[available] @ location_embeddings[anchor_index]
    ranked = sorted(
        zip(available, location_scores.tolist()),
        key=lambda item: (-item[1], item[0]),
    )
    shortlist = ranked[: min(location_top_k, len(ranked))]
    if strategy == "random":
        candidate_index, location_score = rng.choice(shortlist)
        description_score = float(
            description_embeddings[candidate_index] @ description_embeddings[anchor_index]
        )
        return candidate_index, float(location_score), description_score
    scored = [
        (
            candidate_index,
            float(location_score),
            float(description_embeddings[candidate_index] @ description_embeddings[anchor_index]),
        )
        for candidate_index, location_score in shortlist
    ]
    candidate_index, location_score, description_score = min(
        scored, key=lambda item: (item[2], reuse_counts[item[0]], item[0])
    )
    return candidate_index, location_score, description_score


def build_pairs(
    rows: list[dict[str, str]],
    location_embeddings: np.ndarray,
    description_embeddings: np.ndarray,
    output_path: Path,
    model_name_or_path: str,
    seed: int = 42,
    location_top_k: int = 20,
    location_min_similarity: float = 0.1,
    strategy: str = "farthest",
) -> list[dict[str, Any]]:
    if strategy not in {"farthest", "random", "same_group_global_random"}:
        raise ValueError(f"Unsupported pairing strategy: {strategy}")
    rng = random.Random(seed)
    pair_rows: list[dict[str, Any]] = []
    for first_class, second_class in PAIR_GROUPS:
        first = [index for index, row in enumerate(rows) if int(row["label_id"]) == first_class]
        second = [index for index, row in enumerate(rows) if int(row["label_id"]) == second_class]
        anchors, candidates = (first, second) if len(first) >= len(second) else (second, first)
        reuse_cap = math.ceil(len(anchors) / len(candidates))
        reuse_counts: Counter[int] = Counter()
        unused_candidates = set(candidates)
        for anchor_offset, anchor_index in enumerate(anchors):
            candidate_index, location_score, description_score = _choose_candidate(
                anchor_index,
                candidates,
                location_embeddings,
                description_embeddings,
                reuse_counts,
                reuse_cap,
                location_top_k,
                location_min_similarity,
                unused_candidates,
                len(anchors) - anchor_offset,
                rng,
                strategy,
            )
            reuse_counts[candidate_index] += 1
            unused_candidates.discard(candidate_index)
            left_index, right_index = anchor_index, candidate_index
            swapped = rng.random() < 0.5
            if swapped:
                left_index, right_index = right_index, left_index
            left, right = rows[left_index], rows[right_index]
            pair_rows.append(
                {
                    "pair_id": f"pair_{len(pair_rows) + 1:04d}",
                    "group": f"{first_class}-{second_class}",
                    "sample_a_id": left["sample_id"],
                    "label_a": left["label_id"],
                    "sample_b_id": right["sample_id"],
                    "label_b": right["label_id"],
                    "location_similarity": f"{location_score:.8f}",
                    "description_similarity": f"{description_score:.8f}",
                    "candidate_reuse_count": reuse_counts[candidate_index],
                    "candidate_reuse_cap": reuse_cap,
                    "location_min_similarity": location_min_similarity,
                    "swapped": str(swapped).lower(),
                    "strategy": strategy,
                    "seed": seed,
                    "bert_model": model_name_or_path,
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    return pair_rows


def prepare_pairs_from_manifest(
    manifest_path: Path,
    output_path: Path,
    cache_path: Path,
    model_name_or_path: str,
    seed: int,
    location_top_k: int,
    location_min_similarity: float,
    batch_size: int,
    max_length: int,
    strategy: str,
    rebuild_cache: bool,
) -> list[dict[str, Any]]:
    rows = read_csv_rows(manifest_path, split="train")
    location_embeddings, description_embeddings = build_embedding_cache(
        rows,
        model_name_or_path,
        cache_path,
        batch_size=batch_size,
        max_length=max_length,
        rebuild=rebuild_cache,
    )
    return build_pairs(
        rows,
        location_embeddings,
        description_embeddings,
        output_path,
        model_name_or_path,
        seed=seed,
        location_top_k=location_top_k,
        location_min_similarity=location_min_similarity,
        strategy=strategy,
    )
