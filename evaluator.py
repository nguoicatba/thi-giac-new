"""Academic retrieval evaluation for merged local food image datasets."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np

from engine import FeatureExtractor, MODEL_ALIASES
from food_dataset import (
    DEFAULT_DATASET2_ROOT,
    DEFAULT_VINAFOOD21_ROOT,
    FOOD_SPLITS,
    FoodImageDataset,
    load_food_records,
    summarize_records,
)
from indexer import build_faiss_index, create_dataloader, extract_dataset_embeddings


LOGGER = logging.getLogger(__name__)


def recall_at_k(
    neighbor_ids: np.ndarray,
    query_labels: list[str],
    gallery_labels: list[str],
    ks: Iterable[int] = (1, 10, 100),
) -> dict[str, float]:
    """Compute food-class Recall@K while removing query self matches.

    The evaluator searches each query against the same gallery order. The FAISS
    id equal to the query row id is removed before a retrieved item is counted
    as relevant. A result is relevant when its canonical dish label equals the
    query dish label.
    """

    if neighbor_ids.ndim != 2:
        raise ValueError("neighbor_ids must be a 2D array.")
    if neighbor_ids.shape[0] != len(query_labels):
        raise ValueError("Query labels and neighbor rows must have the same length.")

    requested_ks = sorted(set(int(k) for k in ks))
    if not requested_ks or requested_ks[0] < 1:
        raise ValueError("Every K must be >= 1.")

    hits = {k: 0 for k in requested_ks}
    for query_id, query_label in enumerate(query_labels):
        filtered = [
            int(candidate_id)
            for candidate_id in neighbor_ids[query_id]
            if candidate_id >= 0 and int(candidate_id) != query_id
        ]
        for k in requested_ks:
            candidate_labels = [
                gallery_labels[candidate_id]
                for candidate_id in filtered[:k]
                if candidate_id < len(gallery_labels)
            ]
            if any(candidate_label == query_label for candidate_label in candidate_labels):
                hits[k] += 1

    total_queries = max(1, len(query_labels))
    return {f"Recall@{k}": hits[k] / total_queries for k in requested_ks}


def evaluate_food(
    split: str,
    model_name: str,
    device: str | None,
    batch_size: int,
    num_workers: int,
    index_type: str,
    vinafood21_root: Path,
    dataset2_root: Path,
    hnsw_m: int,
    ef_construction: int,
    ef_search: int,
) -> dict[str, float]:
    """Embed merged local food images and compute Recall@1/10/100."""

    records = load_food_records(
        split=split,
        vinafood21_root=vinafood21_root,
        dataset2_root=dataset2_root,
    )
    dataset_summary = summarize_records(records)
    LOGGER.info(
        "Evaluating %s food images across %s canonical classes.",
        dataset_summary["total_images"],
        dataset_summary["canonical_classes"],
    )
    dataset = FoodImageDataset(records)
    dataloader = create_dataloader(dataset, batch_size, num_workers)
    extractor = FeatureExtractor(model_name=model_name, device=device)
    features, metadata = extract_dataset_embeddings(extractor, dataloader)
    index = build_faiss_index(
        features=features,
        index_type=index_type,
        hnsw_m=hnsw_m,
        ef_construction=ef_construction,
        ef_search=ef_search,
    )
    labels = [entry["dish_label"] for entry in metadata]
    _, neighbor_ids = index.search(features, min(101, len(metadata)))
    return recall_at_k(neighbor_ids, labels, labels)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for food retrieval evaluation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=FOOD_SPLITS, default="all")
    parser.add_argument("--model", choices=sorted(MODEL_ALIASES), default="dinov2-large")
    parser.add_argument("--device", default=None, help="Torch device, for example cpu or cuda.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--index-type", choices=("flat", "hnsw"), default="flat")
    parser.add_argument("--vinafood21-root", type=Path, default=DEFAULT_VINAFOOD21_ROOT)
    parser.add_argument("--dataset2-root", type=Path, default=DEFAULT_DATASET2_ROOT)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run local food Recall@K evaluation and print metrics."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    metrics = evaluate_food(
        split=args.split,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        index_type=args.index_type,
        vinafood21_root=args.vinafood21_root,
        dataset2_root=args.dataset2_root,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    )
    print(json.dumps(metrics, indent=2))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        try:
            args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"Unable to write metrics to {args.output_json}.") from exc
        LOGGER.info("Saved metrics to %s.", args.output_json)


if __name__ == "__main__":
    main()

