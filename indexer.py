"""Offline FAISS indexing pipeline for merged local food image datasets."""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from typing import Any, Literal

import faiss
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from engine import FeatureExtractor, MODEL_ALIASES
from food_dataset import (
    DEFAULT_DATASET2_ROOT,
    DEFAULT_VINAFOOD21_ROOT,
    FOOD_SPLITS,
    FoodImageDataset,
    summarize_records,
    load_food_records,
)


LOGGER = logging.getLogger(__name__)
IndexType = Literal["flat", "hnsw"]


def collate_food_batch(
    batch: list[dict[str, Any]],
) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    """Collate local food samples while keeping PIL images as a list."""

    images = [item.pop("image") for item in batch]
    return images, batch


def create_dataloader(
    dataset: FoodImageDataset,
    batch_size: int,
    num_workers: int,
) -> DataLoader[tuple[list[Image.Image], list[dict[str, Any]]]]:
    """Create an ordered DataLoader for batched feature extraction."""

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if num_workers < 0:
        raise ValueError("num_workers must be >= 0.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate_food_batch,
    )


def extract_dataset_embeddings(
    extractor: FeatureExtractor,
    dataloader: DataLoader[tuple[list[Image.Image], list[dict[str, Any]]]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Extract embeddings and FAISS-aligned metadata from a DataLoader."""

    chunks: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []

    for batch_index, (images, records) in enumerate(dataloader, start=1):
        try:
            chunks.append(extractor.extract_numpy(images))
            metadata.extend(records)
        except Exception as exc:
            raise RuntimeError(f"Feature extraction failed at batch {batch_index}.") from exc

        if batch_index % 25 == 0:
            LOGGER.info("Processed %s batches and %s images.", batch_index, len(metadata))

    if not chunks:
        raise ValueError("Cannot build an index from an empty food split.")
    return np.ascontiguousarray(np.concatenate(chunks, axis=0)), metadata


def build_faiss_index(
    features: np.ndarray,
    index_type: IndexType,
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 128,
) -> faiss.Index:
    """Build a cosine-retrieval FAISS index over normalized features."""

    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must have shape (N, D) with N > 0.")
    if features.dtype != np.float32:
        features = features.astype(np.float32)

    dimension = int(features.shape[1])
    if index_type == "flat":
        index = faiss.IndexFlatIP(dimension)
    elif index_type == "hnsw":
        try:
            index = faiss.IndexHNSWFlat(dimension, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        except TypeError:
            index = faiss.index_factory(
                dimension,
                f"HNSW{hnsw_m},Flat",
                faiss.METRIC_INNER_PRODUCT,
            )
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
    else:
        raise ValueError(f"Unsupported index_type '{index_type}'.")

    index.add(np.ascontiguousarray(features))
    return index


def maybe_move_index_to_gpu(index: faiss.Index, use_gpu: bool, gpu_id: int) -> faiss.Index:
    """Move a FAISS index to GPU when the installed build supports it."""

    if not use_gpu:
        return index
    if not hasattr(faiss, "StandardGpuResources"):
        LOGGER.warning("Installed FAISS build has no GPU bindings; keeping index on CPU.")
        return index

    try:
        resources = faiss.StandardGpuResources()
        return faiss.index_cpu_to_gpu(resources, gpu_id, index)
    except Exception as exc:
        LOGGER.warning("FAISS GPU transfer failed; keeping index on CPU: %s", exc)
        return index


def to_cpu_index(index: faiss.Index) -> faiss.Index:
    """Return a CPU FAISS index that can be serialized."""

    if hasattr(faiss, "index_gpu_to_cpu"):
        try:
            return faiss.index_gpu_to_cpu(index)
        except Exception:
            pass
    return index


def artifact_paths(output_dir: Path, model_name: str, split: str, index_type: str) -> tuple[Path, Path]:
    """Build local-food index and metadata paths."""

    artifact_dir = output_dir / "food" / model_name
    return (
        artifact_dir / f"{split}_{index_type}.index",
        artifact_dir / f"{split}_{index_type}_metadata.pkl",
    )


def save_artifacts(
    index: faiss.Index,
    metadata: list[dict[str, Any]],
    index_path: Path,
    metadata_path: Path,
    config: dict[str, Any],
) -> None:
    """Persist a FAISS index and metadata payload to disk."""

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        faiss.write_index(to_cpu_index(index), str(index_path))
        with metadata_path.open("wb") as handle:
            pickle.dump({"entries": metadata, "config": config}, handle)
    except Exception as exc:
        raise RuntimeError("Unable to save FAISS index artifacts.") from exc


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for local food indexing."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=FOOD_SPLITS, default="all")
    parser.add_argument("--model", choices=sorted(MODEL_ALIASES), default="dinov2-large")
    parser.add_argument("--device", default=None, help="Torch device, for example cpu or cuda.")
    parser.add_argument("--index-type", choices=("flat", "hnsw"), default="flat")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--vinafood21-root", type=Path, default=DEFAULT_VINAFOOD21_ROOT)
    parser.add_argument("--dataset2-root", type=Path, default=DEFAULT_DATASET2_ROOT)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--faiss-gpu", action="store_true")
    parser.add_argument("--faiss-gpu-id", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Run local-food DINOv2 extraction and FAISS artifact generation."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    records = load_food_records(
        split=args.split,
        vinafood21_root=args.vinafood21_root,
        dataset2_root=args.dataset2_root,
    )
    dataset_summary = summarize_records(records)
    LOGGER.info(
        "Loaded %s food images across %s canonical classes.",
        dataset_summary["total_images"],
        dataset_summary["canonical_classes"],
    )
    dataset = FoodImageDataset(records)
    dataloader = create_dataloader(dataset, args.batch_size, args.num_workers)
    extractor = FeatureExtractor(model_name=args.model, device=args.device)
    features, metadata = extract_dataset_embeddings(extractor, dataloader)
    index = build_faiss_index(
        features=features,
        index_type=args.index_type,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    )
    index = maybe_move_index_to_gpu(index, args.faiss_gpu, args.faiss_gpu_id)
    index_path, metadata_path = artifact_paths(
        output_dir=args.output_dir,
        model_name=args.model,
        split=args.split,
        index_type=args.index_type,
    )
    save_artifacts(
        index=index,
        metadata=metadata,
        index_path=index_path,
        metadata_path=metadata_path,
        config={
            "dataset_type": "merged_local_food",
            "split": args.split,
            "model": args.model,
            "model_id": extractor.model_id,
            "index_type": args.index_type,
            "vinafood21_root": str(args.vinafood21_root),
            "dataset2_root": str(args.dataset2_root),
            "embedding_dim": int(features.shape[1]),
            "num_vectors": int(features.shape[0]),
            "canonical_classes": dataset_summary["canonical_classes"],
            "duplicate_policy": "retain_all_source_images",
            "hnsw_m": args.hnsw_m,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
        },
    )
    LOGGER.info("Saved %s vectors to %s.", len(metadata), index_path)
    LOGGER.info("Saved metadata to %s.", metadata_path)


if __name__ == "__main__":
    main()

