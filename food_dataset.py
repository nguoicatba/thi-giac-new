"""Local Vietnamese food dataset utilities for DINOv2 retrieval."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
DEFAULT_VINAFOOD21_ROOT = Path("VinaFood21")
DEFAULT_DATASET2_ROOT = Path("Images")
FOOD_SPLITS = ("all", "train", "test")


@dataclass(frozen=True)
class FoodRecord:
    """One image record from a local Vietnamese food dataset.

    Attributes:
        image_id: Stable id derived from source dataset and relative path.
        image_path: Absolute path to the image file.
        source_dataset: Dataset source key.
        source_split: Normalized source split, either ``train`` or ``test``.
        source_label: Folder label exactly as provided by the source dataset.
        dish_label: Canonical no-accent, lower-case label used for retrieval.
        sha256: Exact file hash used to audit duplicate images.
    """

    image_id: str
    image_path: Path
    source_dataset: str
    source_split: str
    source_label: str
    dish_label: str
    sha256: str

    def metadata(self, dataset_index: int) -> dict[str, Any]:
        """Return FAISS-aligned metadata for one image record."""

        return {
            "dataset_index": dataset_index,
            "image_id": self.image_id,
            "image_path": str(self.image_path),
            "source_dataset": self.source_dataset,
            "source_split": self.source_split,
            "source_label": self.source_label,
            "dish_label": self.dish_label,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class FoodSource:
    """Folder layout description for one local food image source."""

    name: str
    root: Path
    split_dirs: dict[str, str]


def canonicalize_label(label: str) -> str:
    """Normalize a source dish name into a canonical retrieval label.

    Args:
        label: Raw folder label such as ``Banh can`` or ``banh-can``.

    Returns:
        Lower-case no-accent slug. Source labels with the same slug are merged
        into one retrieval class.
    """

    no_accents = unicodedata.normalize("NFKD", label)
    ascii_text = no_accents.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")


def sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest for an image file."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise RuntimeError(f"Unable to hash image file '{path}'.") from exc
    return digest.hexdigest()


def local_food_sources(
    vinafood21_root: Path = DEFAULT_VINAFOOD21_ROOT,
    dataset2_root: Path = DEFAULT_DATASET2_ROOT,
) -> tuple[FoodSource, FoodSource]:
    """Return the two local dataset layouts used by this project."""

    return (
        FoodSource(
            name="vinafood21",
            root=vinafood21_root,
            split_dirs={"train": "train", "test": "test"},
        ),
        FoodSource(
            name="vietnamese_food_dataset2",
            root=dataset2_root,
            split_dirs={"train": "Train", "test": "Test"},
        ),
    )


def load_food_records(
    split: str = "all",
    vinafood21_root: Path = DEFAULT_VINAFOOD21_ROOT,
    dataset2_root: Path = DEFAULT_DATASET2_ROOT,
) -> list[FoodRecord]:
    """Scan and merge the two local food datasets into image records.

    Images from classes with the same canonical label are retained and merged
    into one retrieval class. Exact duplicate files are intentionally retained
    because the project policy keeps all source images while recording SHA-256
    hashes for later reporting.

    Args:
        split: ``all``, ``train``, or ``test`` over normalized source splits.
        vinafood21_root: Local VinaFood21 root containing ``train`` and
            ``test`` folders.
        dataset2_root: Local second food dataset root containing ``Train`` and
            ``Test`` folders.

    Returns:
        Deterministically ordered local food records.
    """

    if split not in FOOD_SPLITS:
        raise ValueError(f"Unsupported food split '{split}'. Expected {FOOD_SPLITS}.")

    records: list[FoodRecord] = []
    for source in local_food_sources(vinafood21_root, dataset2_root):
        if not source.root.exists():
            raise FileNotFoundError(f"Missing local food dataset root: {source.root}.")

        for normalized_split, split_dir_name in source.split_dirs.items():
            if split != "all" and split != normalized_split:
                continue
            split_dir = source.root / split_dir_name
            if not split_dir.exists():
                raise FileNotFoundError(f"Missing split directory: {split_dir}.")

            for label_dir in sorted(
                (path for path in split_dir.iterdir() if path.is_dir()),
                key=lambda path: path.name.lower(),
            ):
                for image_path in sorted(label_dir.rglob("*")):
                    if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                        continue
                    absolute_path = image_path.resolve()
                    relative_path = image_path.relative_to(source.root).as_posix()
                    records.append(
                        FoodRecord(
                            image_id=f"{source.name}:{relative_path}",
                            image_path=absolute_path,
                            source_dataset=source.name,
                            source_split=normalized_split,
                            source_label=label_dir.name,
                            dish_label=canonicalize_label(label_dir.name),
                            sha256=sha256_file(absolute_path),
                        )
                    )

    if not records:
        raise ValueError("No local food images were found for the requested split.")
    return records


class FoodImageDataset(Dataset[dict[str, Any]]):
    """Torch dataset that loads local food images and retrieval metadata."""

    def __init__(self, records: list[FoodRecord]) -> None:
        self.records = records

    def __len__(self) -> int:
        """Return the number of local food images."""

        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one image and aligned metadata entry."""

        record = self.records[index]
        try:
            with Image.open(record.image_path) as image:
                rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Unable to read image '{record.image_path}'.") from exc

        return {"image": rgb_image, **record.metadata(index)}


def label_counts(records: Iterable[FoodRecord]) -> Counter[str]:
    """Count canonical dish labels in a record collection."""

    return Counter(record.dish_label for record in records)


def summarize_records(records: list[FoodRecord]) -> dict[str, Any]:
    """Build report-ready statistics for merged local food records."""

    by_source_split: dict[tuple[str, str], list[FoodRecord]] = defaultdict(list)
    by_hash: dict[str, list[FoodRecord]] = defaultdict(list)
    labels_by_source: dict[str, set[str]] = defaultdict(set)

    for record in records:
        by_source_split[(record.source_dataset, record.source_split)].append(record)
        by_hash[record.sha256].append(record)
        labels_by_source[record.source_dataset].add(record.dish_label)

    duplicate_groups = [group for group in by_hash.values() if len(group) > 1]
    label_conflict_groups = [
        group for group in duplicate_groups if len({record.dish_label for record in group}) > 1
    ]
    cross_dataset_groups = [
        group for group in duplicate_groups if len({record.source_dataset for record in group}) > 1
    ]
    source_rows = []
    for (source_dataset, source_split), source_records in sorted(by_source_split.items()):
        counts = label_counts(source_records)
        source_rows.append(
            {
                "source_dataset": source_dataset,
                "source_split": source_split,
                "images": len(source_records),
                "classes": len(counts),
                "min_images_per_class": min(counts.values()),
                "max_images_per_class": max(counts.values()),
            }
        )

    source_label_sets = list(labels_by_source.values())
    merged_labels = sorted(set.intersection(*source_label_sets)) if source_label_sets else []
    return {
        "total_images": len(records),
        "canonical_classes": len(label_counts(records)),
        "source_rows": source_rows,
        "merged_labels_across_sources": merged_labels,
        "exact_unique_hashes": len(by_hash),
        "exact_duplicate_hash_groups": len(duplicate_groups),
        "exact_duplicate_files_beyond_first": sum(len(group) - 1 for group in duplicate_groups),
        "cross_dataset_exact_duplicate_groups": len(cross_dataset_groups),
        "label_conflict_duplicate_groups": len(label_conflict_groups),
    }


def open_record_image(entry: dict[str, Any]) -> Image.Image:
    """Open a metadata entry image for display or query use."""

    path = Path(str(entry["image_path"]))
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Unable to open indexed image '{path}'.") from exc

