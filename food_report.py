"""Generate report-ready statistics for the merged local food datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from food_dataset import (
    DEFAULT_DATASET2_ROOT,
    DEFAULT_VINAFOOD21_ROOT,
    load_food_records,
    summarize_records,
)


def markdown_report(summary: dict[str, Any]) -> str:
    """Render merged food dataset statistics as Markdown."""

    rows = [
        "# Merged Vietnamese Food Dataset Report",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Raw indexed images | {summary['total_images']:,} |",
        f"| Canonical dish labels | {summary['canonical_classes']:,} |",
        f"| Exact unique SHA-256 hashes | {summary['exact_unique_hashes']:,} |",
        f"| Exact duplicate hash groups retained | {summary['exact_duplicate_hash_groups']:,} |",
        f"| Duplicate files beyond first copy retained | {summary['exact_duplicate_files_beyond_first']:,} |",
        f"| Cross-dataset exact duplicate groups | {summary['cross_dataset_exact_duplicate_groups']:,} |",
        f"| Duplicate groups with label conflicts | {summary['label_conflict_duplicate_groups']:,} |",
        "",
        "## Source Splits",
        "",
        "| Source | Source split | Images | Classes | Min/class | Max/class |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for source_row in summary["source_rows"]:
        rows.append(
            f"| {source_row['source_dataset']} | {source_row['source_split']} | "
            f"{source_row['images']:,} | {source_row['classes']:,} | "
            f"{source_row['min_images_per_class']:,} | "
            f"{source_row['max_images_per_class']:,} |"
        )

    rows.extend(
        [
            "",
            "## Merge Policy",
            "",
            "- Folder labels are normalized to no-accent lower-case slugs.",
            "- Classes with the same canonical label are merged and all source images are retained.",
            "- Exact duplicate image files are not removed; SHA-256 is stored in metadata for analysis.",
            "- Relevance for retrieval evaluation is equality of canonical dish label after self-match removal.",
            "",
            "## Canonical labels merged across both sources",
            "",
            ", ".join(summary["merged_labels_across_sources"]) or "None",
            "",
        ]
    )
    return "\n".join(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the food dataset report."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vinafood21-root", type=Path, default=DEFAULT_VINAFOOD21_ROOT)
    parser.add_argument("--dataset2-root", type=Path, default=DEFAULT_DATASET2_ROOT)
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/food_dataset_report.json"))
    parser.add_argument("--output-md", type=Path, default=Path("FOOD_DATASET_REPORT.md"))
    return parser.parse_args()


def main() -> None:
    """Write JSON and Markdown statistics for the merged food datasets."""

    args = parse_args()
    records = load_food_records(
        split="all",
        vinafood21_root=args.vinafood21_root,
        dataset2_root=args.dataset2_root,
    )
    summary = summarize_records(records)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

