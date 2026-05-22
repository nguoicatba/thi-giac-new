# Merged Vietnamese Food Dataset Report

## Summary

| Metric | Value |
| --- | ---: |
| Raw indexed images | 29,912 |
| Canonical dish labels | 49 |
| Exact unique SHA-256 hashes | 29,708 |
| Exact duplicate hash groups retained | 201 |
| Duplicate files beyond first copy retained | 204 |
| Cross-dataset exact duplicate groups | 112 |
| Duplicate groups with label conflicts | 55 |

## Source Splits

| Source | Source split | Images | Classes | Min/class | Max/class |
| --- | --- | ---: | ---: | ---: | ---: |
| vietnamese_food_dataset2 | test | 5,040 | 30 | 89 | 306 |
| vietnamese_food_dataset2 | train | 8,146 | 15 | 249 | 935 |
| vinafood21 | test | 6,682 | 21 | 143 | 607 |
| vinafood21 | train | 10,044 | 21 | 215 | 910 |

## Merge Policy

- Folder labels are normalized to no-accent lower-case slugs.
- Classes with the same canonical label are merged and all source images are retained.
- Exact duplicate image files are not removed; SHA-256 is stored in metadata for analysis.
- Relevance for retrieval evaluation is equality of canonical dish label after self-match removal.

## Canonical labels merged across both sources

banh-can, banh-tet
