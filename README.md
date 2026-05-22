# DINOv2 Vietnamese Food CBIR

This project builds a modular content-based image retrieval system for two local
Vietnamese food image datasets with DINOv2 embeddings and FAISS vector search.
The current pipeline uses merged local food records.

## Directory tree

```text
.
|-- .streamlit/config.toml
|-- app.py
|-- engine.py
|-- evaluator.py
|-- food_dataset.py
|-- food_report.py
|-- indexer.py
|-- FOOD_DATASET_REPORT.md
|-- README.md
|-- REPORT_README.md
|-- REPORT_OUTLINE.md
|-- requirements.txt
|-- archive/
|   `-- VinaFood21/
|       |-- train/
|       `-- test/
|-- archive (1)/
|   `-- Images/
|       |-- Train/
|       `-- Test/
`-- artifacts/
    `-- food/
        `-- <model>/
            |-- <split>_<index>.index
            `-- <split>_<index>_metadata.pkl
```

## Dataset policy

The two local roots are:

```text
archive/VinaFood21
archive (1)/Images
```

`food_dataset.py` scans both roots and converts each raw folder name into a
canonical no-accent lower-case slug. Classes with the same canonical label are
merged and **all images are retained**. In the current local data, the clear
cross-source canonical merges are:

```text
banh-can
banh-tet
```

Exact duplicate files are also retained by policy. Each metadata entry stores a
SHA-256 hash, source dataset, source split, raw folder label, canonical dish
label, and absolute image path so duplicate audits remain reportable.

## Dataset summary

The statistics below come from `food_report.py` on the current local folders.

| Metric | Value |
| --- | ---: |
| Total retained images | 29,912 |
| Canonical food classes | 49 |
| Unique SHA-256 hashes | 29,708 |
| Exact duplicate hash groups retained | 201 |
| Duplicate files beyond first copy retained | 204 |
| Cross-dataset exact duplicate groups | 112 |
| Duplicate groups with label conflicts | 55 |

| Source | Source split | Images | Classes | Min/class | Max/class |
| --- | --- | ---: | ---: | ---: | ---: |
| `vinafood21` | train | 10,044 | 21 | 215 | 910 |
| `vinafood21` | test | 6,682 | 21 | 143 | 607 |
| `vietnamese_food_dataset2` | train | 8,146 | 15 | 249 | 935 |
| `vietnamese_food_dataset2` | test | 5,040 | 30 | 89 | 306 |

The second local dataset has 15 class folders in `Train` and 30 class folders
in `Test`. For the main demo gallery, use `--split all` so every retained image
from both sources is searchable.

## Food classes

The merged retrieval label space contains these 49 canonical dish labels:

```text
banh-beo
banh-bot-loc
banh-can
banh-canh
banh-chung
banh-cuon
banh-duc
banh-gio
banh-hoi
banh-khot
banh-mi
banh-mi-chao
banh-pia
banh-tet
banh-trang-nuong
banh-trang-tron
banh-u
banh-uot
banh-xeo
bap-nuong
bo-kho
bo-la-lot
bot-chien
bun-bo-hue
bun-dau-mam-tom
bun-mam
bun-rieu
bun-thit-nuong
ca-kho-to
ca-ri
canh-chua
canh-kho-qua
canh-khoai-mo
cao-lau
chao-long
com-tam
ga-nuong
goi-cuon
goi-ga
ha-cao
hoanh-thanh-nuoc
hu-tieu
mi-quang
nem-chua
pha-lau
pho
tau-hu
thit-kho-trung
xoi-xeo
```

## End-to-end pipeline

```mermaid
flowchart LR
    A["VinaFood21 folders"] --> C["Food dataset scan"]
    B["Second food folders"] --> C
    C --> D["Canonical dish labels"]
    D --> E["Merged food records and metadata"]
    E --> F["DINOv2 preprocessing"]
    F --> G["CLS embedding + L2 normalization"]
    G --> H["FAISS FlatIP or HNSW index"]
    H --> I["Streamlit Top-K retrieval"]
    G --> J["Recall@K evaluation"]
```

The system executes the following concrete steps:

1. Scan the two local folder trees and keep every image file under the selected source split.
2. Convert raw folder labels to canonical no-accent slugs, then merge records whose canonical label is equal.
3. Compute SHA-256 for every image. Duplicate images remain in the records and are tracked in metadata.
4. Load images through `FoodImageDataset` and batch them with a PyTorch `DataLoader`.
5. Resize, center crop, normalize, and encode images with DINOv2.
6. Use the final DINOv2 CLS token as a global image descriptor and L2-normalize it.
7. Build FAISS over normalized vectors with exact `IndexFlatIP` or approximate HNSW.
8. Save the FAISS `.index` file and FAISS-id-aligned metadata `.pkl`.
9. Use the saved artifacts in the Streamlit UI or compute Recall@K in the evaluator.

## Retrieval flow

For an uploaded or random gallery query:

1. The query image is preprocessed by the same `FeatureExtractor`.
2. DINOv2 emits one normalized query embedding.
3. FAISS returns Top-K vector ids and inner-product similarity scores.
4. Metadata resolves each vector id to its image path, canonical dish label,
   raw source label, source dataset, and source split.
5. The UI displays food images with similarity and cosine-style distance
   `1 - similarity`.

## Evaluation flow

`evaluator.py` searches each selected food image against the same selected
gallery records. Relevance is:

```text
query.dish_label == result.dish_label
```

The evaluator removes the FAISS self-match before computing:

```text
Recall@1
Recall@10
Recall@100
```

Because the current merge policy retains exact duplicate image files, a duplicate
copy can still appear as a relevant result after self-match removal. Report that
policy with any same-gallery metric.

## Modules

`engine.py` defines `FeatureExtractor`. It loads `facebook/dinov2-small`,
`facebook/dinov2-base`, `facebook/dinov2-large`, or `facebook/dinov2-giant`,
performs resize, center crop, RGB conversion, normalization, extracts the final
CLS token, and L2-normalizes each embedding.

`food_dataset.py` scans local images, merges duplicate canonical dish labels,
loads PIL images for PyTorch, keeps source metadata, and summarizes dataset
statistics.

`indexer.py` extracts DINOv2 features in batches and saves either an exact
`IndexFlatIP` index or an approximate HNSW index under `artifacts/food`.

`evaluator.py` reports `Recall@1`, `Recall@10`, and `Recall@100`. A retrieval is
relevant when the result canonical dish label equals the query dish label. When
queries and gallery use the same records, the evaluator removes the FAISS
self-match before computing Recall.

`app.py` loads a pre-built food index and supports uploaded images or random
gallery images. Result cards show dish label, source dataset, raw source label,
 distance, and similarity.

## Environment

PowerShell setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch feature extraction selects CUDA automatically when available. Pass
`--device cpu` to force CPU. `requirements.txt` installs `faiss-cpu`; the
optional `--faiss-gpu` flag needs a compatible FAISS GPU build.

## Generate dataset statistics

```powershell
.\.venv\Scripts\python.exe food_report.py
```

Outputs:

```text
FOOD_DATASET_REPORT.md
artifacts/food_dataset_report.json
```

For report-writing material, use:

```text
REPORT_README.md
FOOD_DATASET_REPORT.md
```

## Build food gallery indexes

Build one gallery over every retained image from both datasets:

```powershell
.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4
```

Build an HNSW demo index:

```powershell
.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-large `
  --split all `
  --index-type hnsw `
  --batch-size 4 `
  --hnsw-m 32 `
  --ef-construction 200 `
  --ef-search 128
```

The default `split=all` uses both source `train` and source `test` folders
because the second dataset has more classes in its Test folder than in Train.
`--split train` and `--split test` remain available for controlled experiments.

Artifact names include the model, selected split, and FAISS backend:

```text
artifacts/food/dinov2-large/all_flat.index
artifacts/food/dinov2-large/all_flat_metadata.pkl
artifacts/food/dinov2-large/all_hnsw.index
artifacts/food/dinov2-large/all_hnsw_metadata.pkl
```

## Evaluate Recall@K

```powershell
.\.venv\Scripts\python.exe evaluator.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4 `
  --output-json artifacts/food/dinov2-large/all_flat_metrics.json
```

Because the current merge policy retains exact duplicate image files, duplicate
copies can make same-gallery Recall easier for some queries. State this policy
when reporting the metric.

## Run the UI

Build the selected gallery artifact first, then run:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The bundled Streamlit config disables file watching for the demo process to
avoid noisy Transformers lazy-import warnings. Restart Streamlit after Python
code edits.

## Recommended run order

```powershell
.\.venv\Scripts\python.exe food_report.py

.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4

.\.venv\Scripts\python.exe evaluator.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4 `
  --output-json artifacts/food/dinov2-large/all_flat_metrics.json

.\.venv\Scripts\streamlit.exe run app.py
```

## Technical parameters

| Parameter | Meaning |
| --- | --- |
| `--split all` | Merge all retained images from both local source splits. |
| `--batch-size` | DINOv2 forward-pass batch size. Start small for `large` and `giant`. |
| `--index-type flat` | Exact inner-product search over L2-normalized embeddings. |
| `--index-type hnsw` | Approximate graph search for faster demo retrieval. |
| `--hnsw-m` | HNSW graph connectivity parameter. |
| `--ef-construction` | HNSW construction search breadth. |
| `--ef-search` | HNSW query search breadth. |
#   t h i - g i a c - n e w  
 