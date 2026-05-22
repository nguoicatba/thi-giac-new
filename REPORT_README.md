# Report README: DINOv2 Vietnamese Food CBIR

This file collects report-ready material for the master's assignment:

> Xay dung he thong truy van anh dua tren noi dung su dung dac trung DINOv2
> va co so du lieu vector FAISS tren tap anh mon an Viet Nam.

Use `README.md` for commands and system operation. Use this file when writing
the Word report, presentation notes, and experiment section.

## 1. Suggested report title

**Xay dung he thong truy van anh mon an Viet Nam dua tren noi dung su dung
dac trung DINOv2 va co so du lieu vector FAISS**

Alternative English title:

**Content-Based Vietnamese Food Image Retrieval with DINOv2 Features and FAISS
Vector Search**

## 2. Problem statement

Content-based image retrieval (CBIR) returns images that are visually relevant
to a query image. Unlike keyword search, CBIR compares visual representations
extracted from the image content. In this project, the query is a food image and
the system returns Top-K visually similar Vietnamese food images from a gallery.

Report-ready paragraph:

> Bai toan dat ra la xay dung mot he thong truy van anh dua tren noi dung cho
> du lieu mon an Viet Nam. Voi mot anh truy van dau vao, he thong can bieu dien
> anh thanh vector dac trung thi giac, tim cac vector gan nhat trong co so du
> lieu anh va tra ve cac anh mon an tuong tu theo thu tu xep hang. Huong tiep
> can nay phu hop trong boi canh ten mon an co the khong duoc cung cap day du,
> trong khi thong tin hinh anh la dau vao truc tiep cua nguoi dung.

## 3. Objectives

1. Build a modular CBIR pipeline for Vietnamese food images.
2. Extract image embeddings with pre-trained DINOv2 models.
3. Use L2-normalized embeddings and FAISS vector search for Top-K retrieval.
4. Compare exact search with `IndexFlatIP` and approximate search with HNSW.
5. Evaluate retrieval quality with `Recall@1`, `Recall@10`, and `Recall@100`.
6. Provide a Streamlit demo for uploaded-image and random-gallery queries.

## 4. Dataset section

### 4.1. Local data sources

The implementation uses two local Vietnamese food image folders:

| Source key in code | Local folder | Split folders |
| --- | --- | --- |
| `vinafood21` | `archive/VinaFood21` | `train`, `test` |
| `vietnamese_food_dataset2` | `archive (1)/Images` | `Train`, `Test` |

VinaFood21 has a local README with the paper citation:

```text
VinaFood21: A Novel Dataset for Evaluating Vietnamese Food Recognition,
RIVF 2021
```

The second local food dataset has no source README or citation file in the
workspace. Confirm its origin before writing a formal citation for it.

### 4.2. Verified statistics

The current statistics were generated from the local folders by:

```powershell
.\.venv\Scripts\python.exe food_report.py
```

| Metric | Value |
| --- | ---: |
| Total retained images after merge policy | 29,912 |
| Canonical dish labels | 49 |
| Unique SHA-256 hashes | 29,708 |
| Exact duplicate hash groups retained | 201 |
| Duplicate files beyond first copy retained | 204 |
| Cross-dataset exact duplicate groups | 112 |
| Duplicate groups with label conflicts | 55 |

| Dataset source | Source split | Images | Classes | Min images/class | Max images/class |
| --- | --- | ---: | ---: | ---: | ---: |
| `vinafood21` | train | 10,044 | 21 | 215 | 910 |
| `vinafood21` | test | 6,682 | 21 | 143 | 607 |
| `vietnamese_food_dataset2` | train | 8,146 | 15 | 249 | 935 |
| `vietnamese_food_dataset2` | test | 5,040 | 30 | 89 | 306 |

Important observation:

> The second local dataset is asymmetric across source splits: `Train` contains
> 15 class folders while `Test` contains 30 class folders. For the main demo
> gallery, the implementation uses `split=all` to make all retained source
> images searchable.

### 4.3. Class merge policy

Raw folder names are converted into canonical dish labels by:

1. Removing accents.
2. Converting to lower case.
3. Replacing separators with `-`.
4. Merging records whose canonical labels are equal.

Examples:

| Raw folder label | Canonical label |
| --- | --- |
| `Banh can` | `banh-can` |
| `banh-can` | `banh-can` |
| `Banh tet` | `banh-tet` |
| `banh-tet` | `banh-tet` |

Canonical labels merged across both sources:

```text
banh-can
banh-tet
```

Project policy selected for this assignment:

> If dish labels overlap after canonicalization, all images are kept and merged
> into the same retrieval class. Exact duplicate files are also retained, while
> SHA-256 is saved in metadata for duplicate analysis.

### 4.4. 49 canonical food classes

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

### 4.5. Report-ready dataset paragraph

> Du lieu thuc nghiem duoc tong hop tu hai nguon anh mon an Viet Nam local.
> Nguon thu nhat la VinaFood21 voi 21 lop mon an va cac thu muc train/test
> da duoc cung cap san. Nguon thu hai co cau truc thu muc `Train/Test` theo
> ten mon an, trong do ban local hien tai co 15 lop trong `Train` va 30 lop
> trong `Test`. Sau khi quet du lieu, chuan hoa nhan mon an ve dang canonical
> khong dau va gop cac nhan trung nhau, he thong thu duoc 29.912 anh thuoc 49
> lop mon an. Hai nhan xuat hien o ca hai nguon va duoc gop truc tiep la
> `banh-can` va `banh-tet`.

### 4.6. Report-ready duplicate paragraph

> Qua kiem tra SHA-256, tap du lieu sau khi gop co 29.708 hash duy nhat va
> 201 nhom anh trung exact, tuong ung 204 file duplicate vuot qua ban dau
> tien. Theo chinh sach du lieu cua bai tap, cac anh nay van duoc giu lai de
> bao toan day du du lieu cua hai nguon, dong thoi gia tri SHA-256 va metadata
> nguon anh duoc luu de phuc vu phan tich. Chinh sach nay can duoc neu ro khi
> bao cao ket qua retrieval, vi ban sao duplicate co the lam mot so truy van
> trong danh gia same-gallery de hon sau khi da loai self-match.

## 5. System architecture

```mermaid
flowchart LR
    A["Food folders"] --> B["Food dataset loader"]
    B --> C["Canonical label merge"]
    C --> D["FoodImageDataset and DataLoader"]
    D --> E["DINOv2 FeatureExtractor"]
    E --> F["L2-normalized embedding"]
    F --> G["FAISS index"]
    G --> H["Streamlit Top-K retrieval"]
    F --> I["Recall@K evaluator"]
```

### 5.1. Module roles

| Module | Responsibility |
| --- | --- |
| `food_dataset.py` | Scan local folders, normalize labels, keep metadata and SHA-256. |
| `engine.py` | Preprocess images and extract normalized DINOv2 embeddings. |
| `indexer.py` | Batch extraction and FAISS artifact construction. |
| `evaluator.py` | Retrieval metric computation with self-match removal. |
| `app.py` | Interactive Streamlit retrieval demo. |
| `food_report.py` | Dataset statistics for report and audit. |

### 5.2. Report-ready architecture paragraph

> He thong duoc thiet ke theo kien truc module hoa. Khoi du lieu local chiu
> trach nhiem quet hai nguon anh, chuan hoa nhan va tao metadata. Khoi Feature
> Engine su dung DINOv2 de trich xuat vector dac trung cho tung anh. Khoi
> Offline Indexing xu ly anh theo batch va xay dung chi muc FAISS. Khoi
> Evaluation tinh cac chi so Recall@K theo nhan mon an canonical. Cuoi cung,
> giao dien Streamlit cho phep nguoi dung tai anh truy van hoac chon ngau
> nhien mot anh trong gallery de quan sat ket qua Top-K.

## 6. Feature extraction method

### 6.1. DINOv2

DINOv2 is used as a pre-trained visual representation model. The project
supports:

```text
dinov2-small
dinov2-base
dinov2-large
dinov2-giant
```

Main experiment setting in the current README:

```text
dinov2-large
```

### 6.2. Image preprocessing

For each image:

1. Correct EXIF orientation and convert to RGB.
2. Resize while preserving aspect ratio.
3. Center crop to the model input size.
4. Rescale pixel values.
5. Normalize channels with checkpoint image processor statistics.

### 6.3. Embedding construction

The final CLS token is used as the global image descriptor. L2 normalization is
applied:

\[
\hat{x} = \frac{x}{\|x\|_2}
\]

For normalized vectors, inner product can be used as cosine similarity:

\[
\operatorname{cos}(x, y) = \hat{x}^{T}\hat{y}
\]

Report-ready paragraph:

> Moi anh sau tien xu ly duoc dua qua mo hinh DINOv2. Dac trung toan cuc cua
> anh duoc lay tu CLS token o dau ra cuoi cua Vision Transformer. Vector nay
> sau do duoc chuan hoa L2. Nho phep chuan hoa nay, phep inner product trong
> FAISS co the duoc dien giai nhu cosine similarity giua cac vector anh.

## 7. FAISS retrieval method

### 7.1. Exact search

`IndexFlatIP` performs exact inner-product search over every indexed vector.
Use it as the primary reference index for quality experiments.

### 7.2. Approximate search

HNSW builds a graph index to accelerate nearest-neighbor search. It introduces
a speed/quality tradeoff controlled by:

| Parameter | Meaning |
| --- | --- |
| `M` | Graph connectivity. |
| `efConstruction` | Construction search breadth. |
| `efSearch` | Query search breadth. |

Report-ready paragraph:

> Hai cau truc chi muc duoc khao sat. `IndexFlatIP` duyet chinh xac tren toan
> bo vector da danh chi muc va duoc dung lam moc so sanh chat luong. HNSW la
> phuong phap truy van gan dung dua tren do thi, cho phep tang toc truy van
> bang cach danh doi mot phan chi phi tim kiem va do chinh xac xep hang.

## 8. Retrieval pipeline

### 8.1. Offline indexing

```mermaid
flowchart TD
    A["Merged food images"] --> B["DataLoader batches"]
    B --> C["DINOv2 embeddings"]
    C --> D["L2 normalization"]
    D --> E["FAISS IndexFlatIP or HNSW"]
    E --> F[".index artifact"]
    B --> G["FAISS aligned metadata"]
    G --> H[".pkl artifact"]
```

### 8.2. Online query

```mermaid
flowchart LR
    A["Query image"] --> B["DINOv2 embedding"]
    B --> C["FAISS Top-K search"]
    D["Saved metadata"] --> E["Result rendering"]
    C --> E
    E --> F["Dish label, source, similarity, distance"]
```

Report-ready paragraph:

> Pipeline duoc tach thanh hai pha. Trong pha offline, tat ca anh gallery duoc
> trich xuat dac trung theo batch, tao thanh ma tran embedding va danh chi muc
> bang FAISS. Trong pha online, chi anh truy van moi can duoc dua qua DINOv2;
> vector query sau do duoc FAISS so sanh voi gallery va tra ve Top-K anh co do
> tuong dong cao nhat cung metadata hien thi.

## 9. Evaluation protocol

### 9.1. Relevance rule

The current evaluator treats a result as relevant if:

```text
query.dish_label == result.dish_label
```

### 9.2. Self-match removal

When the query is evaluated against the same selected gallery records, the image
itself is removed before Recall is computed. This avoids reporting the trivial
nearest neighbor of an image to itself.

### 9.3. Recall@K

For each query, Recall@K equals success if at least one relevant result appears
in the first K ranked results:

\[
\operatorname{Recall@K} =
\frac{\text{number of queries with at least one relevant image in Top-K}}
{\text{number of queries}}
\]

Reported K values:

```text
K = 1, 10, 100
```

Report-ready paragraph:

> Chat luong truy van duoc danh gia bang Recall@K voi K lan luot bang 1, 10
> va 100. Mot ket qua duoc xem la lien quan neu no co cung nhan mon an
> canonical voi anh query. Do query va gallery co the lay tu cung tap anh,
> self-match duoc loai bo truoc khi kiem tra Top-K de tranh ket qua danh gia
> bi tang ao do anh truy van tu khop voi chinh no.

## 10. Experiment plan

### 10.1. Recommended comparisons

| Experiment | Model | Index | Metrics |
| --- | --- | --- | --- |
| Baseline quality | DINOv2-small | FlatIP | Recall@1/10/100 |
| Stronger feature | DINOv2-large | FlatIP | Recall@1/10/100 |
| Speed demo | DINOv2-large | HNSW | Recall@1/10/100, latency |
| Optional heavy model | DINOv2-giant | FlatIP/HNSW | Recall and runtime if resources allow |

### 10.2. Result table template

| Model | Embedding dim | FAISS index | Gallery images | Recall@1 | Recall@10 | Recall@100 | Indexing time | Query latency |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv2-small | fill | FlatIP | 29,912 | fill | fill | fill | fill | fill |
| DINOv2-large | fill | FlatIP | 29,912 | fill | fill | fill | fill | fill |
| DINOv2-large | fill | HNSW | 29,912 | fill | fill | fill | fill | fill |

### 10.3. Qualitative analysis checklist

- Show query image and Top-K retrieved images.
- Include successful queries from visually distinctive dishes.
- Include failure cases where food appearance overlaps.
- Discuss background clutter, plating, viewpoint, color similarity, and label
  ambiguity.

## 11. Implementation notes

### 11.1. GPU use

The implemented code automatically uses CUDA for DINOv2 when PyTorch detects a
GPU and `--device cpu` is not provided. FAISS uses CPU in the default
requirements because `faiss-cpu` is installed.

### 11.2. Saved artifacts

Example artifact names:

```text
artifacts/food/dinov2-large/all_flat.index
artifacts/food/dinov2-large/all_flat_metadata.pkl
```

Metadata stores:

```text
image_id
image_path
source_dataset
source_split
source_label
dish_label
sha256
dataset_index
```

## 12. Limitations

1. DINOv2 is used as a frozen pre-trained feature extractor without food-domain fine-tuning.
2. A global CLS embedding may miss local fine-grained details.
3. Food dishes may share shape, color, garnish, and plating patterns.
4. The merge policy retains exact duplicate files, which can influence
   same-gallery Recall.
5. The second local dataset source citation must be confirmed before final
   submission.

Report-ready paragraph:

> He thong hien tai su dung dac trung global tu mo hinh tien huan luyen va
> chua tinh chinh tren mien du lieu mon an. Do do, cac mon co hinh dang, mau
> sac hoac cach bay tri gan nhau co the bi nham lan. Ngoai ra, chinh sach giu
> anh duplicate exact giup bao toan du lieu gop nhung can duoc xem la mot yeu
> to anh huong toi danh gia same-gallery.

## 13. Future work

1. Fine-tune embeddings with food retrieval or metric-learning objectives.
2. Use a clean held-out query/gallery split without exact duplicates across
   splits.
3. Add mAP@K and Precision@K.
4. Add reranking or local descriptors for fine-grained dish details.
5. Use FAISS GPU or larger-scale ANN indexes for larger galleries.
6. Extend to image-text food search with menu names or ingredient text.

## 14. Suggested Word report structure

1. Introduction
2. Theoretical background
   - CBIR
   - Vision Transformer and DINOv2
   - Cosine similarity and L2 normalization
   - FAISS, FlatIP, HNSW
3. Dataset
   - VinaFood21
   - Second local food dataset
   - Merge policy
   - Dataset statistics and duplicate audit
4. System architecture
5. Implementation
   - Feature engine
   - Offline indexing
   - Evaluation
   - Streamlit UI
6. Experiments and results
7. Discussion
8. Conclusion and future work
9. References

## 15. Reference checklist

Include references for:

1. VinaFood21 paper.
2. Confirmed source of the second local food dataset.
3. DINOv2 paper.
4. FAISS paper.
5. Hugging Face Transformers documentation or model cards used for DINOv2.

