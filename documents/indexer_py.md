# Tài liệu chi tiết: `indexer.py`

> **Module xây dựng chỉ mục FAISS offline**
> Trích xuất embedding toàn bộ dataset và lưu vào file để dùng trong UI.

---

## 1. Vai trò trong hệ thống

`indexer.py` là script **offline** (chạy một lần, mất nhiều thời gian) để:
1. Nạp toàn bộ ảnh từ dataset
2. Trích xuất DINOv2 embedding cho từng ảnh
3. Xây dựng FAISS index (FlatIP hoặc HNSW)
4. Lưu index + metadata ra file để `app.py` load lên dùng

```
[Dataset trên đĩa] → indexer.py → [FAISS .index + metadata .pkl]
```

---

## 2. Cấu trúc file

```
indexer.py
│
├── Types
│   └── IndexType = Literal["flat", "hnsw"]
│
├── Functions
│   ├── collate_food_batch()         ← Gộp batch cho DataLoader
│   ├── create_dataloader()          ← Tạo PyTorch DataLoader
│   ├── extract_dataset_embeddings() ← Vòng lặp trích xuất embedding
│   ├── build_faiss_index()          ← Xây dựng FAISS index
│   ├── maybe_move_index_to_gpu()    ← Chuyển index sang GPU (tuỳ chọn)
│   ├── to_cpu_index()               ← Chuyển index về CPU trước khi lưu
│   ├── artifact_paths()             ← Sinh đường dẫn file artifact
│   ├── save_artifacts()             ← Lưu index + metadata ra đĩa
│   ├── parse_args()                 ← Xử lý tham số dòng lệnh
│   └── main()                      ← Entry point chính
```

---

## 3. Hàm `collate_food_batch` — Gộp batch tùy chỉnh

```python
def collate_food_batch(
    batch: list[dict[str, Any]]
) -> tuple[list[Image.Image], list[dict[str, Any]]]
```

DataLoader mặc định của PyTorch cố gộp tất cả fields thành Tensor, nhưng PIL Image không thể thành Tensor trực tiếp. Hàm này:
- Tách `"image"` ra khỏi mỗi dict trong batch
- Trả về `(list_of_images, list_of_metadata_dicts)`

```python
# Ví dụ với batch_size=4:
# Input:  [{image: PIL, metadata...}, {image: PIL, metadata...}, ...]
# Output: ([PIL, PIL, PIL, PIL], [{metadata...}, {metadata...}, ...])
```

---

## 4. Hàm `create_dataloader` — Tạo DataLoader

```python
def create_dataloader(
    dataset: FoodImageDataset,
    batch_size: int,
    num_workers: int,
) -> DataLoader
```

Tham số quan trọng:
- **`shuffle=False`**: Giữ nguyên thứ tự của records — quan trọng để FAISS id khớp với metadata index
- **`pin_memory=False`**: Tắt pin memory (tối ưu cho GPU, nhưng gây lỗi với PIL)
- **`collate_fn=collate_food_batch`**: Dùng hàm gộp batch tùy chỉnh

**`num_workers=0`** (khuyến nghị trên Windows): Windows không hỗ trợ fork() cho multiprocessing — dùng `num_workers > 0` có thể gây lỗi hoặc chậm hơn.

---

## 5. Hàm `extract_dataset_embeddings` — Vòng lặp trích xuất

```python
def extract_dataset_embeddings(
    extractor: FeatureExtractor,
    dataloader: DataLoader,
) -> tuple[np.ndarray, list[dict[str, Any]]]
```

**Quy trình:**
```
Với mỗi batch (images, records) trong DataLoader:
    │
    ▼
extractor.extract_numpy(images)
→ numpy array shape (batch_size, D)
    │
    ▼
Thêm vào chunks list
Thêm records vào metadata list
    │
    ▼
Log progress mỗi 25 batches

Cuối cùng:
numpy.concatenate(chunks, axis=0) → (N, D)
```

**Tại sao dùng `chunks` list thay vì preallocate?**
- Không biết trước tổng số ảnh (có thể lỗi đọc file giữa chừng)
- Append vào list rồi concatenate một lần ở cuối hiệu quả hơn

**Tính nhất quán FAISS ↔ metadata:**
- `metadata[i]` tương ứng với vector thứ `i` trong FAISS index
- Khi FAISS trả về id=5, ta tra `metadata[5]` để lấy thông tin ảnh
- Điều này **chỉ đúng** khi `shuffle=False` và records không thay đổi thứ tự

---

## 6. Hàm `build_faiss_index` — Xây dựng FAISS Index

```python
def build_faiss_index(
    features: np.ndarray,   # shape (N, D), float32
    index_type: IndexType,  # "flat" hoặc "hnsw"
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 128,
) -> faiss.Index
```

### Chế độ "flat" — IndexFlatIP

```python
index = faiss.IndexFlatIP(dimension)
index.add(features)
```

- **FlatIP**: Flat (không có cấu trúc thêm) + Inner Product (tích vô hướng)
- Tìm kiếm **brute-force**: so sánh query với **toàn bộ** N vectors
- Đảm bảo **kết quả chính xác 100%** (exact nearest neighbors)
- Độ phức tạp: **O(N × D)** mỗi query
- Phù hợp với **N ≤ 100,000** ảnh

### Chế độ "hnsw" — IndexHNSWFlat

```python
index = faiss.IndexHNSWFlat(dimension, hnsw_m, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 200  # Độ rộng tìm kiếm khi xây đồ thị
index.hnsw.efSearch = 128        # Độ rộng tìm kiếm khi query
index.add(features)
```

**HNSW (Hierarchical Navigable Small World)** là thuật toán ANN (Approximate Nearest Neighbor):
- Xây dựng **đồ thị phân cấp** giữa các điểm trong không gian vector
- Tìm kiếm **theo đường đi trên đồ thị**, không duyệt toàn bộ
- Nhanh hơn Flat **10-100x** nhưng có thể bỏ sót 1-5% nearest neighbors

| Tham số | Ý nghĩa | Tăng → |
|---|---|---|
| `hnsw_m=32` | Số cạnh mỗi node trong đồ thị | Chính xác hơn, RAM nhiều hơn |
| `ef_construction=200` | Độ rộng tìm kiếm khi build | Chính xác hơn, build lâu hơn |
| `ef_search=128` | Độ rộng tìm kiếm khi query | Chính xác hơn, query chậm hơn |

**Lưu ý**: Dùng `faiss.METRIC_INNER_PRODUCT` vì embedding đã L2-normalized → inner product = cosine similarity.

---

## 7. Hàm `artifact_paths` — Đường dẫn file artifact

```python
def artifact_paths(
    output_dir: Path,
    model_name: str,
    split: str,
    index_type: str,
) -> tuple[Path, Path]
```

Sinh đường dẫn có cấu trúc:
```
artifacts/food/<model_name>/<split>_<index_type>.index
artifacts/food/<model_name>/<split>_<index_type>_metadata.pkl
```

Ví dụ:
```
artifacts/food/dinov2-large/all_flat.index
artifacts/food/dinov2-large/all_flat_metadata.pkl
artifacts/food/dinov2-large/all_hnsw.index
artifacts/food/dinov2-large/all_hnsw_metadata.pkl
```

Cấu trúc này cho phép lưu **nhiều cấu hình** mà không ghi đè lên nhau.

---

## 8. Hàm `save_artifacts` — Lưu ra đĩa

```python
def save_artifacts(
    index: faiss.Index,
    metadata: list[dict[str, Any]],
    index_path: Path,
    metadata_path: Path,
    config: dict[str, Any],
) -> None
```

Lưu 2 file:
1. **`.index`** (FAISS native format): `faiss.write_index(index, str(index_path))`
   - Binary format, đọc/ghi nhanh
   - Chứa toàn bộ vector và cấu trúc đồ thị (HNSW)

2. **`_metadata.pkl`** (Python pickle): `pickle.dump({"entries": metadata, "config": config}, handle)`
   - `entries`: list dict, mỗi entry tương ứng với 1 vector trong FAISS
   - `config`: thông tin cấu hình build (model, split, index_type, v.v.)

**Tại sao dùng pickle cho metadata?**
- Đơn giản, native Python
- Hỗ trợ dict/list lồng nhau
- Không cần schema cứng nhắc

---

## 9. Tham số dòng lệnh

```
python indexer.py [options]

--split           {all, train, test}    Mặc định: all
--model           {dinov2-small/base/large/giant}  Mặc định: dinov2-large
--device          {cpu, cuda}           Mặc định: tự động
--index-type      {flat, hnsw}          Mặc định: flat
--batch-size      int                   Mặc định: 8
--num-workers     int                   Mặc định: 0
--output-dir      Path                  Mặc định: artifacts/
--vinafood21-root Path                  Mặc định: archive/VinaFood21
--dataset2-root   Path                  Mặc định: archive (1)/Images
--hnsw-m          int                   Mặc định: 32
--ef-construction int                   Mặc định: 200
--ef-search       int                   Mặc định: 128
--faiss-gpu       flag                  Dùng FAISS GPU build
--faiss-gpu-id    int                   Mặc định: 0
```

---

## 10. Hàm `main` — Luồng thực thi chính

```
parse_args()
    │
    ▼
load_food_records(split, roots)
→ list[FoodRecord]
    │
    ▼
summarize_records() + log thống kê
    │
    ▼
FoodImageDataset(records)
    │
    ▼
create_dataloader(dataset, batch_size, num_workers)
    │
    ▼
FeatureExtractor(model_name, device)
    │
    ▼
extract_dataset_embeddings(extractor, dataloader)
→ (features: ndarray(N,D), metadata: list[dict])
    │
    ▼
build_faiss_index(features, index_type, hnsw params)
→ faiss.Index
    │
    ▼
maybe_move_index_to_gpu()  ← nếu --faiss-gpu
    │
    ▼
artifact_paths(output_dir, model, split, index_type)
    │
    ▼
save_artifacts(index, metadata, paths, config)
    │
    ▼
Log: "Saved N vectors to path"
```

---

## 11. Ước tính thời gian và tài nguyên

| Mô hình | Batch size | GPU | Thời gian (29K ảnh) | RAM GPU |
|---|---|---|---|---|
| dinov2-small | 32 | RTX 3060 | ~5 phút | ~2 GB |
| dinov2-large | 4 | RTX 3060 | ~30 phút | ~6 GB |
| dinov2-large | 4 | CPU only | ~3-4 giờ | N/A |

**Kích thước file artifact (dinov2-large, all split):**
- `all_flat.index` ≈ 29,912 × 1024 × 4 bytes ≈ **120 MB**
- `all_flat_metadata.pkl` ≈ **30-50 MB**
- `all_hnsw.index` ≈ **150-200 MB** (thêm cấu trúc đồ thị)

---

## 12. Ví dụ lệnh thường dùng

```powershell
# Build Flat index với dinov2-large (khuyến nghị cho báo cáo)
.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4

# Build HNSW index cho UI demo nhanh hơn
.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-large `
  --split all `
  --index-type hnsw `
  --batch-size 4 `
  --hnsw-m 32 `
  --ef-construction 200 `
  --ef-search 128

# Nếu muốn test nhanh với model nhỏ hơn
.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-small `
  --split train `
  --index-type flat `
  --batch-size 16
```
