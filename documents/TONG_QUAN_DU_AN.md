# Tổng Quan Dự Án: DINOv2 Vietnamese Food CBIR

> **Hệ thống Tìm kiếm Ảnh Món Ăn Việt Nam dựa trên Nội dung (Content-Based Image Retrieval)**
> Sử dụng DINOv2 + FAISS + Streamlit

---

## 1. Mục tiêu dự án

Xây dựng hệ thống **CBIR (Content-Based Image Retrieval)** — tìm kiếm ảnh dựa trên nội dung hình ảnh — cho món ăn Việt Nam. Khi người dùng tải lên (hoặc chọn ngẫu nhiên) một ảnh món ăn, hệ thống sẽ trả về danh sách K ảnh tương đồng nhất từ kho dữ liệu.

---

## 2. Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────────────┐
│                          DỮ LIỆU ĐẦU VÀO                           │
│                                                                     │
│   archive/VinaFood21/          archive (1)/Images/                  │
│   ├── train/                   ├── Train/                           │
│   │   ├── Banh_can/            │   ├── banh can/                    │
│   │   ├── Pho/                 │   ├── pho/                         │
│   │   └── ...                  │   └── ...                          │
│   └── test/                    └── Test/                            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     food_dataset.py                                 │
│  • Quét cây thư mục của 2 dataset                                   │
│  • Chuẩn hóa nhãn: "Bánh Cần" → "banh-can" (bỏ dấu, viết thường)   │
│  • Ghép các lớp cùng nhãn canonical từ cả 2 nguồn                  │
│  • Tính SHA-256 để theo dõi ảnh trùng lặp                           │
│  • Xuất ra: list[FoodRecord]                                        │
└─────────────────────────────────────────────────────────────────────┘
                            │
              ┌─────────────┴──────────────┐
              ▼                            ▼
┌─────────────────────┐      ┌─────────────────────────────┐
│   food_report.py    │      │        indexer.py            │
│                     │      │                              │
│ Thống kê dataset:   │      │ 1. Tạo FoodImageDataset      │
│ • Tổng số ảnh       │      │ 2. DataLoader (batch)        │
│ • Số lớp canonical  │      │ 3. Gọi FeatureExtractor      │
│ • Ảnh trùng lặp     │      │ 4. Trích xuất embedding      │
│ • Xuất REPORT.md    │      │ 5. Xây FAISS index           │
│   + JSON            │      │ 6. Lưu .index + metadata.pkl │
└─────────────────────┘      └─────────────────────────────┘
                                          │ dùng
                                          ▼
                             ┌─────────────────────────────┐
                             │         engine.py            │
                             │                              │
                             │ class FeatureExtractor:      │
                             │  • Load DINOv2 từ HuggingFace│
                             │  • Resize → CenterCrop       │
                             │  • Chuẩn hóa pixel           │
                             │  • Forward pass DINOv2       │
                             │  • Lấy CLS token             │
                             │  • L2-normalize              │
                             │  → float32 NumPy array       │
                             └─────────────────────────────┘
                                          │
              ┌───────────────────────────┤
              ▼                           ▼
┌──────────────────────┐    ┌──────────────────────────────┐
│    evaluator.py      │    │           app.py              │
│                      │    │                               │
│ Đánh giá chất lượng: │    │  Giao diện Streamlit:         │
│ • Recall@1           │    │  • Sidebar: chọn model,       │
│ • Recall@10          │    │    index, K, split            │
│ • Recall@100         │    │  • Tab 1: Upload ảnh query    │
│ • Xuất JSON metrics  │    │  • Tab 2: Ảnh ngẫu nhiên      │
└──────────────────────┘    │  • Hiển thị Top-K kết quả    │
                            └──────────────────────────────┘
```

---

## 3. Luồng dữ liệu chi tiết (End-to-End Pipeline)

### Giai đoạn 1: Chuẩn bị dữ liệu

```
[VinaFood21 folders] ──┐
                        ├──→ food_dataset.py → [list[FoodRecord]]
[Dataset2 folders]  ──┘
```

Mỗi `FoodRecord` chứa:
- `image_id`: định danh duy nhất
- `image_path`: đường dẫn tuyệt đối tới file ảnh
- `source_dataset`: tên dataset nguồn
- `source_split`: `train` hoặc `test`
- `source_label`: nhãn gốc từ tên thư mục
- `dish_label`: nhãn canonical không dấu (dùng cho retrieval)
- `sha256`: hash file để phát hiện trùng lặp

### Giai đoạn 2: Trích xuất đặc trưng (Feature Extraction)

```
[list[FoodRecord]]
      │
      ▼
FoodImageDataset (torch.utils.data.Dataset)
      │
      ▼
DataLoader (batching)
      │
      ▼
FeatureExtractor.extract_numpy(batch_images)
      │
      ├── Mở ảnh PIL, sửa EXIF, chuyển RGB
      ├── Resize: cạnh ngắn nhất → 256px (giữ tỉ lệ)
      ├── Center Crop: 224×224 px
      ├── Rescale: pixel ÷ 255
      ├── Normalize: (pixel - mean) / std
      ├── Forward qua DINOv2 encoder
      ├── Lấy CLS token: output[:,0,:] → shape (B, D)
      └── L2-normalize → embedding đơn vị
      │
      ▼
numpy.ndarray shape (N, D), dtype float32
(D = 384 cho small, 768 cho base, 1024 cho large, 1536 cho giant)
```

### Giai đoạn 3: Xây dựng chỉ mục FAISS

```
numpy.ndarray (N, D)
      │
      ├── [flat]  IndexFlatIP → tìm kiếm chính xác, inner product
      └── [hnsw]  IndexHNSWFlat → tìm kiếm xấp xỉ, nhanh hơn
      │
      ▼
Lưu artifacts:
  artifacts/food/<model>/<split>_<index_type>.index
  artifacts/food/<model>/<split>_<index_type>_metadata.pkl
```

### Giai đoạn 4: Truy vấn (Query/Retrieval)

```
[Ảnh query từ người dùng]
      │
      ▼
FeatureExtractor.extract_numpy([query_image])
→ query_vector shape (1, D)
      │
      ▼
faiss_index.search(query_vector, k)
→ (scores, ids) — top K kết quả
      │
      ▼
Tra metadata[id] → image_path, dish_label, source_dataset, ...
      │
      ▼
Hiển thị Top-K ảnh + thông tin
```

### Giai đoạn 5: Đánh giá (Evaluation)

```
Dùng chính gallery làm query (self-query evaluation):
  - Mỗi ảnh trong gallery làm query
  - Loại bỏ self-match (FAISS id == query id)
  - Kết quả liên quan khi: result.dish_label == query.dish_label

Metrics:
  Recall@1   = % query tìm được ít nhất 1 kết quả đúng trong top-1
  Recall@10  = % query tìm được ít nhất 1 kết quả đúng trong top-10
  Recall@100 = % query tìm được ít nhất 1 kết quả đúng trong top-100
```

---

## 4. Cấu trúc file dự án

```
btl final/
│
├── documents/                    ← Thư mục tài liệu (folder này)
│   ├── TONG_QUAN_DU_AN.md        ← File này: tổng quan + quy trình
│   ├── engine_py.md              ← Giải thích chi tiết engine.py
│   ├── food_dataset_py.md        ← Giải thích chi tiết food_dataset.py
│   ├── indexer_py.md             ← Giải thích chi tiết indexer.py
│   ├── evaluator_py.md           ← Giải thích chi tiết evaluator.py
│   ├── food_report_py.md         ← Giải thích chi tiết food_report.py
│   └── app_py.md                 ← Giải thích chi tiết app.py
│
├── engine.py                     ← Trích xuất đặc trưng DINOv2
├── food_dataset.py               ← Quản lý và nạp dữ liệu
├── indexer.py                    ← Xây dựng chỉ mục FAISS
├── evaluator.py                  ← Đánh giá Recall@K
├── food_report.py                ← Tạo báo cáo thống kê dataset
├── app.py                        ← Giao diện Streamlit
│
├── requirements.txt              ← Các thư viện cần cài đặt
├── README.md                     ← Hướng dẫn tiếng Anh
├── FOOD_DATASET_REPORT.md        ← Báo cáo dataset (auto-generated)
│
├── archive/VinaFood21/           ← Dataset 1: VinaFood21
│   ├── train/
│   └── test/
│
├── archive (1)/Images/           ← Dataset 2: Vietnamese Food Dataset 2
│   ├── Train/
│   └── Test/
│
└── artifacts/food/<model>/       ← Index + metadata đã build
    ├── all_flat.index
    ├── all_flat_metadata.pkl
    ├── all_hnsw.index
    └── all_hnsw_metadata.pkl
```

---

## 5. Các thư viện chính

| Thư viện | Phiên bản | Mục đích |
|---|---|---|
| `torch` | ≥ 2.2 | Deep learning framework, chạy DINOv2 |
| `torchvision` | ≥ 0.17 | Tiện ích xử lý ảnh cho PyTorch |
| `transformers` | ≥ 4.40 | Load mô hình DINOv2 từ HuggingFace |
| `faiss-cpu` | ≥ 1.8 | Vector similarity search (Facebook AI) |
| `streamlit` | ≥ 1.35 | Web UI tương tác |
| `Pillow` | ≥ 10.0 | Đọc/xử lý ảnh PIL |
| `numpy` | ≥ 1.24 | Thao tác mảng số học |

---

## 6. Thứ tự chạy dự án

```powershell
# Bước 0: Thiết lập môi trường (chỉ làm 1 lần)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Bước 1: Tạo báo cáo thống kê dataset
.\.venv\Scripts\python.exe food_report.py

# Bước 2: Build FAISS index (mất nhiều thời gian nhất)
.\.venv\Scripts\python.exe indexer.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4

# Bước 3: Đánh giá Recall@K (tuỳ chọn)
.\.venv\Scripts\python.exe evaluator.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4 `
  --output-json artifacts/food/dinov2-large/all_flat_metrics.json

# Bước 4: Chạy giao diện web
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 7. Các mô hình DINOv2 được hỗ trợ

| Alias | HuggingFace ID | Kích thước embedding | Ghi chú |
|---|---|---|---|
| `dinov2-small` | `facebook/dinov2-small` | 384 chiều | Nhanh nhất |
| `dinov2-base` | `facebook/dinov2-base` | 768 chiều | Cân bằng |
| `dinov2-large` | `facebook/dinov2-large` | 1024 chiều | Khuyến nghị |
| `dinov2-giant` | `facebook/dinov2-giant` | 1536 chiều | Chính xác nhất, chậm nhất |

---

## 8. Loại FAISS Index

| Loại | Ưu điểm | Nhược điểm | Dùng khi nào |
|---|---|---|---|
| `flat` (IndexFlatIP) | Tìm kiếm chính xác 100% | Chậm với dataset lớn | Demo, đánh giá |
| `hnsw` (IndexHNSWFlat) | Rất nhanh, xấp xỉ | Không chính xác 100% | Production, UI demo |

---

## 9. Dataset

| Nguồn | Train | Test | Tổng | Lớp |
|---|---|---|---|---|
| VinaFood21 | 10,044 | 6,682 | 16,726 | 21 |
| Vietnamese Food Dataset 2 | 8,146 | 5,040 | 13,186 | 15 (train) / 30 (test) |
| **Tổng** | **18,190** | **11,722** | **29,912** | **49 canonical** |

---

## 10. Sơ đồ phụ thuộc giữa các module

```
food_dataset.py  ←── (không phụ thuộc module nội bộ nào)
      ↑
engine.py        ←── (không phụ thuộc module nội bộ nào)
      ↑
indexer.py       ←── engine.py + food_dataset.py
      ↑
evaluator.py     ←── engine.py + food_dataset.py + indexer.py
food_report.py   ←── food_dataset.py
app.py           ←── engine.py + food_dataset.py + indexer.py
```
