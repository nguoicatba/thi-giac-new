# Tài liệu chi tiết: `food_dataset.py`

> **Module quản lý, quét và nạp dữ liệu ảnh món ăn Việt Nam**
> Cầu nối giữa dữ liệu thô trên đĩa và pipeline xử lý.

---

## 1. Vai trò trong hệ thống

`food_dataset.py` chịu trách nhiệm:
1. **Quét** cây thư mục của 2 dataset VinaFood21 và Vietnamese Food Dataset 2
2. **Chuẩn hóa nhãn** về dạng slug không dấu (canonical label)
3. **Ghép (merge)** các lớp cùng canonical label từ hai nguồn
4. **Tính SHA-256** để theo dõi file trùng lặp
5. **Cung cấp Dataset** cho PyTorch DataLoader

---

## 2. Cấu trúc file

```
food_dataset.py
│
├── Constants
│   ├── IMAGE_SUFFIXES         ← Định dạng ảnh hợp lệ
│   ├── DEFAULT_VINAFOOD21_ROOT  ← Đường dẫn mặc định dataset 1
│   ├── DEFAULT_DATASET2_ROOT    ← Đường dẫn mặc định dataset 2
│   └── FOOD_SPLITS              ← ("all", "train", "test")
│
├── Dataclasses
│   ├── FoodRecord             ← Một bản ghi ảnh
│   └── FoodSource             ← Mô tả layout thư mục của một dataset
│
├── Functions
│   ├── canonicalize_label()   ← Chuẩn hóa nhãn về slug không dấu
│   ├── sha256_file()          ← Tính hash SHA-256 của file
│   ├── local_food_sources()   ← Định nghĩa 2 dataset layout
│   ├── load_food_records()    ← Quét + ghép dữ liệu từ 2 dataset
│   ├── label_counts()         ← Đếm số ảnh theo canonical label
│   ├── summarize_records()    ← Thống kê toàn diện về dataset
│   └── open_record_image()    ← Mở ảnh từ metadata entry
│
└── Classes
    └── FoodImageDataset       ← PyTorch Dataset
```

---

## 3. Các hằng số

```python
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
DEFAULT_VINAFOOD21_ROOT = Path("archive") / "VinaFood21"
DEFAULT_DATASET2_ROOT   = Path("archive (1)") / "Images"
FOOD_SPLITS = ("all", "train", "test")
```

**`FOOD_SPLITS`:**
- `"all"`: lấy cả train lẫn test từ cả 2 dataset (29,912 ảnh)
- `"train"`: chỉ lấy split train (18,190 ảnh)
- `"test"`: chỉ lấy split test (11,722 ảnh)

---

## 4. Dataclass `FoodRecord`

```python
@dataclass(frozen=True)
class FoodRecord:
    image_id:       str   # "vinafood21:train/Banh_can/img001.jpg"
    image_path:     Path  # D:\...\archive\VinaFood21\train\Banh_can\img001.jpg
    source_dataset: str   # "vinafood21" | "vietnamese_food_dataset2"
    source_split:   str   # "train" | "test"
    source_label:   str   # "Banh can" (tên thư mục gốc)
    dish_label:     str   # "banh-can" (canonical slug)
    sha256:         str   # "a3f9c2..." (hash SHA-256 của file)
```

**`frozen=True`:** Immutable (không thể thay đổi sau khi tạo), an toàn để dùng làm dictionary key hoặc set element.

**Phương thức `metadata(dataset_index)`:**
Chuyển FoodRecord thành dict để lưu vào pickle, phù hợp với FAISS index (mỗi vector FAISS có một metadata dict tương ứng theo index).

---

## 5. Hàm `canonicalize_label` — Chuẩn hóa nhãn

```python
def canonicalize_label(label: str) -> str
```

**Ví dụ biến đổi:**

| Nhãn gốc (source_label) | Canonical (dish_label) |
|---|---|
| `"Bánh Căn"` | `"banh-can"` |
| `"banh can"` | `"banh-can"` |
| `"Banh_Can"` | `"banh-can"` |
| `"BÁNH CĂN"` | `"banh-can"` |
| `"Phở"` | `"pho"` |
| `"Bún Bò Huế"` | `"bun-bo-hue"` |

**Quy trình:**
```python
# Bước 1: Unicode normalization NFKD — tách ký tự gốc và dấu
"Bánh Căn" → "Ba\u0301nh Ca\u0306n"  (NFKD tách dấu)

# Bước 2: Encode ASCII ignore — bỏ các ký tự không phải ASCII (dấu)
→ "Banh Can"

# Bước 3: Chuyển thường
→ "banh can"

# Bước 4: Thay ký tự không phải a-z, 0-9 bằng dấu gạch ngang
re.sub(r"[^a-z0-9]+", "-", ...).strip("-")
→ "banh-can"
```

**Tại sao quan trọng?**
- `"Banh can"` (VinaFood21) và `"banh can"` (Dataset 2) → cùng canonical `"banh-can"` → được **merge thành 1 lớp**
- Đảm bảo retrieval evaluation công bằng: so sánh nhãn canonical thay vì nhãn thô

---

## 6. Hàm `sha256_file` — Tính hash file

```python
def sha256_file(path: Path) -> str
```

Đọc file theo chunks 1MB để:
- Không nạp toàn bộ file vào RAM
- Tính SHA-256 hash để nhận dạng file trùng lặp

**Dùng để:**
- Phát hiện ảnh giống nhau về mặt byte (exact duplicate)
- Ghi vào metadata để có thể audit sau

---

## 7. Dataclass `FoodSource` và `local_food_sources`

```python
@dataclass(frozen=True)
class FoodSource:
    name:       str            # "vinafood21"
    root:       Path           # Path("archive/VinaFood21")
    split_dirs: dict[str, str] # {"train": "train", "test": "test"}
```

Hai dataset có **cấu trúc thư mục khác nhau** (case-sensitive trên Linux):

| Dataset | train folder | test folder |
|---|---|---|
| VinaFood21 | `train/` | `test/` |
| Dataset 2 | `Train/` (chữ hoa T) | `Test/` (chữ hoa T) |

`FoodSource.split_dirs` ánh xạ normalized split (`"train"`) → tên thư mục thực (`"Train"`).

---

## 8. Hàm `load_food_records` — Quét và merge dữ liệu

```python
def load_food_records(
    split: str = "all",
    vinafood21_root: Path = ...,
    dataset2_root: Path = ...,
) -> list[FoodRecord]
```

**Thuật toán:**

```
Với mỗi FoodSource trong (vinafood21, dataset2):
  Với mỗi normalized_split trong split_dirs:
    Nếu split != "all" và split != normalized_split → bỏ qua
    Mở split_dir = source.root / split_dir_name
    
    Với mỗi thư mục lớp (label_dir) trong split_dir:
      (sắp xếp alphabetical để đảm bảo thứ tự deterministic)
      Với mỗi file ảnh trong label_dir (đệ quy rglob):
        Nếu suffix không trong IMAGE_SUFFIXES → bỏ qua
        Tạo FoodRecord:
          image_id   = "{source.name}:{relative_path}"
          image_path = đường dẫn tuyệt đối
          source_label = tên thư mục gốc (label_dir.name)
          dish_label   = canonicalize_label(label_dir.name)
          sha256       = sha256_file(absolute_path)
        Thêm vào records list
```

**Chính sách merge:**
- Ảnh từ `banh-can` (VinaFood21) và `banh can` (Dataset 2) → **cùng `dish_label = "banh-can"`**
- Tất cả ảnh được giữ lại (retain all), không xóa bản trùng
- SHA-256 được lưu để có thể báo cáo duplicates sau

**Tính deterministic:**
- `sorted()` trên label directories (theo `path.name.lower()`)
- `sorted()` trên image files
- Đảm bảo cùng input → cùng thứ tự output → FAISS index nhất quán

---

## 9. Class `FoodImageDataset` — PyTorch Dataset

```python
class FoodImageDataset(Dataset[dict[str, Any]]):
    def __init__(self, records: list[FoodRecord])
    def __len__(self) -> int
    def __getitem__(self, index: int) -> dict[str, Any]
```

**`__getitem__`** trả về dict chứa:
```python
{
    "image":          PIL.Image,   # ảnh RGB đã sửa EXIF
    "dataset_index":  int,          # = index (vị trí trong records)
    "image_id":       str,
    "image_path":     str,
    "source_dataset": str,
    "source_split":   str,
    "source_label":   str,
    "dish_label":     str,
    "sha256":         str,
}
```

**Tại sao `dataset_index` = `index`?**
- `FoodImageDataset` dùng `record.metadata(index)` → `dataset_index = index`
- Trong quá trình collate và đưa vào FAISS, `dataset_index` cho phép loại bỏ self-match (ảnh query tự tìm chính nó)

---

## 10. Hàm `summarize_records` — Thống kê dataset

```python
def summarize_records(records: list[FoodRecord]) -> dict[str, Any]
```

Trả về dict thống kê toàn diện:

```python
{
    "total_images":                     29912,
    "canonical_classes":                49,
    "source_rows": [                    # thống kê theo (source, split)
        {
            "source_dataset":           "vinafood21",
            "source_split":             "train",
            "images":                   10044,
            "classes":                  21,
            "min_images_per_class":     215,
            "max_images_per_class":     910,
        },
        ...
    ],
    "merged_labels_across_sources":     ["banh-can", "banh-tet"],
    "exact_unique_hashes":              29708,
    "exact_duplicate_hash_groups":      201,
    "exact_duplicate_files_beyond_first": 204,
    "cross_dataset_exact_duplicate_groups": 112,
    "label_conflict_duplicate_groups":  55,
}
```

**Giải thích các chỉ số trùng lặp:**
- `exact_duplicate_hash_groups`: Có 201 nhóm hash bị trùng (201 ảnh có ít nhất 1 bản sao)
- `exact_duplicate_files_beyond_first`: 204 ảnh là bản sao dư thừa (tổng 204 ảnh không unique)
- `cross_dataset_exact_duplicate_groups`: 112 nhóm trùng lặp **xuyên dataset** (cùng ảnh xuất hiện trong cả 2 dataset)
- `label_conflict_duplicate_groups`: 55 nhóm trùng hash nhưng **khác nhãn canonical** (cùng ảnh nhưng 2 dataset gán nhãn khác nhau)

---

## 11. Hàm `open_record_image` — Mở ảnh từ metadata

```python
def open_record_image(entry: dict[str, Any]) -> Image.Image
```

Dùng trong `app.py` để:
- Hiển thị ảnh query ngẫu nhiên từ gallery
- Hiển thị ảnh kết quả tìm kiếm

---

## 12. Chính sách về ảnh trùng lặp

Dự án **giữ lại tất cả ảnh** dù trùng lặp, vì:
1. **Mục đích học thuật**: muốn biết phân phối thực của dataset
2. **SHA-256 tracking**: luôn có thể audit và báo cáo sau
3. **Self-match removal**: evaluator.py loại bỏ FAISS self-match khi đánh giá

Tuy nhiên, cần **ghi rõ chính sách** trong báo cáo vì ảnh trùng có thể làm Recall@K **dễ hơn thực tế** (duplicate của query vẫn được tính là relevant result).

---

## 13. Luồng dữ liệu trong module

```
Thư mục dataset trên đĩa
    │
    ▼ load_food_records()
list[FoodRecord] (e.g., 29,912 records)
    │
    ├──▶ summarize_records() → dict thống kê → food_report.py
    │
    └──▶ FoodImageDataset(records)
              │
              ▼ DataLoader (indexer.py/evaluator.py)
         dict{"image": PIL, metadata...}  ← mỗi item
              │
              ▼ FeatureExtractor.extract_numpy(images)
         numpy embedding → FAISS index
```
