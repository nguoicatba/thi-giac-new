# Tài liệu chi tiết: `app.py`

> **Module giao diện web Streamlit — Demo tìm kiếm ảnh tương tác**
> Giao diện người dùng để truy vấn và hiển thị kết quả retrieval.

---

## 1. Vai trò trong hệ thống

`app.py` là **điểm cuối của pipeline** — nơi người dùng tương tác với hệ thống CBIR. Script load các artifact đã build sẵn từ `indexer.py` và cung cấp UI tương tác để:
- Upload ảnh query → tìm K ảnh tương đồng nhất
- Chọn ảnh ngẫu nhiên từ gallery → dùng làm query

```
[FAISS .index + metadata .pkl] → app.py → [Giao diện web Streamlit]
```

---

## 2. Cấu trúc file

```
app.py
│
├── Constants
│   ├── ARTIFACT_ROOT  ← Path("artifacts")
│   └── INDEX_TYPES    ← ("flat", "hnsw")
│
├── Cached resource loaders (st.cache_resource)
│   ├── load_feature_engine()  ← Load FeatureExtractor (DINOv2 model)
│   ├── load_index()           ← Load FAISS index từ .index file
│   └── load_metadata()        ← Load metadata từ .pkl file
│
├── Helper functions
│   ├── read_uploaded_image()  ← Decode ảnh upload thành PIL Image
│   └── search_index()         ← Thực hiện FAISS search + filter
│
├── UI functions
│   └── show_result_grid()     ← Hiển thị lưới K kết quả
│
└── main()                     ← Render toàn bộ Streamlit UI
```

---

## 3. Streamlit Cache — Tối ưu hiệu năng

### `@st.cache_resource`

Đây là decorator quan trọng nhất trong `app.py`. Streamlit **re-render toàn bộ script** mỗi khi người dùng tương tác (click button, thay đổi slider). Nếu không có cache:
- DINOv2 model sẽ được load lại mỗi lần click → **30 giây chờ mỗi lần**
- FAISS index 120MB sẽ được đọc từ đĩa mỗi lần → **chậm**

`@st.cache_resource` lưu object vào **RAM session** và tái dùng khi tham số không thay đổi:

```python
@st.cache_resource(show_spinner=False)
def load_feature_engine(model_name: str) -> FeatureExtractor:
    return FeatureExtractor(model_name=model_name)
```

**Khi nào cache bị invalidate?**
- Khi `model_name` thay đổi (user chọn model khác trong sidebar)
- Khi Streamlit app restart

**3 resource được cache:**

| Function | Cache key | Kích thước trong RAM |
|---|---|---|
| `load_feature_engine(model_name)` | `model_name` | ~300MB–4GB |
| `load_index(index_path)` | `index_path` (string) | ~120–200MB |
| `load_metadata(metadata_path)` | `metadata_path` (string) | ~30–50MB |

---

## 4. Sidebar — Bảng điều khiển cài đặt

```python
with st.sidebar:
    model_name   = st.selectbox("Model", options=sorted(MODEL_ALIASES), index=2)
    index_type   = st.selectbox("FAISS index", options=INDEX_TYPES)
    result_count = st.slider("Results K", min_value=1, max_value=24, value=9)
    split        = st.selectbox("Gallery split", options=FOOD_SPLITS, index=0)
```

| Widget | Lựa chọn | Mặc định |
|---|---|---|
| Model | dinov2-base, dinov2-giant, dinov2-large, dinov2-small | `dinov2-large` |
| FAISS index | flat, hnsw | `flat` |
| Results K | 1 – 24 | 9 |
| Gallery split | all, train, test | `all` |

**Thay đổi Model hoặc Split** → app check lại artifact paths → nếu artifact chưa build sẽ báo lỗi kèm lệnh `indexer.py` cần chạy.

---

## 5. Kiểm tra artifact tồn tại

```python
index_path, metadata_path = artifact_paths(ARTIFACT_ROOT, model_name, split, index_type)
if not index_path.exists() or not metadata_path.exists():
    st.error(
        "Missing food gallery artifacts. Build them first with "
        f"`python indexer.py --model {model_name} --split {split} --index-type {index_type}`."
    )
    st.stop()
```

Nếu artifact chưa được build → hiển thị thông báo lỗi rõ ràng với **lệnh cụ thể** cần chạy → dừng app.

---

## 6. Hai tab query

### Tab 1: "Upload image"

```python
uploaded_file = st.file_uploader("Query image", type=("jpg", "jpeg", "png", "webp"))
if uploaded_file is not None:
    query_image = read_uploaded_image(uploaded_file)
    st.session_state.active_random_food_query = None  # Tắt random query
```

- Người dùng upload ảnh từ máy tính
- `read_uploaded_image()`: mở file, sửa EXIF rotation, convert RGB
- Xóa state của random query khi có upload mới

### Tab 2: "Random food query"

```python
if "random_food_index" not in st.session_state:
    st.session_state.random_food_index = random.randrange(len(metadata_entries))
if st.button("Sample another food image"):
    st.session_state.random_food_index = random.randrange(len(metadata_entries))
# ...
if st.button("Use random image as query", type="primary"):
    st.session_state.active_random_food_query = random_index
```

- Hiển thị 1 ảnh ngẫu nhiên từ gallery
- Button "Sample another" → random ảnh khác
- Button "Use as query" → dùng ảnh này làm query và loại nó khỏi kết quả

**`st.session_state`** — Lưu trạng thái giữa các lần re-render:
- `random_food_index`: index ảnh đang hiển thị (để không thay đổi khi re-render)
- `active_random_food_query`: index ảnh đang dùng làm query

---

## 7. Hàm `search_index` — Thực hiện FAISS search

```python
def search_index(
    index: faiss.Index,
    extractor: FeatureExtractor,
    query_image: Image.Image,
    k: int,
    self_dataset_index: int | None,  # None nếu là upload; int nếu là gallery image
    metadata_entries: list[dict],
) -> list[dict]
```

**Quy trình:**

```
1. search_k = k + 1 nếu có self_dataset_index (để sau khi bỏ self-match vẫn đủ k kết quả)

2. query_vector = extractor.extract_numpy([query_image])  # shape (1, D)

3. scores, ids = index.search(query_vector, search_k)
   # scores: inner product (cosine similarity vì L2-normalized)
   # ids:    FAISS vector indices

4. Với mỗi (score, faiss_id):
   Bỏ qua nếu faiss_id < 0 (không tìm được)
   Bỏ qua nếu faiss_id == self_dataset_index (tự tìm chính nó)
   
   entry = metadata_entries[faiss_id]
   entry["rank"]     = thứ hạng (1-based)
   entry["score"]    = score (inner product = cosine similarity)
   entry["distance"] = 1.0 - score  (cosine distance)
   
   Thêm vào results
   Dừng khi đủ k results

5. Return results
```

**`self_dataset_index`:**
- `None` khi query là ảnh upload từ bên ngoài (không có trong gallery)
- `int` khi query là ảnh từ gallery → cần loại bỏ nó khỏi kết quả

---

## 8. Hàm `show_result_grid` — Hiển thị kết quả dạng lưới

```python
def show_result_grid(results: list[dict]) -> None
```

Hiển thị K ảnh kết quả trong **lưới 3 cột**:

```
[Ảnh 1]           [Ảnh 2]           [Ảnh 3]
#1 | dish=pho     #2 | dish=pho     #3 | dish=pho
distance=0.123    distance=0.145    distance=0.167
source=vinafood21 source=dataset2   source=vinafood21

[Ảnh 4]           [Ảnh 5]           [Ảnh 6]
...
```

Mỗi card hiển thị:
- **Ảnh** (full width trong column)
- **Caption 1**: `#rank | dish=<canonical_label> | distance=X | similarity=X`
- **Caption 2**: `source=<dataset> | split=<split> | raw_label=<folder_name>`

---

## 9. Luồng UI hoàn chỉnh

```
Mở app.py trong Streamlit
    │
    ▼
Sidebar: Chọn model, index, K, split
    │
    ▼
Kiểm tra artifact tồn tại?
    ├── Không → Hiện error + lệnh indexer.py → st.stop()
    └── Có ↓
    │
    ▼
Load (cached):
  - metadata: list[dict] (29,912 entries)
  - faiss index: ~120MB in RAM
  - FeatureExtractor: DINOv2 model in RAM/VRAM
    │
    ▼
Render 2 tabs:
┌──────────────────────────────────┐
│ Tab 1: Upload image              │
│   [file uploader]                │
│   → query_image = uploaded img   │
├──────────────────────────────────┤
│ Tab 2: Random food query         │
│   [Hiển thị ảnh ngẫu nhiên]      │
│   [Button: Sample another]       │
│   [Button: Use as query] ←PRIMARY│
│   → self_dataset_index = N       │
│   → query_image = gallery img    │
└──────────────────────────────────┘
    │
    ▼ (Khi có query_image)
Layout 2 cột:
  ┌────────────┬──────────────────────┐
  │ Query      │ Top-K Results        │
  │ [Ảnh query]│ [Grid 3 cột × K/3]  │
  └────────────┴──────────────────────┘
    │
    ▼
search_index(index, extractor, query_image, k, self_idx, metadata)
    │
    ▼
show_result_grid(results)
```

---

## 10. Cấu hình Streamlit (`.streamlit/config.toml`)

File `.streamlit/config.toml` cấu hình hành vi của Streamlit server:
- **Tắt file watching**: Tránh Streamlit reload khi Transformers import gây warning nhiễu
- Restart thủ công sau khi sửa code Python

---

## 11. Chạy app

```powershell
# Phải build artifact trước
.\.venv\Scripts\python.exe indexer.py --model dinov2-large --split all --index-type flat --batch-size 4

# Sau đó chạy UI
.\.venv\Scripts\streamlit.exe run app.py

# Mở trình duyệt: http://localhost:8501
```

---

## 12. Các điểm kỹ thuật nổi bật

| Điểm | Giải thích |
|---|---|
| `st.cache_resource` | Load model/index 1 lần, tái dùng nhiều lần → UX mượt |
| `st.session_state` | Giữ trạng thái random index qua re-renders |
| `self_dataset_index` | Loại ảnh query khỏi kết quả khi query từ gallery |
| `distance = 1 - score` | Chuyển cosine similarity thành cosine distance để hiển thị dễ hiểu |
| `st.stop()` | Dừng render ngay khi thiếu artifact, tránh crash không rõ nguyên nhân |
| `show_spinner=False` | Ẩn spinner mặc định của cache, tự quản lý UX |
