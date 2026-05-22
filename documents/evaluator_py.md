# Tài liệu chi tiết: `evaluator.py`

> **Module đánh giá chất lượng hệ thống retrieval**
> Tính toán Recall@K để đo hiệu quả tìm kiếm ảnh.

---

## 1. Vai trò trong hệ thống

`evaluator.py` là script **đánh giá học thuật** — đo lường chất lượng của hệ thống CBIR bằng metric **Recall@K**. Không cần artifact đã build sẵn; script tự trích xuất embedding và xây index tạm thời trong bộ nhớ.

```
[Dataset] → (embedding) → [FAISS Index tạm] → [Recall@1/10/100] → JSON
```

---

## 2. Cấu trúc file

```
evaluator.py
│
├── Functions
│   ├── recall_at_k()    ← Tính Recall@K từ kết quả FAISS
│   ├── evaluate_food()  ← Pipeline đánh giá end-to-end
│   ├── parse_args()     ← Xử lý tham số dòng lệnh
│   └── main()           ← Entry point
```

---

## 3. Recall@K là gì?

**Recall@K** đo xác suất một query tìm được **ít nhất 1 kết quả đúng** trong top-K kết quả trả về.

```
Recall@K = (số query có ít nhất 1 relevant result trong top-K) / (tổng số query)
```

**Ví dụ:**
- 100 ảnh phở được dùng làm query
- 87 ảnh tìm được ít nhất 1 ảnh phở khác trong top-1 → **Recall@1 = 0.87**
- 95 ảnh tìm được ít nhất 1 ảnh phở khác trong top-10 → **Recall@10 = 0.95**

**Định nghĩa "relevant":**
```
result.dish_label == query.dish_label
```
Tức là, kết quả relevant khi có cùng **canonical dish label** với ảnh query.

---

## 4. Hàm `recall_at_k` — Tính Recall@K

```python
def recall_at_k(
    neighbor_ids:   np.ndarray,     # shape (N, K+1) — ids từ FAISS search
    query_labels:   list[str],      # canonical labels của N queries
    gallery_labels: list[str],      # canonical labels của gallery
    ks: Iterable[int] = (1, 10, 100),
) -> dict[str, float]
```

**Thuật toán:**

```
hits = {1: 0, 10: 0, 100: 0}

Với mỗi query_id trong range(N):
    query_label = query_labels[query_id]
    
    # Lọc bỏ self-match (FAISS trả về chính query là kết quả đầu tiên)
    filtered = [
        candidate_id
        for candidate_id in neighbor_ids[query_id]
        if candidate_id >= 0 and candidate_id != query_id
    ]
    
    Với mỗi k trong ks:
        top_k_labels = [gallery_labels[id] for id in filtered[:k]]
        if any(label == query_label for label in top_k_labels):
            hits[k] += 1

Recall@K = hits[K] / len(query_labels)
```

**Self-match removal:**
- FAISS search trên cùng gallery sẽ luôn trả về **chính ảnh query** là nearest neighbor (distance = 0)
- Phải loại bỏ kết quả có `candidate_id == query_id`
- Với `neighbor_ids` shape (N, 101): mỗi row có tối đa 101 candidates, sau khi bỏ self-match còn tối đa 100

---

## 5. Hàm `evaluate_food` — Pipeline đánh giá

```python
def evaluate_food(
    split, model_name, device, batch_size, num_workers,
    index_type, vinafood21_root, dataset2_root,
    hnsw_m, ef_construction, ef_search,
) -> dict[str, float]
```

**Quy trình:**

```
load_food_records(split, roots)
→ list[FoodRecord]
    │
    ▼
FoodImageDataset + DataLoader
    │
    ▼
FeatureExtractor.extract_numpy(all images)
→ features: ndarray(N, D)
→ metadata: list[dict] (song song với features)
    │
    ▼
build_faiss_index(features, index_type, ...)
→ faiss.Index (in-memory, không lưu ra đĩa)
    │
    ▼
labels = [entry["dish_label"] for entry in metadata]
    │
    ▼
_, neighbor_ids = index.search(features, min(101, N))
# Tìm top-101 nearest neighbors cho TẤT CẢ ảnh cùng lúc
# neighbor_ids shape: (N, 101)
    │
    ▼
recall_at_k(neighbor_ids, labels, labels)
→ {"Recall@1": 0.xx, "Recall@10": 0.xx, "Recall@100": 0.xx}
```

**Tại sao `min(101, N)`?**
- Tìm top-101 để sau khi bỏ self-match vẫn còn đủ 100 candidates cho Recall@100
- Nếu N < 101, lấy tất cả N

**Self-evaluation (query = gallery):**
Evaluator dùng **cùng tập ảnh** làm cả query lẫn gallery. Đây là **closed-set evaluation**:
- Ưu điểm: không cần tập test riêng, đơn giản
- Nhược điểm: có thể bị ảnh hưởng bởi ảnh trùng lặp

---

## 6. Tham số dòng lệnh

```
python evaluator.py [options]

--split           {all, train, test}    Mặc định: all
--model           {dinov2-small/base/large/giant}  Mặc định: dinov2-large
--device          {cpu, cuda}           Mặc định: tự động
--batch-size      int                   Mặc định: 8
--num-workers     int                   Mặc định: 0
--index-type      {flat, hnsw}          Mặc định: flat
--vinafood21-root Path                  Mặc định: archive/VinaFood21
--dataset2-root   Path                  Mặc định: archive (1)/Images
--hnsw-m          int                   Mặc định: 32
--ef-construction int                   Mặc định: 200
--ef-search       int                   Mặc định: 128
--output-json     Path                  Mặc định: None (chỉ in ra stdout)
```

---

## 7. Output

**Stdout:**
```json
{
  "Recall@1": 0.8734,
  "Recall@10": 0.9512,
  "Recall@100": 0.9823
}
```

**File JSON** (nếu `--output-json` được chỉ định):
```
artifacts/food/dinov2-large/all_flat_metrics.json
```

---

## 8. Lưu ý về kết quả đánh giá

### Ảnh hưởng của ảnh trùng lặp

Dataset giữ 204 ảnh trùng lặp. Khi đánh giá:
- Bản sao của ảnh query (cùng hash SHA-256) vẫn được tính là **relevant** (vì `dish_label` giống nhau)
- Self-match chỉ loại bỏ **chính ảnh query** (theo `candidate_id == query_id`), không loại các bản sao
- Điều này có thể **tăng nhẹ** Recall@K so với thực tế không có trùng lặp

**→ Cần ghi chú rõ trong báo cáo:** "Chính sách retain-all-duplicates có thể làm Recall@K cao hơn thực tế."

### So sánh index types

| Index | Recall@1 | Recall@10 | Ghi chú |
|---|---|---|---|
| flat | Chính xác 100% | Chính xác 100% | Ground truth |
| hnsw | ~99% của flat | ~99% của flat | Gần bằng flat |

HNSW với `ef_search=128` thường đạt ≥99% recall so với exact search.

---

## 9. Ví dụ lệnh

```powershell
# Đánh giá với dinov2-large trên toàn bộ dataset
.\.venv\Scripts\python.exe evaluator.py `
  --model dinov2-large `
  --split all `
  --index-type flat `
  --batch-size 4 `
  --output-json artifacts/food/dinov2-large/all_flat_metrics.json

# Chỉ đánh giá trên test split
.\.venv\Scripts\python.exe evaluator.py `
  --model dinov2-large `
  --split test `
  --index-type flat `
  --batch-size 4

# So sánh nhanh model nhỏ vs lớn
.\.venv\Scripts\python.exe evaluator.py --model dinov2-small --split test
.\.venv\Scripts\python.exe evaluator.py --model dinov2-large --split test
```

---

## 10. Phân biệt `evaluator.py` vs `indexer.py`

| Đặc điểm | `indexer.py` | `evaluator.py` |
|---|---|---|
| Mục đích | Build artifact để dùng sau | Đo metric ngay lập tức |
| Index | Lưu ra đĩa (.index file) | Chỉ trong RAM |
| Output | .index + metadata.pkl | Recall@K metrics (JSON/stdout) |
| Khi nào dùng | Một lần, trước khi chạy app.py | Khi cần đánh giá model |
| Phụ thuộc artifact | Không | Không |
