# Tài liệu chi tiết: `food_report.py`

> **Module tạo báo cáo thống kê dataset**
> Xuất báo cáo Markdown và JSON về tổng quan dữ liệu.

---

## 1. Vai trò trong hệ thống

`food_report.py` là script tiện ích **tạo báo cáo thống kê** về dataset hợp nhất. Không liên quan đến embedding hay FAISS — chỉ phân tích cấu trúc dữ liệu thô.

```
[Dataset trên đĩa] → food_report.py → [FOOD_DATASET_REPORT.md] + [food_dataset_report.json]
```

**Thứ tự chạy:** Nên chạy **đầu tiên** trước `indexer.py` để nắm tổng quan dữ liệu.

---

## 2. Cấu trúc file

```
food_report.py
│
├── Functions
│   ├── markdown_report()  ← Render báo cáo dạng Markdown từ summary dict
│   ├── parse_args()       ← Xử lý tham số dòng lệnh
│   └── main()             ← Entry point
```

---

## 3. Hàm `markdown_report` — Tạo báo cáo Markdown

```python
def markdown_report(summary: dict[str, Any]) -> str
```

Nhận vào dict từ `food_dataset.summarize_records()`, trả về chuỗi Markdown được format sẵn.

**Cấu trúc báo cáo xuất ra (`FOOD_DATASET_REPORT.md`):**

```markdown
# Merged Vietnamese Food Dataset Report

## Summary
| Metric                          | Value  |
| Raw indexed images              | 29,912 |
| Canonical dish labels           | 49     |
| Exact unique SHA-256 hashes     | 29,708 |
| ...                             | ...    |

## Source Splits
| Source | Source split | Images | Classes | Min/class | Max/class |
| vinafood21 | train | 10,044 | 21 | 215 | 910 |
| ...

## Merge Policy
- Folder labels are normalized to no-accent lower-case slugs.
- ...

## Canonical labels merged across both sources
banh-can, banh-tet
```

**Các section trong báo cáo:**

| Section | Nội dung |
|---|---|
| **Summary** | Bảng các chỉ số tổng thể: tổng ảnh, số lớp, hash trùng lặp |
| **Source Splits** | Phân tích theo từng (dataset, split): số ảnh, số lớp, min/max ảnh/lớp |
| **Merge Policy** | Giải thích chính sách ghép nhãn và giữ trùng lặp |
| **Canonical labels** | Danh sách nhãn canonical xuất hiện trong **cả 2 dataset** |

---

## 4. Hàm `main` — Luồng thực thi

```
parse_args()
    │
    ▼
load_food_records(split="all", roots)
→ list[FoodRecord] — toàn bộ 29,912 ảnh
    │
    ▼
summarize_records(records)
→ dict summary (thống kê đầy đủ)
    │
    ├──▶ args.output_json.write_text(json.dumps(summary))
    │    → artifacts/food_dataset_report.json
    │
    └──▶ args.output_md.write_text(markdown_report(summary))
         → FOOD_DATASET_REPORT.md
    │
    ▼
print(json.dumps(summary))  ← In ra stdout để xem ngay
```

---

## 5. Tham số dòng lệnh

```
python food_report.py [options]

--vinafood21-root  Path  Mặc định: archive/VinaFood21
--dataset2-root    Path  Mặc định: archive (1)/Images
--output-json      Path  Mặc định: artifacts/food_dataset_report.json
--output-md        Path  Mặc định: FOOD_DATASET_REPORT.md
```

---

## 6. File output

### `FOOD_DATASET_REPORT.md`
Báo cáo Markdown đẹp, sẵn sàng đưa vào báo cáo học thuật.

### `artifacts/food_dataset_report.json`
JSON thống kê raw — dùng để xử lý thêm hoặc tham chiếu chéo trong code.

```json
{
  "total_images": 29912,
  "canonical_classes": 49,
  "source_rows": [
    {
      "source_dataset": "vinafood21",
      "source_split": "train",
      "images": 10044,
      "classes": 21,
      "min_images_per_class": 215,
      "max_images_per_class": 910
    },
    ...
  ],
  "merged_labels_across_sources": ["banh-can", "banh-tet"],
  "exact_unique_hashes": 29708,
  "exact_duplicate_hash_groups": 201,
  "exact_duplicate_files_beyond_first": 204,
  "cross_dataset_exact_duplicate_groups": 112,
  "label_conflict_duplicate_groups": 55
}
```

---

## 7. Kết quả thực tế của dự án

Chạy `food_report.py` trên dataset hiện tại cho kết quả:

| Chỉ số | Giá trị | Ý nghĩa |
|---|---|---|
| Tổng ảnh giữ lại | 29,912 | Tổng số ảnh trong cả 2 dataset |
| Nhãn canonical | 49 | Sau merge, có 49 lớp món ăn độc lập |
| SHA-256 unique | 29,708 | Số ảnh thực sự khác nhau về nội dung |
| Nhóm hash trùng | 201 | 201 nhóm có ảnh bị trùng lặp |
| Ảnh dư thừa | 204 | 204 ảnh là bản copy của ảnh khác |
| Trùng xuyên dataset | 112 | 112 nhóm trùng giữa VinaFood21 và Dataset 2 |
| Nhóm nhãn xung đột | 55 | Cùng ảnh nhưng 2 dataset gán nhãn canonical khác nhau |

**Nhãn được merge từ cả 2 nguồn:**
- `banh-can`: VinaFood21 có folder `Banh can`, Dataset 2 có folder `banh can`
- `banh-tet`: VinaFood21 có folder `Banh tet`, Dataset 2 có folder `banh tet`

---

## 8. Lệnh chạy

```powershell
# Chạy với cấu hình mặc định
.\.venv\Scripts\python.exe food_report.py

# Chỉ định đường dẫn output tùy chỉnh
.\.venv\Scripts\python.exe food_report.py `
  --output-md documents/dataset_stats.md `
  --output-json artifacts/stats.json
```

---

## 9. Phân biệt `food_report.py` vs các script khác

| Script | Dùng embedding? | Dùng FAISS? | Output |
|---|---|---|---|
| `food_report.py` | ❌ Không | ❌ Không | Báo cáo thống kê |
| `indexer.py` | ✅ Có | ✅ Có | .index + .pkl |
| `evaluator.py` | ✅ Có | ✅ Có | Recall@K metrics |
| `app.py` | ✅ Có | ✅ Có (load sẵn) | Giao diện web |
