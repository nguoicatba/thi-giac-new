# Tài liệu chi tiết: `engine.py`

> **Module trích xuất đặc trưng hình ảnh bằng DINOv2**
> Đây là "trái tim" của hệ thống — biến ảnh thành vector số học để so sánh.

---

## 1. Vai trò trong hệ thống

`engine.py` cung cấp lớp `FeatureExtractor` — dùng mô hình **DINOv2** của Meta AI để chuyển đổi ảnh PIL thành các vector embedding L2-normalized. Những vector này sau đó được lưu vào FAISS index và dùng để tìm kiếm ảnh tương đồng.

```
Ảnh PIL → [engine.py] → numpy array (1, D) → FAISS index
```

---

## 2. DINOv2 là gì?

**DINOv2** (Self-DIstillation with NO labels v2) là mô hình vision transformer của Meta AI, được huấn luyện bằng **self-supervised learning** trên 142 triệu ảnh. Điểm đặc biệt:
- **Không cần nhãn** trong quá trình huấn luyện
- Tạo ra **embedding chất lượng cao** biểu diễn ngữ nghĩa của ảnh
- **CLS token** (token đặc biệt đầu tiên) đóng vai trò biểu diễn toàn ảnh

---

## 3. Cấu trúc file

```
engine.py
├── MODEL_ALIASES (dict)          ← Ánh xạ tên ngắn → HuggingFace model ID
└── class FeatureExtractor
    ├── __init__()                ← Load model + processor
    ├── _resolve_device()         ← Chọn CPU/CUDA tự động
    ├── _read_resize_short_edge() ← Đọc cấu hình resize từ processor
    ├── _read_crop_size()         ← Đọc cấu hình crop từ processor
    ├── preprocess()              ← Tiền xử lý batch ảnh
    ├── _preprocess_one()         ← Tiền xử lý 1 ảnh
    ├── _resize_short_edge()      ← Resize giữ tỉ lệ
    ├── _center_crop()            ← Cắt giữa ảnh
    ├── extract()                 ← Trích xuất embedding (Tensor)
    └── extract_numpy()           ← Trích xuất embedding (NumPy)
```

---

## 4. Biến toàn cục

### `MODEL_ALIASES`

```python
MODEL_ALIASES: dict[str, str] = {
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base":  "facebook/dinov2-base",
    "dinov2-large": "facebook/dinov2-large",
    "dinov2-giant": "facebook/dinov2-giant",
}
```

| Alias | Embedding dim | Thông số | Ghi chú |
|---|---|---|---|
| `dinov2-small` | 384 | ~22M | Nhanh nhất |
| `dinov2-base`  | 768 | ~86M | Cân bằng |
| `dinov2-large` | 1024 | ~307M | **Khuyến nghị** |
| `dinov2-giant` | 1536 | ~1.1B | Chính xác nhất |

---

## 5. Phân tích chi tiết từng phương thức

### 5.1. `__init__` — Khởi tạo

```python
def __init__(self, model_name: str = "dinov2-small", device: str | None = None)
```

**Quy trình khởi tạo:**
1. Giải quyết `device` (CUDA hoặc CPU) bằng `_resolve_device()`
2. Load **image processor** từ HuggingFace: `AutoImageProcessor.from_pretrained(model_id)`
3. Load **mô hình DINOv2**: `Dinov2Model.from_pretrained(model_id)`
4. Chuyển model sang device đã chọn: `.to(device)`
5. Đặt model ở chế độ **evaluation** (tắt dropout, batchnorm): `.eval()`
6. Đọc các tham số preprocessing từ processor:
   - `resize_short_edge`: cạnh ngắn nhất sau resize (thường là 256)
   - `crop_size`: kích thước crop (thường là 224×224)
   - `image_mean`, `image_std`: giá trị chuẩn hóa ImageNet
   - `rescale_factor`: hệ số chia pixel (thường là 1/255)

**Ý nghĩa việc dùng `.eval()`:**
- Tắt `Dropout` (không drop ngẫu nhiên neurons)
- `BatchNorm` dùng thống kê training đã lưu, không tính lại
- Đảm bảo **tính nhất quán**: cùng ảnh → cùng embedding

---

### 5.2. `_resolve_device` — Chọn thiết bị tính toán

```python
@staticmethod
def _resolve_device(device: str | None) -> torch.device
```

- Nếu `device=None`: tự động chọn CUDA nếu có, ngược lại dùng CPU
- Nếu yêu cầu CUDA nhưng không có: raise `RuntimeError`

---

### 5.3. Pipeline tiền xử lý ảnh

Quy trình biến đổi ảnh gốc thành tensor đầu vào cho DINOv2:

```
Ảnh gốc (bất kỳ kích thước)
    │
    ▼ ImageOps.exif_transpose()
Sửa xoay theo EXIF metadata
    │
    ▼ .convert("RGB")
Đảm bảo 3 kênh màu (RGB), loại bỏ alpha channel
    │
    ▼ _resize_short_edge(256)
Resize: cạnh ngắn = 256px, giữ tỉ lệ aspect ratio
Ví dụ: 800×600 → 341×256 (cạnh ngắn từ 600→256, scale=256/600)
    │
    ▼ _center_crop(224×224)
Cắt vùng trung tâm 224×224 từ ảnh 341×256
    │
    ▼ np.asarray(dtype=float32)
Chuyển PIL → NumPy array, shape (224, 224, 3)
    │
    ▼ torch.from_numpy().permute(2,0,1)
Đổi chiều: (H, W, C) → (C, H, W), shape (3, 224, 224)
    │
    ▼ tensor * rescale_factor (÷ 255)
Pixel từ [0, 255] → [0.0, 1.0]
    │
    ▼ (tensor - mean) / std
Chuẩn hóa với mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
(giá trị ImageNet chuẩn)
    │
    ▼ torch.stack()
Gộp batch: list of (3,224,224) → tensor (B, 3, 224, 224)
```

**Tại sao Resize → CenterCrop (không resize thẳng về 224)?**
- Resize thẳng có thể bóp méo tỉ lệ ảnh
- Resize cạnh ngắn → CenterCrop giữ đúng tỉ lệ, lấy vùng trung tâm quan trọng nhất

---

### 5.4. `extract` — Trích xuất embedding chính

```python
@torch.inference_mode()
def extract(self, images: Sequence[Image.Image]) -> Tensor
```

```python
pixel_values = self.preprocess(images).to(self.device)   # (B, 3, 224, 224)
outputs = self.model(pixel_values=pixel_values)            # DINOv2 forward pass
cls_tokens = outputs.last_hidden_state[:, 0]              # (B, D) — CLS token
embeddings = functional.normalize(cls_tokens, p=2, dim=1) # L2 normalize
return embeddings.detach().cpu()                           # (B, D) trên CPU
```

**Tại sao dùng `@torch.inference_mode()`?**
- Tắt tính toán gradient (không cần backpropagation)
- Tiết kiệm bộ nhớ ~2-3x
- Tăng tốc inference

**Tại sao lấy CLS token (`[:, 0]`)?**
- Trong Vision Transformer, **CLS token** là token đặc biệt được prepend vào chuỗi patches
- Qua quá trình attention, CLS token **tích lũy thông tin** từ toàn bộ ảnh
- Sau training, CLS token embedding là **biểu diễn toàn cục** của ảnh

**Tại sao L2-normalize?**
- Sau L2-normalize, tất cả vector có độ dài = 1 (nằm trên hyper-sphere đơn vị)
- **Inner product = Cosine similarity** (vì ||a|| = ||b|| = 1)
- FAISS IndexFlatIP đo **inner product** → thực chất là **cosine similarity**
- Ảnh càng tương đồng về nội dung → cosine similarity càng gần 1

---

### 5.5. `extract_numpy` — Xuất định dạng NumPy

```python
def extract_numpy(self, images: Sequence[Image.Image]) -> np.ndarray
```

Gọi `extract()` rồi chuyển sang NumPy contiguous array dtype `float32` — định dạng mà FAISS yêu cầu.

---

## 6. Luồng dữ liệu tóm tắt

```
[list[PIL.Image]] 
    → preprocess() → Tensor(B, 3, 224, 224) 
    → DINOv2.forward() → last_hidden_state(B, num_patches+1, D)
    → [:, 0] → CLS tokens (B, D)
    → L2 normalize → (B, D), ||each row|| = 1
    → .numpy() → ndarray(B, D), float32
    → FAISS index
```

---

## 7. Ví dụ sử dụng

```python
from engine import FeatureExtractor
from PIL import Image

# Khởi tạo (sẽ download model lần đầu ~300MB-1.1GB tuỳ model)
extractor = FeatureExtractor(model_name="dinov2-large")

# Trích xuất embedding từ ảnh
img = Image.open("pho.jpg")
embedding = extractor.extract_numpy([img])
# → numpy array shape (1, 1024), dtype float32

# So sánh 2 ảnh
img1 = Image.open("banh_mi_1.jpg")
img2 = Image.open("banh_mi_2.jpg")
embs = extractor.extract_numpy([img1, img2])
similarity = float(embs[0] @ embs[1])  # inner product = cosine similarity
print(f"Độ tương đồng: {similarity:.4f}")  # gần 1 = rất tương đồng
```

---

## 8. Điểm đặc biệt kỹ thuật

| Điểm | Giải thích |
|---|---|
| L2-normalized embedding | Biến inner product thành cosine similarity |
| `@torch.inference_mode()` | Tắt gradient, tăng tốc và tiết kiệm RAM |
| `.eval()` mode | Đảm bảo kết quả nhất quán, không ngẫu nhiên |
| `non_blocking=True` | Truyền tensor CPU→GPU không đồng bộ, tăng throughput |
| `np.ascontiguousarray` | FAISS yêu cầu bộ nhớ liên tục (C-contiguous) |
| Đọc params từ processor | Tự động thích ứng với bất kỳ checkpoint DINOv2 nào |
