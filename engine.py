"""DINOv2 feature extraction utilities for content-based image retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageOps
from torch import Tensor
from transformers import AutoImageProcessor, Dinov2Model
from transformers.utils import logging as transformers_logging


MODEL_ALIASES: dict[str, str] = {
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
    "dinov2-large": "facebook/dinov2-large",
    "dinov2-giant": "facebook/dinov2-giant",
}

# Streamlit inspects imported modules while the app runs. Transformers lazy
# image-processor aliases emit noisy deprecation warnings during that scan.
transformers_logging.set_verbosity_error()


class FeatureExtractor:
    """Extract L2-normalized DINOv2 CLS embeddings from PIL images.

    The extractor keeps the DINOv2 encoder in evaluation mode and performs the
    retrieval preprocessing explicitly: resize, center crop, convert to RGB,
    rescale pixel values, and normalize channels with the Hugging Face image
    processor statistics shipped with the selected checkpoint.

    Args:
        model_name: Alias or Hugging Face model identifier. The aliases
            ``dinov2-small``, ``dinov2-base``, ``dinov2-large``, and
            ``dinov2-giant`` are supported by default.
        device: Torch device string. If omitted, CUDA is selected when
            available and CPU is used otherwise.
    """

    def __init__(self, model_name: str = "dinov2-small", device: str | None = None) -> None:
        self.model_name = model_name
        self.model_id = MODEL_ALIASES.get(model_name, model_name)
        self.device = self._resolve_device(device)

        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = Dinov2Model.from_pretrained(self.model_id)
        except Exception as exc:
            raise RuntimeError(
                f"Unable to load DINOv2 resources for '{self.model_id}'."
            ) from exc

        self.model.to(self.device)
        self.model.eval()
        self.resize_short_edge = self._read_resize_short_edge()
        self.crop_size = self._read_crop_size()
        self.image_mean = torch.tensor(
            self.processor.image_mean, dtype=torch.float32
        ).view(3, 1, 1)
        self.image_std = torch.tensor(
            self.processor.image_std, dtype=torch.float32
        ).view(3, 1, 1)
        self.rescale_factor = float(getattr(self.processor, "rescale_factor", 1.0 / 255.0))

    @staticmethod
    def _resolve_device(device: str | None) -> torch.device:
        """Resolve an explicit or automatic Torch device.

        Args:
            device: Requested device string or ``None`` for auto selection.

        Returns:
            A validated Torch device object.

        Raises:
            RuntimeError: If CUDA is requested but not available.
        """

        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
        return resolved

    def _read_resize_short_edge(self) -> int:
        """Read the checkpoint resize short edge from the image processor."""

        size: Any = getattr(self.processor, "size", None)
        if isinstance(size, dict):
            if "shortest_edge" in size:
                return int(size["shortest_edge"])
            if "height" in size and "width" in size:
                return int(max(size["height"], size["width"]))
        if isinstance(size, int):
            return size
        return 256

    def _read_crop_size(self) -> tuple[int, int]:
        """Read the checkpoint center-crop size from the image processor."""

        crop_size: Any = getattr(self.processor, "crop_size", None)
        if isinstance(crop_size, dict):
            height = int(crop_size.get("height", crop_size.get("shortest_edge", 224)))
            width = int(crop_size.get("width", height))
            return height, width
        if isinstance(crop_size, int):
            return crop_size, crop_size
        return 224, 224

    def preprocess(self, images: Sequence[Image.Image]) -> Tensor:
        """Preprocess PIL images for DINOv2 inference.

        Args:
            images: Non-empty sequence of PIL images.

        Returns:
            Batch tensor with shape ``(B, 3, H, W)`` on CPU.

        Raises:
            ValueError: If no images are supplied.
            TypeError: If an input item is not a PIL image.
        """

        if not images:
            raise ValueError("At least one image is required for feature extraction.")

        processed = [self._preprocess_one(image) for image in images]
        return torch.stack(processed, dim=0)

    def _preprocess_one(self, image: Image.Image) -> Tensor:
        """Apply RGB conversion, resize, crop, rescale, and normalization."""

        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, received {type(image)!r}.")

        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        resized = self._resize_short_edge(rgb_image, self.resize_short_edge)
        cropped = self._center_crop(resized, self.crop_size)
        array = np.asarray(cropped, dtype=np.float32)
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        tensor = tensor * self.rescale_factor
        return (tensor - self.image_mean) / self.image_std

    @staticmethod
    def _resize_short_edge(image: Image.Image, short_edge: int) -> Image.Image:
        """Resize an image while preserving aspect ratio.

        Args:
            image: RGB PIL image.
            short_edge: Requested size of the shorter image edge.

        Returns:
            Resized PIL image.
        """

        width, height = image.size
        if min(width, height) == short_edge:
            return image

        scale = short_edge / float(min(width, height))
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        return image.resize((new_width, new_height), Image.Resampling.BICUBIC)

    @staticmethod
    def _center_crop(image: Image.Image, crop_size: tuple[int, int]) -> Image.Image:
        """Center crop an image to the target height and width."""

        crop_height, crop_width = crop_size
        width, height = image.size
        left = max(0, (width - crop_width) // 2)
        top = max(0, (height - crop_height) // 2)
        right = min(width, left + crop_width)
        bottom = min(height, top + crop_height)
        cropped = image.crop((left, top, right, bottom))
        if cropped.size != (crop_width, crop_height):
            cropped = cropped.resize((crop_width, crop_height), Image.Resampling.BICUBIC)
        return cropped

    @torch.inference_mode()
    def extract(self, images: Sequence[Image.Image]) -> Tensor:
        """Extract normalized embeddings from a batch of PIL images.

        Args:
            images: Non-empty sequence of PIL images.

        Returns:
            CPU tensor with shape ``(B, D)``. Every row has L2 norm close to 1.
        """

        pixel_values = self.preprocess(images).to(self.device, non_blocking=True)
        outputs = self.model(pixel_values=pixel_values)
        cls_tokens = outputs.last_hidden_state[:, 0]
        embeddings = functional.normalize(cls_tokens, p=2, dim=1)
        return embeddings.detach().cpu()

    def extract_numpy(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Extract float32 NumPy embeddings suitable for FAISS.

        Args:
            images: Non-empty sequence of PIL images.

        Returns:
            Contiguous NumPy array with shape ``(B, D)``.
        """

        features = self.extract(images).numpy().astype(np.float32, copy=False)
        return np.ascontiguousarray(features)
