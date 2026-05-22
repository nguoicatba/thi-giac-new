"""Streamlit retrieval demo for merged Vietnamese food image datasets."""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Any

import faiss
import streamlit as st
from PIL import Image, ImageOps

from engine import FeatureExtractor, MODEL_ALIASES
from food_dataset import FOOD_SPLITS, open_record_image
from indexer import artifact_paths


ARTIFACT_ROOT = Path("artifacts")
INDEX_TYPES = ("flat", "hnsw")


@st.cache_resource(show_spinner=False)
def load_feature_engine(model_name: str) -> FeatureExtractor:
    """Load one cached DINOv2 feature extractor for the UI."""

    return FeatureExtractor(model_name=model_name)


@st.cache_resource(show_spinner=False)
def load_index(index_path: str) -> faiss.Index:
    """Load a serialized FAISS index for Streamlit retrieval."""

    try:
        return faiss.read_index(index_path)
    except Exception as exc:
        raise RuntimeError(f"Unable to read FAISS index at {index_path}.") from exc


@st.cache_resource(show_spinner=False)
def load_metadata(metadata_path: str) -> dict[str, Any]:
    """Load row-aligned metadata created by ``indexer.py``."""

    try:
        with Path(metadata_path).open("rb") as handle:
            payload = pickle.load(handle)
    except Exception as exc:
        raise RuntimeError(f"Unable to read metadata at {metadata_path}.") from exc

    if "entries" not in payload or "config" not in payload:
        raise ValueError("Metadata payload must contain 'entries' and 'config'.")
    return payload


def read_uploaded_image(uploaded_file: Any) -> Image.Image:
    """Decode an uploaded image as an EXIF-corrected RGB PIL image."""

    try:
        return ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc


def search_index(
    index: faiss.Index,
    extractor: FeatureExtractor,
    query_image: Image.Image,
    k: int,
    self_dataset_index: int | None,
    metadata_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run FAISS search and return ranked UI records."""

    search_k = min(index.ntotal, k + (1 if self_dataset_index is not None else 0))
    if search_k < 1:
        return []

    scores, ids = index.search(extractor.extract_numpy([query_image]), search_k)
    results: list[dict[str, Any]] = []
    for score, faiss_id in zip(scores[0], ids[0]):
        if faiss_id < 0 or faiss_id >= len(metadata_entries):
            continue
        entry = dict(metadata_entries[int(faiss_id)])
        if self_dataset_index is not None and entry.get("dataset_index") == self_dataset_index:
            continue
        entry["rank"] = len(results) + 1
        entry["score"] = float(score)
        entry["distance"] = float(1.0 - score)
        results.append(entry)
        if len(results) == k:
            break
    return results


def show_result_grid(results: list[dict[str, Any]]) -> None:
    """Render retrieved food images, distances, and source metadata."""

    columns = st.columns(3)
    for offset, result in enumerate(results):
        column = columns[offset % len(columns)]
        with column:
            st.image(open_record_image(result), use_container_width=True)
            st.caption(
                f"#{result['rank']} | dish={result['dish_label']} | "
                f"distance={result['distance']:.4f} | similarity={result['score']:.4f}"
            )
            st.caption(
                f"source={result['source_dataset']} | "
                f"split={result['source_split']} | raw_label={result['source_label']}"
            )


def main() -> None:
    """Render the local Vietnamese food retrieval demo."""

    st.set_page_config(page_title="DINOv2 Food CBIR", layout="wide")
    st.title("DINOv2 + FAISS Vietnamese Food Retrieval")
    st.caption("Merged VinaFood21 and local Vietnamese food dataset")

    with st.sidebar:
        st.header("Retrieval settings")
        model_name = st.selectbox("Model", options=sorted(MODEL_ALIASES), index=2)
        index_type = st.selectbox("FAISS index", options=INDEX_TYPES)
        result_count = st.slider("Results K", min_value=1, max_value=24, value=9)
        split = st.selectbox("Gallery split", options=FOOD_SPLITS, index=0)

    index_path, metadata_path = artifact_paths(ARTIFACT_ROOT, model_name, split, index_type)
    if not index_path.exists() or not metadata_path.exists():
        st.error(
            "Missing food gallery artifacts. Build them first with "
            f"`python indexer.py --model {model_name} --split {split} "
            f"--index-type {index_type}`."
        )
        st.stop()

    try:
        metadata_payload = load_metadata(str(metadata_path))
        metadata_entries = metadata_payload["entries"]
        index = load_index(str(index_path))
        extractor = load_feature_engine(model_name)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    upload_tab, dataset_tab = st.tabs(("Upload image", "Random food query"))
    query_image: Image.Image | None = None
    self_dataset_index: int | None = None

    with upload_tab:
        uploaded_file = st.file_uploader(
            "Query image",
            type=("jpg", "jpeg", "png", "webp"),
        )
        if uploaded_file is not None:
            try:
                query_image = read_uploaded_image(uploaded_file)
                st.session_state.active_random_food_query = None
            except ValueError as exc:
                st.error(str(exc))

    with dataset_tab:
        if "random_food_index" not in st.session_state:
            st.session_state.random_food_index = random.randrange(len(metadata_entries))
        if st.button("Sample another food image"):
            st.session_state.random_food_index = random.randrange(len(metadata_entries))
        random_index = int(st.session_state.random_food_index)
        random_entry = metadata_entries[random_index]
        st.image(open_record_image(random_entry), width=360)
        st.caption(
            f"dish={random_entry['dish_label']} | source={random_entry['source_dataset']} | "
            f"raw_label={random_entry['source_label']}"
        )
        if st.button("Use random image as query", type="primary"):
            st.session_state.active_random_food_query = random_index

    active_random = st.session_state.get("active_random_food_query")
    if query_image is None and active_random is not None:
        self_dataset_index = int(active_random)
        query_image = open_record_image(metadata_entries[self_dataset_index])

    if query_image is None:
        st.info("Upload an image or choose a random food image to run retrieval.")
        return

    left, right = st.columns((1, 2))
    with left:
        st.subheader("Query")
        st.image(query_image, use_container_width=True)
    with right:
        st.subheader("Top results")
        try:
            results = search_index(
                index=index,
                extractor=extractor,
                query_image=query_image,
                k=result_count,
                self_dataset_index=self_dataset_index,
                metadata_entries=metadata_entries,
            )
            show_result_grid(results)
        except Exception as exc:
            st.exception(exc)


if __name__ == "__main__":
    main()
