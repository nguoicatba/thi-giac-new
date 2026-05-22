# Report outline

## 1. Introduction

- Motivation for content-based image retrieval in product search.
- Problem statement for Vietnamese food image retrieval.
- Objectives, scope, and expected outputs of the project.

## 2. Theoretical background

- CBIR pipeline: query image, feature extraction, vector search, ranking.
- Vision Transformer representation learning.
- DINOv2 feature embeddings and the CLS token.
- Similarity metrics: cosine similarity, inner product, L2 normalization.
- Approximate nearest-neighbor search and FAISS.

## 3. Dataset

- VinaFood21 overview and citation.
- Local second Vietnamese food dataset folder structure and source note.
- Source split statistics and merged canonical dish labels.
- Exact duplicate audit and retained-duplicate policy.
- Dataset manifest fields: image path, source, raw label, dish label, SHA-256.
- Image preprocessing and data quality considerations.

## 4. System design

- Module architecture diagram.
- Feature Engine responsibilities.
- Offline Indexing Pipeline responsibilities.
- Evaluation Pipeline responsibilities.
- Streamlit UI responsibilities.
- Artifact formats: FAISS index and metadata pickle.

## 5. Methodology

- DINOv2-small and DINOv2-base configuration.
- Resize, center crop, normalization, CLS extraction, L2 normalization.
- Exact FlatIP indexing.
- HNSW indexing and tunable parameters.
- Retrieval workflow for uploaded and dataset queries.

## 6. Evaluation protocol

- Same-gallery evaluation over the chosen merged food split.
- Relevance rule: same canonical dish label.
- Self-match removal before metric computation.
- Recall@1, Recall@10, Recall@100 definitions.
- Effect of retaining exact duplicate image files on metrics.
- Runtime environment and reproducibility settings.

## 7. Experiments and results

- Comparison table for DINOv2-small versus DINOv2-base.
- Comparison table for FlatIP versus HNSW.
- Recall and latency plots.
- Qualitative retrieval examples.
- Failure cases and confusion patterns.

## 8. Demo application

- Sidebar controls and artifact selection.
- Uploaded-image query workflow.
- Random food query workflow.
- Result grid and displayed similarity information.

## 9. Discussion

- Accuracy versus speed tradeoff.
- Memory and indexing cost.
- Limits of frozen global image descriptors.
- Effect of product background, viewpoint, and fine-grained detail.

## 10. Conclusion and future work

- Summary of achieved system.
- Key empirical findings.
- Possible extensions: re-ranking, local features, fine-tuning, hybrid text-image retrieval.

## References

- VinaFood21 paper.
- Source note or citation for the second local Vietnamese food dataset after it is confirmed.
- DINOv2 paper and model documentation.
- FAISS paper and documentation.
- Hugging Face Transformers and Datasets documentation.
