"""Text-to-photo search over the caption embeddings.

The captions were embedded with microsoft/harrier-oss-v1-0.6b behind the GeoReSeT corpus instruction,
then L2-normalised; a query is embedded the same way, so a dot product is a cosine similarity. Only the
encoder needs a GPU (ZeroGPU on the Space): the ranking is a matrix-vector product on the CPU.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from photos_explorer.catalog import Catalog

MODEL = "microsoft/harrier-oss-v1-0.6b"
REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"  # the revision that embedded the captions
INSTRUCTION = "Instruct: Identify the land use or land cover described\nQuery: "
MAX_TOKENS = 512


class Encoder(Protocol):
    """Maps a text to its L2-normalised embedding."""

    def __call__(self, text: str) -> np.ndarray:
        """The unit-length embedding of a text."""


def instructed(query: str) -> str:
    """The query as the captions were embedded: behind the corpus instruction."""
    return INSTRUCTION + query.strip()


def rank(vectors: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows of `vectors` most similar to `query`, best first, and their cosine similarities."""
    scores = vectors @ query
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    order = top[np.argsort(-scores[top], kind="stable")]
    return order, scores[order]


class Search:
    """Finds the photos whose captions, by one model, best match a text."""

    def __init__(self, catalog: Catalog, encoder: Encoder) -> None:
        self.catalog = catalog
        self.encoder = encoder

    def __call__(self, text: str, model: str, k: int) -> list[tuple[int, float]]:
        """The `k` photos whose `model` captions best match `text`, with their scores."""
        if not text.strip():
            return []
        query = np.asarray(self.encoder(instructed(text)), dtype=np.float32)
        indices, scores = rank(self.catalog.vectors[model], query, k)
        return list(zip(indices.tolist(), scores.tolist(), strict=True))


class HarrierEncoder:  # pragma: no cover - needs the model; the Space runs it under ZeroGPU
    """Harrier, last-token pooling, L2-normalised, as for the captions: bfloat16 on a GPU, else float32.

    On ZeroGPU, CUDA looks available when the module loads, so the model goes to the GPU there.
    """

    def __init__(self) -> None:
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModel, AutoTokenizer  # ty: ignore[import-not-found]

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=dtype).eval().to(self.device)

    def __call__(self, text: str) -> np.ndarray:
        """The unit-length embedding of a text."""
        batch = self.tokenizer([text], max_length=MAX_TOKENS, truncation=True, return_tensors="pt")
        batch = batch.to(self.device)
        with self.torch.no_grad():
            vector = self.model(**batch).last_hidden_state[0, -1].float()
        return self.torch.nn.functional.normalize(vector, dim=0).cpu().numpy()
