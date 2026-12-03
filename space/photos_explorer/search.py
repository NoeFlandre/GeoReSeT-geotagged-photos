"""The query encoder: microsoft/harrier-oss-v1-0.6b behind the corpus instruction, as for the captions.

A query is L2-normalised like the captions, so a dot product is a cosine similarity. On the Space it runs on a
ZeroGPU when one is free and on the CPU otherwise (``encoder.with_fallback``).
"""

from __future__ import annotations

import numpy as np

MODEL = "microsoft/harrier-oss-v1-0.6b"
REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"  # the revision that embedded the captions
INSTRUCTION = "Instruct: Identify the land use or land cover described\nQuery: "
MAX_TOKENS = 512


def instructed(query: str) -> str:
    """The query as the captions were embedded: behind the corpus instruction."""
    return INSTRUCTION + query.strip()


class HarrierEncoder:  # pragma: no cover - needs the model; the Space runs it on a GPU or the CPU
    """Harrier, last-token pooling, L2-normalised: bfloat16 on a GPU, float32 on the CPU."""

    def __init__(self, device: str) -> None:
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModel, AutoTokenizer  # ty: ignore[import-not-found]

        self.torch = torch
        self.device = device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=dtype).eval().to(device)

    def __call__(self, query: str) -> np.ndarray:  # noqa: D102 - see the class
        batch = self.tokenizer(
            [instructed(query)], max_length=MAX_TOKENS, truncation=True, return_tensors="pt"
        )
        batch = batch.to(self.device)
        with self.torch.no_grad():
            vector = self.model(**batch).last_hidden_state[0, -1].float()
        return self.torch.nn.functional.normalize(vector, dim=0).cpu().numpy()
