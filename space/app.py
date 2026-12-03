"""The GeoReSeT Photos Explorer Space: downloads its sample, loads the query encoder, then serves the page.

Adapted from the GeoReSeT Corpus Explorer's ``app.py`` (GeoReSeT-Corpus main, 4851216). On ZeroGPU the encoder
is placed on ``cuda`` here, at import, and only runs on a GPU inside ``encode_on_gpu``. Without a GPU for the
visitor, queries are encoded on the CPU instead (``photos_explorer.encoder``).
"""

import os
from pathlib import Path

import numpy as np
import spaces
from huggingface_hub import snapshot_download

from photos_explorer import ui
from photos_explorer.corpus import Corpus
from photos_explorer.encoder import with_fallback
from photos_explorer.search import HarrierEncoder

SAMPLE_REPO = "NoeFlandre/GeoReSeT-Photos-Explorer-data"
DATA = Path(os.environ.get("EXPLORER_DATA") or snapshot_download(SAMPLE_REPO, repo_type="dataset"))
corpus = Corpus(DATA)
gpu_encoder = HarrierEncoder("cuda")


@spaces.GPU(duration=15)
def encode_on_gpu(query: str) -> np.ndarray:
    """The query encoded on a ZeroGPU, when one is free for this visitor."""
    return gpu_encoder(query)


demo = ui.blocks(
    ui.Explorer(corpus, with_fallback(encode_on_gpu, lambda: HarrierEncoder("cpu")), np.random.default_rng())
)

if __name__ == "__main__":
    ui.launch(demo)
