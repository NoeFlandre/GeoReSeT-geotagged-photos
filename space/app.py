"""The GeoReSeT photos explorer Space: the sample in data/ and the query encoder on ZeroGPU."""

import os
from pathlib import Path

import numpy as np
import spaces
from huggingface_hub import snapshot_download

from photos_explorer import theme
from photos_explorer.app import build
from photos_explorer.catalog import Catalog
from photos_explorer.explore import Explorer
from photos_explorer.search import HarrierEncoder, Search

SAMPLE_REPO = "NoeFlandre/GeoReSeT-Photos-Explorer-data"
DATA = Path(os.environ.get("EXPLORER_DATA") or snapshot_download(SAMPLE_REPO, repo_type="dataset"))

catalog = Catalog(DATA)
encoder = HarrierEncoder()


@spaces.GPU(duration=15)
def embed(text: str) -> np.ndarray:
    """The query encoder's embedding of `text`, on ZeroGPU."""
    return encoder(text)


demo = build(Explorer(catalog, Search(catalog, embed), np.random.default_rng()), catalog.revision)

if __name__ == "__main__":
    demo.launch(theme=theme.THEME, css=theme.CSS, js=theme.FORCE_DARK)
