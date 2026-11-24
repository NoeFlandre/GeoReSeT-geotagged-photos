"""Where the files of a source sit on the Hub.

Data, embeddings, scores and shape360 are one folder per platform: folder/<source>/. Captions and caption
embeddings are one folder per caption model, then per platform: folder/<model>/<source>/.
"""

from __future__ import annotations

GEMMA = "gemma-4-E4B-it"  # the captions of google/gemma-4-E4B-it
LFM = "LFM3-VL-2B"  # the captions of LiquidAI/LFM3-VL-2B
CAPTION_MODELS = (GEMMA, LFM)
MODEL_FOLDERS = ("captions", "caption_embeddings")


def source_folders(folder: str, source: str) -> list[str]:
    """The Hub folders, each ending in /, that hold the files of one source under `folder`."""
    if folder in MODEL_FOLDERS:
        return [f"{folder}/{model}/{source}/" for model in CAPTION_MODELS]
    return [f"{folder}/{source}/"]


def flat(path: str) -> str:
    """A repo path as one local file name, so files of different folders never share a name."""
    return path.replace("/", "-")
