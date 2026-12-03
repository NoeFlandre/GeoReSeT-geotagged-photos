"""Query encoding: on a ZeroGPU when one is free, else on the CPU, slower but always there.

Adapted from the GeoReSeT Corpus Explorer's ``explorer/encoder.py`` (GeoReSeT-Corpus main, 4851216).
ZeroGPU gives each visitor a daily GPU quota; past it (or when no GPU is free) the GPU call fails. Then the
query is encoded on the CPU by a second copy of the model, loaded the first time it is needed, and the visitor
is told why the search is slower.
"""

import logging
from collections.abc import Callable

import gradio as gr
import numpy as np

Encode = Callable[[str], np.ndarray]
SLOWER = "No GPU free for you right now, so this search ran on the CPU: a few seconds slower."


def with_fallback(
    fast: Encode, load_slow: Callable[[], Encode], warn: Callable[[str], object] = gr.Warning
) -> Encode:
    """``fast``, or, when it fails, the encoder ``load_slow`` returns (loaded once), with a ``warn``ing."""
    slow: list[Encode] = []

    def encode(query: str) -> np.ndarray:
        try:
            return fast(query)
        except Exception:
            logging.getLogger(__name__).warning("GPU encoding failed; using the CPU", exc_info=True)
            warn(SLOWER)
            if not slow:
                slow.append(load_slow())
            return slow[0](query)

    return encode
