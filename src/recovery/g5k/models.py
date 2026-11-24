"""The captioners the Grid'5000 workers can run, and where each keeps its files on a site and on the Hub.

Run:  python -m recovery.g5k.models gemma   (prints the site folders of the captioner: venv, model)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from recovery import layout


@dataclass(frozen=True)
class Profile:
    """One captioner: its name, the Hub folder of its captions, and its files on a site."""

    name: str
    folder: str  # the Hub folder of its captions, one per model
    venv: str  # the site folder holding venv.tar.zst, the caption virtualenv
    model: str  # the site folder holding the model files
    prepare: str  # the script that checks the environment of a site, then writes its fingerprint
    env_files: tuple[str, ...]  # the files the environment is built from: its fingerprint


PROFILES = {
    "gemma": Profile(
        name="gemma",
        folder=f"captions/{layout.GEMMA}",
        venv="georeset-env",
        model="georeset-env/model",
        prepare="georeset/scripts/g5k/prepare.sh",
        env_files=(
            "scripts/g5k/caption-env/pyproject.toml",
            "scripts/g5k/caption-env/uv.lock",
            "scripts/g5k/prepare.sh",
            "src/recovery/model.txt",
        ),
    ),
}


if __name__ == "__main__":  # pragma: no cover
    profile = PROFILES[sys.argv[1]]
    print(profile.venv, profile.model)
