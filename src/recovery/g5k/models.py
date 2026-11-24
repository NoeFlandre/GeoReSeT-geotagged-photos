"""The captioners the Grid'5000 workers can run, and where each keeps its files on a site and on the Hub.

Run:  python -m recovery.g5k.models NAME   (prints the venv, model, project and model file of a captioner)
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
    prepare: str  # the script that prepares the environment of a site
    project: str  # the uv project of the virtualenv
    model_file: str  # the file naming the model and its revision
    env_files: tuple[str, ...]  # the files the environment is built from: its fingerprint


PREPARE = "georeset/scripts/g5k/prepare.sh"
PROFILES = {
    "gemma": Profile(
        name="gemma",
        folder=f"captions/{layout.GEMMA}",
        venv="georeset-env",
        model="georeset-env/model",
        prepare=PREPARE,
        project="scripts/g5k/caption-env",
        model_file="src/recovery/model.txt",
        env_files=(
            "scripts/g5k/caption-env/pyproject.toml",
            "scripts/g5k/caption-env/uv.lock",
            "scripts/g5k/prepare.sh",
            "src/recovery/model.txt",
        ),
    ),
    "lfm": Profile(
        name="lfm",
        folder=f"captions/{layout.LFM}",
        venv="georeset-lfm-env",
        model="georeset-lfm-env/model",
        prepare=PREPARE,
        project="scripts/g5k/lfm-env",
        model_file="src/recovery/lfm.txt",
        env_files=(
            "scripts/g5k/lfm-env/pyproject.toml",
            "scripts/g5k/lfm-env/uv.lock",
            "scripts/g5k/prepare.sh",
            "src/recovery/lfm.txt",
        ),
    ),
}


if __name__ == "__main__":  # pragma: no cover
    profile = PROFILES[sys.argv[1]]
    print(profile.venv, profile.model, profile.project, profile.model_file)
