"""Where the inputs and the work files live. Set from the environment, never hard-coded."""

import os
from pathlib import Path


def audit_root() -> Path:
    """Folder with raw/, ananthu/ and data/photos/ (see manifest.py for the files read)."""
    return Path(os.environ.get("AUDIT_ROOT", "."))


def work_root() -> Path:
    """Folder for the manifest and the temporary files of the run."""
    return Path(os.environ.get("RECOVERY_ROOT", "recovery_work"))


def hf_token() -> str | None:
    """Write token for the Hub, read from HF_TOKEN. Never stored in code or files."""
    return os.environ.get("HF_TOKEN")


def job_work(step: str) -> Path:
    """The folder where a step of a Grid'5000 job keeps its temporary files: one per job.

    Outside a job it is `local`.
    """
    return work_root() / step / os.environ.get("OAR_JOB_ID", "local")
