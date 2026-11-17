"""The caption work for g5k-dispatch: per source, the photo shards with no caption file yet.

`python -m recovery caption-pending` prints JSON, a list of work items with the most pending first, for the
`pending` command of g5k-dispatch (scripts/g5k/caption.dispatch.yaml). Reads the Hub only; no GPU, no model.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from huggingface_hub import HfApi

from recovery import hub
from recovery.config import hf_token
from recovery.schema import SOURCES

GPU_MEMORY_GB = 40  # the model in bfloat16 with its cache: only GPUs of 40 GB or more
PARTS = 60  # up to this many jobs of one source run at once, each on its own part of the shards
PROMPT_VERSION = "caption-v2"  # the prompt of the full run, as approved from the pilot


@dataclass(frozen=True)
class WorkItem:
    """One source: `remaining` photo shards still to caption, `done` already captioned. The jobs of one batch
    take their own part of the shards (SHARD_INDEX of SHARD_COUNT), so the item is exclusive."""

    key: str
    memory_gb: int
    remaining: int
    done: int
    exclusive: bool = False
    parts: int = PARTS
    env: dict[str, str] = field(default_factory=lambda: {"PROMPT_VERSION": PROMPT_VERSION})


def work_items(api: hub.HubApi, sources: Sequence[str] = SOURCES) -> list[WorkItem]:
    items = []
    for source in sources:
        shards = {Path(p).name for p in hub.list_shards(api, source)}
        captioned = {Path(p).name for p in hub.list_files(api, f"captions/{source}/")}
        if shards - captioned:
            items.append(WorkItem(source, GPU_MEMORY_GB, len(shards - captioned), len(shards & captioned)))
    return sorted(items, key=lambda item: -item.remaining)


def main() -> None:
    print(json.dumps([asdict(item) for item in work_items(HfApi(token=hf_token()))]))


if __name__ == "__main__":
    main()
