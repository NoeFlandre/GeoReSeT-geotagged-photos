"""The iNaturalist photos of NoeFlandre/inat-landscape-filtering, unified with the inat_landscape source.

Every photo becomes an index row without an image (status "not stored", with its medium-size URL) and an
embedding stored as float16 and scaled to unit length, the format of every other embedding of the dataset.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from recovery.embed import DIM, normalise

PLATFORM = "inat_landscape"
EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field("photo_id", pa.string()),
        pa.field("embedding", pa.list_(pa.float16(), DIM)),
    ],
    metadata={b"model": b"google/siglip2-base-patch16-224", b"normalised": b"true"},
)


def embedding_table(photo_ids: Sequence[str], vectors: np.ndarray) -> pa.Table:
    """One row per photo: its embedding scaled to unit length, as float16."""
    scaled = normalise(np.asarray(vectors, dtype=np.float32)).astype(np.float16)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(scaled.ravel(), pa.float16()), DIM)
    return pa.table(
        {"photo_id": pa.array(photo_ids, pa.string()), "embedding": embedding}, schema=EMBEDDING_SCHEMA
    )


def index_row(source: dict[str, Any]) -> dict[str, Any]:
    """The index row of one photo of the source table, with no image stored."""
    return {
        "origin": PLATFORM,
        "platform": PLATFORM,
        "photo_id": str(source["photo_id"]),
        "url": source["url_medium"],
        "lat": source["latitude"],
        "lon": source["longitude"],
        "captured_at": source["observed_on"],
        "license": source["license"],
        "country": None,
        "continent": None,
        "url_expires": None,
        "scene_id": None,
        "cluster_id": None,
        "status": "not stored",
        "bytes": 0,
        "shard": None,
        "embedded": True,
    }


def split(table: pa.Table, rows: int) -> list[pa.Table]:
    """The table in consecutive parts of at most `rows` rows."""
    return [table.slice(start, rows) for start in range(0, table.num_rows, rows)]


def part_name(number: int) -> str:
    """The file name of an embedding part, numbered like the existing ones (part-NNNNN.parquet)."""
    return f"part-{number:05d}.parquet"


def new_photo_ids(source: pa.Table, known: set[str]) -> list[str]:
    """The photo ids of the source that are not in the dataset yet, in the source's order."""
    return [str(photo_id) for photo_id in source.column("photo_id").to_pylist() if str(photo_id) not in known]


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Copy this worker's source embedding files, as new photos only, float16 scaled to unit length.

    The workers split the source's files between them (--worker K of --workers N). Parts go to --folder, which
    is staged outside the dataset config until the copy is complete.
    """
    import argparse
    import sys

    from huggingface_hub import HfApi, HfFileSystem

    from recovery import hub
    from recovery.config import hf_token

    parser = argparse.ArgumentParser(prog="python -m recovery inat-port", description=__doc__)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rows", type=int, default=25_000, help="rows of each part (about 40 MB)")
    parser.add_argument("--folder", default="embeddings_port/inat_landscape", help="repo folder of the parts")
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    source = "NoeFlandre/inat-landscape-filtering"
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    known = {
        str(i)
        for table in hub.read_each(fs, hub.list_files(api, f"embeddings/{PLATFORM}/"), ["photo_id"])
        for i in table["photo_id"].to_pylist()
    }
    files = sorted(
        f.path
        for f in api.list_repo_tree(source, path_in_repo="embeddings", repo_type="dataset", recursive=True)
        if f.path.endswith(".parquet")
    )
    work = Path(os.environ.get("RECOVERY_ROOT", ".")) / "inat_port"
    work.mkdir(parents=True, exist_ok=True)
    adds = []
    for index, path in enumerate(files):
        if index % args.workers != args.worker:
            continue
        with fs.open(f"datasets/{source}/{path}", "rb") as handle:
            table = pq.read_table(handle, columns=["photo_id", "embedding"])
        ids = new_photo_ids(table, known)
        if not ids:
            continue
        keep = pa.array([str(i) not in known for i in table.column("photo_id").to_pylist()])
        rows = table.filter(keep).column("embedding").combine_chunks().flatten().to_numpy()
        for split_index, part in enumerate(
            split(embedding_table(ids, rows.reshape(len(ids), DIM)), args.rows)
        ):
            local = work / staged_part_name(index, split_index).replace("/", "_")
            pq.write_table(part, local, compression="zstd")
            adds.append((local, f"{args.folder}/{staged_part_name(index, split_index)}"))
    hub.commit(
        api, adds, [], f"iNaturalist embeddings, worker {args.worker}/{args.workers}: {len(adds)} parts"
    )
    print(f"worker {args.worker}: {len(adds)} parts", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()


PART_BASE = 1000  # the staged parts are numbered from here, so no two workers pick the same name


def source_slice(files: Sequence[str], worker: int, workers: int) -> list[str]:
    """The source files of one worker: every `workers`-th file, from its offset `worker`."""
    return [path for index, path in enumerate(files) if index % workers == worker]


def staged_part_name(source_index: int, split: int) -> str:
    """The name of one part of a source file: its index among the source files, then its split."""
    return part_name(PART_BASE + source_index * 100 + split)
