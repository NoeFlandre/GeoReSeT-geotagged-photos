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
    """Copy one embedding file of the source to our repo: its new photos, float16, scaled to unit length."""
    import argparse
    import sys

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    from recovery import hub
    from recovery.config import hf_token

    parser = argparse.ArgumentParser(prog="python -m recovery inat-port", description=__doc__)
    parser.add_argument("--source-file", required=True, help="a file of embeddings/ in the source dataset")
    parser.add_argument("--rows", type=int, default=25_000, help="rows of each part (about 40 MB)")
    parser.add_argument("--folder", default=f"embeddings/{PLATFORM}", help="repo folder of the parts")
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    source = "NoeFlandre/inat-landscape-filtering"
    repo_folder = args.folder
    existing = [path for path in hub.list_files(api, f"{repo_folder}/")]
    known = {
        str(i) for table in hub.read_each(fs, existing, ["photo_id"]) for i in table["photo_id"].to_pylist()
    }
    numbers = [int(Path(path).stem.removeprefix("part-")) for path in existing]
    with fs.open(f"datasets/{source}/{args.source_file}", "rb") as handle:
        table = pq.read_table(handle, columns=["photo_id", "embedding"])
    ids = new_photo_ids(table, known)
    keep = [str(i) not in known for i in table.column("photo_id").to_pylist()]
    rows = table.filter(pa.array(keep)).column("embedding").combine_chunks().flatten().to_numpy()
    vectors = rows.reshape(len(ids), DIM)
    work = Path(os.environ.get("RECOVERY_ROOT", ".")) / "inat_port"
    work.mkdir(parents=True, exist_ok=True)
    adds = []
    start = max(numbers, default=-1) + 1
    for offset, part in enumerate(split(embedding_table(ids, vectors), args.rows)):
        local = work / part_name(start + offset)
        pq.write_table(part, local, compression="zstd")
        adds.append((local, f"{repo_folder}/{part_name(start + offset)}"))
    hub.commit(api, adds, [], f"iNaturalist embeddings: {len(ids):,} photos from {args.source_file}")
    print(f"{len(ids):,} photos in {len(adds)} parts", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
