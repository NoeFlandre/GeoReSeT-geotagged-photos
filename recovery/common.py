"""Shared schema and helpers for the photo recovery.

Every file the recovery writes is Parquet. Photo shards hold the image bytes in an
`image` column typed as the Hugging Face `Image` feature, so the dataset viewer shows them.
"""

import json

import pyarrow as pa
from huggingface_hub import HfFileSystem, HfApi

REPO = "NoeFlandre/GeoReSeT-geotagged-photos"
SOURCES = {
    "mapillary": "mapillary",
    "inaturalist": "inaturalist",
    "kartaview": "kartaview",
    "flickr": "flickr",
}

_VALUE = lambda dtype: {"dtype": dtype, "_type": "Value"}  # noqa: E731
FEATURES = {
    "image": {"_type": "Image"},
    "origin": _VALUE("string"),        # "raw" (geo-rag raw table) or "cluster_sample" (cluster viewer data)
    "platform": _VALUE("string"),
    "photo_id": _VALUE("string"),
    "status": _VALUE("string"),        # "ok" or the failure ("http_404", "http_403", ...)
    "url": _VALUE("string"),           # link as stored in the source
    "fetch_url": _VALUE("string"),     # link actually downloaded (iNaturalist: medium size)
    "bytes": _VALUE("int64"),
    "lat": _VALUE("float64"),
    "lon": _VALUE("float64"),
    "captured_at": _VALUE("string"),
    "license": _VALUE("string"),
    "country": _VALUE("string"),
    "continent": _VALUE("string"),
    "scene_id": _VALUE("int32"),
    "cluster_id": _VALUE("int64"),
    "url_expires": _VALUE("string"),   # signed links only (Mapillary CDN): hex unix time
}

SCHEMA = pa.schema(
    [
        pa.field("image", pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
        pa.field("origin", pa.string()),
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("status", pa.string()),
        pa.field("url", pa.string()),
        pa.field("fetch_url", pa.string()),
        pa.field("bytes", pa.int64()),
        pa.field("lat", pa.float64()),
        pa.field("lon", pa.float64()),
        pa.field("captured_at", pa.string()),
        pa.field("license", pa.string()),
        pa.field("country", pa.string()),
        pa.field("continent", pa.string()),
        pa.field("scene_id", pa.int32()),
        pa.field("cluster_id", pa.int64()),
        pa.field("url_expires", pa.string()),
    ],
    metadata={b"huggingface": json.dumps({"info": {"features": FEATURES}}).encode()},
)


def hub_state(token: str, source: str) -> tuple[set, int]:
    """Photos already stored as ok, and the next shard number, read from the Hub (no local state needed)."""
    api = HfApi(token=token)
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(f"data/{source}/shard-") and f.endswith(".parquet"))
    if not files:
        return set(), 0
    import pyarrow.parquet as pq
    fs = HfFileSystem(token=token)
    done = set()
    for f in files:
        with fs.open(f"datasets/{REPO}/{f}", "rb") as fh:
            t = pq.read_table(fh, columns=["platform", "photo_id", "status"])
        for p, i, s in zip(t["platform"].to_pylist(), t["photo_id"].to_pylist(), t["status"].to_pylist()):
            if s == "ok":
                done.add((p, i))
    next_no = max(int(f.split("shard-")[1].split(".")[0]) for f in files) + 1
    return done, next_no
