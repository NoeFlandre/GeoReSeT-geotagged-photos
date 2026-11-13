import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import origin
from recovery.schema import SCHEMA


def _shard(path, origins, ids=None, platform="flickr"):
    """A shard with the Hub schema: one row per photo, with the origin given (None for empty)."""
    ids = ids or [str(i) for i in range(len(origins))]
    rows = [
        {"image": None, "origin": o, "platform": platform, "photo_id": i, "status": "ok"}
        for o, i in zip(origins, ids, strict=True)
    ]
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


MANIFEST = pl.DataFrame(
    {
        "origin": ["raw", "raw", "cluster_sample", "raw"],
        "platform": ["flickr", "flickr", "flickr", "mapillary"],
        "photo_id": ["0", "1", "2", "9"],
    }
)


def test_origins_has_one_row_per_photo():
    twice = pl.concat([MANIFEST, MANIFEST.head(1)])
    lookup = origin.origins(twice)
    assert lookup.height == 4
    assert lookup.columns == ["platform", "photo_id", "origin"]


def test_fill_origin_sets_only_the_empty_origins(tmp_path):
    path = _shard(tmp_path / "s.parquet", [None, "raw", None], ids=["0", "1", "2"])
    table = pq.read_table(path)
    filled = origin.fill_origin(table, origin.origins(MANIFEST))
    assert filled["origin"].to_pylist() == ["raw", "raw", "cluster_sample"]
    assert filled.schema.metadata == table.schema.metadata  # the Image feature stays described


def test_missing_origin_lists_only_the_shards_with_an_empty_origin(hub_root, tmp_path):
    complete = _shard(tmp_path / "a" / "shard-00000.parquet", ["raw"], ids=["0"])
    empty = _shard(tmp_path / "b" / "shard-00001.parquet", [None], ids=["1"])
    api = FakeHub(
        hub_root, {"data/flickr/shard-00000.parquet": complete, "data/flickr/shard-00001.parquet": empty}
    )
    assert origin.missing_origin(api, api) == ["data/flickr/shard-00001.parquet"]


def test_repair_rewrites_each_shard_in_place_in_one_commit(hub_root, tmp_path):
    empty = _shard(tmp_path / "src" / "shard-00001.parquet", [None, None], ids=["0", "2"])
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": empty})
    count = origin.repair(
        api, api, origin.origins(MANIFEST), ["data/flickr/shard-00001.parquet"], tmp_path / "w"
    )
    assert count == 1
    assert [path for path, _ in api.uploads] == ["data/flickr/shard-00001.parquet"]
    repaired = pq.read_table(hub_root / "data/flickr/shard-00001.parquet")
    assert repaired["origin"].to_pylist() == ["raw", "cluster_sample"]
    assert repaired.schema.metadata == pq.read_schema(empty).metadata
