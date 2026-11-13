import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import pano
from recovery.schema import SCHEMA

TAGGED = b'\xff\xd8 xmp <GPano:ProjectionType="equirectangular" /> \xff\xd9'
ELEMENT = b"<GPano:ProjectionType>cylindrical</GPano:ProjectionType>"
PLAIN = b"\xff\xd8 plain \xff\xd9"


def _shard(path, rows):
    """A shard with the Hub schema. rows: (platform, photo_id, image bytes or None)."""
    table = pa.Table.from_pylist(
        [
            {
                "image": None if data is None else {"bytes": data, "path": "x.jpg"},
                "platform": platform,
                "photo_id": photo_id,
                "status": "ok" if data is not None else "http_404",
            }
            for platform, photo_id, data in rows
        ],
        schema=SCHEMA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def test_projection_reads_the_attribute_and_the_element_forms():
    assert pano.projection(TAGGED) == "equirectangular"
    assert pano.projection(ELEMENT) == "cylindrical"
    assert pano.projection(PLAIN) is None


def test_projections_are_aligned_with_the_rows_and_empty_without_an_image(tmp_path):
    table = pq.read_table(_shard(tmp_path / "s.parquet", [("flickr", "1", TAGGED), ("flickr", "2", None)]))
    assert pano.projections(table) == ["equirectangular", None]


def test_shard_flags_keeps_only_the_photos_that_have_an_image(tmp_path):
    table = pq.read_table(
        _shard(
            tmp_path / "s.parquet", [("flickr", "1", TAGGED), ("flickr", "2", PLAIN), ("flickr", "3", None)]
        )
    )
    flags = pano.shard_flags(table, "data/flickr/s.parquet", pano.projections(table))
    assert flags["photo_id"].to_list() == ["1", "2"]
    assert flags["projection"].to_list() == ["equirectangular", None]


def test_flagged_subset_keeps_the_tagged_rows_with_their_projection(tmp_path):
    table = pq.read_table(_shard(tmp_path / "s.parquet", [("flickr", "1", TAGGED), ("flickr", "2", PLAIN)]))
    subset = pano.flagged_subset(table, pano.projections(table))
    assert subset["photo_id"].to_pylist() == ["1"]
    assert subset["projection"].to_pylist() == ["equirectangular"]
    assert b"huggingface" in subset.schema.metadata


def test_sweep_flags_each_shard_once_and_uploads_the_subset(tmp_path, hub_root):
    work = tmp_path / "work"
    flickr = _shard(
        tmp_path / "src" / "a.parquet",
        [("flickr", "1", TAGGED), ("flickr", "2", PLAIN), ("flickr", "3", None)],
    )
    mapillary = _shard(tmp_path / "src" / "b.parquet", [("mapillary", "9", PLAIN)])
    api = FakeHub(
        hub_root, {"data/flickr/shard-00000.parquet": flickr, "data/mapillary/shard-00000.parquet": mapillary}
    )
    flags = pano.sweep(api, api, work)
    assert flags.height == 3  # the failed photo has no image: not checked
    assert flags.filter(pl.col("projection").is_not_null())["photo_id"].to_list() == ["1"]
    uploads = [path for path, _ in api.uploads]
    assert "pano360/flickr/shard-00000.parquet" in uploads
    assert "pano360/mapillary/shard-00000.parquet" not in uploads
    assert pq.read_table(hub_root / "pano360/flickr/shard-00000.parquet").num_rows == 1
    # a second sweep finds nothing new and uploads nothing new
    before = len(api.uploads)
    again = pano.sweep(api, api, work)
    assert again.height == 3 and len(api.uploads) == before  # nothing new to check, nothing written


def test_read_flags_is_empty_before_the_first_sweep(hub_root):
    api = FakeHub(hub_root)
    assert pano.read_flags(api, api).height == 0
