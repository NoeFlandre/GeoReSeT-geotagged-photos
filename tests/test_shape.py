import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub
from PIL import Image
from tables import data_shard, put

from georeset_photos import shape
from georeset_photos.schema import SHAPE_FLAGS_DIR


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _wrapping() -> bytes:
    """A 2:1 picture whose left and right edges meet: a smooth band that repeats every turn."""
    x = np.arange(shape.SCORE_WIDTH)
    row = (127 + 120 * np.sin(2 * np.pi * x / shape.SCORE_WIDTH)).astype(np.uint8)
    band = np.stack([row, row, row], axis=1)
    return _png(np.broadcast_to(band, (shape.SCORE_WIDTH // 2, shape.SCORE_WIDTH, 3)))


def _noise() -> bytes:
    return _png(np.random.default_rng(0).integers(0, 256, (shape.SCORE_WIDTH // 2, shape.SCORE_WIDTH, 3)))


def _square() -> bytes:
    return _png(np.full((400, 400, 3), 90))


def test_dimensions_read_the_header_and_reject_bytes_that_are_not_images():
    assert shape.dimensions(_wrapping()) == (shape.SCORE_WIDTH, shape.SCORE_WIDTH // 2)
    assert shape.dimensions(b"not an image") is None


def test_is_candidate_wants_a_wide_image_twice_as_wide_as_high():
    assert shape.is_candidate(2000, 1000)
    assert shape.is_candidate(2000, 1010)
    assert not shape.is_candidate(2000, 1100)
    assert not shape.is_candidate(300, 150)


def test_wrap_score_is_a_number_for_a_readable_picture():
    assert isinstance(shape.wrap_score(_wrapping()), float)
    assert isinstance(shape.wrap_score(_noise()), float)


def test_only_scores_inside_the_band_are_flagged():
    assert not shape._flagged((2000, 1000), 1.0)
    assert shape._flagged((2000, 1000), 2.5)
    assert not shape._flagged((2000, 1000), 4.0)
    assert not shape._flagged((2000, 1000), None)


def test_wrap_score_is_none_for_undecodable_bytes():
    assert shape.wrap_score(b"not an image") is None


def test_check_flags_only_the_band_candidate_and_keeps_a_row_for_every_image(monkeypatch, tmp_path):
    wrapping, noise = _wrapping(), _noise()
    monkeypatch.setattr(shape, "wrap_score", lambda data: 2.5 if data == wrapping else 1.0)
    table = pq.read_table(
        put(
            tmp_path / "s.parquet",
            data_shard(
                [
                    ("mapillary", "1", wrapping),
                    ("mapillary", "2", noise),
                    ("mapillary", "3", _square()),
                    ("mapillary", "4", None),
                ]
            ),
        )
    )
    flags, subset = shape.check(table, "data/mapillary/s.parquet")
    assert flags["photo_id"].to_list() == ["1", "2", "3"]
    assert flags["candidate"].to_list() == [True, True, False]
    assert flags.filter(flags["score"].is_not_null()).height == 2
    assert subset is not None and subset["photo_id"].to_pylist() == ["1"]
    assert {"width", "height", "score"} <= set(subset.column_names)


def test_check_without_a_flagged_photo_writes_no_subset(tmp_path):
    table = pq.read_table(put(tmp_path / "s.parquet", data_shard([("flickr", "9", _square())])))
    flags, subset = shape.check(table, "data/flickr/s.parquet")
    assert flags.height == 1 and subset is None


def test_sweep_flags_each_shard_once_and_uploads_the_subset(tmp_path, hub_root):
    source = put(
        tmp_path / "src" / "a.parquet",
        data_shard([("mapillary", "1", _wrapping()), ("mapillary", "2", _square())]),
    )
    api = FakeHub(hub_root, {"data/mapillary/shard-00000.parquet": source})
    flags = shape.sweep(api, api, tmp_path / "work")
    assert flags.height == 2
    uploads = [path for path, _ in api.uploads]
    assert "shape360/mapillary/shard-00000.parquet" in uploads
    before = len(api.uploads)
    assert shape.sweep(api, api, tmp_path / "work").height == 2
    assert len(api.uploads) == before


def test_sweep_of_a_shard_without_a_flagged_photo_uploads_only_the_flags(tmp_path, hub_root):
    source = put(tmp_path / "src" / "a.parquet", data_shard([("mapillary", "1", _square())]))
    api = FakeHub(hub_root, {"data/mapillary/shard-00000.parquet": source})
    assert shape.sweep(api, api, tmp_path / "work").height == 1
    assert [path for path, _ in api.uploads] == [f"{SHAPE_FLAGS_DIR}/part-00000.parquet"]


def test_read_flags_is_empty_before_the_first_sweep(hub_root):
    api = FakeHub(hub_root)
    assert shape.read_flags(api, api).height == 0


def _viewer_file(path, platform, photo_ids):
    """A viewer file of the shape check: whole rows with width, height and score."""
    n = len(photo_ids)
    table = pa.table(
        {
            "image": [{"bytes": b"jpeg-bytes", "path": "x.jpg"} for _ in range(n)],
            "platform": [platform] * n,
            "photo_id": photo_ids,
            "width": pa.array([1000] * n, pa.int32()),
            "height": pa.array([500] * n, pa.int32()),
            "score": pa.array([2.0] * n, pa.float64()),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def test_parts_group_tables_up_to_the_part_size(monkeypatch):
    tables = [pa.table({"a": [i]}) for i in range(3)]
    monkeypatch.setattr(shape, "PART_BYTES", 10**9)
    assert [t.num_rows for t in shape._parts(tables)] == [3]
    monkeypatch.setattr(shape, "PART_BYTES", 1)
    assert [t.num_rows for t in shape._parts(tables)] == [1, 1, 1]


def test_consolidate_merges_the_shard_files_per_source(tmp_path, hub_root):
    files = {
        "shape360/mapillary/shard-00000.parquet": _viewer_file(
            tmp_path / "a.parquet", "mapillary", ["1", "2"]
        ),
        "shape360/mapillary/shard-00001.parquet": _viewer_file(tmp_path / "b.parquet", "mapillary", ["3"]),
        "shape360/flickr/shard-00002.parquet": _viewer_file(tmp_path / "c.parquet", "flickr", ["4"]),
    }
    api = FakeHub(hub_root, files)
    assert shape.consolidate(api, api, tmp_path / "work") == 2
    assert sorted(path for path, _ in api.uploads) == [
        "shape360/flickr/subset-00000.parquet",
        "shape360/mapillary/subset-00000.parquet",
    ]
    assert sorted(api.deletes) == sorted(files)
    merged = pq.read_table(hub_root / "shape360/mapillary/subset-00000.parquet")
    assert merged["photo_id"].to_pylist() == ["1", "2", "3"]
    assert {"width", "height", "score"} <= set(merged.column_names)


def test_consolidate_adds_the_parts_first_then_removes_the_files_in_batches(tmp_path, hub_root, monkeypatch):
    files = {
        "shape360/mapillary/shard-00000.parquet": _viewer_file(
            tmp_path / "a.parquet", "mapillary", ["1", "2"]
        ),
        "shape360/mapillary/shard-00001.parquet": _viewer_file(tmp_path / "b.parquet", "mapillary", ["3"]),
        "shape360/flickr/shard-00002.parquet": _viewer_file(tmp_path / "c.parquet", "flickr", ["4"]),
    }
    api = FakeHub(hub_root, files)
    commits = []
    real_commit = shape.hub.commit

    def record(api_, adds, deletes, message, **kwargs):
        commits.append((len(adds), len(deletes)))
        real_commit(api_, adds, deletes, message, **kwargs)

    monkeypatch.setattr(shape.hub, "commit", record)
    monkeypatch.setattr(shape, "DELETE_BATCH", 2)
    assert shape.consolidate(api, api, tmp_path / "work") == 2
    assert commits == [(2, 0), (0, 2), (0, 1)]
    assert sorted(api.deletes) == sorted(files)
