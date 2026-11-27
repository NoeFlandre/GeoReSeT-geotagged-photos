import polars as pl
import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import inat_dedupe


def test_drops_are_the_later_rows_of_a_repeated_photo():
    ids = pl.DataFrame({"part": [0, 0, 1, 1], "row": [0, 1, 0, 1], "photo_id": ["1", "2", "1", "3"]})
    assert inat_dedupe.drops(ids).rows() == [(1, 0)]


def test_a_photo_repeated_inside_one_part_keeps_its_first_row():
    ids = pl.DataFrame({"part": [0, 0], "row": [0, 1], "photo_id": ["7", "7"]})
    assert inat_dedupe.drops(ids).rows() == [(0, 1)]


def test_repeated_rows_leave_their_part_and_its_scores_aligned_and_empty_parts_are_deleted(
    hub_root, write_table, tmp_path
):
    files = {
        "embeddings/inaturalist/part-00000.parquet": write_table(
            tmp_path / "e0.parquet", {"photo_id": ["1", "2"], "embedding": [[1.0], [2.0]]}
        ),
        "scores/inaturalist/part-00000.parquet": write_table(
            tmp_path / "s0.parquet", {"photo_id": ["1", "2"], "score_landscape": [0.1, 0.2]}
        ),
        "embeddings/inaturalist/part-00001.parquet": write_table(
            tmp_path / "e1.parquet", {"photo_id": ["2", "3"], "embedding": [[2.0], [3.0]]}
        ),
        "scores/inaturalist/part-00001.parquet": write_table(
            tmp_path / "s1.parquet", {"photo_id": ["2", "3"], "score_landscape": [0.2, 0.3]}
        ),
        "embeddings/inaturalist/part-00002.parquet": write_table(
            tmp_path / "e2.parquet", {"photo_id": ["1"], "embedding": [[1.0]]}
        ),
        "scores/inaturalist/part-00002.parquet": write_table(
            tmp_path / "s2.parquet", {"photo_id": ["1"], "score_landscape": [0.1]}
        ),
    }
    fake = FakeHub(hub_root, files)
    report = inat_dedupe.run(fake, fake, tmp_path)
    assert report == {"rows_dropped": 2, "parts_rewritten": 1, "parts_deleted": 1}
    kept_embeddings = pq.read_table(hub_root / "embeddings/inaturalist/part-00001.parquet")
    kept_scores = pq.read_table(hub_root / "scores/inaturalist/part-00001.parquet")
    assert kept_embeddings["photo_id"].to_pylist() == ["3"]
    assert kept_scores["photo_id"].to_pylist() == ["3"] and kept_scores["score_landscape"].to_pylist() == [
        0.3
    ]
    assert "embeddings/inaturalist/part-00002.parquet" in fake.deletes
    assert "scores/inaturalist/part-00002.parquet" in fake.deletes


def test_a_dry_run_counts_the_repeats_and_writes_nothing(hub_root, write_table, tmp_path):
    files = {
        "embeddings/inaturalist/part-00000.parquet": write_table(
            tmp_path / "e0.parquet", {"photo_id": ["1", "2"], "embedding": [[1.0], [2.0]]}
        ),
        "embeddings/inaturalist/part-00001.parquet": write_table(
            tmp_path / "e1.parquet", {"photo_id": ["2", "3"], "embedding": [[2.0], [3.0]]}
        ),
        "scores/inaturalist/part-00000.parquet": write_table(
            tmp_path / "s0.parquet", {"photo_id": ["1", "2"], "score_landscape": [0.1, 0.2]}
        ),
        "scores/inaturalist/part-00001.parquet": write_table(
            tmp_path / "s1.parquet", {"photo_id": ["2", "3"], "score_landscape": [0.2, 0.3]}
        ),
    }
    fake = FakeHub(hub_root, files)
    report = inat_dedupe.run(fake, fake, tmp_path, dry_run=True)
    assert report == {"rows_dropped": 1, "parts_rewritten": 1, "parts_deleted": 0}
    assert fake.uploads == [] and fake.deletes == []
