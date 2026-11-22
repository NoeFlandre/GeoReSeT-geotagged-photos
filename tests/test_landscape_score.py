import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from recovery import embed, landscape_score
from recovery.landscape_score import Prompt

E1 = np.eye(embed.DIM)[0]
E2 = np.eye(embed.DIM)[1]


def _prompt(scale=2.0, bias=-1.0, vector=E1):
    return Prompt(vector=vector, scale=scale, bias=bias)


def _embedding_table(rows):
    """An embedding shard with the Hub schema. rows: (platform, photo_id, unit vector)."""
    vectors = np.stack([v for _, _, v in rows]).astype(np.float32) if rows else np.zeros((0, embed.DIM), "f4")
    columns = {
        "platform": [p for p, _, _ in rows],
        "photo_id": [i for _, i, _ in rows],
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), embed.DIM),
    }
    return pa.table(columns, schema=embed.SCHEMA)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def test_scores_are_the_sigmoid_of_scale_times_cosine_plus_bias():
    embeddings = np.stack([E1, -E1, E2])
    scores = landscape_score.landscape_scores(embeddings, _prompt(scale=2.0, bias=-1.0))
    assert scores == pytest.approx([_sigmoid(1.0), _sigmoid(-3.0), _sigmoid(-1.0)])


def test_scores_do_not_depend_on_the_length_of_the_embeddings():
    scores = landscape_score.landscape_scores(np.stack([5 * E1, E1]), _prompt())
    assert scores[0] == pytest.approx(scores[1])


def test_a_zero_embedding_scores_the_bias_alone():
    scores = landscape_score.landscape_scores(np.zeros((1, embed.DIM)), _prompt(scale=3.0, bias=-2.0))
    assert scores == pytest.approx([_sigmoid(-2.0)])


def test_sigmoid_is_stable_for_large_logits():
    assert landscape_score.sigmoid(np.array([-1000.0, 1000.0])) == pytest.approx([0.0, 1.0])


def test_no_embeddings_give_no_scores():
    assert landscape_score.landscape_scores(np.zeros((0, embed.DIM)), _prompt()).shape == (0,)


def test_score_table_has_one_row_per_photo_and_the_score_schema():
    table = _embedding_table([("flickr", "1", E1), ("mapillary", "2", E2)])
    scored = landscape_score.score_table(table, _prompt(scale=2.0, bias=-1.0))
    assert scored.schema.names == ["platform", "photo_id", "score_landscape"]
    assert scored.column("score_landscape").type == pa.float64()
    assert scored.column("platform").to_pylist() == ["flickr", "mapillary"]
    assert scored.column("photo_id").to_pylist() == ["1", "2"]
    assert scored.column("score_landscape").to_pylist() == pytest.approx([_sigmoid(1.0), _sigmoid(-1.0)])


def test_score_table_of_an_empty_shard_is_empty():
    scored = landscape_score.score_table(_embedding_table([]), _prompt())
    assert scored.num_rows == 0


def test_run_scores_each_embedding_shard_once(tmp_path, hub_root, write_table):
    shard = write_table(tmp_path / "shard.parquet", _embedding_table([("flickr", "1", E1)]))
    hub = FakeHub(hub_root, {"embeddings/flickr/shard-00000.parquet": shard})
    prompt = _prompt()
    work = tmp_path / "work"
    assert landscape_score.run(hub, hub, "flickr", prompt, work) == 1
    written = pq.read_table(hub_root / "scores/flickr/shard-00000.parquet")
    assert written.column("photo_id").to_pylist() == ["1"]
    assert written.column("score_landscape").to_pylist() == pytest.approx(
        landscape_score.landscape_scores(E1[None, :], prompt).tolist()
    )
    assert landscape_score.run(hub, hub, "flickr", prompt, work) == 0


def test_run_scores_only_the_shards_of_its_part(tmp_path, hub_root, write_table):
    files = {
        f"embeddings/flickr/shard-{n:05d}.parquet": write_table(
            tmp_path / f"{n}.parquet", _embedding_table([("flickr", str(n), E1)])
        )
        for n in range(3)
    }
    hub = FakeHub(hub_root, files)
    assert landscape_score.run(hub, hub, "flickr", _prompt(), tmp_path / "work", part=(1, 2)) == 1
    assert sorted(p.name for p in (hub_root / "scores/flickr").iterdir()) == ["shard-00001.parquet"]


def test_run_scores_nothing_for_a_source_without_embeddings(tmp_path, hub_root):
    hub = FakeHub(hub_root)
    assert landscape_score.run(hub, hub, "kartaview", _prompt(), tmp_path / "work") == 0


def test_load_thresholds_reads_six_values_per_source_lowest_first(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"thresholds": {"flickr": [0.3, 0.1, 0.2, 0.6, 0.5, 0.4]}}', encoding="utf-8")
    assert landscape_score.load_thresholds(path) == {"flickr": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)}


def test_load_thresholds_refuses_another_count(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"thresholds": {"flickr": [0.1, 0.2]}}', encoding="utf-8")
    with pytest.raises(ValueError, match="expected 6 thresholds"):
        landscape_score.load_thresholds(path)


def test_parser_refuses_the_landscape_source():
    with pytest.raises(SystemExit):
        landscape_score._parser().parse_args(["--source", "inat_landscape"])


def test_parser_takes_one_source_and_a_part():
    args = landscape_score._parser().parse_args(["--source", "flickr", "--part", "1/4"])
    assert (args.source, args.part) == ("flickr", (1, 4))


def test_quantile_thresholds_are_the_25th_to_99th_percentiles():
    scores = np.linspace(0.0, 1.0, 101)
    assert landscape_score.quantile_thresholds(scores) == pytest.approx((0.25, 0.5, 0.75, 0.9, 0.95, 0.99))


def test_write_thresholds_gives_every_source_its_quantiles_and_keeps_the_prompt(tmp_path):
    path = tmp_path / "thresholds.json"
    existing = {"prompt": "p", "thresholds": {"flickr": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}}
    path.write_text(json.dumps(existing), encoding="utf-8")
    scores = {"flickr": np.linspace(0, 1, 101), "wikimedia": np.linspace(0, 1, 101)}
    written = landscape_score.write_thresholds(path, scores)
    expected = [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    assert written["flickr"] == pytest.approx(expected) and written["wikimedia"] == pytest.approx(expected)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["prompt"] == "p"
    assert set(data["thresholds"]) == {"flickr", "wikimedia"}
    assert data["thresholds"]["flickr"] == pytest.approx(expected)


def test_score_values_reads_the_landscape_scores_of_a_source(tmp_path, hub_root, write_table):
    shard = write_table(
        hub_root / "scores/wikimedia/shard-00001.parquet",
        {"platform": ["wikimedia", "wikimedia"], "photo_id": ["1", "2"], "score_landscape": [0.25, 0.5]},
    )
    api = FakeHub(hub_root, {"scores/wikimedia/shard-00001.parquet": shard})
    assert landscape_score.score_values(api, api, "wikimedia").tolist() == [0.25, 0.5]
