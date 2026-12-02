import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from georeset_photos import embed, landscape_score
from georeset_photos.landscape_score import (
    NEGATIVES,
    POSITIVE,
    PROMPTS,
    VERSION,
    combined,
    negative_maxima,
    probabilities,
)

E1 = np.eye(embed.DIM)[0]
E2 = np.eye(embed.DIM)[1]


def _prompts(scale=2.0, bias=-1.0):
    """One prompt per axis: a photo along axis j has cosine 1 with prompt j and 0 with the others."""
    count = len(PROMPTS)
    return landscape_score.Prompts(vectors=np.eye(embed.DIM)[:count], scale=scale, bias=bias)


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


def test_probabilities_are_the_sigmoid_of_scale_times_cosine_plus_bias():
    probs = probabilities(E1[None, :], _prompts(scale=2.0, bias=-1.0))
    assert probs.shape == (1, len(PROMPTS))
    assert probs[0, 0] == pytest.approx(_sigmoid(1.0))
    assert probs[0, 1:] == pytest.approx([_sigmoid(-1.0)] * len(NEGATIVES))


def test_a_zero_embedding_gives_the_bias_alone_for_every_prompt():
    probs = probabilities(np.zeros((1, embed.DIM)), _prompts(scale=3.0, bias=-2.0))
    assert probs == pytest.approx(np.full((1, len(PROMPTS)), _sigmoid(-2.0)))


def test_sigmoid_is_stable_for_large_logits():
    assert landscape_score.sigmoid(np.array([-1000.0, 1000.0])) == pytest.approx([0.0, 1.0])


def test_combined_is_the_positive_times_one_minus_the_strongest_negative():
    assert combined(np.array([[0.8, 0.5, 0.2]])) == pytest.approx([0.4])


def test_a_strong_negative_zeroes_the_score_whatever_the_positive():
    assert combined(np.array([[0.99, 1.0, 0.0]])) == pytest.approx([0.0])


def test_a_weaker_negative_leaves_the_score_unchanged():
    assert combined(np.array([[0.8, 0.5]])) == pytest.approx(combined(np.array([[0.8, 0.5, 0.1]])))


def test_without_negative_signal_the_score_is_the_positive_probability():
    assert combined(np.array([[0.7, 0.0, 0.0]])) == pytest.approx([0.7])


def test_negative_maxima_names_the_strongest_negative_of_each_photo():
    probs = np.array([[0.9, 0.1, 0.6, 0.2], [0.9, 0.3, 0.1, 0.7]])
    assert negative_maxima(probs).tolist() == [1, 2]


def test_the_positive_prompt_is_the_landscape_and_each_negative_is_one_sentence():
    assert (POSITIVE, *NEGATIVES) == PROMPTS
    assert POSITIVE == "a photo of a landscape"
    assert len(NEGATIVES) == 23
    for sentence in NEGATIVES:
        assert sentence.endswith(".") and "\n" not in sentence


def test_no_negative_names_a_built_structure_or_a_timestamp():
    text = " ".join(NEGATIVES).lower()
    assert not any(word in text for word in ("building", "church", "monument", "timestamp", "temperature"))


def test_landscape_scores_are_the_combined_probabilities():
    embeddings = np.stack([E1, E2, -E1])
    prompts = _prompts()
    assert landscape_score.combined(landscape_score.probabilities(embeddings, prompts)) == pytest.approx(
        combined(probabilities(embeddings, prompts))
    )


def test_no_embeddings_give_no_scores():
    assert landscape_score.combined(
        landscape_score.probabilities(np.zeros((0, embed.DIM)), _prompts())
    ).shape == (0,)


def test_score_table_has_one_row_per_photo_and_the_score_schema():
    table = _embedding_table([("flickr", "1", E1), ("mapillary", "2", E2)])
    prompts = _prompts()
    scored = landscape_score.score_shard(table, prompts)[0]
    assert scored.schema.names == ["platform", "photo_id", "score_landscape"]
    assert scored.column("score_landscape").type == pa.float64()
    assert scored.column("platform").to_pylist() == ["flickr", "mapillary"]
    assert scored.column("photo_id").to_pylist() == ["1", "2"]
    assert scored.column("score_landscape").to_pylist() == pytest.approx(
        landscape_score.combined(landscape_score.probabilities(np.stack([E1, E2]), prompts)).tolist()
    )


def test_score_table_records_the_version_and_the_prompts_in_its_metadata():
    scored = landscape_score.score_shard(_embedding_table([("flickr", "1", E1)]), _prompts())[0]
    metadata = scored.schema.metadata
    assert metadata[b"version"] == VERSION.encode()
    assert json.loads(metadata[b"prompts"]) == list(PROMPTS)


def test_score_table_of_an_empty_shard_is_empty():
    assert landscape_score.score_shard(_embedding_table([]), _prompts())[0].num_rows == 0


def test_embedding_folder_is_the_staged_copy_for_inaturalist_and_embeddings_otherwise():
    assert landscape_score.embedding_folder("inaturalist") == "embeddings/inaturalist"
    assert landscape_score.embedding_folder("flickr") == "embeddings/flickr"


def test_run_overwrites_the_score_of_each_embedding_shard(tmp_path, hub_root, write_table):
    shard = write_table(tmp_path / "shard.parquet", _embedding_table([("flickr", "1", E1)]))
    old = tmp_path / "old.parquet"
    pq.write_table(pa.table({"platform": ["flickr"], "photo_id": ["1"], "score_landscape": [0.123]}), old)
    (hub_root / "scores/flickr").mkdir(parents=True)
    (hub_root / "scores/flickr/shard-00000.parquet").write_bytes(old.read_bytes())
    hub = FakeHub(hub_root, {"embeddings/flickr/shard-00000.parquet": shard})
    prompts = _prompts()
    assert landscape_score.run(hub, hub, "flickr", prompts, tmp_path / "work") == 1
    written = pq.read_table(hub_root / "scores/flickr/shard-00000.parquet")
    assert written.column("score_landscape").to_pylist() == pytest.approx(
        landscape_score.combined(landscape_score.probabilities(E1[None, :], prompts)).tolist()
    )


def test_run_scores_only_the_shards_of_its_part(tmp_path, hub_root, write_table):
    files = {
        f"embeddings/flickr/shard-{n:05d}.parquet": write_table(
            tmp_path / f"{n}.parquet", _embedding_table([("flickr", str(n), E1)])
        )
        for n in range(3)
    }
    hub = FakeHub(hub_root, files)
    assert landscape_score.run(hub, hub, "flickr", _prompts(), tmp_path / "work", part=(1, 2)) == 1
    assert sorted(p.name for p in (hub_root / "scores/flickr").iterdir()) == ["shard-00001.parquet"]


def test_run_scores_the_staged_inaturalist_copy_into_its_own_scores_folder(tmp_path, hub_root, write_table):
    shard = write_table(tmp_path / "part.parquet", _embedding_table([("inaturalist", "9", E1)]))
    hub = FakeHub(hub_root, {"embeddings/inaturalist/part-01000.parquet": shard})
    assert landscape_score.run(hub, hub, "inaturalist", _prompts(), tmp_path / "work") == 1
    assert (hub_root / "scores/inaturalist/part-01000.parquet").exists()


def test_run_scores_nothing_for_a_source_without_embeddings(tmp_path, hub_root):
    hub = FakeHub(hub_root)
    assert landscape_score.run(hub, hub, "kartaview", _prompts(), tmp_path / "work") == 0


def test_load_thresholds_reads_six_values_per_source_lowest_first(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"thresholds": {"flickr": [0.3, 0.1, 0.2, 0.6, 0.5, 0.4]}}', encoding="utf-8")
    assert landscape_score.load_thresholds(path) == {"flickr": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)}


def test_load_thresholds_refuses_another_count(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"thresholds": {"flickr": [0.1, 0.2]}}', encoding="utf-8")
    with pytest.raises(ValueError, match="expected 6 thresholds"):
        landscape_score.load_thresholds(path)


def test_parser_takes_the_inaturalist_source_and_a_part():
    args = landscape_score._parser().parse_args(["--source", "inaturalist", "--part", "1/4"])
    assert (args.source, args.part) == ("inaturalist", (1, 4))


def test_parser_refuses_a_source_that_is_not_a_platform():
    with pytest.raises(SystemExit):
        landscape_score._parser().parse_args(["--source", "kartaview"])


def test_quantile_thresholds_are_the_25th_to_99th_percentiles():
    scores = np.linspace(0.0, 1.0, 101)
    assert landscape_score.quantile_thresholds(scores) == pytest.approx((0.25, 0.5, 0.75, 0.9, 0.95, 0.99))


def test_write_thresholds_gives_every_source_its_quantiles_and_records_the_version(tmp_path):
    path = tmp_path / "thresholds.json"
    existing = {"prompt": "old", "name": "kept", "thresholds": {"flickr": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}}
    path.write_text(json.dumps(existing), encoding="utf-8")
    scores = {"flickr": np.linspace(0, 1, 101), "wikimedia": np.linspace(0, 1, 101)}
    written = landscape_score.write_thresholds(path, scores)
    expected = [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    assert written["flickr"] == pytest.approx(expected) and written["wikimedia"] == pytest.approx(expected)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "prompt" not in data and data["name"] == "kept"
    assert data["version"] == VERSION and data["prompts"] == list(PROMPTS)
    assert set(data["thresholds"]) == {"flickr", "wikimedia"}
    assert data["thresholds"]["flickr"] == pytest.approx(expected)


def test_score_values_reads_the_landscape_scores_of_a_source(tmp_path, hub_root, write_table):
    shard = write_table(
        hub_root / "scores/wikimedia/shard-00001.parquet",
        {"platform": ["wikimedia", "wikimedia"], "photo_id": ["1", "2"], "score_landscape": [0.25, 0.5]},
    )
    api = FakeHub(hub_root, {"scores/wikimedia/shard-00001.parquet": shard})
    assert landscape_score.score_values(api, api, "wikimedia").tolist() == [0.25, 0.5]


def test_run_prints_how_often_each_negative_is_the_strongest(tmp_path, hub_root, write_table, capsys):
    shard = write_table(
        tmp_path / "shard.parquet", _embedding_table([("flickr", "1", E1), ("flickr", "2", E1)])
    )
    hub = FakeHub(hub_root, {"embeddings/flickr/shard-00000.parquet": shard})
    landscape_score.run(hub, hub, "flickr", _prompts(), tmp_path / "work")
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["source"] == "flickr"
    assert summary["strongest_negative"] == [2] + [0] * (len(NEGATIVES) - 1)  # ties go to the first


def test_run_scores_the_staged_inaturalist_parts_that_have_no_platform_column(tmp_path, hub_root):
    from georeset_photos import inat_port

    staged = tmp_path / "part.parquet"
    pq.write_table(inat_port.embedding_table(["9"], E1[None, :]), staged)
    hub = FakeHub(hub_root, {"embeddings/inaturalist/part-01000.parquet": staged})
    prompts = _prompts()
    assert landscape_score.run(hub, hub, "inaturalist", prompts, tmp_path / "work") == 1
    written = pq.read_table(hub_root / "scores/inaturalist/part-01000.parquet")
    assert written.column("platform").to_pylist() == ["inaturalist"]
    assert written.column("photo_id").to_pylist() == ["9"]
    assert written.column("score_landscape").to_pylist() == pytest.approx(
        landscape_score.combined(landscape_score.probabilities(E1[None, :], prompts)).tolist(), rel=1e-3
    )


def test_logits_are_the_scale_times_cosine_plus_bias_before_the_sigmoid():
    raw = landscape_score.logits(E1[None, :], _prompts(scale=2.0, bias=-1.0))
    assert raw[0, 0] == pytest.approx(1.0)
    assert raw[0, 1:] == pytest.approx([-1.0] * len(NEGATIVES))


def test_fit_calibration_takes_the_mean_and_spread_of_each_prompt():
    raw = np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]])
    calibration = landscape_score.fit_calibration(raw)
    assert calibration.mean == pytest.approx([2.0, 4.0])
    assert calibration.std == pytest.approx(np.std(raw, axis=0))


def test_calibrated_negatives_are_centred_on_half_for_the_sample_they_came_from():
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=[0.0, 5.0, -3.0], scale=[1.0, 2.0, 0.5], size=(5000, 3))
    calibration = landscape_score.fit_calibration(raw)
    z = (raw - calibration.mean) / calibration.std
    assert np.median(landscape_score.sigmoid(z[:, 1:]), axis=0) == pytest.approx([0.5, 0.5], abs=0.02)


def test_calibration_pulls_a_prompt_that_is_always_high_down_before_the_penalty():
    prompts = _prompts()
    # four photos that all score high on the second prompt (index 1) and vary a little
    sample = np.zeros((4, embed.DIM))
    sample[:, 0] = 1.0
    sample[:, 1] = [0.90, 0.85, 0.95, 0.80]
    calibration = landscape_score.fit_calibration(landscape_score.logits(sample, prompts))
    probs = landscape_score.probabilities(E1[None, :], prompts, calibration)
    raw = landscape_score.logits(E1[None, :], prompts)
    assert probs[0, 0] == pytest.approx(_sigmoid(raw[0, 0]))
    assert probs[0, 1:] == pytest.approx(
        landscape_score.sigmoid((raw[0, 1:] - calibration.mean[1:]) / calibration.std[1:])
    )


def test_calibration_file_round_trips_and_refuses_other_prompts(tmp_path):
    calibration = landscape_score.Calibration(
        mean=np.arange(len(PROMPTS), dtype=float), std=np.ones(len(PROMPTS))
    )
    path = tmp_path / "calibration.json"
    landscape_score.write_calibration(path, calibration, shards=["flickr/shard-00000.parquet"], photos=3)
    loaded = landscape_score.load_calibration(path)
    assert loaded.mean == pytest.approx(calibration.mean) and loaded.std == pytest.approx(calibration.std)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["prompts"] = ["other"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="prompts"):
        landscape_score.load_calibration(path)


def test_calibration_sample_takes_the_same_shards_for_the_same_seed():
    paths = [f"embeddings/flickr/shard-{n:05d}.parquet" for n in range(20)]
    first = landscape_score.calibration_sample(paths, per_source=3, seed=7)
    assert first == landscape_score.calibration_sample(paths, per_source=3, seed=7)
    assert len(first) == 3 and set(first) <= set(paths)


def test_calibration_sample_takes_every_shard_of_a_small_source():
    paths = ["embeddings/flickr/shard-00000.parquet", "embeddings/flickr/shard-00001.parquet"]
    assert sorted(landscape_score.calibration_sample(paths, per_source=5, seed=1)) == sorted(paths)


def test_calibrate_fits_on_a_sample_of_the_embedding_shards(hub_root, write_table, tmp_path):
    path = write_table(tmp_path / "e.parquet", {"photo_id": ["1"], "embedding": [E1.tolist()]})
    api = FakeHub(hub_root, {"embeddings/flickr/shard-00000.parquet": path})
    _, sample, photos, counts = landscape_score.calibrate(api, api, _prompts())
    assert sample == ["embeddings/flickr/shard-00000.parquet"] and photos == 1
    assert counts.shape == (len(landscape_score.NEGATIVES),) and counts.sum() == 1
