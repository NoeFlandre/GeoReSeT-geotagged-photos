import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from huggingface_hub import CommitOperationAdd
from huggingface_hub.utils import EntryNotFoundError

from georeset_photos import hub, layout, pack

GEMMA = layout.GEMMA


def _fetch(fake: FakeHub):
    return lambda path: (fake.root / path).read_bytes()


def _files(fake: FakeHub, folder: str) -> list[str]:
    paths = fake.list_repo_files(pack.hub.REPO, repo_type="dataset")
    return [p.removeprefix(f"{folder}/") for p in paths if p.startswith(f"{folder}/")]


@pytest.fixture
def flickr(hub_root, write_table):
    """Captions and caption embeddings of flickr shards 0, 1, 2 and 4, and embeddings of shard 0 alone."""
    for n in (0, 1, 2, 4):
        write_table(hub_root / f"captions/{GEMMA}/flickr/shard-{n:05d}.parquet", {"photo_id": [f"c{n}"]})
        write_table(
            hub_root / f"caption_embeddings/{GEMMA}/flickr/shard-{n:05d}.parquet", {"photo_id": [f"e{n}"]}
        )
    write_table(hub_root / "captions/other/flickr/shard-00000.parquet", {"photo_id": ["x"]})
    write_table(hub_root / "embeddings/flickr/shard-00000.parquet", {"photo_id": ["p0"]})
    return FakeHub(hub_root)


def test_run_packs_each_family_with_the_same_ranges_on_the_pull_request(flickr, tmp_path):
    sleeps = []
    report = pack.run(
        flickr, ["flickr"], "refs/pr/7", tmp_path / "w", fetch=_fetch(flickr), sleep=sleeps.append
    )

    for folder in (f"captions/{GEMMA}/flickr", f"caption_embeddings/{GEMMA}/flickr"):
        assert _files(flickr, folder) == ["shard-00004.parquet", "shards-00000-00002.parquet"]
    table = pq.read_table(flickr.root / f"captions/{GEMMA}/flickr/shards-00000-00002.parquet")
    assert table.column("photo_id").to_pylist() == ["c0", "c1", "c2"]
    assert table.column("shard").to_pylist() == [f"flickr/shard-{n:05d}.parquet" for n in range(3)]
    assert _files(flickr, "embeddings/flickr") == ["shard-00000.parquet"]
    assert report[f"captions/{GEMMA}/flickr,caption_embeddings/{GEMMA}/flickr"] == 1
    assert set(flickr.revisions) == {"refs/pr/7"}
    assert sleeps == []
    assert not list((tmp_path / "w").rglob("*.parquet"))


def test_run_with_only_plan_writes_nothing(flickr, tmp_path):
    pack.run(flickr, ["flickr"], "refs/pr/7", tmp_path / "w", fetch=_fetch(flickr), only_plan=True)
    assert flickr.revisions == []


def test_the_inaturalist_embeddings_get_part_names_and_parts_packs(hub_root, write_table, tmp_path):
    for n in (0, 1, 3):
        for folder in ("embeddings", "scores"):
            write_table(
                hub_root / f"{folder}/inaturalist/shard-{n:05d}.parquet", {"photo_id": [f"{folder}{n}"]}
            )
    fake = FakeHub(hub_root)

    pack.run(fake, ["inaturalist"], "refs/pr/1", tmp_path / "w", fetch=_fetch(fake))

    for folder in ("embeddings/inaturalist", "scores/inaturalist"):
        assert _files(fake, folder) == ["part-00003.parquet", "parts-00000-00001.parquet"]
    table = pq.read_table(hub_root / "scores/inaturalist/parts-00000-00001.parquet")
    assert table.column("part").to_pylist() == [
        "inaturalist/part-00000.parquet",
        "inaturalist/part-00001.parquet",
    ]


def test_pack_table_replaces_a_label_column_and_describes_it_for_the_viewer():
    described = {b"huggingface": json.dumps({"info": {"features": {"photo_id": {}}}}).encode()}
    first = pa.table({"photo_id": ["a"], "shard": ["old"]}).replace_schema_metadata(described)
    table = pack.pack_table([first, pa.table({"photo_id": ["b"]})], ["s/1", "s/2"], "shard")
    assert table.column("shard").to_pylist() == ["s/1", "s/2"]
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    assert features["shard"] == {"dtype": "string", "_type": "Value"}
    assert pack.pack_table([pa.table({"x": [1]})], ["s/1"], "shard").schema.metadata is None


def test_listing_of_a_missing_folder_is_empty(hub_root):
    class Api(FakeHub):
        def list_repo_tree(
            self, repo_id, *, path_in_repo=None, recursive=False, repo_type=None, revision=None
        ):
            raise EntryNotFoundError("no folder")

    assert pack.listing(Api(hub_root), "captions/x/flickr", "refs/pr/1") == {}


def test_committer_splits_on_the_operation_limit_and_pauses_between_commits(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(pack, "OPS_PER_COMMIT", 3)
    sent = []

    class Api(FakeHub):
        def create_commit(self, repo_id, operations, *, commit_message, repo_type=None, revision=None):
            sent.append(len(operations))

    local = tmp_path / "p.parquet"
    local.write_bytes(b"x")
    sleeps = []
    committer = pack.Committer(Api(hub_root), "refs/pr/1", "m", pause_s=5, sleep=sleeps.append)
    committer.add(([CommitOperationAdd(path_in_repo="a", path_or_fileobj=str(local)), "d1"], 1))
    committer.add((["d2", "d3"], 0))
    committer.flush()
    committer.flush()
    assert (sent, sleeps, committer.sent) == ([2, 2], [5], 2)
    assert not local.exists()


def test_batch_is_full_on_bytes_only_when_it_holds_something(monkeypatch):
    monkeypatch.setattr(pack, "ADD_BYTES_PER_COMMIT", 10)
    assert not pack.Batch().full(1, 50)
    assert pack.Batch(["op"], 6).full(1, 5)


def test_parser_needs_the_pull_request():
    args = pack._parser().parse_args(["--pr", "4", "--source", "flickr", "--plan"])
    assert (args.pr, args.source, args.plan) == (4, ["flickr"], True)


def test_pacer_spaces_requests_at_the_rate_it_is_given():
    now, slept = [0.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    pacer = hub.Pacer(2.0, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        pacer.wait()
    assert slept == [0.5, 0.5]


def test_hub_fetch_reads_one_file_with_the_token_from_the_environment(monkeypatch):
    seen = []

    def fetch_bytes(path, token=None, *, revision=None):
        seen.append((path, token, revision))
        return b"x"

    monkeypatch.setattr(hub, "fetch_bytes", fetch_bytes)
    monkeypatch.setenv("HF_TOKEN", "t")
    assert pack.hub_fetch("captions/a.parquet", revision="refs/pr/1") == b"x"
    assert seen == [("captions/a.parquet", "t", "refs/pr/1")]
