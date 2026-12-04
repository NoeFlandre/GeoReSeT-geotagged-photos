from types import SimpleNamespace
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from huggingface_hub.errors import EntryNotFoundError

from georeset_photos import hub
from georeset_photos.hub import REPO, HubApi


def _seed(hub_root, names):
    fake = FakeHub(hub_root)
    for name in names:
        fake._store(name, b"x")
    return fake


def test_list_shards_keeps_only_parquet_of_one_source(hub_root):
    fake = _seed(
        hub_root,
        [
            "data/mapillary/shard-00001.parquet",
            "data/flickr/shard-00000.parquet",
            "index/a.parquet",
            "data/mapillary/notes.txt",
            "data/mapillary/shard-00000.parquet",
        ],
    )
    assert hub.list_shards(fake, "mapillary") == [
        "data/mapillary/shard-00000.parquet",
        "data/mapillary/shard-00001.parquet",
    ]


def test_list_shards_without_source_lists_every_data_shard(hub_root):
    fake = _seed(hub_root, ["data/flickr/shard-00000.parquet", "index/part-00000.parquet", "README.md"])
    assert hub.list_shards(fake) == ["data/flickr/shard-00000.parquet"]


def test_list_files_matches_a_prefix(hub_root):
    fake = _seed(hub_root, ["index/part-00000.parquet", "index/part-00001.parquet", "data/x/shard-0.parquet"])
    assert hub.list_files(fake, "index/part-") == ["index/part-00000.parquet", "index/part-00001.parquet"]


def test_read_columns_reads_at_a_revision(hub_root, write_table):
    write_table(hub_root / "data/x/s.parquet", {"a": [1]})
    fake = FakeHub(hub_root)
    assert hub.read_each(fake, ["data/x/s.parquet"], ["a"], revision="v1.0")[0]["a"].to_pylist() == [1]
    assert fake.revisions == ["v1.0"]


def test_read_columns_reads_only_the_asked_columns(hub_root, write_table):
    local = write_table(hub_root.parent / "s.parquet", {"a": [1], "b": ["x"], "c": [2.0]})
    fake = FakeHub(hub_root, {"data/x/s.parquet": local})
    table = hub.read_columns(fake, "data/x/s.parquet", ["b"])
    assert table.column_names == ["b"]
    assert table["b"].to_pylist() == ["x"]


def test_read_table_and_file_size(hub_root, write_table):
    local = write_table(hub_root.parent / "s.parquet", {"a": [1, 2, 3]})
    fake = FakeHub(hub_root, {"data/x/s.parquet": local})
    assert hub.read_table(fake, "data/x/s.parquet")["a"].to_pylist() == [1, 2, 3]
    assert hub.file_size(fake, "data/x/s.parquet") == local.stat().st_size


def test_read_table_keeps_the_schema_metadata(hub_root, write_table):
    local = write_table(
        hub_root.parent / "m.parquet", pa.table({"a": [1]}).replace_schema_metadata({b"k": b"v"})
    )
    fake = FakeHub(hub_root, {"data/x/m.parquet": local})
    assert hub.read_table(fake, "data/x/m.parquet").schema.metadata[b"k"] == b"v"


def test_commit_adds_and_deletes_in_one_call(tmp_path, hub_root):
    fake = _seed(hub_root, ["data/a/old.parquet"])
    local = tmp_path / "new.parquet"
    local.write_bytes(b"new")
    hub.commit(fake, [(local, "data/a/new.parquet")], ["data/a/old.parquet"], "swap")
    assert fake.uploads == [("data/a/new.parquet", "swap")]
    assert fake.deletes == ["data/a/old.parquet"]


def test_commit_with_nothing_to_do_sends_nothing(hub_root):
    fake = FakeHub(hub_root)
    hub.commit(fake, [], [], "nothing")
    assert fake.uploads == [] and fake.deletes == []


def test_commit_buffer_waits_for_the_limit_then_commits(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    buffer = hub.CommitBuffer(fake, "batch", limit=10)
    first = tmp_path / "a.parquet"
    first.write_bytes(b"x" * 4)
    second = tmp_path / "b.parquet"
    second.write_bytes(b"x" * 6)
    buffer.add(first, "data/a/a.parquet")
    assert fake.uploads == []
    buffer.add(second, "data/a/b.parquet")
    assert [p for p, _ in fake.uploads] == ["data/a/a.parquet", "data/a/b.parquet"]
    assert not first.exists() and not second.exists()


def test_commit_buffer_flush_sends_the_rest_and_can_keep_local_files(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    buffer = hub.CommitBuffer(fake, "batch", keep_local=True)
    local = tmp_path / "a.parquet"
    local.write_bytes(b"x")
    buffer.add(local, "index/part-00000.parquet")
    buffer.flush()
    buffer.flush()
    assert fake.uploads == [("index/part-00000.parquet", "batch")]
    assert local.exists()


def test_repo_path_builds_the_shard_path():
    assert hub.repo_path("flickr", 12) == "data/flickr/shard-00012.parquet"
    assert REPO == "NoeFlandre/GeoReSeT-geotagged-photos"


def test_next_shard_number_never_reuses_a_number():
    assert hub.next_shard_number([]) == 0
    assert hub.next_shard_number(["data/a/shard-00002.parquet", "data/a/shard-00000.parquet"]) == 3


def test_stored_photos_returns_ok_photos_and_the_paths(hub_root, write_table):
    shard = write_table(
        hub_root.parent / "shard.parquet",
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "status": ["ok", "http_500", "ok"],
        },
    )
    path = "data/flickr/shard-00000.parquet"
    fake = FakeHub(hub_root, {path: shard})
    done, paths = hub.stored_photos(fake, fake, "flickr")
    assert done == {("flickr", "1"), ("flickr", "3")}
    assert paths == [path]


def test_stored_photos_skips_photos_refused_for_good_but_retries_other_failures(hub_root, write_table):
    shard = write_table(
        hub_root.parent / "shard.parquet",
        {
            "platform": ["flickr"] * 6,
            "photo_id": ["1", "2", "3", "4", "5", "6"],
            "status": ["ok", "http_403", "http_404", "http_410", "http_500", "curl_28"],
        },
    )
    path = "data/flickr/shard-00000.parquet"
    fake = FakeHub(hub_root, {path: shard})
    done, _ = hub.stored_photos(fake, fake, "flickr")
    assert done == {("flickr", "1"), ("flickr", "2"), ("flickr", "3"), ("flickr", "4")}


def test_stored_photos_without_shards_is_empty(hub_root):
    fake = FakeHub(hub_root)
    assert hub.stored_photos(fake, fake, "flickr") == (set(), [])


@pytest.mark.parametrize("names", [["data/a/shard-00000.parquet"]])
def test_fake_lists_what_it_stores(hub_root, names):
    fake = _seed(hub_root, names)
    assert fake.list_repo_files(REPO, repo_type="dataset") == names


def test_commit_buffer_starts_counting_again_after_a_flush(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    buffer = hub.CommitBuffer(fake, "batch", limit=10)
    big = tmp_path / "big.parquet"
    big.write_bytes(b"x" * 10)
    buffer.add(big, "data/a/big.parquet")
    small = tmp_path / "small.parquet"
    small.write_bytes(b"x" * 9)
    buffer.add(small, "data/a/small.parquet")
    assert [p for p, _ in fake.uploads] == ["data/a/big.parquet"]


def test_stored_photos_only_counts_the_asked_source(hub_root, write_table, tmp_path):
    flickr = write_table(
        tmp_path / "f.parquet", {"platform": ["flickr"], "photo_id": ["1"], "status": ["ok"]}
    )
    kartaview = write_table(
        tmp_path / "k.parquet", {"platform": ["kartaview"], "photo_id": ["9"], "status": ["ok"]}
    )
    fake = FakeHub(
        hub_root, {"data/flickr/shard-00000.parquet": flickr, "data/kartaview/shard-00000.parquet": kartaview}
    )
    done, paths = hub.stored_photos(fake, fake, "flickr")
    assert done == {("flickr", "1")} and paths == ["data/flickr/shard-00000.parquet"]


def test_commit_message_is_passed_through(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    local = tmp_path / "x.parquet"
    local.write_bytes(b"x")
    hub.commit(fake, [(local, "data/a/x.parquet")], [], "exact message")
    assert fake.uploads == [("data/a/x.parquet", "exact message")]


class _RateLimit(Exception):
    """Stands in for the Hub's 429 error: it carries the HTTP response with its status code."""

    def __init__(self, status: int) -> None:
        super().__init__(f"{status}")
        self.response = type("Response", (), {"status_code": status})()


class _FlakyHub(FakeHub):
    """Refuses the first `refusals` commits with the given error."""

    def __init__(self, root, refusals: int, error: Exception) -> None:
        super().__init__(root)
        self.refusals = refusals
        self.error = error
        self.attempts = 0

    def create_commit(self, repo_id, operations, *, commit_message, repo_type=None, revision=None):
        self.attempts += 1
        if self.attempts <= self.refusals:
            raise self.error
        return super().create_commit(repo_id, operations, commit_message=commit_message, repo_type=repo_type)


def test_commit_waits_out_a_rate_limit_and_then_succeeds(tmp_path, hub_root):
    local = tmp_path / "x.parquet"
    local.write_bytes(b"x")
    waits = []
    fake = _FlakyHub(hub_root, refusals=2, error=_RateLimit(429))
    hub.commit(fake, [(local, "data/a/x.parquet")], [], "retried", sleep=waits.append)
    assert fake.attempts == 3 and waits == [hub.COMMIT_RETRY_S, hub.COMMIT_RETRY_S]
    assert fake.uploads == [("data/a/x.parquet", "retried")]


def test_commit_gives_up_after_all_attempts(tmp_path, hub_root):
    local = tmp_path / "x.parquet"
    local.write_bytes(b"x")
    fake = _FlakyHub(hub_root, refusals=10**6, error=_RateLimit(429))
    with pytest.raises(_RateLimit):
        hub.commit(fake, [(local, "data/a/x.parquet")], [], "never", sleep=lambda s: None)
    assert fake.attempts == hub.COMMIT_ATTEMPTS and fake.uploads == []


def test_commit_raises_other_errors_at_once(tmp_path, hub_root):
    local = tmp_path / "x.parquet"
    local.write_bytes(b"x")
    waits = []
    fake = _FlakyHub(hub_root, refusals=1, error=_RateLimit(500))
    with pytest.raises(_RateLimit):
        hub.commit(fake, [(local, "data/a/x.parquet")], [], "broken", sleep=waits.append)
    assert fake.attempts == 1 and waits == []


def test_read_each_returns_every_file_in_order_with_only_the_columns_asked(tmp_path, hub_root):
    files = {}
    for number in range(20):
        local = tmp_path / f"f{number}.parquet"
        pq.write_table(pa.table({"a": [number], "b": [number * 10]}), local)
        files[f"data/x/shard-{number:05d}.parquet"] = local
    api = FakeHub(hub_root, files)
    paths = sorted(files)
    small = hub.read_each(api, paths, ["b"])
    assert [t.column_names for t in small] == [["b"]] * 20
    assert [t["b"][0].as_py() for t in small] == [number * 10 for number in range(20)]
    whole = hub.read_each(api, paths[:2])
    assert [t.column_names for t in whole] == [["a", "b"], ["a", "b"]]


def test_read_each_waits_and_retries_a_rate_limited_read(monkeypatch, tmp_path, hub_root):
    class RateLimited(Exception):
        response = type("Response", (), {"status_code": 429})()

    local = tmp_path / "f.parquet"
    pq.write_table(pa.table({"a": [1]}), local)
    api = FakeHub(hub_root, {"data/x/shard-00000.parquet": local})
    calls, waits = [], []
    real = hub.read_columns

    def flaky(fs, path, columns, revision=None):
        calls.append(path)
        if len(calls) == 1:
            raise RateLimited()
        return real(fs, path, columns, revision)

    monkeypatch.setattr(hub, "read_columns", flaky)
    monkeypatch.setattr(hub.time, "sleep", waits.append)
    assert hub.read_each(api, ["data/x/shard-00000.parquet"], ["a"])[0]["a"][0].as_py() == 1
    assert len(calls) == 2 and waits == [hub.READ_RETRY_S]


def test_read_each_raises_other_read_errors_at_once(monkeypatch, tmp_path, hub_root):
    def broken(fs, path, columns, revision=None):
        raise OSError("disk")

    monkeypatch.setattr(hub, "read_columns", broken)
    with pytest.raises(OSError):
        hub.read_each(FakeHub(hub_root), ["data/x/shard-00000.parquet"], ["a"])


def test_list_files_asks_the_hub_only_for_the_folder_of_the_prefix(hub_root):
    asked = []

    class Api(FakeHub):
        def list_repo_tree(
            self, repo_id, *, path_in_repo=None, recursive=False, repo_type=None, revision=None
        ):
            asked.append((path_in_repo, recursive))
            return [
                SimpleNamespace(path=f"{path_in_repo}/{name}")
                for name in ["shard-00000.parquet", "notes.txt"]
            ]

    assert hub.list_files(Api(hub_root), "embeddings/mapillary/") == [
        "embeddings/mapillary/shard-00000.parquet"
    ]
    assert asked == [("embeddings/mapillary", True)]


def test_list_files_of_a_folder_that_is_not_on_the_hub_is_empty(hub_root):
    class Api(FakeHub):
        def list_repo_tree(
            self, repo_id, *, path_in_repo=None, recursive=False, repo_type=None, revision=None
        ):
            raise EntryNotFoundError("no such folder")

    assert hub.list_files(Api(hub_root), "embeddings/wikimedia/") == []


def test_stage_writes_a_parquet_file_under_the_folder_of_the_work_dir(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"photo_id": ["1", "2"]})
    local = hub.stage(table, tmp_path, "drop", "shard-00001.parquet")
    assert local == tmp_path / "drop" / "shard-00001.parquet"
    assert pq.read_table(local).equals(table)
    assert pq.ParquetFile(local).metadata.row_group(0).column(0).compression == "ZSTD"


def test_connect_gives_the_api_and_the_file_system_with_the_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_example")
    api, fs = hub.connect()
    assert api.token == "hf_example"  # noqa: S105 - a fake token
    assert fs.token == "hf_example"  # noqa: S105 - a fake token


def test_parse_each_with_the_identity_gives_the_bytes_of_each_file_in_order(tmp_path, hub_root):
    files = {}
    for number in range(12):
        local = tmp_path / f"f{number}.parquet"
        pq.write_table(pa.table({"a": [number]}), local)
        files[f"data/x/shard-{number:05d}.parquet"] = local
    api = FakeHub(hub_root, files)
    paths = sorted(files)
    assert hub.parse_each(api, paths, lambda data: data) == [hub.read_bytes(api, path) for path in paths]


def test_parse_each_waits_and_retries_a_rate_limited_download(monkeypatch, tmp_path, hub_root):
    class RateLimited(Exception):
        response = type("Response", (), {"status_code": 429})()

    local = tmp_path / "f.parquet"
    pq.write_table(pa.table({"a": [1]}), local)
    api = FakeHub(hub_root, {"data/x/shard-00000.parquet": local})
    calls, waits = [], []
    real = hub.read_bytes

    def flaky(fs, path):
        calls.append(path)
        if len(calls) == 1:
            raise RateLimited()
        return real(fs, path)

    monkeypatch.setattr(hub, "read_bytes", flaky)
    monkeypatch.setattr(hub.time, "sleep", waits.append)
    assert hub.parse_each(api, ["data/x/shard-00000.parquet"], len) == [
        len(real(api, "data/x/shard-00000.parquet"))
    ]
    assert len(calls) == 2 and waits == [hub.READ_RETRY_S]


def test_list_paths_leaves_out_the_folders_of_the_tree():
    from types import SimpleNamespace

    class TreeApi:
        def list_repo_tree(self, repo, *, path_in_repo=None, recursive=False, repo_type=None):
            return [
                SimpleNamespace(path="audits/camera_traps", tree_id="t"),
                SimpleNamespace(path="audits/camera_traps/report.json", blob_id="b"),
            ]

    assert hub.list_paths(cast(HubApi, TreeApi()), "audits/") == ["audits/camera_traps/report.json"]


def test_keyed_statuses_pairs_each_photo_with_its_status():
    table = pa.table({"platform": ["flickr", "mapillary"], "photo_id": ["1", "2"], "status": ["ok", "404"]})
    assert list(hub.keyed_statuses(table)) == [(("flickr", "1"), "ok"), (("mapillary", "2"), "404")]


def test_fetch_bytes_gets_one_file_at_a_revision_with_the_token(monkeypatch):
    import httpx2

    requests = []

    class Session:
        def request(self, method, url, *, headers, **_):
            requests.append((method, url, headers["authorization"]))
            return httpx2.Response(200, content=b"parquet", request=httpx2.Request(method, url))

    monkeypatch.setattr(hub, "get_session", Session)
    assert hub.fetch_bytes("index/part-00000.parquet", "hf_test", revision="v1.0") == b"parquet"
    [(method, url, authorization)] = requests
    assert method == "GET"
    assert url.endswith(f"/datasets/{REPO}/resolve/v1.0/index/part-00000.parquet")
    assert authorization == "Bearer hf_test"


class _Status(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.response = type("Response", (), {"status_code": status})()


def _snapshots(monkeypatch, *errors):
    """Fake snapshot_download: raises `errors` in turn, then returns its local_dir; records each call."""
    calls, pending = [], list(errors)

    def snapshot(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        if pending:
            raise pending.pop(0)
        return str(kwargs["local_dir"])

    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    return calls


def test_download_folders_fetches_the_folders_once_at_a_revision(monkeypatch, tmp_path):
    calls = _snapshots(monkeypatch)
    local = hub.download_folders(["index", "caption_embeddings"], tmp_path / "hub", "abc123", sleep=print)
    [(repo, kwargs)] = calls
    assert local == tmp_path / "hub" and repo == REPO
    assert kwargs["repo_type"] == "dataset" and kwargs["revision"] == "abc123"
    assert kwargs["allow_patterns"] == ["index/*", "caption_embeddings/*"]
    assert kwargs["local_dir"] == tmp_path / "hub"


def test_download_folders_backs_off_and_resumes_after_a_timeout_or_a_rate_limit(monkeypatch, tmp_path):
    calls = _snapshots(monkeypatch, TimeoutError("read"), _Status(429), _Status(502))
    waits = []
    assert hub.download_folders(["index"], tmp_path, "abc", sleep=waits.append) == tmp_path
    assert len(calls) == 4 and waits == [2, 4, 8]


def test_download_folders_raises_a_permanent_error_at_once(monkeypatch, tmp_path):
    calls = _snapshots(monkeypatch, _Status(404))
    waits = []
    with pytest.raises(_Status):
        hub.download_folders(["index"], tmp_path, "abc", sleep=waits.append)
    assert len(calls) == 1 and waits == []


def test_download_folders_gives_up_after_its_attempts(monkeypatch, tmp_path):
    calls = _snapshots(monkeypatch, *[TimeoutError("read")] * 3)
    with pytest.raises(TimeoutError):
        hub.download_folders(["index"], tmp_path, "abc", attempts=3, sleep=lambda _: None)
    assert len(calls) == 3
