import json

from fakes import FakeHub

from recovery import caption_pending
from recovery.caption_pending import WorkItem


def _touch(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _api(tmp_path) -> FakeHub:
    root = tmp_path / "hub"
    for n in range(3):
        _touch(root / f"data/flickr/shard-{n:05d}.parquet")
    _touch(root / "captions/flickr/shard-00001.parquet")
    for n in range(2):
        _touch(root / f"data/mapillary/shard-{n:05d}.parquet")
    _touch(root / "captions/mapillary/shard-00000.parquet")
    return FakeHub(root)


def test_work_items_list_the_sources_with_shards_left_most_pending_first(tmp_path):
    items = caption_pending.work_items(_api(tmp_path), ("flickr", "mapillary", "kartaview"))
    assert items == [WorkItem("flickr", 40, 2, 1), WorkItem("mapillary", 40, 1, 1)]


def test_a_work_item_runs_in_parts_and_needs_a_40_gb_gpu():
    item = WorkItem("flickr", 40, 2, 1)
    assert not item.exclusive
    assert item.parts == caption_pending.PARTS == 60
    assert item.memory_gb == caption_pending.GPU_MEMORY_GB == 40


def test_pending_prints_the_items_as_json(tmp_path, monkeypatch, capsys):
    api = _api(tmp_path)
    monkeypatch.setattr(caption_pending, "HfApi", lambda token: api)
    caption_pending.main()
    items = json.loads(capsys.readouterr().out)
    assert items[0] == {
        "key": "flickr",
        "memory_gb": 40,
        "remaining": 2,
        "done": 1,
        "exclusive": False,
        "parts": 60,
        "env": {"PROMPT_VERSION": "caption-v2"},
    }
