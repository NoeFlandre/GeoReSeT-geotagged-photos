"""Compare the iNaturalist photo ids of the index, of the stored images and of the stored embeddings.

Prints how many ids each set has and how many differ from the index, with a few examples, so the gap between
the index's iNaturalist rows and the stored subset can be explained.
"""

from __future__ import annotations

from collections.abc import Iterable

from recovery.inat_index import OLD_AND_NEW

SAMPLE = 5


def differences(index_ids: set[str], other_ids: set[str]) -> dict[str, object]:
    """The ids of `other_ids` missing from the index, and the ids of the index missing from `other_ids`."""
    missing_from_index = sorted(other_ids - index_ids)
    missing_from_other = sorted(index_ids - other_ids)
    return {
        "in_other_not_index": len(missing_from_index),
        "in_index_not_other": len(missing_from_other),
        "sample_in_other_not_index": missing_from_index[:SAMPLE],
        "sample_in_index_not_other": missing_from_other[:SAMPLE],
    }


def ids_of(tables: Iterable, *, platforms: tuple[str, ...] | None = None) -> set[str]:
    """The photo ids of the tables, optionally only the rows of some platform values."""
    ids: set[str] = set()
    for table in tables:
        photo_ids = table["photo_id"].to_pylist()
        if platforms is None or "platform" not in table.column_names:
            ids.update(str(i) for i in photo_ids)
        else:
            ids.update(
                str(i)
                for p, i in zip(table["platform"].to_pylist(), photo_ids, strict=True)
                if p in platforms
            )
    return ids


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    """Run as `python -m recovery inat-gap`."""
    from huggingface_hub import HfApi, HfFileSystem

    from recovery import hub
    from recovery.config import hf_token
    from recovery.index import INDEX_PREFIX

    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    index = ids_of(
        hub.read_each(fs, hub.list_files(api, INDEX_PREFIX), ["platform", "photo_id"]), platforms=OLD_AND_NEW
    )
    stored = ids_of(hub.read_each(fs, hub.list_files(api, "data/inat_landscape/"), ["photo_id"]))
    embedded = ids_of(hub.read_each(fs, hub.list_files(api, "embeddings/inat_landscape/"), ["photo_id"]))
    print({"index": len(index), "stored_images": len(stored), "stored_embeddings": len(embedded)}, flush=True)
    print({"stored_images_vs_index": differences(index, stored)}, flush=True)
    print({"embeddings_vs_index": differences(index, embedded)}, flush=True)
    new_parts = [
        p for p in hub.list_files(api, INDEX_PREFIX) if int(p.rsplit("-", 1)[1].split(".")[0]) >= 1000
    ]
    print(
        {
            "index_rows_new_parts": row_counts(
                hub.read_each(fs, new_parts, ["platform", "photo_id"]), platforms=OLD_AND_NEW
            )
        },
        flush=True,
    )


def row_counts(tables: Iterable, *, platforms: tuple[str, ...]) -> dict[str, int]:
    """The rows of the given platforms and how many distinct photo ids they have, to find repeated photos."""
    rows = 0
    ids: set[str] = set()
    for table in tables:
        for platform, photo_id in zip(
            table["platform"].to_pylist(), table["photo_id"].to_pylist(), strict=True
        ):
            if platform in platforms:
                rows += 1
                ids.add(str(photo_id))
    return {"rows": rows, "distinct": len(ids), "repeated": rows - len(ids)}
