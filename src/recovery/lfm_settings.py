"""Set the sampling columns of the stored LFM caption rows to the sampling LFM ran with.

Until the fix in caption.py, LFM rows recorded Gemma's temperature, top_p and top_k. Each shard is read, its
three columns are set to LFM_SAMPLING, and the shard is written back only if one of them changed, so a rerun
skips the shards already fixed. Nothing else in a row changes.

Run:  python -m recovery lfm-settings
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from recovery import hub, layout
from recovery.caption import LFM_SAMPLING
from recovery.config import work_root

COLUMNS = ("temperature", "top_p", "top_k")
READ_CHUNK = 256  # shards held in memory at once


def fixed(table: pa.Table) -> pa.Table:
    """The table with its sampling columns set to the LFM sampling; other columns and the metadata stay."""
    for name in COLUMNS:
        index = table.schema.get_field_index(name)
        field = table.schema.field(index)
        values = pa.array([LFM_SAMPLING[name]] * table.num_rows, type=field.type)
        table = table.set_column(index, field, values)
    return table


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    api, fs = hub.connect()
    paths = hub.list_files(api, f"captions/{layout.LFM}/")
    work = work_root() / "lfm_settings"
    buffer = hub.CommitBuffer(
        api, "Caption settings of the LFM rows: the sampling LFM ran with", keep_local=False
    )
    rewritten = 0
    for start in range(0, len(paths), READ_CHUNK):
        chunk = paths[start : start + READ_CHUNK]
        tables = hub.parse_each(fs, chunk, lambda data: pq.read_table(io.BytesIO(data)))
        for path, table in zip(chunk, tables, strict=True):
            new = fixed(table)
            if new.equals(table):
                continue
            buffer.add(hub.stage(new, work, str(Path(path).parent), Path(path).name), path)
            rewritten += 1
    buffer.flush()
    print(f"rewrote {rewritten} of {len(paths)} LFM caption shards")
