import pyarrow as pa

from recovery import lfm_settings
from recovery.caption import LFM_SAMPLING


def _table(temperature: float = 1.0, top_p: float = 0.95, top_k: int = 64) -> pa.Table:
    schema = pa.schema(
        [
            pa.field("photo_id", pa.string()),
            pa.field("caption", pa.string()),
            pa.field("temperature", pa.float64()),
            pa.field("top_p", pa.float64()),
            pa.field("top_k", pa.int32()),
        ],
        metadata={b"huggingface": b'{"features": []}'},
    )
    return pa.Table.from_pylist(
        [{"photo_id": "1", "caption": "a", "temperature": temperature, "top_p": top_p, "top_k": top_k}] * 3,
        schema=schema,
    )


def test_fixed_sets_the_three_sampling_columns_and_keeps_the_rest():
    table = lfm_settings.fixed(_table())
    assert table["temperature"].to_pylist() == [LFM_SAMPLING["temperature"]] * 3
    assert table["top_p"].to_pylist() == [LFM_SAMPLING["top_p"]] * 3
    assert table["top_k"].to_pylist() == [LFM_SAMPLING["top_k"]] * 3
    assert table["photo_id"].to_pylist() == ["1", "1", "1"]
    assert table["caption"].to_pylist() == ["a", "a", "a"]
    assert table.schema == _table().schema
    assert table.schema.metadata == _table().schema.metadata


def test_fixed_is_idempotent_so_a_rerun_finds_nothing_to_change():
    once = lfm_settings.fixed(_table())
    assert lfm_settings.fixed(once).equals(once)
    assert once.equals(
        lfm_settings.fixed(_table(LFM_SAMPLING["temperature"], LFM_SAMPLING["top_p"], LFM_SAMPLING["top_k"]))
    )
