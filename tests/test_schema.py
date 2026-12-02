import itertools
import json

import pyarrow as pa
import pytest
from hypothesis import given
from hypothesis import strategies as st

from georeset_photos import schema


def test_schema_columns_follow_the_column_table():
    assert schema.SCHEMA.names == list(schema.COLUMNS)


def test_image_is_an_image_feature_and_others_are_values():
    assert schema.FEATURES["image"] == {"_type": "Image"}
    assert schema.FEATURES["bytes"] == {"dtype": "int64", "_type": "Value"}
    assert set(schema.FEATURES) == set(schema.COLUMNS)


def test_metadata_carries_the_features_for_the_hub_viewer():
    meta = json.loads(schema.SCHEMA.metadata[b"huggingface"])
    assert meta["info"]["features"] == schema.FEATURES


def test_image_column_is_a_struct_of_bytes_and_path():
    image = schema.SCHEMA.field("image").type
    assert image == pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])


def test_shard_names_round_trip():
    assert schema.shard_name(7) == "shard-00007.parquet"
    assert schema.shard_number("shard-00007.parquet") == 7
    assert schema.shard_number(schema.shard_name(123456)) == 123456


@pytest.mark.parametrize(
    ("sizes", "budget", "expected"),
    [
        ([], 10, []),
        ([3, 3], 10, [(0, 2)]),
        ([10, 10, 10], 10, [(0, 1), (1, 1), (2, 1)]),
        ([10, 10, 10], 25, [(0, 2), (2, 1)]),
        ([10, 10, 10, 10, 10], 25, [(0, 2), (2, 2), (4, 1)]),
    ],
)
def test_split_offsets_keeps_pieces_within_the_budget(sizes, budget, expected):
    assert schema.split_offsets(sizes, budget) == expected


def test_split_offsets_gives_an_oversized_item_a_piece_of_its_own():
    assert schema.split_offsets([5, 50, 5], 20) == [(0, 1), (1, 1), (2, 1)]


def test_split_offsets_starts_a_new_budget_after_each_piece():
    assert schema.split_offsets([10, 10, 10, 12, 12, 1], 25) == [(0, 2), (2, 2), (4, 2)]


SIZES = st.lists(st.integers(min_value=0, max_value=100), max_size=40)
BUDGETS = st.integers(min_value=1, max_value=150)


@given(SIZES, BUDGETS)
def test_split_offsets_covers_every_item_once_and_in_order(sizes, budget):
    pieces = schema.split_offsets(sizes, budget)
    covered = [i for start, length in pieces for i in range(start, start + length)]
    assert covered == list(range(len(sizes)))
    assert all(length >= 1 for _, length in pieces)


@given(SIZES, BUDGETS)
def test_split_offsets_keeps_each_piece_within_the_budget_unless_it_is_one_item(sizes, budget):
    for start, length in schema.split_offsets(sizes, budget):
        assert length == 1 or sum(sizes[start : start + length]) <= budget


@given(SIZES, BUDGETS)
def test_split_offsets_closes_a_piece_only_when_the_next_item_overflows_it(sizes, budget):
    pieces = schema.split_offsets(sizes, budget)
    for (start, length), (next_start, _) in itertools.pairwise(pieces):
        assert sum(sizes[start : start + length]) + sizes[next_start] > budget
