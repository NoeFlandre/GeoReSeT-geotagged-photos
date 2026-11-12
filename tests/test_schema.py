import json

import pyarrow as pa

from recovery import schema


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
