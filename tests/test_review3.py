"""Regression tests for the third independent review of 0.1.0."""

import json
import time

import pyarrow as pa
import pytest
from pyiceberg.io.pyarrow import schema_to_pyarrow
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import ListType, LongType, MapType, NestedField, StringType, StructType

from helpers import ALICE, KEY, ROWS, cats, codes, delta_table, field, iceberg_catalog, local, run, write_commit
from lakehouse_erase import Subject
from lakehouse_erase._match import Matcher

BOB = "bob@example.com"

# Start path, then ("rename", path, new name) or ("drop", path): dropped and added again. Last: names to declare.
HISTORIES = {
    "parent renamed": ("contact.email", [("drop", "contact.email"), ("rename", "contact", "person")], ["person.email"]),
    "parent renamed twice": (
        "contact.email",
        [("rename", "contact", "a"), ("drop", "a.email"), ("rename", "a", "b"), ("rename", "b", "c")],
        ["c.email", "a.email", "contact.email", "b.email"],
    ),
    "parent and child renamed": (
        "contact.email",
        [("drop", "contact.email"), ("rename", "contact.email", "mail"), ("rename", "contact", "person")],
        ["person.mail", "person.email", "contact.mail"],
    ),
    "three levels": (
        "a.b.email",
        [("drop", "a.b.email"), ("rename", "a.b", "c"), ("drop", "a.c"), ("rename", "a.c", "d"), ("rename", "a", "z")],
        ["z.d.email", "a.b.email"],
    ),
    "parent dropped": ("contact.email", [("drop", "contact"), ("rename", "contact", "person")], ["person.email"]),
    "top level": ("email", [("drop", "email"), ("rename", "email", "mail")], ["mail", "email"]),
}


def nested(path, value):
    for name in reversed(path):
        value = {name: value}
    return value


def struct_type(names, leaf, first_id=100):
    for i, name in enumerate(reversed(names)):
        leaf = StructType(NestedField(first_id + 2 * i, name, leaf), NestedField(first_id + 2 * i + 1, "n", LongType()))
    return leaf


@pytest.mark.parametrize("name", HISTORIES)
def test_iceberg_history_of_a_nested_column(tmp_path, name):
    start, changes, declared = HISTORIES[name]
    path = start.split(".")
    schema = Schema(NestedField(1, path[0], struct_type(path[1:], StringType())), NestedField(2, "k", LongType()))
    table = iceberg_catalog(tmp_path).create_table("db.people", schema)
    arrow = schema_to_pyarrow(table.schema(), include_field_ids=False)
    table.append(pa.Table.from_pylist([{**nested(path, ALICE), "k": 1}], schema=arrow))
    for kind, where, *new in changes:
        parts = where.split(".")
        with table.update_schema() as update:
            if kind == "rename":
                update.rename_column(tuple(parts), new[0])
            else:
                update.delete_column(tuple(parts))
        if kind == "rename":
            path[len(parts) - 1] = new[0]
        else:
            with table.update_schema() as update:
                update.add_column(tuple(parts), struct_type(path[len(parts) :], StringType()))
    for column in declared:
        assert "live_rows" in cats(run(table, Subject({column: ALICE}))), column
        assert run(table, Subject({column: BOB})).verdict == "clean"


def delta_schema(names, nodes, wrap=None):
    kind = "string"
    for name, (physical, fid) in reversed(list(zip(names, nodes, strict=True))):
        mapping = {"delta.columnMapping.id": fid, "delta.columnMapping.physicalName": physical}
        kind = {"type": "struct", "fields": [{"name": name, "type": kind, "nullable": True, "metadata": mapping}]}
    if wrap:
        kind["fields"][0]["type"] = wrap(kind["fields"][0]["type"])
    return kind


def delta_commit(path, version, schema, *actions):
    meta = {
        "id": "x",
        "format": {"provider": "parquet", "options": {}},
        "schemaString": json.dumps(schema),
        "partitionColumns": [],
        "configuration": {"delta.columnMapping.mode": "name"},
        "createdTime": 1,
    }
    write_commit(path, version, {"metaData": meta}, *actions)


@pytest.mark.parametrize("name", HISTORIES)
def test_delta_history_of_a_nested_column(tmp_path, name):
    start, changes, declared = HISTORIES[name]
    names, table = start.split("."), tmp_path / "t"
    nodes = [(f"col-{i}", i) for i in range(1, len(names) + 1)]
    (table / "_delta_log").mkdir(parents=True)
    kind = pa.string()
    for physical, fid in reversed(nodes[1:]):
        kind = pa.struct([field(physical, kind, fid)])
    data = pa.Table.from_pylist([nested([p for p, _ in nodes], ALICE)], pa.schema([field(nodes[0][0], kind, 1)]))
    pa.parquet.write_table(data, table / "f.parquet")
    size = (table / "f.parquet").stat().st_size
    add = {"path": "f.parquet", "partitionValues": {}, "size": size, "modificationTime": 1, "dataChange": True}
    protocol = {"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}}
    delta_commit(table, 0, delta_schema(names, nodes), protocol, {"add": add})
    for version, (kind, where, *new) in enumerate(changes, 1):
        level = where.count(".")
        if kind == "rename":
            names[level] = new[0]
        else:
            nodes[level:] = [(f"col-{version}-{i}", 10 * version + i) for i in range(level, len(names))]
        delta_commit(table, version, delta_schema(names, nodes))
    for column in declared:
        assert "live_rows" in cats(run(table, Subject({column: ALICE}))), column
        assert run(table, Subject({column: BOB})).verdict == "clean"


@pytest.mark.parametrize("kind", ["list", "map"])
def test_struct_in_a_list_or_map_is_never_clean(tmp_path, kind):
    """These columns are not searched. That must hold too if the name was a plain struct before or after."""
    struct = StructType(NestedField(10, "email", StringType()))
    item = ListType(11, struct) if kind == "list" else MapType(12, StringType(), 13, struct)
    table = iceberg_catalog(tmp_path).create_table("db.people", Schema(NestedField(1, "contact", item)))
    value = [{"email": ALICE}] if kind == "list" else {"x": {"email": ALICE}}
    arrow = schema_to_pyarrow(table.schema(), include_field_ids=False)
    table.append(pa.Table.from_pylist([{"contact": value}], schema=arrow))
    subject = Subject({"contact.email": ALICE})
    assert codes(run(table, subject)) == {"unsupported_column_type"}
    with table.update_schema() as update:
        update.delete_column("contact")
        update.add_column("other", LongType())
    with table.update_schema() as update:
        update.add_column("contact", struct)
    with table.update_schema() as update:
        update.rename_column("contact", "person")
    for column in ("contact.email", "person.email"):
        assert codes(run(table, Subject({column: ALICE}))) == {"unsupported_column_type"}

    arrow_struct = pa.struct([("email", pa.string())])
    arrow_type = pa.list_(arrow_struct) if kind == "list" else pa.map_(pa.string(), arrow_struct)
    cell = value if kind == "list" else list(value.items())
    dt = delta_table(tmp_path / "t", pa.table({"contact": pa.array([cell], arrow_type)}))
    assert codes(run(dt, subject)) == {"unsupported_column_type"}


# ---- directory names ----


@pytest.mark.parametrize("name", ["user id_p", "a+b", "a%2Bb", "50% x"])
def test_iceberg_partition_field_names(tmp_path, name):
    schema = Schema(NestedField(1, "user_id", LongType()), NestedField(2, "email", StringType()))
    for column, source in (("user_id", 1), ("email", 2)):
        (tmp_path / column).mkdir()
        spec = PartitionSpec(PartitionField(source, 1000, IdentityTransform(), name))
        table = iceberg_catalog(tmp_path / column).create_table("db.people", schema, partition_spec=spec)
        table.append(ROWS.select(["user_id", "email"]))
        assert "file_path" in cats(run(table))
        assert run(table, Subject({"user_id": 12345678, "email": "never@example.com"})).verdict == "clean"
        assert any(local(table.location()).glob("data/*=*"))


@pytest.mark.parametrize("name", ["user id", "a+b", "a%2Bb"])
def test_delta_partition_column_names(tmp_path, name):
    dt = delta_table(tmp_path / "t", pa.table({name: [ALICE, BOB], "k": [1, 2]}), partition_by=[name])
    assert "file_path" in cats(run(dt, Subject({name: ALICE})))
    assert run(dt, Subject({name: "never@example.com"})).verdict == "clean"


# ---- speed ----

SHAPES = {
    "plain text": "a",
    "words": "ab ",
    "truncated names": "email_trunc",
    "values": "email = 'x' or ",
    "number list": "1000001, ",
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method", ["text", "predicate"])
def test_long_texts_take_linear_time(shape, method):
    """CPU time, so that other processes do not matter. Eight times the text must not take 64 times as long."""
    matcher = Matcher(Subject({"email": ALICE, "user_id": 90210042}), KEY)
    matcher.add_type("email", pa.string())
    matcher.add_type("user_id", pa.int64())

    def seconds(size):
        text = "user_id IN (" + SHAPES[shape] * (size // len(SHAPES[shape])) + "7)"
        best = float("inf")
        for _ in range(3):
            start = time.process_time()
            getattr(matcher, method)(text)
            best = min(best, time.process_time() - start)
        return best

    assert seconds(80_000) < 24 * max(seconds(10_000), 0.002)


def test_literals_in_a_list_with_function_calls():
    matcher = Matcher(Subject({"email": ALICE}), KEY)
    matcher.add_type("email", pa.string())
    text = f"k = 1 AND email IN (lower('a(b'), upper('x'), trim('{ALICE}')) AND other = 'z'"
    assert {h.confidence for h in matcher.predicate(text).hits} == {"confirmed"}
