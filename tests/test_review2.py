"""Regression tests for the second independent review of 0.1.0."""

import json
import random
import shutil
import uuid
from datetime import date, datetime, timezone
from decimal import Context, Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import DeltaTable
from pyiceberg.manifest import DataFileContent
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform, TruncateTransform
from pyiceberg.types import BinaryType, DecimalType, FixedType, FloatType, LongType, NestedField, StringType, StructType

from helpers import (
    ALICE,
    ROWS,
    add_delete_file,
    cats,
    codes,
    delta_table,
    drop_old_log,
    expire_all,
    field,
    iceberg_catalog,
    iceberg_table,
    local,
    log_file,
    remove_orphans,
    run,
    write_commit,
    write_metadata,
)
from lakehouse_erase import Subject, plan

EMAIL = Subject({"email": ALICE})
CONTACT = Subject({"contact.email": ALICE})
OTHERS = ROWS.filter(pa.compute.not_equal(ROWS["email"], ALICE))
WIDE = Context(prec=80)


# ---- A: decimal statistics, written by deltalake itself ----


def random_decimals(seed, count):
    rng = random.Random(seed)
    for i in range(count):
        precision = rng.randint(1, 38)
        scale = rng.randint(0, precision)
        digits = rng.randint(1, precision)
        unscaled = rng.randint(10 ** (digits - 1), 10**digits - 1) * rng.choice([1, -1])
        yield f"c{i}", Decimal(unscaled).scaleb(-scale, WIDE), pa.decimal128(precision, scale)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("checkpoint", [False, True], ids=["commit", "checkpoint"])
def test_random_decimal_statistics(tmp_path, seed, checkpoint):
    made = list(random_decimals(seed, 30))
    path = tmp_path / "t"
    settings = {"delta.dataSkippingNumIndexedCols": "-1", "delta.checkpoint.writeStatsAsStruct": "true"}
    dt = delta_table(path, pa.table({n: pa.array([v], t) for n, v, t in made}), configuration=settings)
    artifact = "delta_commit"
    if checkpoint:
        artifact = "delta_checkpoint"
        dt.create_checkpoint()
        log_file(path, 0).unlink()
    report = run(path, Subject({n: v for n, v, _ in made}))
    # deltalake converts the minimum and the maximum differently, so each of them must be found.
    found = {(f.column, f.detail["bound"]) for f in report.findings if f.artifact == artifact and "bound" in f.detail}
    assert {(n, bound) for n, _, _ in made for bound in ("min", "max")} - found == set()
    # A clearly different value is not reported.
    others = Subject({n: v * Decimal("1.00001") + 1 for n, v, _ in made})
    assert run(path, others).verdict == "clean"


# ---- B: empty partition directories ----

DIRECTORIES = {
    "decimal": (DecimalType(12, 2), pa.decimal128(12, 2), 90210042, 7),
    "binary": (BinaryType(), pa.binary(), b"a\x01\xffz", b"q"),
    "fixed": (FixedType(4), pa.binary(4), b"a\x01\xffz", b"qqqq"),
    "float": (FloatType(), pa.float32(), Decimal("90210.42"), 7),
}


def arrow(values, arrow_type):
    if pa.types.is_floating(arrow_type):
        values = [float(v) for v in values]
    elif pa.types.is_decimal(arrow_type):
        values = [Decimal(v) for v in values]
    return pa.array(values, arrow_type)


@pytest.mark.parametrize("name", [*DIRECTORIES, "truncated"])
def test_iceberg_leftover_directory(tmp_path, name):
    kind, arrow_type, value, other = DIRECTORIES.get(name, (StringType(), pa.string(), ALICE, "bob@example.com"))
    transform = TruncateTransform(3) if name == "truncated" else IdentityTransform()
    table = iceberg_table(
        tmp_path,
        None,
        schema=Schema(NestedField(1, "c", kind), NestedField(2, "k", LongType())),
        partition_spec=PartitionSpec(PartitionField(1, 1000, transform, "pc")),
    )
    table.append(pa.table({"c": arrow([value], arrow_type), "k": [1]}))
    (made,) = (p for p in local(table.location()).glob("data/*") if p.is_dir())
    table.overwrite(pa.table({"c": arrow([other], arrow_type), "k": [2]}))
    table.append(pa.table({"c": arrow([other], arrow_type), "k": [3]}))
    expire_all(table)
    remove_orphans(table)
    assert not made.exists() and run(table, Subject({"c": value})).verdict == "clean"
    made.mkdir()
    report = run(table, Subject({"c": value}))
    assert report.verdict == "residue_found" and cats(report) == {"file_path"}
    assert {f.artifact for f in report.findings} == {"empty_directory"}


@pytest.mark.parametrize("name", ["decimal", "binary", "float"])
def test_delta_leftover_directory_after_log_expiry(tmp_path, name):
    _, arrow_type, value, other = DIRECTORIES[name]
    path = tmp_path / "t"
    dt = delta_table(path, pa.table({"c": arrow([value], arrow_type), "k": [1]}), partition_by=["c"])
    (made,) = (p.name for p in path.iterdir() if p.name.startswith("c="))
    shutil.rmtree(path)
    dt = delta_table(path, pa.table({"c": arrow([other], arrow_type), "k": [1]}), partition_by=["c"])
    assert run(dt, Subject({"c": value})).verdict == "clean"
    (path / made).mkdir()
    report = run(path, Subject({"c": value}))
    assert report.verdict == "residue_found" and cats(report) == {"file_path"}


@pytest.mark.parametrize("make", ["delta", "iceberg"])
@pytest.mark.parametrize("with_file", [False, True])
def test_directory_of_a_forgotten_partition_field(tmp_path, make, with_file):
    """No schema or spec names the field, so the value cannot be read and must not be clean."""
    table = delta_table(tmp_path / "t", OTHERS) if make == "delta" else iceberg_table(tmp_path, OTHERS)
    root = tmp_path / "t" if make == "delta" else local(table.location()) / "data"
    subject = Subject({"user_id": 90210042})
    assert run(table, subject).verdict == "clean"
    (root / "old_id=90210042.00").mkdir()
    if with_file:
        pq.write_table(OTHERS, root / "old_id=90210042.00" / f"{uuid.uuid4()}.parquet")
    assert "uninterpreted_value" in codes(run(table, subject))


def test_partition_like_parents_of_the_table_are_not_a_gap(tmp_path):
    root = tmp_path / "env=prod" / "zone=1"
    root.mkdir(parents=True)
    assert run(delta_table(root / "t", OTHERS), EMAIL).verdict == "clean"
    assert run(iceberg_table(root, OTHERS), EMAIL).verdict == "clean"


def test_iceberg_partition_field_of_a_renamed_column(tmp_path):
    """The field is in the newest spec only and the declared name in an older metadata file only."""
    table = iceberg_table(tmp_path, OTHERS)
    old = json.loads(local(table.metadata_location).read_text())
    new = json.loads(json.dumps(old))
    for schema in new["schemas"]:
        schema["fields"][0]["name"] = "customer"
    new["partition-specs"].append(
        {"spec-id": 1, "fields": [{"name": "pc", "source-id": 1, "field-id": 1000, "transform": "identity"}]}
    )
    write_metadata(table, old, 80)
    path = write_metadata(table, new, 90)
    for p in local(table.location()).glob("metadata/0000*.metadata.json"):
        p.unlink()
    meta = json.loads(local(path).read_text()) | {"metadata-log": []}
    local(path).write_text(json.dumps(meta))
    (local(table.location()) / "data" / "pc=90210042.0").mkdir(parents=True)
    report = run(path, Subject({"user_id": 90210042}))
    assert "empty_directory" in {f.artifact for f in report.findings}


# ---- C: nested columns ----


def column(name, physical, fid, type_="string"):
    mapping = {"delta.columnMapping.id": fid, "delta.columnMapping.physicalName": physical}
    return {"name": name, "type": type_, "nullable": True, "metadata": mapping}


def nested_table(path, mode, file, stats=None, partition=None):
    """contact.email was dropped and added again as col-new; the log before that has expired."""
    (path / "_delta_log").mkdir(parents=True)
    name = f"part-00000-{uuid.uuid4()}-c000.parquet"
    pq.write_table(file, path / name)
    struct = {"type": "struct", "fields": [column("email", "col-new", 7), column("tel", "col-tel", 3)]}
    meta = {
        "id": "x",
        "format": {"provider": "parquet", "options": {}},
        "schemaString": json.dumps({"type": "struct", "fields": [column("contact", "col-c", 1, struct)]}),
        "partitionColumns": [],
        "configuration": {"delta.columnMapping.mode": mode},
        "createdTime": 1,
    }
    size = (path / name).stat().st_size
    add = {"path": name, "partitionValues": {}, "size": size, "modificationTime": 1, "dataChange": True}
    if stats:
        add["stats"] = json.dumps({"numRecords": 1, "minValues": stats, "maxValues": stats})
    extra = []
    if partition:
        removed = {"path": "gone.parquet", "dataChange": True, "deletionTimestamp": 1, "partitionValues": partition}
        extra = [{"remove": removed}]
    protocol = {"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}}
    write_commit(path, 0, protocol, {"metaData": meta}, {"add": add}, *extra)
    return path


def contact(email_name, email, ids):
    children = [(email_name, email, ids[0]), ("col-tel", "1", 3)]
    fields = [field(n, pa.string(), i) if i else pa.field(n, pa.string()) for n, _, i in children]
    struct = pa.array([{n: v for n, v, _ in children}], pa.struct(fields))
    return pa.table([struct], schema=pa.schema([field("col-c", struct.type, 1) if ids[0] else ("col-c", struct.type)]))


@pytest.mark.parametrize(("mode", "ids"), [("name", (None,)), ("name", (2,)), ("id", (2,))])
def test_nested_column_dropped_and_added_again(tmp_path, mode, ids):
    report = run(nested_table(tmp_path / "t", mode, contact("col-old", ALICE, ids)), CONTACT)
    assert report.verdict == "incomplete" and "column_not_resolved" in codes(report)


def test_nested_statistics_of_a_forgotten_column(tmp_path):
    file = contact("col-new", "bob@example.com", (7,))
    known, forgotten = {"col-c": {"col-tel": "1"}}, {"col-c": {"col-old": ALICE, "col-tel": "1"}}
    assert run(nested_table(tmp_path / "a", "name", file, known), CONTACT).verdict == "clean"
    assert "column_not_resolved" in codes(run(nested_table(tmp_path / "b", "name", file, forgotten), CONTACT))


def test_partition_value_of_a_forgotten_column(tmp_path):
    file = contact("col-new", "bob@example.com", (7,))
    path = nested_table(tmp_path / "t", "name", file, partition={"col-old": "90210042.00"})
    assert "column_not_resolved" in codes(run(path, CONTACT))


def test_nested_column_that_is_known_is_found_or_clean(tmp_path):
    for name, email, verdict in (("a", ALICE, "residue_found"), ("b", "bob@example.com", "clean")):
        assert run(nested_table(tmp_path / name, "id", contact("x", email, (7,))), CONTACT).verdict == verdict


@pytest.mark.parametrize("nested", [True, False])
def test_iceberg_column_dropped_and_added_again(tmp_path, nested):
    """The file, bounds and partition value belong to a field id that no schema names any more."""
    fields = NestedField(2, "maile", StringType()), NestedField(3, "tel", StringType())
    row, name = {"maile": ALICE, "tel": "1", "k": "1"}, "email"
    schema, spec = (
        Schema(NestedField(1, "k", StringType()), *fields),
        PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "pc")),
    )
    if nested:
        row, name = {"contact": {"maile": ALICE, "tel": "1"}}, "contact.email"
        schema, spec = Schema(NestedField(1, "contact", StructType(*fields))), PartitionSpec()
    table = iceberg_catalog(tmp_path).create_table("db.people", schema, partition_spec=spec)
    table.append(pa.Table.from_pylist([row]))
    assert "live_rows" in cats(run(table, Subject({name.replace("email", "maile"): ALICE})))
    meta = json.loads(local(table.metadata_location).read_text())
    for known in meta["schemas"]:
        parent = known["fields"][0]["type"] if nested else known
        parent["fields"][0 if nested else 1] |= {"id": 9, "name": "email"}
    for p in local(table.location()).glob("metadata/*.metadata.json"):
        p.unlink()
    meta["metadata-log"] = []
    path = write_metadata(table, meta)
    # Manifests carry the schema they were written with; make it the new one, as rewrite_manifests would.
    for p in local(table.location()).glob("metadata/*-m0.avro"):
        rewrite_header(p, (b'"id":2,', b'"id":9,'), (b'"maile"', b'"email"'))
    report = run(path, Subject({name: ALICE}))
    messages = {g.message.split()[0] for g in report.gaps if g.code == "column_not_resolved"}
    # pyiceberg writes no bounds for the struct, so only the data file shows it there.
    assert report.verdict == "incomplete" and messages == ({"A"} if nested else {"A", "Bounds"})
    artifacts = {g.artifact for g in report.gaps if g.code == "column_not_resolved"}
    assert artifacts == ({"data_file"} if nested else {"data_file", "manifest", "manifest_list"})


def rewrite_header(path, *changes):
    raw = path.read_bytes()
    for old, new in changes:
        assert old in raw and len(old) == len(new)
        raw = raw.replace(old, new)
    path.write_bytes(raw)


def test_iceberg_equality_delete_on_a_forgotten_column(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    deletes = pa.table([pa.array([ALICE])], schema=pa.schema([field("old_mail", pa.string(), 99)]))
    path = add_delete_file(table, DataFileContent.EQUALITY_DELETES, deletes, [99])
    assert "column_not_resolved" in codes(run(path, EMAIL))


# ---- D: plan ----


def test_plan_copy_step(tmp_path):
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    dt = delta_table(tmp_path / "t")
    for report in (run(table), run(dt)):
        steps = plan(report).steps
        assert [s.id for s in steps][-2:] == ["copy_to_new_table", "verify"]
        text = " ".join(steps[-2].notes)
        for words in ("Stop all writers", "grants", "Scan the new table", "PURGE", "is empty", "noncurrent"):
            assert words in text
        assert "DROP" not in " ".join(q for qs in steps[-2].sql.values() for q in qs)


# ---- usefulness ----


def test_ordinary_tables_with_other_types_are_clean(tmp_path):
    rows = pa.table(
        {
            "email": ["bob@example.com", "zoe@example.com"],
            "active": [True, False],
            "born": [date(1980, 1, 1), date(1981, 1, 1)],
            "seen": pa.array([datetime(2024, 1, 1, tzinfo=timezone.utc)] * 2, pa.timestamp("us", "UTC")),
            "local": pa.array([datetime(2024, 1, 1)] * 2, pa.timestamp("us")),
            "tags": [["a", "b"], ["c"]],
            "orders": [[{"id": 1, "note": "x"}], []],
            "home": [{"city": "x", "geo": {"lat": 1.5}}, {"city": "y", "geo": {"lat": 2.5}}],
            "extra": pa.array([[("k", "v")], []], pa.map_(pa.string(), pa.string())),
        }
    )
    path = tmp_path / "t"
    dt = delta_table(path, rows, partition_by=["active", "born"])
    assert run(dt, EMAIL).verdict == "clean"
    dt.create_checkpoint()
    drop_old_log(path)
    assert run(DeltaTable(str(path)), EMAIL).verdict == "clean"
    table = iceberg_catalog(tmp_path).create_table("db.wide", rows.schema)
    table.append(rows)
    with table.update_spec() as spec:
        spec.add_identity("active").add_identity("born")
    table.append(rows)
    assert run(table, EMAIL).verdict == "clean"
