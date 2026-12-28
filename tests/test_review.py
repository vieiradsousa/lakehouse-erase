"""Regression tests for the independent review of 0.1.0."""

import base64
import json
import re
import shutil
import uuid
from datetime import date
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import CommitProperties, DeltaTable, write_deltalake

from helpers import (
    ALICE,
    ALICE_ID,
    KEY,
    ROWS,
    actions,
    cats,
    codes,
    delta_table,
    field,
    iceberg_table,
    local,
    log_file,
    run,
    write_commit,
    write_metadata,
)
from lakehouse_erase import Subject, plan
from lakehouse_erase._match import Matcher, Segment

OTHERS = ROWS.filter(pa.compute.not_equal(ROWS["email"], ALICE))
EMAIL = Subject({"email": ALICE})


def mapped_table(path, mode, columns, file, active=True):
    """A Delta table with column mapping, which deltalake cannot write."""
    path.mkdir()
    (path / "_delta_log").mkdir()
    name = f"part-00000-{uuid.uuid4()}-c000.parquet"
    pq.write_table(file, path / name)
    fields = [
        {
            "name": logical,
            "type": "string",
            "nullable": True,
            "metadata": {"delta.columnMapping.id": fid, "delta.columnMapping.physicalName": physical},
        }
        for logical, physical, fid in columns
    ]
    meta = {
        "id": "x",
        "format": {"provider": "parquet", "options": {}},
        "schemaString": json.dumps({"type": "struct", "fields": fields}),
        "partitionColumns": [],
        "configuration": {"delta.columnMapping.mode": mode},
        "createdTime": 1,
    }
    size = (path / name).stat().st_size
    add = {"path": name, "partitionValues": {}, "size": size, "modificationTime": 1, "dataChange": True}
    write_commit(
        path, 0, {"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}}, {"metaData": meta}, {"add": add}
    )
    return path


# ---- 1: typed partition values (all types: test_matrix.py) ----


@pytest.mark.parametrize("text", ["not-a-number", "1.2.3"])
def test_unreadable_partition_value_is_a_gap(tmp_path, text):
    path = tmp_path / "t"
    delta_table(path, pa.table({"c": pa.array([7]), "k": [1]}), partition_by=["c"])
    raw = log_file(path, 0).read_text().replace('"partitionValues":{"c":"7"}', f'"partitionValues":{{"c":"{text}"}}')
    log_file(path, 0).write_text(raw)
    assert "uninterpreted_value" in codes(run(path, Subject({"c": 90210042})))


@pytest.mark.parametrize(("text", "found"), [("1990-01-01 06:00:00", True), ("1990-01-03 00:00:00", False)])
def test_partition_timestamp_without_zone_is_possible(tmp_path, text, found):
    """Older writers store session-local time, so nearby values cannot be ruled out."""
    path = tmp_path / "t"
    when = pa.array([0], pa.timestamp("us", "UTC"))
    delta_table(path, pa.table({"c": when, "k": [1]}), partition_by=["c"])
    raw = log_file(path, 0).read_text()
    changed = re.sub(r'("partitionValues":\{"c":)"[^"]*"', rf'\1"{text}"', raw)
    assert changed != raw
    log_file(path, 0).write_text(changed)
    report = run(path, Subject({"c": "1990-01-01T00:00:00Z"}))
    hits = {f.confidence for f in report.findings if f.category == "partition_value"}
    assert hits == ({"possible"} if found else set())


# ---- 2: column mapping ----


def test_id_mode_uses_field_ids(tmp_path):
    file = pa.table([pa.array([ALICE])], schema=pa.schema([field("some_other_name", pa.string(), 5)]))
    path = mapped_table(tmp_path / "t", "id", [("email", "col-1", 5)], file)
    assert "live_rows" in cats(run(path, EMAIL))


def test_dropped_and_readded_column_after_log_expiry(tmp_path):
    """The active file still has the old physical column, which no remaining schema names."""
    file = pa.table({"col-old": [ALICE], "col-k": ["1"]})
    path = mapped_table(tmp_path / "t", "name", [("email", "col-new", 7), ("k", "col-k", 2)], file)
    report = run(path, EMAIL)
    assert report.verdict == "incomplete" and "column_not_resolved" in codes(report)


def test_column_added_later_is_not_a_gap(tmp_path):
    path = tmp_path / "t"
    delta_table(path, pa.table({"k": [1]}))
    write_deltalake(str(path), pa.table({"k": [2], "email": ["bob@example.com"]}), mode="append", schema_mode="merge")
    assert run(path, EMAIL).verdict == "clean"


def test_iceberg_file_with_unknown_field_id(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    target = next(local(table.location()).glob("data/*.parquet"))
    meta = json.loads(local(table.metadata_location).read_text())
    path = write_metadata(table, meta)
    data = pa.table([pa.array([ALICE])], schema=pa.schema([field("x", pa.string(), 99)]))
    pq.write_table(data, target)
    assert "column_not_resolved" in codes(run(path, EMAIL))


# ---- 3: decimal statistics ----


def test_rounded_decimal_statistics_are_possible(tmp_path):
    path, value = tmp_path / "t", Decimal("123456789012345678901.25")
    dt = delta_table(path, pa.table({"c": pa.array([value], pa.decimal128(38, 2)), "k": [1]}))
    dt.delete("k = 1")
    dt.vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False, full=True)
    report = run(path, Subject({"c": value}))
    assert {(f.category, f.confidence) for f in report.findings} == {("log_stats", "possible")}


@pytest.mark.parametrize(
    ("literal", "confidence"), [("9021004200", "possible"), ("90210042.00", "confirmed"), ("9021004300", None)]
)
def test_decimal_predicate_spellings(literal, confidence):
    """deltalake 1.6 records the unscaled integer, 1.7 the decimal text."""
    m = Matcher(Subject({"c": 90210042}), KEY)
    m.add_type("c", pa.decimal128(12, 2))
    hits, certain = m.predicate(f"c = '{literal}'::decimal(12, 2)")
    assert certain and {h.confidence for h in hits} == ({confidence} if confidence else set())


# ---- 4: Parquet footer ----


@pytest.mark.parametrize("make", ["delta", "iceberg"])
def test_footer_metadata_is_searched(tmp_path, make):
    if make == "delta":
        root, table = tmp_path / "t", tmp_path / "t"
        delta_table(root, OTHERS)
    else:
        table = iceberg_table(tmp_path, OTHERS)
        root = local(table.location()) / "data"
    noted = OTHERS.replace_schema_metadata({"note": f"export for {ALICE}"})
    pq.write_table(noted, root / f"{uuid.uuid4()}.parquet")
    report = run(table)
    assert cats(report) == {"file_metadata"} and report.verdict == "residue_found"


def test_unsearched_parquet_content_is_a_stated_limit(tmp_path):
    assert "dictionary entries" in run(delta_table(tmp_path / "t")).to_markdown()


# ---- 5: Iceberg partition directories (all types: test_matrix.py) ----


def test_segments_by_type():
    who = uuid.UUID("0a1b2c3d-1111-4222-8333-444455556666")
    m = Matcher(Subject({"c": [b"\x01\xfe\xff", who]}), KEY)
    m.segments["pc"] = {Segment("c", pa.binary(3))}
    assert m.segment("pc", base64.b64encode(b"\x01\xfe\xff").decode().replace("/", "%2F")).hits
    m = Matcher(Subject({"c": "alice@example.com"}), KEY)
    m.segments["pc"] = {Segment("c", pa.string(), 5)}
    assert [h.confidence for h in m.segment("pc", "alice").hits] == ["possible"]
    assert m.segment("pc", "bobby") == ([], True)
    m.segments["pt"] = {Segment("c", None)}
    assert m.segment("pt", "10%3A00").certain is False


# ---- 6: file names ----


def test_numeric_file_names_are_redacted():
    m = Matcher(Subject({"phone": "+525512345678", "born": date(1990, 2, 3)}), KEY)
    for name in ("525512345678.parquet", "19900203.parquet", "part-5512345678.parquet", "deadbeef.parquet"):
        assert m.redact_path("data/" + name).startswith("data/<hmac:")
    for name in (
        f"00000-0-{uuid.uuid4()}.parquet",
        f"part-00000-{uuid.uuid4()}-c000.snappy.parquet",
        f"part-00000-{uuid.uuid4()}.c000.zstd.parquet",
        "00000000000000000012.json",
        "00000000000000000012.checkpoint.parquet",
        f"snap-4282251067499423061-0-{uuid.uuid4()}.avro",
        f"{uuid.uuid4()}-m0.avro",
        f"00002-{uuid.uuid4()}.metadata.json",
    ):
        assert m.redact_path(name) == name


# ---- 7: files outside the root ----


@pytest.mark.parametrize("spelling", ["../side.parquet", "x/../../side.parquet", "%2E%2E/side.parquet"])
def test_removed_file_beside_the_table_is_scanned(tmp_path, spelling):
    path = tmp_path / "t"
    delta_table(path, OTHERS)
    pq.write_table(ROWS, tmp_path / "side.parquet")
    write_commit(path, 1, {"remove": {"path": spelling, "dataChange": True, "deletionTimestamp": 1}})
    assert "historical_data_file" in cats(run(path))


# ---- 8: numbers without a known name ----


def test_unnamed_numbers_in_commit_info(tmp_path):
    path = tmp_path / "t"
    note = json.dumps({"customer": ALICE_ID})
    delta_table(path, OTHERS, commit_properties=CommitProperties(custom_metadata={"note": note}))
    rows = [json.loads(line) for line in log_file(path, 0).read_text().splitlines()]
    for row in rows:
        if "commitInfo" in row:
            row["commitInfo"] = {"operation": "WRITE", "customer": ALICE_ID}
    assert run(path).verdict == "residue_found"
    write_commit(path, 0, *rows)
    report = run(path, Subject({"user_id": ALICE_ID}))
    assert {(f.category, f.confidence) for f in report.findings} == {("commit_info", "possible")}


# ---- 9 and 10: plan ----


def test_plan_separates_the_two_cutoffs_and_gap_advice(tmp_path):
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    (local(table.location()) / "data" / "junk.bin").write_bytes(b"junk")
    steps = {s.id: s for s in plan(run(table)).steps}
    expire, orphans = steps["expire_snapshots"], steps["remove_orphan_files"]
    assert "{{snapshot_cutoff_timestamp}}" in expire.sql["spark"][0]
    assert all("{{orphan_cutoff_timestamp}}" in q and "{{snapshot_" not in q for q in orphans.sql["spark"])
    assert "must be OLD" in orphans.notes[0] and "still reading" in " ".join(expire.notes)
    advice = " ".join(steps["resolve_gaps"].notes)
    assert "Do not delete" in advice and "confirmed to be an orphan" in advice


def test_plan_mentions_documented_exceptions(tmp_path):
    text = plan(run(iceberg_table(tmp_path, ROWS.slice(1, 1)))).to_markdown()
    assert "global equality deletes" in text and "may not help" in text
    assert "delta.vacuum.min-retention" in plan(run(delta_table(tmp_path / "t"))).to_markdown()


# ---- low ----


def test_unicode_normalisation(tmp_path):
    composed, decomposed = "jos\u00e9@example.com", "jose\u0301@example.com"
    delta_table(tmp_path / "a", pa.table({"email": [composed]}))
    delta_table(tmp_path / "b", pa.table({"email": [decomposed]}))
    for name in "ab":
        for value in (composed, decomposed):
            assert "live_rows" in cats(run(tmp_path / name, Subject({"email": value})))


def test_limits_are_in_every_report(tmp_path):
    limits = " ".join(run(delta_table(tmp_path / "t")).to_dict()["limits"])
    for words in ("1.5 does not match the text 1.50", "newest Delta commit", "noncurrent"):
        assert words in limits


def test_checkpoint_only_table_keeps_typed_partition_values(tmp_path):
    path = tmp_path / "t"
    rows = pa.table({"c": pa.array([Decimal(90210042), Decimal(7)], pa.decimal128(12, 2)), "k": [1, 2]})
    dt = delta_table(path, rows, partition_by=["c"])
    dt.create_checkpoint()
    log_file(path, 0).unlink()
    shutil.rmtree(path / "c=90210042.00")
    report = run(path, Subject({"c": 90210042}))
    assert {f.artifact for f in report.findings if f.category == "partition_value"} == {"delta_checkpoint"}
    assert DeltaTable(str(path)).version() == 0 and not actions_exist(path)


def actions_exist(path):
    return log_file(path, 0).exists() and actions(path, 0, "add")
