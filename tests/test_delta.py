import json
import zlib
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import CommitProperties, DeltaTable

from helpers import (
    ALICE,
    ALICE_ID,
    KEY,
    ROWS,
    SUBJECT,
    actions,
    add_deletion_vector,
    cats,
    codes,
    delta_table,
    drop_old_log,
    log_file,
    run,
    write_commit,
)
from lakehouse_erase import ScanError, Subject, scan, verify

OTHERS = ROWS.filter(pa.compute.not_equal(ROWS["email"], ALICE))


def vacuum(path: Path) -> None:
    DeltaTable(str(path)).vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False, full=True)


def test_never_present_is_clean(tmp_path):
    delta_table(tmp_path / "t", OTHERS)
    report = run(tmp_path / "t")
    assert report.verdict == "clean" and not report.findings


def test_live_rows(tmp_path):
    report = run(delta_table(tmp_path / "t"))
    assert report.verdict == "residue_found"
    live = [f for f in report.findings if f.category == "live_rows"]
    assert {f.column for f in live} == {"email", "user_id"}
    assert all(f.occurrences == 1 and f.confidence == "confirmed" for f in live)


def test_delete_leaves_old_version_and_predicate(tmp_path):
    dt = delta_table(tmp_path / "t")
    dt.delete(f"email = '{ALICE}' or user_id = {ALICE_ID}")
    report = run(dt)
    assert "live_rows" not in cats(report)
    assert {"historical_data_file", "commit_info"} <= cats(report, "confirmed")
    assert {f.column for f in report.findings if f.category == "commit_info"} == {"email", "user_id"}


@pytest.mark.parametrize("predicate", ["user_id in (5, {})", "user_id = {}", "user_id >= {0} and user_id <= {0}"])
def test_numeric_predicates(tmp_path, predicate):
    dt = delta_table(tmp_path / "t")
    dt.delete(predicate.format(ALICE_ID))
    assert "commit_info" in cats(run(dt))


def test_stats_and_checkpoint(tmp_path):
    path = tmp_path / "t"
    dt = delta_table(path, ROWS.slice(1, 1))
    dt.create_checkpoint()
    report = run(dt)
    stats = [f for f in report.findings if f.category == "log_stats"]
    assert {f.artifact for f in stats} == {"delta_commit", "delta_checkpoint"}
    assert {f.detail["bound"] for f in stats} == {"min", "max"}
    assert all(f.confidence == "confirmed" for f in stats)


def test_truncated_stats_are_only_possible(tmp_path):
    long = "alice." + "x" * 90 + "@example.com"
    rows = pa.table({"email": [long]})
    dt = delta_table(tmp_path / "t", rows)
    report = run(dt, Subject({"email": long}), leaks=("alice.",))
    assert {f.confidence for f in report.findings if f.category == "log_stats"} == {"possible"}


def test_spark_style_tie_breaker_upper_bound(tmp_path):
    path = tmp_path / "t"
    long = "alice." + "x" * 90 + "@example.com"
    delta_table(path, pa.table({"email": ["bob@example.com"]}))
    add = actions(path, 0, "add")[0]
    add["stats"] = json.dumps({"numRecords": 1, "minValues": {}, "maxValues": {"email": long[:32] + "\U0010ffff"}})
    rows = [json.loads(x) for x in log_file(path, 0).read_text().splitlines()]
    write_commit(path, 0, *[r for r in rows if "add" not in r], {"add": add})
    report = run(path, Subject({"email": long}))
    assert [(f.category, f.confidence) for f in report.findings] == [("log_stats", "possible")]


def test_partition_values_and_paths(tmp_path):
    path = tmp_path / "t"
    dt = delta_table(path, partition_by=["email"])
    dt.delete(f"email = '{ALICE}'")
    vacuum(path)
    report = run(path)
    assert {"partition_value", "file_path"} <= cats(report, "confirmed")
    assert "historical_data_file" not in cats(report)
    assert all("example" not in f.location for f in report.findings)


def test_live_partition_rows(tmp_path):
    report = run(delta_table(tmp_path / "t", partition_by=["email"]), Subject({"email": ALICE}))
    live = [f for f in report.findings if f.category == "live_rows"]
    assert len(live) == 1 and live[0].detail["source"] == "partition"


def test_change_data(tmp_path):
    path = tmp_path / "t"
    dt = delta_table(path, configuration={"delta.enableChangeDataFeed": "true"})
    dt.delete(f"email = '{ALICE}'")
    report = run(path)
    assert "change_data_file" in cats(report)
    assert report.checked["change_data_file"] == 1


def test_orphan_file(tmp_path):
    path = tmp_path / "t"
    delta_table(path, OTHERS)
    pq.write_table(ROWS, path / "part-00000-11111111-aaaa-bbbb-cccc-000000000000-c000.parquet")
    report = run(path)
    assert cats(report) == {"orphan_file"} and report.verdict == "residue_found"


def test_deletion_vector_hides_rows(tmp_path):
    path = tmp_path / "t"
    delta_table(path, configuration={"delta.enableDeletionVectors": "true"})
    add_deletion_vector(path, [1])
    report = run(path)
    assert report.gaps == ()
    assert "hidden_rows" in cats(report) and "live_rows" not in cats(report)
    assert report.checked["deletion_vector_file"] == 1


def test_deletion_vector_for_other_rows_keeps_row_live(tmp_path):
    path = tmp_path / "t"
    delta_table(path, configuration={"delta.enableDeletionVectors": "true"})
    add_deletion_vector(path, [0, 2])
    assert "live_rows" in cats(run(path)) and "hidden_rows" not in cats(run(path))


def test_full_remediation_becomes_clean(tmp_path):
    path = tmp_path / "t"
    dt = delta_table(path, configuration={"delta.enableChangeDataFeed": "true"})
    dt.delete(f"email = '{ALICE}'")
    before = run(path)
    assert before.verdict == "residue_found"
    vacuum(path)
    middle = verify(path, SUBJECT, key=KEY)
    assert middle.verdict == "residue_found"
    assert not {"historical_data_file", "change_data_file"} & cats(middle)  # really gone from disk
    assert "commit_info" in cats(middle)  # but the log still has the identifier
    DeltaTable(str(path)).optimize.compact()
    DeltaTable(str(path)).create_checkpoint()
    drop_old_log(path)
    after = verify(path, SUBJECT, key=KEY)
    assert (after.verdict, after.findings, after.gaps) == ("clean", (), ())


def test_column_mapping_physical_names(tmp_path):
    path = tmp_path / "t"
    path.mkdir()
    (path / "_delta_log").mkdir()
    name = "part-00000-22222222-aaaa-bbbb-cccc-000000000000-c000.parquet"
    pq.write_table(pa.table({"col-9f": [ALICE]}), path / name)
    meta = {"delta.columnMapping.id": 1, "delta.columnMapping.physicalName": "col-9f"}
    schema = {"type": "struct", "fields": [{"name": "email", "type": "string", "nullable": True, "metadata": meta}]}
    write_commit(
        path,
        0,
        {"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}},
        {
            "metaData": {
                "id": "x",
                "format": {"provider": "parquet", "options": {}},
                "schemaString": json.dumps(schema),
                "partitionColumns": [],
                "configuration": {"delta.columnMapping.mode": "name"},
                "createdTime": 1,
            }
        },
        {
            "add": {
                "path": name,
                "partitionValues": {},
                "size": (path / name).stat().st_size,
                "modificationTime": 1,
                "dataChange": True,
                "stats": json.dumps({"numRecords": 1, "minValues": {"col-9f": ALICE}, "maxValues": {"col-9f": ALICE}}),
            }
        },
    )
    report = run(path, Subject({"email": ALICE}))
    assert {"live_rows", "log_stats"} <= cats(report)


def test_checksum_file_with_all_files(tmp_path):
    path = tmp_path / "t"
    delta_table(path, OTHERS)
    crc = {"numFiles": 1, "allFiles": [{"path": "x", "stats": json.dumps({"minValues": {"email": ALICE}})}]}
    (path / "_delta_log" / f"{0:020d}.crc").write_text(json.dumps(crc))
    report = run(path)
    assert {(f.category, f.artifact) for f in report.findings} == {("log_stats", "delta_checksum")}


def test_user_metadata(tmp_path):
    path = tmp_path / "t"
    delta_table(path, OTHERS, commit_properties=CommitProperties(custom_metadata={"note": f"requested by {ALICE}"}))
    assert cats(run(path)) == {"commit_info"}


def test_typed_columns(tmp_path):
    rows = pa.table({"born": pa.array([date(1984, 2, 29)]), "code": pa.array([7], pa.int32())})
    path = tmp_path / "t"
    delta_table(path, rows)
    subject = Subject({"born": date(1984, 2, 29), "code": 7})
    report = run(path, subject)
    assert {f.column for f in report.findings if f.category == "live_rows"} == {"born", "code"}
    assert {f.column for f in report.findings if f.category == "log_stats"} == {"born", "code"}


# ---- never clean when something was not checked ----


def _clean(tmp_path: Path) -> Path:
    path = tmp_path / "t"
    dt = delta_table(path, OTHERS)
    dt.create_checkpoint()
    delta_table(path, OTHERS, mode="append")
    assert run(path).verdict == "clean"
    return path


def _truncate(p: Path) -> None:
    p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])


@pytest.mark.parametrize("pattern", ["*.parquet", "_delta_log/*0.json", "_delta_log/*1.json", "_delta_log/*.parquet"])
@pytest.mark.parametrize("how", ["truncate", "garbage", "delete", "empty"])
def test_damage_is_incomplete(tmp_path, pattern, how):
    path = _clean(tmp_path)
    target = sorted(path.glob(pattern))[0]
    if how == "truncate":
        _truncate(target)
    elif how == "garbage":
        target.write_bytes(b"\x00garbage" * 50)
    elif how == "empty":
        target.write_bytes(b"")
    else:
        target.unlink()
    if how == "delete" and pattern in ("_delta_log/*0.json", "_delta_log/*1.json"):
        # The first commit is covered by the checkpoint. Without the last commit this is simply the
        # previous version of the table; the file that commit added is still searched, as an orphan.
        assert run(path).verdict == "clean"
        assert sum(run(path).checked.values()) == 5
        return
    report = run(path)
    assert report.verdict == "incomplete" and report.gaps


def test_unreadable_permissions(tmp_path):
    path = _clean(tmp_path)
    target = sorted(path.glob("*.parquet"))[0]
    target.chmod(0)
    try:
        assert run(path).verdict == "incomplete"
    finally:
        target.chmod(0o644)


def test_unlistable_directory(tmp_path):
    path = _clean(tmp_path)
    (path / "sub").mkdir()
    (path / "sub").chmod(0)
    try:
        with pytest.raises(ScanError):
            run(path)
    finally:
        (path / "sub").chmod(0o755)


@pytest.mark.parametrize("name", ["notes.txt", "old.orc", "data.csv", "_delta_log/unknown.bin", ".hidden"])
def test_unknown_files_are_incomplete(tmp_path, name):
    path = _clean(tmp_path)
    (path / name).write_text(f"x,{ALICE}\n")
    report = run(path)
    assert report.verdict == "incomplete" and codes(report) == {"unsupported_file"}


def test_harmless_files_stay_clean(tmp_path):
    path = _clean(tmp_path)
    (path / "_SUCCESS").write_bytes(b"")
    target = sorted(path.glob("*.parquet"))[0]
    checksum = b"crc\0" + (1 << 20).to_bytes(4, "big") + zlib.crc32(target.read_bytes()).to_bytes(4, "big")
    crc = path / f".{target.name}.crc"
    crc.write_bytes(checksum)
    assert run(path).verdict == "clean"
    crc.write_bytes(checksum + ALICE.encode())
    assert codes(run(path)) == {"unsupported_file"}


def test_corrupt_deletion_vector(tmp_path):
    path = tmp_path / "t"
    delta_table(path, OTHERS, configuration={"delta.enableDeletionVectors": "true"})
    name = add_deletion_vector(path, [0])
    assert run(path).verdict == "clean"
    raw = bytearray((path / name).read_bytes())
    raw[-6] ^= 0xFF
    (path / name).write_bytes(raw)
    assert run(path).verdict == "incomplete"


def test_unknown_action_and_feature(tmp_path):
    path = _clean(tmp_path)
    write_commit(path, 2, {"brandNewAction": {"x": 1}})
    assert "unknown_action" in codes(run(path))
    protocol = {"minReaderVersion": 3, "minWriterVersion": 7, "readerFeatures": ["fromTheFuture"]}
    write_commit(path, 2, {"protocol": {**protocol, "writerFeatures": ["fromTheFuture"]}})
    assert "unsupported_table_feature" in codes(run(path))


def test_missing_and_mistyped_columns(tmp_path):
    path = _clean(tmp_path)
    assert codes(run(path, Subject({"no_such_column": "abcdef"}))) == {"column_not_found"}
    assert codes(run(path, Subject({"user_id": "not-a-number"}))) == {"type_mismatch", "uninterpreted_value"}


def test_orphan_without_the_column(tmp_path):
    path = _clean(tmp_path)
    pq.write_table(pa.table({"mail_address": [ALICE]}), path / "part-0-aaaaaaaa.parquet")
    assert codes(run(path)) == {"column_not_resolved"}


def test_size_mismatch(tmp_path):
    path = _clean(tmp_path)
    target = sorted(path.glob("*.parquet"))[0]
    pq.write_table(OTHERS.slice(0, 1), target)
    assert "size_mismatch" in codes(run(path))


def test_change_during_scan(tmp_path, monkeypatch):
    from lakehouse_erase import _delta

    path = _clean(tmp_path)
    original = _delta._scan_data

    def racing(*args):
        original(*args)
        pq.write_table(ROWS, path / "part-0-bbbbbbbb.parquet")

    monkeypatch.setattr(_delta, "_scan_data", racing)
    assert codes(run(path)) == {"changed_during_scan"}


def test_not_a_table(tmp_path):
    with pytest.raises(ScanError) as info:
        scan(tmp_path / f"email={ALICE}", SUBJECT, key=KEY)
    assert ALICE not in str(info.value) and info.value.__cause__ is None and info.value.__context__ is None


def test_table_description(tmp_path):
    delta_table(tmp_path / "t", OTHERS, description=f"owner {ALICE}")
    assert cats(run(tmp_path / "t")) == {"log_metadata"}
