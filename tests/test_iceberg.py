import json
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyiceberg.manifest import DataFileContent
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import BucketTransform, IdentityTransform, TruncateTransform
from pyiceberg.types import NestedField, StringType, UUIDType

from helpers import (
    ALICE,
    ALICE_ID,
    KEY,
    ROWS,
    SCHEMA,
    SUBJECT,
    add_delete_file,
    cats,
    codes,
    data_paths,
    dv_blob,
    expire_all,
    field,
    iceberg_table,
    local,
    puffin,
    remove_orphans,
    run,
    write_metadata,
)
from lakehouse_erase import ScanError, Subject, scan, verify

OTHERS = ROWS.filter(pa.compute.not_equal(ROWS["email"], ALICE))


def by_email(transform) -> PartitionSpec:
    return PartitionSpec(PartitionField(2, 1000, transform, "email_part"))


def test_never_present_is_clean(tmp_path):
    report = run(iceberg_table(tmp_path, OTHERS))
    assert (report.verdict, report.findings, report.gaps) == ("clean", (), ())
    assert report.checked["manifest"] == 1 and report.checked["metadata_json"] == 2


def test_empty_table_is_clean(tmp_path):
    assert run(iceberg_table(tmp_path, None)).verdict == "clean"


def test_live_rows(tmp_path):
    report = run(iceberg_table(tmp_path))
    live = [f for f in report.findings if f.category == "live_rows"]
    assert {f.column for f in live} == {"email", "user_id"} and {f.state for f in live} == {"current"}


def test_delete_leaves_old_snapshot(tmp_path):
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    report = run(table)
    assert "live_rows" not in cats(report)
    assert "historical_data_file" in cats(report, "confirmed")


def test_stale_table_object_is_reloaded(tmp_path):
    stale = iceberg_table(tmp_path)
    stale.catalog.load_table("db.people").delete(f"email = '{ALICE}'")
    assert "live_rows" not in cats(run(stale))


def test_orphans_after_metadata_only_expiry(tmp_path):
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    expire_all(table)
    report = run(table)
    assert "historical_data_file" not in cats(report)
    assert "orphan_file" in cats(report, "confirmed")


def test_deleted_entry_bounds_issue_19690(tmp_path):
    """The value survives in a DELETED entry that the current snapshot still references."""
    table = iceberg_table(tmp_path, ROWS.slice(1, 1))
    table.append(OTHERS)
    table.delete(f"user_id = {ALICE_ID}")
    expire_all(table)
    remove_orphans(table)
    report = run(table)
    assert not {"live_rows", "historical_data_file", "orphan_file"} & cats(report)
    found = [f for f in report.findings if f.category == "deleted_entry_bounds" and f.state == "current"]
    assert {(f.column, f.confidence) for f in found} == {("user_id", "confirmed"), ("email", "possible")}
    assert {f.detail["entry_status"] for f in found} == {"deleted"}


def test_full_remediation_becomes_clean(tmp_path):
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    assert run(table).verdict == "residue_found"
    # pyiceberg cannot rewrite manifests; a full overwrite gives new data files and manifests.
    table.overwrite(table.scan().to_arrow())
    table.append(OTHERS.slice(0, 1))
    expire_all(table)
    remove_orphans(table)
    after = verify(table, SUBJECT, key=KEY)
    assert (after.verdict, after.findings, after.gaps) == ("clean", (), ())


def test_recreated_table_is_clean(tmp_path):
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    keep = table.scan().to_arrow()
    catalog = table.catalog
    new = catalog.create_table("db.people_new", SCHEMA)
    new.append(keep)
    assert verify(new, SUBJECT, key=KEY).verdict == "clean"


def test_truncated_bounds_are_only_possible(tmp_path):
    long = "alice.longer.than.sixteen@example.com"
    table = iceberg_table(tmp_path, pa.table({"email": [long]}), schema=Schema(NestedField(1, "email", StringType())))
    report = run(table, Subject({"email": long}))
    bounds = [f for f in report.findings if f.category == "manifest_bounds"]
    assert {(f.detail["bound"], f.confidence) for f in bounds} == {("lower", "possible"), ("upper", "possible")}
    # Someone else with the same first 16 characters is also only a possible match.
    other = run(table, Subject({"email": long.replace("sixteen", "sixty")}))
    assert cats(other) == {"manifest_bounds"} and cats(other, "confirmed") == set()


def test_configured_truncation_length(tmp_path):
    table = iceberg_table(tmp_path, None, properties={"write.metadata.metrics.column.email": "truncate(3)"})
    table.append(ROWS.slice(1, 1))
    report = run(table, Subject({"email": ALICE}))
    assert "manifest_bounds" in cats(report, "possible")


def test_partition_values_and_paths(tmp_path):
    table = iceberg_table(tmp_path, partition_spec=by_email(IdentityTransform()))
    table.delete(f"email = '{ALICE}'")
    report = run(table)
    assert {"partition_value", "file_path"} <= cats(report, "confirmed")
    artifacts = {f.artifact for f in report.findings if f.category == "partition_value"}
    assert artifacts == {"manifest", "manifest_list"}
    assert all("example" not in f.location for f in report.findings)


def test_truncate_partition_is_possible(tmp_path):
    table = iceberg_table(tmp_path, partition_spec=by_email(TruncateTransform(6)))
    report = run(table)
    assert "partition_value" in cats(report, "possible") and "partition_value" not in cats(report, "confirmed")


def test_bucket_partition_is_not_a_match(tmp_path):
    report = run(iceberg_table(tmp_path, partition_spec=by_email(BucketTransform(4))))
    assert "partition_value" not in cats(report) and report.gaps == ()


def test_previous_metadata_json(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    with table.transaction() as tx:
        tx.set_properties({"comment": f"contact {ALICE}"})
    with table.transaction() as tx:
        tx.remove_properties("comment")
    report = run(table)
    assert {(f.category, f.state) for f in report.findings} == {("metadata_json", "historical")}


def test_partition_summary_in_metadata_json(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    meta = json.loads(local(table.metadata_location).read_text())
    meta["snapshots"][0]["summary"][f"partitions.user_id={ALICE_ID}"] = "added-data-files=1"
    report = run(write_metadata(table, meta))
    assert "metadata_json" in cats(report, "confirmed")


def test_uuid_column(tmp_path):
    who = uuid.UUID("0a1b2c3d-1111-4222-8333-444455556666")
    rows = pa.table({"uid": pa.array([who.bytes], pa.uuid())})
    table = iceberg_table(tmp_path, rows, schema=Schema(NestedField(1, "uid", UUIDType())))
    for value in (who, str(who)):
        report = run(table, Subject({"uid": value}), leaks=(str(who), who.hex))
        assert "live_rows" in cats(report, "confirmed") and "manifest_bounds" in cats(report)
    assert codes(run(table, Subject({"uid": "nope"}))) >= {"type_mismatch"}


def test_renamed_column(tmp_path):
    table = iceberg_table(tmp_path)
    with table.update_schema() as update:
        update.rename_column("email", "contact")
    for name in ("contact", "email"):
        assert "live_rows" in cats(run(table, Subject({name: ALICE})))


def test_dropped_column(tmp_path):
    table = iceberg_table(tmp_path)
    with table.update_schema() as update:
        update.delete_column("email")
    assert "live_rows" in cats(run(table, Subject({"email": ALICE})))


def test_orphan_file(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    pq.write_table(ROWS, local(table.location()) / "data" / "00000-0-aaaaaaaa.parquet")
    assert cats(run(table)) == {"orphan_file"}


def test_write_data_path_outside_the_table(tmp_path):
    outside = tmp_path / "elsewhere"
    table = iceberg_table(tmp_path, None, properties={"write.data.path": f"file://{outside}"})
    assert run(table).verdict == "clean"  # configured but not created yet
    table.append(ROWS)
    table.delete(f"email = '{ALICE}'")
    expire_all(table)
    report = run(table)
    assert "orphan_file" in cats(report) and report.gaps == ()
    assert "elsewhere" not in report.to_json()


def test_malformed_previous_metadata_is_incomplete(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    write_metadata(table, {"location": table.location(), "format-version": 2}, number=0)
    assert run(table).verdict == "incomplete"


# ---- crafted delete files (pyiceberg cannot write them) ----


def position_deletes(target: str, rows: list[int], with_row: bool = False) -> pa.Table:
    fields = [field("file_path", pa.string(), 2147483546), field("pos", pa.int64(), 2147483545)]
    columns = [pa.array([target] * len(rows)), pa.array(rows, pa.int64())]
    if with_row:
        struct = pa.struct([field("user_id", pa.int64(), 1), field("email", pa.string(), 2)])
        fields.append(field("row", struct, 2147483544))
        columns.append(pa.array([{"user_id": ALICE_ID, "email": ALICE}] * len(rows), struct))
    return pa.Table.from_arrays(columns, schema=pa.schema(fields))


def test_position_deletes_hide_rows(tmp_path):
    table = iceberg_table(tmp_path)
    data = data_paths(table)[0]
    report = run(add_delete_file(table, DataFileContent.POSITION_DELETES, position_deletes(data, [1])))
    assert report.gaps == ()
    assert "hidden_rows" in cats(report) and "live_rows" not in cats(report)
    assert report.checked["position_delete_file"] == 1


def test_position_delete_for_other_row(tmp_path):
    table = iceberg_table(tmp_path)
    data = data_paths(table)[0]
    report = run(add_delete_file(table, DataFileContent.POSITION_DELETES, position_deletes(data, [0])))
    assert "live_rows" in cats(report) and "hidden_rows" not in cats(report)


def test_position_delete_file_with_row_values(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    data = data_paths(table)[0]
    report = run(add_delete_file(table, DataFileContent.POSITION_DELETES, position_deletes(data, [1], True)))
    assert cats(report) == {"position_delete_row"}


def test_equality_delete_file(tmp_path):
    table = iceberg_table(tmp_path)
    deletes = pa.Table.from_arrays([pa.array([ALICE])], schema=pa.schema([field("email", pa.string(), 2)]))
    report = run(
        add_delete_file(table, DataFileContent.EQUALITY_DELETES, deletes, equality_ids=[2]), Subject({"email": ALICE})
    )
    assert report.gaps == ()
    assert {"equality_delete_file", "hidden_rows"} <= cats(report, "confirmed")
    assert "live_rows" not in cats(report)


def test_multi_column_equality_delete_is_undetermined(tmp_path):
    table = iceberg_table(tmp_path)
    schema = pa.schema([field("email", pa.string(), 2), field("country", pa.string(), 3)])
    deletes = pa.Table.from_arrays([pa.array([ALICE]), pa.array(["mx"])], schema=schema)
    report = run(add_delete_file(table, DataFileContent.EQUALITY_DELETES, deletes, equality_ids=[2, 3]))
    live = [f for f in report.findings if f.category == "live_rows"]
    assert live and all(f.detail["visibility"] == "undetermined" for f in live)


def test_v3_deletion_vector(tmp_path):
    table = iceberg_table(tmp_path)
    data = data_paths(table)[0]
    report = run(add_delete_file(table, DataFileContent.POSITION_DELETES, puffin(dv_blob([1]), data)))
    assert report.gaps == ()
    assert "hidden_rows" in cats(report) and "live_rows" not in cats(report)
    broken = bytearray(dv_blob([1]))
    broken[-6] ^= 0xFF
    (tmp_path / "2").mkdir()
    table = iceberg_table(tmp_path / "2")
    bad = puffin(bytes(broken), data_paths(table)[0])
    assert run(add_delete_file(table, DataFileContent.POSITION_DELETES, bad)).verdict == "incomplete"


def test_unknown_puffin_blob(tmp_path):
    table = iceberg_table(tmp_path, OTHERS)
    (local(table.location()) / "metadata" / "x.stats").write_bytes(puffin(b"abcd", "x", "mystery-v1"))
    assert codes(run(table)) == {"unsupported_blob"}


# ---- never clean when something was not checked ----


def _clean(tmp_path: Path):
    table = iceberg_table(tmp_path, OTHERS)
    table.append(OTHERS)
    assert run(table).verdict == "clean"
    return table


@pytest.mark.parametrize(
    "pattern", ["data/*.parquet", "metadata/*-m0.avro", "metadata/snap-*.avro", "metadata/00000-*"]
)
@pytest.mark.parametrize("how", ["truncate", "garbage", "delete", "empty", "chmod", "cut_tail"])
def test_damage_is_incomplete(tmp_path, pattern, how):
    table = _clean(tmp_path)
    for target in sorted(local(table.location()).glob(pattern)):
        raw = target.read_bytes()
        if how == "truncate":
            target.write_bytes(raw[: len(raw) // 2])
        elif how == "cut_tail":
            target.write_bytes(raw[:-20])
        elif how == "garbage":
            target.write_bytes(b"\x00garbage" * 50)
        elif how == "empty":
            target.write_bytes(b"")
        elif how == "chmod":
            target.chmod(0)
        else:
            target.unlink()
        report = run(table)
        assert report.verdict == "incomplete" and report.gaps
        if target.exists():
            target.chmod(0o644)
        target.write_bytes(raw)
    assert run(table).verdict == "clean"


def test_every_truncation_point_of_a_manifest(tmp_path):
    from lakehouse_erase._avro import read_avro

    table = _clean(tmp_path)
    raw = next(local(table.location()).glob("metadata/*-m0.avro")).read_bytes()
    assert read_avro(raw)[1]
    header_only = 0
    for cut in range(len(raw)):
        try:
            records = read_avro(raw[:cut])[1]
        except Exception:
            continue
        header_only += 1
        assert records == []  # a file cut exactly after the header is valid Avro without records
    assert header_only == 1


def test_manifest_cut_at_block_boundary_is_incomplete(tmp_path):
    from lakehouse_erase._avro import read_avro

    table = _clean(tmp_path)
    target = next(local(table.location()).glob("metadata/*-m0.avro"))
    raw = target.read_bytes()
    for cut in range(len(raw)):
        try:
            read_avro(raw[:cut])
        except Exception:
            continue
        target.write_bytes(raw[:cut])
        assert {"size_mismatch", "count_mismatch"} <= codes(run(table))


def test_unsupported_formats(tmp_path):
    table = _clean(tmp_path)
    for name, content in {"a.orc": b"ORC" + ALICE.encode(), "a.csv": b"x", "b.parquet": b"PARExxxxPARE"}.items():
        target = local(table.location()) / "data" / name
        target.write_bytes(content)
        assert run(table).verdict == "incomplete"
        target.unlink()


def test_future_format_version(tmp_path):
    table = _clean(tmp_path)
    meta = json.loads(local(table.metadata_location).read_text())
    meta["format-version"] = 4

    class Table:
        metadata_location = write_metadata(table, meta)
        io = table.io

        class catalog:
            pass

    from lakehouse_erase._iceberg import scan_iceberg
    from lakehouse_erase._match import Matcher
    from lakehouse_erase._storage import Storage

    report = scan_iceberg(Table, Storage.from_file_io(table.io), Matcher(SUBJECT, KEY))
    assert "unsupported_format_version" in codes(report)


def test_missing_column(tmp_path):
    assert codes(run(_clean(tmp_path), Subject({"nope": "abcdef"}))) == {"column_not_found"}


def test_nested_list_column_is_unsupported(tmp_path):
    from pyiceberg.types import ListType

    schema = Schema(NestedField(1, "emails", ListType(2, StringType(), False)))
    table = iceberg_table(tmp_path, pa.table({"emails": [[ALICE]]}), schema=schema)
    assert "unsupported_column_type" in codes(run(table, Subject({"emails": ALICE})))


def test_struct_column(tmp_path):
    from pyiceberg.types import StructType

    schema = Schema(NestedField(1, "contact", StructType(NestedField(2, "email", StringType()))))
    table = iceberg_table(tmp_path, pa.table({"contact": [{"email": ALICE}, None]}), schema=schema)
    assert "live_rows" in cats(run(table, Subject({"contact.email": ALICE})))


def test_metadata_path_argument_and_errors(tmp_path):
    table = iceberg_table(tmp_path)
    assert run(table.metadata_location).findings == run(table).findings
    with pytest.raises(ScanError) as info:
        scan(f"{tmp_path}/{ALICE}/x.metadata.json", SUBJECT, key=KEY)
    assert ALICE not in str(info.value) and info.value.__context__ is None


def test_fsspec_file_io(tmp_path):
    table = iceberg_table(tmp_path)
    from pyiceberg.io.fsspec import FsspecFileIO
    from pyiceberg.table import StaticTable

    static = StaticTable.from_metadata(table.metadata_location, {"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"})
    assert isinstance(static.io, FsspecFileIO)
    assert run(static).findings == run(table).findings


@pytest.mark.parametrize("version", ["1", "2"])
def test_format_versions(tmp_path, version):
    table = iceberg_table(tmp_path, properties={"format-version": version})
    assert table.format_version == int(version)
    table.delete(f"email = '{ALICE}'")
    report = run(table)
    assert report.gaps == () and "historical_data_file" in cats(report)


def test_table_upgraded_to_v3(tmp_path):
    """pyiceberg cannot write v3, so this is v3 metadata over manifests from before the upgrade."""
    table = iceberg_table(tmp_path)
    table.delete(f"email = '{ALICE}'")
    meta = json.loads(local(table.metadata_location).read_text())
    meta.update({"format-version": 3, "next-row-id": 0})
    report = run(write_metadata(table, meta))
    assert report.table_state["format_version"] == 3
    assert report.gaps == () and "historical_data_file" in cats(report)
