"""Builders for real tables, and for the cases the Python writers cannot produce."""

from __future__ import annotations

import json
import os
import shutil
import uuid
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import pyarrow as pa
import pyarrow.parquet as pq
from deltalake import DeltaTable, write_deltalake
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.manifest import (
    DataFile,
    DataFileContent,
    FileFormat,
    ManifestContent,
    ManifestEntry,
    ManifestEntryStatus,
    ManifestWriterV2,
    write_manifest_list,
)
from pyiceberg.partitioning import PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.typedef import Record
from pyiceberg.types import LongType, NestedField, StringType
from pyroaring import BitMap

from lakehouse_erase import Report, Subject, plan, scan

KEY = b"unit-test-key-0123456789abcdef--"
ALICE = "alice@example.com"
ALICE_ID = 90210042
SUBJECT = Subject({"email": [ALICE], "user_id": [ALICE_ID]})

ROWS = pa.table(
    {
        "user_id": pa.array([1001, ALICE_ID, 95000000, 1002], pa.int64()),
        "email": [ALICE.replace("alice", "aaron"), ALICE, "zoe@example.com", "bob@example.com"],
        "country": ["mx", "mx", "br", "br"],
    }
)


def assert_no_leak(text: str, *values: str) -> None:
    for raw in (ALICE, str(ALICE_ID), "alice", *values):
        for form in (raw, quote(raw, safe=""), quote_plus(raw), raw.upper()):
            assert form not in text, "raw identifier in output"


def run(table: Any, subject: Subject = SUBJECT, leaks: tuple[str, ...] = ()) -> Report:
    """Scan, and check the properties that every report must have."""
    report = scan(table, subject, key=KEY)
    steps = plan(report)
    for text in (report.to_json(), report.to_markdown(), steps.to_json(), steps.to_markdown(), repr(report)):
        assert_no_leak(text, *leaks)
    assert Report.from_dict(json.loads(report.to_json())) == report
    if report.gaps:
        assert report.verdict == "incomplete"
    return report


def cats(report: Report, confidence: str | None = None) -> set[str]:
    return {f.category for f in report.findings if confidence in (None, f.confidence)}


def codes(report: Report) -> set[str]:
    return {g.code for g in report.gaps}


# ---- Delta ----


def delta_table(path: Path, rows: pa.Table = ROWS, **kwargs: Any) -> DeltaTable:
    write_deltalake(str(path), rows, **kwargs)
    return DeltaTable(str(path))


def log_file(path: Path, version: int) -> Path:
    return path / "_delta_log" / f"{version:020d}.json"


def write_commit(path: Path, version: int, *actions: dict[str, Any]) -> None:
    log_file(path, version).write_text("".join(json.dumps(a) + "\n" for a in actions))


def actions(path: Path, version: int, kind: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in log_file(path, version).read_text().splitlines()]
    return [r[kind] for r in rows if kind in r]


def drop_old_log(path: Path) -> None:
    """Simulate log expiry: keep only the newest checkpoint and what follows it."""
    log = path / "_delta_log"
    newest = max(int(p.name[:20]) for p in log.glob("*.checkpoint.parquet"))
    for p in log.iterdir():
        if p.name[:20].isdigit() and int(p.name[:20]) < newest:
            p.unlink()


_Z85 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"


def z85(data: bytes) -> str:
    out = ""
    for i in range(0, len(data), 4):
        n = int.from_bytes(data[i : i + 4], "big")
        out += "".join(_Z85[n // 85**p % 85] for p in (4, 3, 2, 1, 0))
    return out


def add_deletion_vector(path: Path, rows: list[int]) -> str:
    """Hide ``rows`` of the table's only data file with a spec-conforming deletion vector file."""
    bitmap = BitMap(rows).serialize()
    body = (1681511377).to_bytes(4, "little") + (1).to_bytes(8, "little") + (0).to_bytes(4, "little") + bitmap
    dv_id = uuid.UUID("d2c639aa-8816-431a-aaf6-d3fe2512ff61")
    name = f"deletion_vector_{dv_id}.bin"
    framed = b"\x01" + len(body).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")
    (path / name).write_bytes(framed)
    version = DeltaTable(str(path)).version()
    add = [a for v in range(version + 1) for a in actions(path, v, "add")][-1]
    remove = {"path": add["path"], "deletionTimestamp": 1, "dataChange": True}
    descriptor = {
        "storageType": "u",
        "pathOrInlineDv": z85(dv_id.bytes),
        "offset": 1,
        "sizeInBytes": len(body),
        "cardinality": len(rows),
    }
    new = {**add, "deletionVector": descriptor}
    write_commit(path, version + 1, {"remove": remove}, {"add": new})
    return name


# ---- Iceberg ----

SCHEMA = Schema(
    NestedField(1, "user_id", LongType()),
    NestedField(2, "email", StringType()),
    NestedField(3, "country", StringType()),
)


def iceberg_catalog(tmp: Path) -> SqlCatalog:
    catalog = SqlCatalog("test", uri=f"sqlite:///{tmp}/catalog.db", warehouse=f"file://{tmp}/wh")
    catalog.create_namespace_if_not_exists("db")
    return catalog


def iceberg_table(tmp: Path, rows: pa.Table | None = ROWS, **kwargs: Any) -> Any:
    table = iceberg_catalog(tmp).create_table("db.people", kwargs.pop("schema", SCHEMA), **kwargs)
    if rows is not None:
        table.append(rows)
    return table


def local(uri: str) -> Path:
    return Path(uri.removeprefix("file://"))


def expire_all(table: Any) -> None:
    """pyiceberg only drops snapshots from the metadata; files stay behind as orphans."""
    current = table.current_snapshot().snapshot_id
    old = [s.snapshot_id for s in table.snapshots() if s.snapshot_id != current]
    if old:
        table.maintenance.expire_snapshots().by_ids(old).commit()


def reachable(table: Any) -> set[Path]:
    table.refresh()
    keep = {local(table.metadata_location)}
    keep |= {local(e.metadata_file) for e in table.metadata.metadata_log}
    for snap in table.snapshots():
        keep.add(local(snap.manifest_list))
        for m in snap.manifests(table.io):
            keep.add(local(m.manifest_path))
            for entry in m.fetch_manifest_entry(table.io, discard_deleted=True):
                keep.add(local(entry.data_file.file_path))
    return keep


def remove_orphans(table: Any) -> None:
    """Stand-in for remove_orphan_files, which pyiceberg does not offer."""
    keep = reachable(table)
    root = local(table.location())
    for p in root.rglob("*"):
        if p.is_file() and p not in keep:
            p.unlink()
    for d in sorted((d for d in root.rglob("*") if d.is_dir()), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()


def copy_table(table: Any, target: Path) -> Path:
    """Copying a table breaks its absolute paths, so tests only copy single files."""
    return Path(shutil.copy(local(table.metadata_location), target))


class _DeleteManifestWriter(ManifestWriterV2):
    def content(self) -> ManifestContent:
        return ManifestContent.DELETES

    @property
    def _meta(self) -> dict[str, str]:
        return {**super()._meta, "content": "deletes"}


def field(name: str, type_: pa.DataType, fid: int) -> pa.Field:
    return pa.field(name, type_, metadata={b"PARQUET:field_id": str(fid).encode()})


def add_delete_file(
    table: Any,
    content: DataFileContent,
    data: pa.Table | bytes,
    equality_ids: list[int] | None = None,
    codec: str = "deflate",
    **extra: Any,
) -> str:
    """Commit one crafted delete file on top of the table; returns the new metadata file path.

    pyiceberg cannot write delete files, so the manifest, manifest list and metadata are built here
    with its low-level writers.
    """
    table.refresh()
    io, location = PyArrowFileIO(), table.location()
    snap = table.current_snapshot()
    new_id, seq = 7_000_000_001, table.metadata.last_sequence_number + 1
    if isinstance(data, bytes):
        path = f"{location}/data/{uuid.uuid4()}-deletes.puffin"
        local(path).write_bytes(data)
        file_format, count = FileFormat.PUFFIN, 1
    else:
        path = f"{location}/data/{uuid.uuid4()}-deletes.parquet"
        pq.write_table(data, local(path))
        file_format, count = FileFormat.PARQUET, data.num_rows
    file = DataFile.from_args(
        content=content,
        file_path=path,
        file_format=file_format,
        partition=Record(),
        record_count=count,
        file_size_in_bytes=os.path.getsize(local(path)),
        equality_ids=equality_ids,
        **extra,
    )
    out = io.new_output(f"{location}/metadata/{uuid.uuid4()}-m0.avro")
    with _DeleteManifestWriter(PartitionSpec(), table.schema(), out, new_id, codec) as writer:
        writer.add_entry(ManifestEntry.from_args(status=ManifestEntryStatus.ADDED, snapshot_id=new_id, data_file=file))
    list_path = f"{location}/metadata/snap-{new_id}-0-{uuid.uuid4()}.avro"
    with write_manifest_list(2, io.new_output(list_path), new_id, snap.snapshot_id, seq, codec) as lists:
        lists.add_manifests([*snap.manifests(io), writer.to_manifest_file()])
    meta = json.loads(local(table.metadata_location).read_text())
    meta["last-sequence-number"] = seq
    meta["current-snapshot-id"] = new_id
    meta["refs"]["main"]["snapshot-id"] = new_id
    meta["snapshots"].append(
        {
            "snapshot-id": new_id,
            "parent-snapshot-id": snap.snapshot_id,
            "sequence-number": seq,
            "timestamp-ms": meta["last-updated-ms"] + 1,
            "manifest-list": list_path,
            "summary": {"operation": "delete"},
            "schema-id": 0,
        }
    )
    return write_metadata(table, meta)


def write_metadata(table: Any, meta: dict[str, Any], number: int = 90) -> str:
    path = local(table.location()) / "metadata" / f"{number:05d}-{uuid.uuid4()}.metadata.json"
    path.write_text(json.dumps(meta))
    return str(path)


def data_paths(table: Any) -> list[str]:
    table.refresh()
    return [t.file.file_path for t in table.scan().plan_files()]


def puffin(blob: bytes, target: str, type_: str = "deletion-vector-v1") -> bytes:
    footer = {
        "blobs": [
            {
                "type": type_,
                "fields": [],
                "snapshot-id": -1,
                "sequence-number": -1,
                "offset": 4,
                "length": len(blob),
                "properties": {"referenced-data-file": target, "cardinality": "1"},
            }
        ]
    }
    payload = json.dumps(footer).encode()
    return b"PFA1" + blob + b"PFA1" + payload + len(payload).to_bytes(4, "little") + bytes(4) + b"PFA1"


def dv_blob(rows: list[int]) -> bytes:
    bitmap = BitMap(rows).serialize()
    body = b"\xd1\xd3\x39\x64" + (1).to_bytes(8, "little") + (0).to_bytes(4, "little") + bitmap
    return len(body).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")
