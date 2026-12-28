"""Every primitive type, in every place that stores a value, against an oracle that reads raw bytes.

The Delta oracle does not interpret values. It compares the raw text of a table that held the subject
with a twin table that never did: any extra value text or partition directory is residue. The Iceberg
oracle looks for the hand-written byte encoding of the value in uncompressed manifests, and for extra
partition directories.
"""

import re
import struct
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import (
    BinaryType,
    DateType,
    DecimalType,
    DoubleType,
    FixedType,
    FloatType,
    IntegerType,
    LongType,
    NestedField,
    StringType,
    TimestampType,
    TimestamptzType,
)

from helpers import cats, expire_all, iceberg_table, local, remove_orphans, run
from lakehouse_erase import Subject

UTC = timezone.utc
BIG = Decimal("123456789012345678901.25")

# name: (arrow type, subject value, other value, never stored, other spellings of the subject)
DELTA = {
    "string": (pa.string(), "Zoë/x y%='\\z@example.com", "q", "never@example.com", []),
    "long": (pa.int64(), 90210042, 7, 90210043, ["90210042", Decimal(90210042)]),
    "integer": (pa.int32(), 90210042, 7, 90210043, ["90210042"]),
    "short": (pa.int16(), 12345, 7, 12346, ["12345"]),
    "byte": (pa.int8(), 101, 7, 102, ["101"]),
    "decimal": (pa.decimal128(12, 2), 90210042, 7, 90210043, ["90210042", "90210042.00", Decimal("90210042.0")]),
    "decimal_big": (pa.decimal128(38, 2), BIG, 7, Decimal(5), [str(BIG)]),
    "decimal_small": (pa.decimal128(20, 10), Decimal("0.0000001"), 7, Decimal("0.0000002"), ["0.0000001"]),
    "float": (pa.float32(), Decimal("90210.42"), 7, Decimal("90210.52"), ["90210.42"]),
    "double": (pa.float64(), 90210042, 7, 90210043, ["90210042", "90210042.0"]),
    "double_small": (pa.float64(), Decimal("0.0000001"), 7, Decimal("0.0000002"), []),
    "date": (pa.date32(), date(1990, 2, 3), date(2020, 1, 1), date(1990, 2, 4), ["1990-02-03"]),
    "timestamp": (
        pa.timestamp("us", "UTC"),
        datetime(1990, 1, 1, 1, 2, 3, 123456, tzinfo=UTC),
        datetime(2020, 1, 1, tzinfo=UTC),
        datetime(1991, 1, 1, tzinfo=UTC),
        ["1990-01-01T01:02:03.123456Z", "1989-12-31 19:02:03.123456-06:00"],
    ),
    "timestamp_midnight": (
        pa.timestamp("us", "UTC"),
        datetime(1990, 1, 1, tzinfo=UTC),
        datetime(2020, 1, 1, tzinfo=UTC),
        datetime(1991, 1, 1, tzinfo=UTC),
        ["1990-01-01T00:00:00Z"],
    ),
    "timestamp_ntz": (
        pa.timestamp("us"),
        datetime(1990, 1, 1, 1, 2, 3, 123456),
        datetime(2020, 1, 1),
        datetime(1990, 1, 1, 1, 2, 4),
        ["1990-01-01 01:02:03.123456"],
    ),
    "binary": (pa.binary(), b"a\x01\xffz", b"q", b"a\x01\xffy", []),
}


def _stored(value, arrow_type):
    if pa.types.is_floating(arrow_type):
        return float(value)
    return Decimal(value) if pa.types.is_decimal(arrow_type) else value


def _delta(path: Path, arrow_type, values, partitioned: bool) -> DeltaTable:
    rows = pa.table(
        {"c": pa.array([_stored(v, arrow_type) for v in values], arrow_type), "k": pa.array(range(len(values)))}
    )
    write_deltalake(str(path), rows, partition_by=["c"] if partitioned else None)
    return DeltaTable(str(path))


def _delta_tokens(path: Path) -> set[str]:
    out = {p.name for p in path.iterdir() if p.name.startswith("c=")}
    for log in (path / "_delta_log").glob("*.json"):
        out |= set(
            re.findall(r'"c\\?":(\\?"(?:[^"\\]|\\\\.|\\[^"])*|[^,}]*)', log.read_text().replace('\\"nullCount', ""))
        )
    return out


@pytest.mark.parametrize("partitioned", [False, True], ids=["stats", "partition"])
@pytest.mark.parametrize("name", DELTA)
def test_delta(tmp_path, name, partitioned):
    arrow_type, value, other, never, spellings = DELTA[name]
    twin, path = tmp_path / "twin", tmp_path / "t"
    _delta(twin, arrow_type, [other, other], partitioned)
    dt = _delta(path, arrow_type, [other, value], partitioned)
    subjects = [Subject({"c": v}) for v in [value, *spellings]]
    for phase in ("live", "deleted", "vacuumed"):
        if phase == "deleted":
            dt.delete("k = 1")
        elif phase == "vacuumed":
            dt.vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False, full=True)
        residue = phase != "vacuumed" or bool(_delta_tokens(path) - _delta_tokens(twin))
        for subject in subjects:
            report = run(path, subject)
            assert report.verdict == ("residue_found" if residue else "clean"), (phase, report.gaps)
            assert ("live_rows" in cats(report)) == (phase == "live")
        if phase == "vacuumed" and partitioned:
            assert residue and {"partition_value", "file_path"} <= cats(report)
        assert run(path, Subject({"c": never})).verdict == "clean"


PREDICATES = {
    "string": "c = 'Zoë/x y%=''\\z@example.com'",
    "long": "c in (90210042, 5)",
    "decimal": "c = 90210042",
    "decimal_big": "c = cast('123456789012345678901.25' as decimal(38, 2))",
    "double": "c = 90210042",
    "date": "c = '1990-02-03'",
    "timestamp": "c = '1990-01-01T01:02:03.123456Z'",
    "timestamp_ntz": "c = '1990-01-01T01:02:03.123456'",
    "binary": "c = X'6101ff7a'",
}


@pytest.mark.parametrize("name", PREDICATES)
def test_delta_predicates(tmp_path, name):
    arrow_type, value, other, never, _ = DELTA[name]
    dt = _delta(tmp_path / "t", arrow_type, [other, value], False)
    assert dt.delete(PREDICATES[name])["num_deleted_rows"] == 1
    report = run(dt, Subject({"c": value}))
    assert report.gaps == () and "commit_info" in cats(report)
    assert run(dt, Subject({"c": never})).verdict == "clean"


# name: (iceberg type, arrow type, subject, other, never, spellings, single-value bytes from the spec)
ICEBERG = {
    "string": (StringType(), *DELTA["string"], "Zoë/x y%='\\z@e".encode()),
    "int": (IntegerType(), *DELTA["integer"], struct.pack("<i", 90210042)),
    "long": (LongType(), *DELTA["long"], struct.pack("<q", 90210042)),
    "decimal": (DecimalType(12, 2), *DELTA["decimal"], (9021004200).to_bytes(5, "big")),
    "decimal_big": (DecimalType(38, 2), *DELTA["decimal_big"], int(BIG * 100).to_bytes(10, "big")),
    "float": (FloatType(), *DELTA["float"], struct.pack("<f", 90210.42)),
    "double": (DoubleType(), *DELTA["double"], struct.pack("<d", 90210042.0)),
    "double_small": (DoubleType(), *DELTA["double_small"], struct.pack("<d", 1e-7)),
    "date": (DateType(), *DELTA["date"], struct.pack("<i", (date(1990, 2, 3) - date(1970, 1, 1)).days)),
    "timestamptz": (TimestamptzType(), *DELTA["timestamp"], struct.pack("<q", 631155723123456)),
    "timestamp": (TimestampType(), *DELTA["timestamp_ntz"], struct.pack("<q", 631155723123456)),
    "binary": (BinaryType(), *DELTA["binary"], b"a\x01\xffz"),
    "fixed": (FixedType(4), pa.binary(4), b"a\x01\xffz", b"qqqq", b"a\x01\xffy", [], b"a\x01\xffz"),
}


@pytest.mark.parametrize("partitioned", [False, True], ids=["bounds", "partition"])
@pytest.mark.parametrize("name", ICEBERG)
def test_iceberg(tmp_path, name, partitioned):
    iceberg_type, arrow_type, value, other, never, spellings, encoded = ICEBERG[name]
    spec = PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "pc")) if partitioned else PartitionSpec()
    schema = Schema(NestedField(1, "c", iceberg_type), NestedField(2, "k", LongType()))
    table = iceberg_table(
        tmp_path,
        None,
        schema=schema,
        partition_spec=spec,
        properties={"write.avro.compression-codec": "null"},
    )
    for k, v in enumerate([value, other]):
        table.append(pa.table({"c": pa.array([_stored(v, arrow_type)], arrow_type), "k": pa.array([k])}))
    root = local(table.location())
    other_dirs = {p.parent.name for p in root.glob("data/*/*.parquet") if pa.parquet.read_table(p)["k"][0].as_py() == 1}
    subject_dirs = {p.name for p in root.glob("data/*") if p.is_dir()} - other_dirs
    assert bool(subject_dirs) == partitioned
    for phase in ("live", "deleted", "cleaned", *(["directories"] if partitioned else [])):
        if phase == "deleted":
            table.delete("k = 0")
        elif phase == "cleaned":
            expire_all(table)
            remove_orphans(table)
        elif phase == "directories":  # what a clean-up that only knows files leaves behind
            for name_ in subject_dirs:
                (root / "data" / name_).mkdir()
        on_disk = {p.name for p in root.glob("data/*") if p.is_dir()}
        in_manifests = any(encoded in p.read_bytes() for p in root.glob("metadata/*.avro"))
        residue = phase in ("live", "deleted") or in_manifests or bool(on_disk & subject_dirs)
        for subject in [Subject({"c": v}) for v in [value, *spellings]]:
            report = run(table, subject)
            assert report.verdict == ("residue_found" if residue else "clean"), (phase, report.gaps)
            if phase == "directories":
                assert "file_path" in cats(report)
        assert run(table, Subject({"c": never})).verdict == "clean"
