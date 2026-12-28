"""Random tables, compared with the brute-force search in oracle.py.

``clean`` is an error whenever the oracle finds the value. The default run uses fixed seeds. For more:

    LAKEHOUSE_ERASE_FUZZ_SECONDS=300 LAKEHOUSE_ERASE_FUZZ_SEED=1000000 pytest -s tests/test_fuzz.py

A failure prints its seed; LAKEHOUSE_ERASE_FUZZ_SEED=<seed> with LAKEHOUSE_ERASE_FUZZ_SECONDS=0 repeats that table.
"""

import json
import os
import random
import shutil
import time
import uuid
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import DeltaTable, write_deltalake
from pyiceberg.io.pyarrow import schema_to_pyarrow
from pyiceberg.manifest import DataFileContent
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import BucketTransform, IdentityTransform, TruncateTransform
from pyiceberg.types import (
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    ListType,
    LongType,
    MapType,
    NestedField,
    StringType,
    StructType,
    TimestampType,
    TimestamptzType,
)

from helpers import (
    KEY,
    add_delete_file,
    add_deletion_vector,
    drop_old_log,
    dv_blob,
    expire_all,
    field,
    iceberg_catalog,
    local,
    puffin,
    remove_orphans,
    write_commit,
)
from lakehouse_erase import Subject, scan
from oracle import Oracle

SECONDS = os.environ.get("LAKEHOUSE_ERASE_FUZZ_SECONDS")
SEED = int(os.environ.get("LAKEHOUSE_ERASE_FUZZ_SEED", "1"))
DEFAULT_TABLES = 40  # per kind of table

LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789"


def text(rng):
    tail = rng.choice(["@example.com", " o'hara/x%y=1+2", "ñandú", "", "x" * 50])
    return "".join(rng.choices(LETTERS, k=rng.randint(12, 24))) + tail


def moment(rng):
    return datetime(1901, 1, 1) + timedelta(microseconds=rng.randrange(10**15, 3 * 10**15))


# name: (arrow type, Iceberg type, Delta type name, generator)
TYPES = {
    "string": (pa.string(), StringType(), "string", text),
    "long": (pa.int64(), LongType(), "long", lambda r: r.randint(10**8, 10 ** r.randint(9, 18))),
    "decimal": (
        pa.decimal128(30, 4),
        DecimalType(30, 4),
        "decimal(30,4)",
        lambda r: Decimal(r.randint(10**10, 10 ** r.randint(11, 29))).scaleb(-4),
    ),
    "double": (pa.float64(), DoubleType(), "double", lambda r: r.uniform(1e5, 1e9)),
    "date": (pa.date32(), DateType(), "date", lambda r: date(1900, 1, 1) + timedelta(days=r.randint(0, 36000))),
    "timestamp": (
        pa.timestamp("us", "UTC"),
        TimestamptzType(),
        "timestamp",
        lambda r: moment(r).replace(tzinfo=timezone.utc),
    ),
    "timestamp_ntz": (pa.timestamp("us"), TimestampType(), "timestamp_ntz", moment),
    "binary": (pa.binary(), BinaryType(), "binary", lambda r: b"\xff" + r.randbytes(6)),
}
TOPS, MIDDLES, LEAVES = ["contact", "person", "the party"], ["home", "work", "a+b"], ["email", "mail", "user id"]


def random_path(rng):
    depth = rng.choice([0, 0, 1, 1, 2])
    return [rng.choice(p) for p in ([], [TOPS], [TOPS, MIDDLES])[depth]] + [rng.choice(LEAVES)]


def pool(path, level):
    return LEAVES if level == len(path) - 1 else TOPS if level == 0 else MIDDLES


def nest(path, value):
    for name in reversed(path):
        value = {name: value}
    return value


class Case:
    """One table with a target column. ``history`` has every full path under which the target was known."""

    def __init__(self, seed, root):
        self.rng = rng = random.Random(seed)
        self.root = root
        self.kind = rng.choice(list(TYPES))
        self.arrow, self.iceberg, self.delta, make = TYPES[self.kind]
        self.value = make(rng)
        self.others = [x for x in (make(rng) for _ in range(6)) if x != self.value]
        self.never = make(rng)
        self.path = random_path(rng)
        self.history = [tuple(self.path)]
        self.prefixes: list[int] = []
        self.next_key = 0
        self.keys: dict[int, bool] = {}  # row key -> holds the subject
        self.trace: list[str] = []

    def rows(self, share=0.35):
        """(key, target value or None)"""
        out = []
        for _ in range(self.rng.randint(1, 4)):
            hit = self.rng.random() < share
            value = self.value if hit else self.rng.choice([*self.others, None])
            self.keys[self.next_key] = hit
            out.append((self.next_key, value))
            self.next_key += 1
        return out

    def ops(self, count, table):
        for name in self.rng.choices(list(table), weights=list(table.values()), k=count):
            before = len(self.trace)
            self.trace.append(name)
            if getattr(self, name)() is False:
                del self.trace[before:]

    def subject_keys(self):
        return [k for k, hit in self.keys.items() if hit]

    def declared(self):
        """Usually the current name, sometimes an earlier one."""
        path = self.path if self.rng.random() < 0.75 else self.rng.choice(self.history)
        return ".".join(path)

    def check(self, table, where, counts):
        column = self.declared()
        oracle = Oracle(self.value, 4, self.prefixes)
        found = oracle.find(where)
        for value, evidence in ((self.value, found), (self.never, Oracle(self.never, 4).find(where))):
            subject = Subject({column: Decimal(repr(value)) if isinstance(value, float) else value})
            report = scan(table, subject, key=KEY)
            counts["scans"] += 1
            counts["present"] += bool(evidence)
            counts[report.verdict] += 1
            confirmed = [f for f in report.findings if f.confidence == "confirmed"]
            story = f"{self.kind} {column!r} {self.trace} oracle={evidence[:4]} gaps={[g.message for g in report.gaps]}"
            assert not (evidence and report.verdict == "clean"), f"FALSE CLEAN: {story}"
            assert evidence or not confirmed, f"FALSE FINDING: {story} {confirmed[:3]}"


# ---- Iceberg, written by pyiceberg ----


class IcebergCase(Case):
    def build(self, counts):
        rng = self.rng
        extras = [
            NestedField(50, "flag", BooleanType()),
            NestedField(51, "tags", ListType(52, StringType())),
            NestedField(53, "notes", MapType(54, StringType(), 55, StructType(NestedField(56, "x", LongType())))),
        ]
        kind = self.iceberg
        for i, name in enumerate(reversed(self.path[1:])):
            kind = StructType(NestedField(20 + i, name, kind), NestedField(30 + i, "side", LongType()))
        schema = Schema(
            NestedField(1, "k", LongType()), NestedField(2, self.path[0], kind), *extras[: rng.randint(0, 3)]
        )
        spec = PartitionSpec()
        if len(self.path) == 1 and rng.random() < 0.5:
            spec = PartitionSpec(PartitionField(2, 1000, self.transform(), rng.choice(["p", "user id_p", "a+b"])))
        self.partitioned = bool(spec.fields)
        properties = {"write.avro.compression-codec": "null"}
        if rng.random() < 0.5:
            mode = rng.choice(["truncate(6)", "full", "counts", "none"])
            properties["write.metadata.metrics.default"] = mode
            if mode == "truncate(6)" and self.kind == "string":
                self.prefixes.append(6)
        self.table = iceberg_catalog(self.root).create_table("db.t", schema, partition_spec=spec, properties=properties)
        self.append()
        weights = {
            "append": 4, "delete_key": 3, "delete_value": 1, "rename": 3, "drop": 2, "compact": 2,
            "expire": 2, "orphans": 2, "clean_up": 1, "leftover": 1,
        }  # fmt: skip
        self.leftovers: list[Path] = []
        for _ in range(2):
            self.ops(rng.randint(1, 5), weights)
            self.check(self.table, local(self.table.location()), counts)
        if not self.partitioned and self.table.current_snapshot() and rng.random() < 0.7:
            path = self.delete_file()
            if path:
                self.check(path, local(self.table.location()), counts)

    def transform(self):
        if self.kind == "string" and self.rng.random() < 0.4:
            self.prefixes.append(7)
            return TruncateTransform(7)
        if self.kind == "long" and self.rng.random() < 0.4:
            self.prefixes.append(1000)
            return TruncateTransform(1000)
        lossy = self.kind in ("string", "long") and self.rng.random() < 0.2
        return BucketTransform(4) if lossy else IdentityTransform()

    def arrow_rows(self, rows):
        schema = schema_to_pyarrow(self.table.schema(), include_field_ids=False)
        base = {"flag": True, "tags": ["x", "y"], "notes": {"n": {"x": 5}}}
        names = set(schema.names)
        items = [{**{n: v for n, v in base.items() if n in names}, "k": k, **nest(self.path, v)} for k, v in rows]
        return pa.Table.from_pylist(items, schema=schema)

    def append(self):
        self.table.append(self.arrow_rows(self.rows()))

    def delete_key(self):
        if not self.keys:
            return False
        keys = self.subject_keys() if self.rng.random() < 0.6 else [self.rng.choice(list(self.keys))]
        for key in keys:
            self.table.delete(f"k == {key}")
            self.keys.pop(key)

    def delete_value(self):
        if self.kind != "string" or "'" in self.value or len(self.path) > 1 or " " in self.path[0]:
            return False
        self.table.delete(f"{self.path[0]} == '{self.value}'")
        for key in self.subject_keys():
            self.keys.pop(key)

    def rename(self):
        level = self.rng.randrange(len(self.path))
        new = self.rng.choice(pool(self.path, level))
        if new == self.path[level]:
            return False
        with self.table.update_schema() as update:
            update.rename_column(tuple(self.path[: level + 1]), new)
        self.path[level] = new
        self.history.append(tuple(self.path))
        self.trace.append(f"-> {self.path}")

    def drop(self):
        if self.partitioned:
            return False
        level = self.rng.randrange(len(self.path))
        with self.table.update_schema() as update:
            update.delete_column(tuple(self.path[: level + 1]))
        kind = self.iceberg
        for i, name in enumerate(reversed(self.path[level + 1 :])):
            kind = StructType(NestedField(90 + i, name, kind), NestedField(95 + i, "side", LongType()))
        if self.rng.random() < 0.3:
            self.table.append(self.arrow_rows_without(level))
        with self.table.update_schema() as update:
            update.add_column(tuple(self.path[: level + 1]), kind)

    def arrow_rows_without(self, level):
        schema = schema_to_pyarrow(self.table.schema(), include_field_ids=False)
        return pa.Table.from_pylist([{"k": -1}], schema=schema)

    def compact(self):
        self.table.overwrite(self.table.scan().to_arrow())

    def expire(self):
        if self.table.current_snapshot() is None:
            return False
        expire_all(self.table)

    def orphans(self):
        remove_orphans(self.table)

    def clean_up(self):
        """Everything that an erasure should do."""
        for key in self.subject_keys():
            self.table.delete(f"k == {key}")
            self.keys.pop(key)
        self.compact()
        expire_all(self.table)
        directories = [p for p in local(self.table.location()).glob("data/*") if p.is_dir()]
        remove_orphans(self.table)
        if self.rng.random() < 0.3:
            for p in directories:
                p.mkdir(parents=True, exist_ok=True)

    def leftover(self):
        """An older data file that nothing references any more."""
        files = sorted(local(self.table.location()).rglob("data/**/*.parquet"))
        if not files:
            return False
        source = self.rng.choice(files)
        shutil.copy(source, source.with_name(f"{uuid.UUID(int=self.rng.getrandbits(128))}.parquet"))

    def delete_file(self):
        files = [t.file for t in self.table.scan().plan_files()]
        if not files:
            return None
        target, form = self.rng.choice(files), self.rng.choice(["equality", "position", "vector"])
        self.trace.append(form)
        if form == "equality":
            column = self.table.schema().find_field(".".join(self.path))
            value = self.value if self.rng.random() < 0.7 else self.others[0]
            data = pa.table(
                [pa.array([value], self.arrow)], schema=pa.schema([field("x", self.arrow, column.field_id)])
            )
            return add_delete_file(self.table, DataFileContent.EQUALITY_DELETES, data, [column.field_id], "null")
        if form == "position":
            positions = [field("file_path", pa.string(), 2147483546), field("pos", pa.int64(), 2147483545)]
            data = pa.table([pa.array([target.file_path]), pa.array([0])], schema=pa.schema(positions))
            return add_delete_file(self.table, DataFileContent.POSITION_DELETES, data, codec="null")
        blob = puffin(dv_blob([0]), target.file_path)
        return add_delete_file(self.table, DataFileContent.POSITION_DELETES, blob, codec="null")


# ---- Delta, written by deltalake ----


class DeltaCase(Case):
    def build(self, counts):
        rng = self.rng
        self.where = self.root / "t"
        self.has_target = True
        self.partition = None
        # deltalake encodes binary partition values again at every rewrite, until the name is too long.
        if len(self.path) == 1 and self.kind != "binary" and rng.random() < 0.5:
            self.partition = list(self.path)
        self.extras = rng.sample(["flag", "tags", "side"], rng.randint(0, 3))
        self.settings = {}
        if rng.random() < 0.4:
            self.settings["delta.enableChangeDataFeed"] = "true"
        if rng.random() < 0.3:
            self.settings["delta.checkpoint.writeStatsAsStruct"] = "true"
        self.write(configuration=self.settings)
        weights = {
            "append": 4, "delete_key": 3, "delete_value": 2, "compact": 2, "vacuum": 3, "expire": 2,
            "replace": 1, "clean_up": 1, "leftover": 1,
        }  # fmt: skip
        for _ in range(2):
            self.ops(rng.randint(1, 5), weights)
            self.check(str(self.where), self.where, counts)
        if self.subject_keys() and rng.random() < 0.7 and self.hide():
            self.check(str(self.where), self.where, counts)

    @property
    def dt(self):
        return DeltaTable(str(self.where))

    def write(self, mode="append", **kwargs):
        kind = self.arrow
        for name in reversed(self.path[1:]):
            kind = pa.struct([(name, kind), ("side", pa.int64())])
        types = {"flag": pa.bool_(), "tags": pa.list_(pa.string()), "side": pa.int64()}
        fields = [("k", pa.int64()), *((n, types[n]) for n in self.extras)]
        if self.has_target:
            fields.append((self.path[0], kind))
        values = {"flag": True, "tags": ["x"], "side": 5}
        rows = [
            {"k": k, **{n: values[n] for n in self.extras}, **nest(self.path, v)}
            for k, v in self.rows(0.35 if self.has_target else 0)
        ]
        data = pa.Table.from_pylist(rows, schema=pa.schema(fields))
        write_deltalake(str(self.where), data, mode=mode, partition_by=self.partition, **kwargs)

    def append(self):
        self.write()

    def delete_key(self):
        if not self.keys:
            return False
        keys = self.subject_keys() if self.rng.random() < 0.6 else [self.rng.choice(list(self.keys))]
        for key in keys:
            self.dt.delete(f"k = {key}")
            self.keys.pop(key)

    def delete_value(self):
        if self.kind not in ("string", "long", "date") or len(self.path) > 1 or not self.has_target:
            return False
        shown = str(self.value).replace("'", "''")
        self.dt.delete(f'"{self.path[0]}" = ' + (shown if self.kind == "long" else f"'{shown}'"))
        for key in self.subject_keys():
            self.keys.pop(key)

    def compact(self):
        self.dt.optimize.compact()

    def vacuum(self):
        self.dt.vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False, full=True)

    def expire(self):
        self.dt.create_checkpoint()
        drop_old_log(self.where)

    def replace(self):
        """Overwrite with another schema: the target goes away, or comes back."""
        if self.partition:
            return False
        self.has_target = not self.has_target
        self.keys.clear()
        self.write("overwrite", schema_mode="overwrite")

    def clean_up(self):
        for key in self.subject_keys():
            self.dt.delete(f"k = {key}")
            self.keys.pop(key)
        self.write("overwrite", schema_mode="overwrite") if self.rng.random() < 0.3 else self.append()
        for key in self.subject_keys():
            self.dt.delete(f"k = {key}")
            self.keys.pop(key)
        self.vacuum()
        self.expire()

    def leftover(self):
        files = sorted(p for p in self.where.rglob("*.parquet") if "_delta_log" not in p.parts)
        if not files:
            return False
        source = self.rng.choice(files)
        shutil.copy(source, source.with_name(f"part-00000-{uuid.UUID(int=self.rng.getrandbits(128))}-c000.parquet"))

    def hide(self):
        """A deletion vector in the newest commit that added a file."""
        log = sorted((self.where / "_delta_log").glob("*.json"))
        if not log or int(log[0].name[:20]) != 0 or not any('"add"' in p.read_text() for p in log):
            return False
        self.trace.append("deletion vector")
        add_deletion_vector(self.where, [0])
        return True


# ---- Delta with column mapping, written by hand because deltalake cannot ----


class MappedCase(Case):
    def build(self, counts):
        rng = self.rng
        self.where = self.root / "t"
        (self.where / "_delta_log").mkdir(parents=True)
        self.mode = rng.choice(["name", "id"])
        self.version, self.fields = -1, 1
        self.vector = False
        self.live: dict[str, list] = {}
        self.removed: set[str] = set()
        self.nodes = [self.node(name, upgraded=rng.random() < 0.5) for name in self.path]
        protocol = {"minReaderVersion": 2, "minWriterVersion": 5}
        if self.kind == "timestamp_ntz":
            features = ["columnMapping", "timestampNtz"]
            protocol = {"minReaderVersion": 3, "minWriterVersion": 7}
            protocol |= {"readerFeatures": features, "writerFeatures": features}
        self.commit({"protocol": protocol}, self.metadata())
        self.append()
        weights = {
            "append": 4, "delete": 3, "rename": 4, "drop": 3, "compact": 2, "vacuum": 3, "expire": 1, "clean_up": 1,
        }  # fmt: skip
        for _ in range(3):
            self.ops(rng.randint(1, 5), weights)
            self.check(str(self.where), self.where, counts)

    def node(self, name, upgraded=False):
        """(physical name, field id); an upgraded table uses its old names as physical names."""
        self.fields += 1
        return (name if upgraded else f"col-{self.rng.getrandbits(64):016x}", self.fields)

    def metadata(self):
        kind = self.delta
        for name, (physical, fid) in reversed(list(zip(self.path, self.nodes, strict=True))):
            mapping = {"delta.columnMapping.id": fid, "delta.columnMapping.physicalName": physical}
            fields = [{"name": name, "type": kind, "nullable": True, "metadata": mapping}]
            kind = {"type": "struct", "fields": fields}
        mapping = {"delta.columnMapping.id": 1, "delta.columnMapping.physicalName": "k"}
        kind["fields"].append({"name": "k", "type": "long", "nullable": True, "metadata": mapping})
        return {
            "metaData": {
                "id": "x",
                "format": {"provider": "parquet", "options": {}},
                "schemaString": json.dumps(kind),
                "partitionColumns": [],
                "configuration": {"delta.columnMapping.mode": self.mode},
                "createdTime": 1,
            }
        }

    def commit(self, *actions):
        self.version += 1
        write_commit(self.where, self.version, *actions)

    def add(self, rows):
        kind = self.arrow
        for i, (physical, fid) in reversed(list(enumerate(self.nodes))):
            kind = pa.struct([field(physical, kind, fid)]) if i else kind
        top = field(self.nodes[0][0], kind, self.nodes[0][1])
        names = [n for n, _ in self.nodes]
        data = pa.Table.from_pylist(
            [{"k": k, **nest(names, v)} for k, v in rows], pa.schema([top, field("k", pa.int64(), 1)])
        )
        name = f"part-00000-{uuid.UUID(int=self.rng.getrandbits(128))}-c000.parquet"
        pq.write_table(data, self.where / name)
        self.live[name] = rows
        out = {"path": name, "partitionValues": {}, "size": (self.where / name).stat().st_size}
        out |= {"modificationTime": 1, "dataChange": True}
        present = [v for _, v in rows if v is not None]
        if present and self.kind in ("string", "long", "date") and self.rng.random() < 0.7:
            shown = [x.isoformat() if isinstance(x, date) else x for x in (min(present), max(present))]
            low, high = (nest(names, x) for x in shown)
            out["stats"] = json.dumps({"numRecords": len(rows), "minValues": low, "maxValues": high})
        return {"add": out}

    def remove(self, name):
        del self.live[name]
        self.removed.add(name)
        return {"remove": {"path": name, "deletionTimestamp": 1, "dataChange": True}}

    def append(self):
        self.commit(self.add(self.rows()))

    def delete(self):
        changed = []
        for name, rows in list(self.live.items()):
            kept = [(k, v) for k, v in rows if v != self.value]
            if len(kept) < len(rows):
                changed.append(self.remove(name))
                if kept:
                    changed.append(self.add(kept))
        if not changed:
            return False
        self.commit({"commitInfo": {"operation": "DELETE", "timestamp": 1}}, *changed)

    def rename(self):
        level = self.rng.randrange(len(self.path))
        new = self.rng.choice(pool(self.path, level))
        if new == self.path[level]:
            return False
        self.path[level] = new
        self.history.append(tuple(self.path))
        self.commit(self.metadata())
        self.trace.append(f"-> {self.path}")

    def drop(self):
        """Drop one level and add it again under the same name. The old files stay as they are."""
        level = self.rng.randrange(len(self.path))
        self.nodes[level:] = [self.node(name) for name in self.path[level:]]
        self.commit(self.metadata())

    def compact(self):
        if not self.live:
            return False
        rows = [r for part in self.live.values() for r in part]
        self.commit(*[self.remove(name) for name in list(self.live)], self.add(rows))

    def vacuum(self):
        for name in self.removed:
            (self.where / name).unlink(missing_ok=True)

    def expire(self):
        """What log clean-up leaves: a commit cannot be the first one, so write the state as a checkpoint."""
        if not self.live:
            return False
        DeltaTable(str(self.where)).create_checkpoint()
        drop_old_log(self.where)

    def clean_up(self):
        self.delete()
        self.vacuum()
        self.expire()


CASES = {"iceberg": IcebergCase, "delta": DeltaCase, "mapped": MappedCase}


@pytest.mark.parametrize("kind", CASES)
def test_random_tables(tmp_path, kind):
    counts: Counter = Counter()
    limit = None if SECONDS is None else time.monotonic() + float(SECONDS) / len(CASES)
    seed = SEED
    while seed < SEED + DEFAULT_TABLES if limit is None else (seed == SEED or time.monotonic() < limit):
        root = tmp_path / str(seed)
        root.mkdir()
        try:
            CASES[kind](seed, root).build(counts)
        except BaseException:
            print(f"failed: kind={kind} seed={seed}")
            raise
        shutil.rmtree(root)
        counts["tables"] += 1
        seed += 1
    print(f"{kind}: seeds {SEED} to {seed - 1}, {dict(counts)}")
    if limit is None:
        assert min(counts[v] for v in ("clean", "residue_found", "present")) > 5
