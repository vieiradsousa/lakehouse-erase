"""Delta Lake scan. The log is read directly; deltalake is used as a cross-check of the live state."""

from __future__ import annotations

import json
import os
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq

from ._collect import Collector
from ._columns import Columns
from ._match import Hit, Match, Matcher, Path, name_keys
from ._parquet import ParquetScan, scan_parquet
from ._storage import Storage, checks_sibling, empty_dirs, normalise
from ._typed import CONFIRMED
from .errors import ScanError, guarded

LOG = "_delta_log/"
# Prefix lengths used for string statistics: 32 in Delta on Spark, 64 in delta-rs.
_STAT_LENGTHS = (32, 64)
_COMMIT = re.compile(r"_delta_log/(\d{20})\.json")
_STAGED = re.compile(r"_delta_log/_staged_commits/\d{20}\.[0-9a-f-]+\.json")
_CHECKPOINT = re.compile(r"_delta_log/(\d{20})\.checkpoint(?:\.(\d{10})\.(\d{10})|\.[0-9a-f-]{36})?\.(parquet|json)")
_COMPACTED = re.compile(r"_delta_log/\d{20}\.\d{20}\.compacted\.json")
_CRC = re.compile(r"_delta_log/\d{20}\.crc")
_SIDECAR = re.compile(r"_delta_log/_sidecars/[^/]+\.parquet")
_DV_FILE = re.compile(r"deletion_vector_[0-9a-f-]{36}\.bin")
_ACTIONS = {
    "add", "remove", "cdc", "metaData", "protocol", "txn", "commitInfo", "domainMetadata", "sidecar",
    "checkpointMetadata",
}  # fmt: skip
_READER_FEATURES = {
    "columnMapping", "deletionVectors", "timestampNtz", "v2Checkpoint", "vacuumProtocolCheck",
    "typeWidening", "typeWidening-preview", "variantType", "variantType-preview", "variantShredding-preview",
}  # fmt: skip


@dataclass
class _State:
    storage: Storage
    m: Matcher
    c: Collector
    root: str
    files: dict[str, int] = field(default_factory=dict)  # path relative to the root -> size
    active: dict[str, dict[str, Any]] = field(default_factory=dict)
    known: set[str] = field(default_factory=set)  # every data path the log mentions
    ids: dict[str, set[int]] = field(default_factory=dict)
    known_fields: set[Path] = field(default_factory=set)  # full paths, logical and physical
    known_ids: set[int] = field(default_factory=set)
    columns: Columns = field(default_factory=Columns)
    field_ids: dict[Path, set[int]] = field(default_factory=dict)  # by physical path
    failed: set[str] = field(default_factory=set)
    protocol: dict[str, Any] = field(default_factory=dict)
    version: int = -1

    def uri(self, rel: str) -> str:
        return rel if rel.startswith("/") or "://" in rel else f"{self.root.rstrip('/')}/{rel}"

    def rel(self, path: str) -> str:
        """Log paths are URL-encoded and either relative or absolute."""
        decoded = unquote(path)
        if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:/", decoded) or decoded.startswith("/"):
            full = normalise(decoded)
            # deltalake resolves symbolic links, so the root can have a second spelling.
            for root in (self.root, os.path.realpath(self.root) if self.root.startswith("/") else self.root):
                base = root.rstrip("/") + "/"
                if full.startswith(base):
                    return full[len(base) :]
            return full
        # Some writers do not encode; prefer whichever spelling exists.
        found = path if decoded not in self.files and path in self.files else decoded
        full = normalise(f"{self.root.rstrip('/')}/{found}")
        base = self.root.rstrip("/") + "/"
        return full[len(base) :] if full.startswith(base) else full

    def path_match(self, path: str) -> Match:
        outside = path.startswith("/") or re.match(r"[A-Za-z][A-Za-z0-9+.-]*:/", path)
        return self.m.path(path) if outside else self.m.table_path(path)


def scan_delta(uri: str, storage: Storage, matcher: Matcher, storage_options: dict[str, str] | None) -> Any:
    c = Collector(matcher)
    s = _State(storage, matcher, c, normalise(uri))
    listing, error = guarded(lambda: storage.list(s.root))
    if listing is None:
        raise ScanError(f"the Delta table location could not be listed ({error})")
    s.files, dirs, unknown = listing
    if not any(_COMMIT.fullmatch(f) or _CHECKPOINT.fullmatch(f) for f in s.files):
        raise ScanError("no Delta log was found at the given location")
    for rel in unknown:
        c.gap("unknown_entry", "directory", rel, "Not a regular file or directory.")
    _learn(s)
    for d in empty_dirs(s.files, dirs):  # after _learn, because names are read with the column types
        c.match(s.path_match(d), "file_path", "empty_directory", d, "orphan")
    _replay(s)
    masks = _cross_check(s, storage_options)
    for rel in sorted(s.files):
        c.match(s.path_match(rel), "file_path", "path", rel, _path_state(s, rel))
        if rel.startswith(LOG):
            _scan_log_file(s, rel)
    _scan_data(s, masks)
    after, _ = guarded(lambda: storage.list(s.root))
    if after is None or after[0] != {k: v for k, v in s.files.items() if not (k.startswith("/") or "://" in k)}:
        c.gap("changed_during_scan", "directory", "", "Files changed during the scan; scan again.")
    return c.report("delta", s.root, {"version": s.version, "active_files": len(s.active)})


# ---- log reading ----


def _maps(value: Any) -> Any:
    """Arrow returns maps as lists of pairs; turn them into dicts."""
    if isinstance(value, dict):
        return {k: _maps(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        if value and all(isinstance(x, tuple) and len(x) == 2 for x in value):
            return {k: _maps(v) for k, v in value}
        return [_maps(v) for v in value]
    return value


def _rows(s: _State, rel: str) -> Iterator[dict[str, Any]]:
    """Decode one log file into action rows; raises on any damage."""
    if rel.endswith(".parquet"):
        with s.storage.open(s.uri(rel)) as f:
            parquet = pq.ParquetFile(f, page_checksum_verification=True)
            for batch in parquet.iter_batches(batch_size=4096):
                for row in batch.to_pylist():
                    yield _maps(row)
        return
    text = s.storage.read(s.uri(rel)).decode("utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError
    for line in lines:
        row = json.loads(line, parse_float=Decimal)
        if not isinstance(row, dict):
            raise ValueError
        yield row


def _is_action_file(rel: str) -> bool:
    return any(p.fullmatch(rel) for p in (_COMMIT, _STAGED, _CHECKPOINT, _COMPACTED, _SIDECAR))


def _learn(s: _State) -> None:
    """First pass: schemas (for physical column names) and every data path the log mentions."""
    for rel in sorted(s.files):
        if not _is_action_file(rel):
            continue

        def learn(rel: str = rel) -> None:
            for row in _rows(s, rel):
                for kind in ("add", "remove", "cdc"):
                    if row.get(kind):
                        s.known.add(s.rel(row[kind]["path"]))
                if row.get("metaData"):
                    _learn_schema(s, json.loads(row["metaData"]["schemaString"]))

        if not s.c.attempt("delta_log", rel, learn):
            s.failed.add(rel)
    for column in s.m.values:
        found = s.c.declare(s.columns, column)
        s.ids[column] = set().union(*(s.field_ids.get(path, ()) for path in found))
        if not found:
            s.c.gap("column_not_found", "schema", "", f"Declared column {column!r} is in no known table schema.")


def _learn_schema(s: _State, schema: dict[str, Any]) -> None:
    """A field is known by its physical path, which never changes."""

    def visit(node: Any, logical: Path, physical: Path, repeated: bool) -> None:
        if not isinstance(node, dict):
            return
        for part in ("elementType", "keyType", "valueType"):
            visit(node.get(part), logical, physical, True)
        for f in node.get("fields", []):
            names = (*logical, f["name"].casefold())
            mapping = f.get("metadata") or {}
            phys = (*physical, mapping.get("delta.columnMapping.physicalName", f["name"]).casefold())
            fid = mapping.get("delta.columnMapping.id")
            if fid is not None:
                s.known_ids.add(int(fid))
                s.field_ids.setdefault(phys, set()).add(int(fid))
            s.known_fields |= {names, phys}
            if not logical:
                s.m.known_names |= {names[0], phys[0]}
            s.columns.add(physical or Columns.ROOT, phys, names, arrow_type(f["type"]), repeated)
            s.columns.fields[phys].paths.add(phys)
            visit(f["type"], names, phys, repeated)

    visit(schema, (), (), False)


def arrow_type(delta: Any) -> Any:
    """Arrow type for a Delta primitive type name; None for anything that cannot be compared."""
    simple = {
        "string": pa.string(), "long": pa.int64(), "integer": pa.int32(), "short": pa.int16(), "byte": pa.int8(),
        "float": pa.float32(), "double": pa.float64(), "date": pa.date32(), "binary": pa.binary(),
        "timestamp": pa.timestamp("us", "UTC"), "timestamp_ntz": pa.timestamp("us"),
    }  # fmt: skip
    if isinstance(delta, str):
        if m := re.fullmatch(r"decimal\((\d+),\s*(\d+)\)", delta):
            return pa.decimal128(int(m.group(1)), int(m.group(2)))
        return simple.get(delta)
    return None


def _replay(s: _State) -> None:
    """Rebuild the latest state from the newest usable checkpoint plus the commits after it."""
    commits = {int(m.group(1)): rel for rel in s.files if (m := _COMMIT.fullmatch(rel))}
    checkpoints: dict[int, list[tuple[int, str]]] = {}
    for rel in sorted(s.files):
        m = _CHECKPOINT.fullmatch(rel)
        if m and rel not in s.failed:
            checkpoints.setdefault(int(m.group(1)), []).append((int(m.group(3) or 0), rel))
    s.version = max([*commits, *checkpoints])
    base, sources = -1, []
    for version in sorted(checkpoints, reverse=True):
        parts = checkpoints[version]
        single = [rel for total, rel in parts if total == 0]
        multi = [rel for total, rel in parts if total and len([1 for t, _ in parts if t == total]) == total]
        if single or multi:
            base, sources = version, single[:1] or multi
            break
    missing = [v for v in range(base + 1, s.version + 1) if v not in commits]
    if missing:
        s.c.gap("log_gap", "delta_log", LOG, "Commits are missing, so the current table state is unknown.")

    def apply(row: dict[str, Any]) -> None:
        if row.get("protocol"):
            s.protocol = row["protocol"]
        if row.get("remove"):
            s.active.pop(s.rel(row["remove"]["path"]), None)
        if row.get("add"):
            s.active[s.rel(row["add"]["path"])] = row["add"]

    def load(rel: str) -> None:
        rows = list(_rows(s, rel))
        # Within one commit a file may be removed and re-added with a new deletion vector.
        for row in rows:
            if not row.get("add"):
                apply(row)
            if row.get("sidecar"):
                side = LOG + "_sidecars/" + unquote(row["sidecar"]["path"]).rpartition("/")[2]
                if side not in s.files:
                    s.c.gap("missing_file", "delta_checkpoint", side, "A checkpoint sidecar does not exist.")
                else:
                    load(side)
        for row in rows:
            if row.get("add"):
                apply(row)

    for rel in [*sources, *(commits[v] for v in sorted(commits) if v > base)]:
        s.c.attempt("delta_log", rel, lambda rel=rel: load(rel))  # type: ignore[misc]
    features = set(s.protocol.get("readerFeatures") or [])
    if not s.protocol or s.protocol.get("minReaderVersion", 99) > 3 or features - _READER_FEATURES:
        s.c.gap(
            "unsupported_table_feature",
            "delta_log",
            LOG,
            "The protocol needs a feature that is not supported.",
        )
    writer = set(s.protocol.get("writerFeatures") or [])
    if any(f.startswith(("catalogManaged", "catalogOwned")) for f in writer):
        s.c.gap("unsupported_table_feature", "delta_log", LOG, "Catalog-managed commits are not supported.")


def _cross_check(s: _State, storage_options: dict[str, str] | None) -> dict[str, list[bool]]:
    """Compare the replayed state with deltalake's and fetch deletion vector masks from it."""
    from deltalake import DeltaTable

    def load() -> tuple[int, set[str], dict[str, list[bool]]]:
        table = DeltaTable(s.root, storage_options=storage_options)
        files = {s.rel(u) for u in table.file_uris()}
        masks: dict[str, list[bool]] = {}
        if any(a.get("deletionVector") for a in s.active.values()):
            for batch in table.deletion_vectors():
                paths, vectors = batch.column("filepath"), batch.column("selection_vector")
                for path, vector in zip(paths.to_pylist(), vectors.to_pylist(), strict=True):
                    masks[s.rel(path)] = vector
        return table.version(), files, masks

    result, error = guarded(load)
    if result is None:
        s.c.gap("cross_check_failed", "delta_log", LOG, "deltalake could not open the table.", error)
        return {}
    version, files, masks = result
    # URIs may come back encoded or decoded, so compare the decoded forms.
    if version != s.version or {unquote(f) for f in files} != {unquote(f) for f in s.active}:
        s.c.gap("cross_check_failed", "delta_log", LOG, "deltalake reports a different current table state.")
    for path, add in s.active.items():
        if add.get("deletionVector") and path not in masks:
            s.c.gap("unreadable", "deletion_vector", path, "The deletion vector of this file was not returned.")
    return masks


# ---- log content ----


def _scan_log_file(s: _State, rel: str) -> None:
    c = s.c
    if _is_action_file(rel):
        artifact = "delta_checkpoint" if _CHECKPOINT.fullmatch(rel) or _SIDECAR.fullmatch(rel) else "delta_commit"
        c.checked[artifact] += 1

        def scan() -> None:
            for row in _rows(s, rel):
                _scan_row(s, row, artifact, rel)

        c.attempt("delta_log", rel, scan)
    elif _CRC.fullmatch(rel):
        c.checked["delta_checksum"] += 1

        def scan_crc() -> None:
            for doc in _rows(s, rel):
                for add in doc.pop("allFiles", None) or []:
                    _scan_file_action(s, add, "add", "delta_checksum", rel)
                c.match(s.m.json(doc), "log_metadata", "delta_checksum", rel, "log")

        c.attempt("delta_log", rel, scan_crc)
    elif rel == LOG + "_last_checkpoint":
        c.checked["delta_last_checkpoint"] += 1

        def scan_last() -> None:
            for doc in _rows(s, rel):
                c.match(s.m.json(doc), "log_metadata", "delta_last_checkpoint", rel, "log")

        c.attempt("delta_log", rel, scan_last)
    else:
        _scan_other(s, rel)


def _scan_row(s: _State, row: dict[str, Any], artifact: str, rel: str) -> None:
    for kind, action in row.items():
        if action is None:
            continue
        if kind in ("add", "remove", "cdc"):
            _scan_file_action(s, action, kind, artifact, rel)
        elif kind == "commitInfo":
            s.c.match(s.m.json(action, "predicate"), "commit_info", artifact, rel, "log")
        else:
            if kind not in _ACTIONS:
                s.c.gap("unknown_action", artifact, rel, "The log has an action type that is not supported.")
            s.c.match(s.m.json(action), "log_metadata", artifact, rel, "log")


def _scan_file_action(s: _State, action: dict[str, Any], kind: str, artifact: str, rel: str) -> None:
    s.c.match(s.path_match(action["path"]), "file_path", artifact, rel, "log", action=kind)
    for name in ("partitionValues", "partitionValues_parsed"):
        partition = action.get(name) or {}
        if any((str(k).casefold(),) not in s.known_fields for k in partition):
            s.c.gap("column_not_resolved", artifact, rel, "A partition column is in no known schema.")
        for column, stored in _lookup_all(s, partition):
            s.c.match(s.m.stored(column, stored), "partition_value", artifact, rel, "log", action=kind)
    raw = action.get("stats")
    stats = [json.loads(raw, parse_float=Decimal)] if raw else []
    if action.get("stats_parsed"):
        stats.append(action["stats_parsed"])
    for doc in stats:
        for side in ("minValues", "maxValues"):
            values = doc.get(side) or {}
            found = dict(_lookup_all(s, values))
            if len(found) < len(s.m.values) and _unknown_stats(s, values):
                s.c.gap("column_not_resolved", artifact, rel, "Statistics name a column that is in no known schema.")
            for column, stored in _lookup_all(s, values):
                match = s.m.stat(column, stored, side == "maxValues", _STAT_LENGTHS)
                s.c.match(match, "log_stats", artifact, rel, "log", action=kind, bound=side[:3])
    vector = action.get("deletionVector") or {}
    if vector.get("storageType") == "p":
        s.c.match(s.m.path(vector["pathOrInlineDv"]), "file_path", artifact, rel, "log", action=kind)
    rest = {k: v for k, v in action.items() if k not in _HANDLED}
    s.c.match(s.m.json(rest), "log_metadata", artifact, rel, "log")


_HANDLED = {
    "path", "partitionValues", "partitionValues_parsed", "stats", "stats_parsed", "deletionVector", "size",
    "modificationTime", "deletionTimestamp", "dataChange", "extendedFileMetadata",
}  # fmt: skip


def _unknown_stats(s: _State, node: dict[str, Any], prefix: Path = ()) -> bool:
    for key, value in node.items():
        path = (*prefix, str(key).casefold())
        if path not in s.known_fields or (isinstance(value, dict) and _unknown_stats(s, value, path)):
            return True
    return False


def _lookup_all(s: _State, doc: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    folded = {str(k).casefold(): v for k, v in doc.items()}
    for column, paths in s.m.names.items():
        for path in paths:
            node: Any = folded
            for i, name in enumerate(path):
                node = node.get(name) if isinstance(node, dict) else None
                if isinstance(node, dict) and i < len(path) - 1:
                    node = {str(k).casefold(): v for k, v in node.items()}
            if node is not None and not isinstance(node, (dict, list)):
                yield column, node


# ---- data files ----


def _path_state(s: _State, rel: str) -> str:
    if rel.startswith(LOG):
        return "log"
    if rel in s.active:
        return "current"
    return "historical" if rel in s.known else "orphan"


def _scan_data(s: _State, masks: dict[str, list[bool]]) -> None:
    for rel in sorted(s.known - s.files.keys()):
        outside = rel.startswith("/") or "://" in rel
        if not outside:
            if rel in s.active:
                s.c.gap("missing_file", "data_file", rel, "The current table version references a missing file.")
            continue  # a removed file that is gone has been vacuumed
        size, error = guarded(lambda rel=rel: s.storage.size(rel))  # type: ignore[misc]
        if size is not None:
            s.files[rel] = size
        elif error is not None or rel in s.active:
            s.c.gap("missing_file", "data_file", rel, "A referenced file outside the table was not found.", error)
    for rel in sorted(s.files):
        if rel.startswith(LOG):
            continue
        name = rel.rpartition("/")[2]
        if _DV_FILE.fullmatch(name):
            s.c.checked["deletion_vector_file"] += 1
            s.c.attempt("deletion_vector", rel, lambda rel=rel: _check_dv_file(s, rel))  # type: ignore[misc]
        elif rel in s.known or name.endswith(".parquet"):
            _scan_data_file(s, rel, masks.get(rel))
        else:
            _scan_other(s, rel)


def _scan_other(s: _State, rel: str) -> None:
    def head() -> bytes:
        with s.storage.open(s.uri(rel)) as f:
            return bytes(f.read(4))

    magic, error = guarded(head)
    if magic is None:
        s.c.gap("unreadable", "file", rel, "The file could not be opened.", error)
    elif not magic or checks_sibling(s.storage, s.uri(rel), magic):
        s.c.checked["no_data"] += 1
    else:
        s.c.gap("unsupported_file", "file", rel, "The file type is not recognised, so it was not searched.")


def _scan_data_file(s: _State, rel: str, mask: list[bool] | None) -> None:
    found: list[ParquetScan] = []

    def check() -> None:
        with s.storage.open(s.uri(rel)) as f:
            found.append(scan_parquet(f, s.m, s.c, "data_file", rel, _path_state(s, rel), s.ids))

    if not s.c.attempt("data_file", rel, check):
        return
    scan = found[0]
    add = s.active.get(rel)
    change = rel.startswith("_change_data/")
    s.c.checked["change_data_file" if change else "data_file"] += 1
    if add is not None and add.get("size") is not None and add["size"] != s.files[rel]:
        s.c.gap("size_mismatch", "data_file", rel, "The size differs from the size in the log.")
    # An absent column is explained by the partition directory, or if every field of the file is known.
    segments = {name for p in rel.split("/")[:-1] if "=" in p for name in name_keys(p.partition("=")[0])}
    partitions = set((add or {}).get("partitionValues") or {})
    names = segments | {str(p).casefold() for p in partitions}
    unknown = [p for p, fid in scan.fields if not _known_field(s, p, fid)]
    unresolved = [c for c in scan.absent if not names & {".".join(n) for n in s.m.names[c]}]
    if unresolved and (unknown or rel not in s.known):
        s.c.gap("column_not_resolved", "data_file", rel, "A declared column could not be located in this file.")
    if add is not None:
        # Partition columns are not stored in the file, but the rows still carry the value.
        for column, stored in _lookup_all(s, add.get("partitionValues") or {}):
            match = s.m.stored(column, stored)
            s.c.match(match, "live_rows", "data_file", rel, "current", scan.num_rows, source="partition")
    for h in scan.hits:
        hit = [Hit(h.column, h.value_ref, CONFIRMED)]
        if change:
            state = "historical" if rel in s.known else "orphan"
            s.c.hits(hit, "change_data_file", "change_data_file", rel, state, len(h.rows))
        elif add is not None:
            hidden = sum(mask is not None and r < len(mask) and not mask[r] for r in h.rows)
            if hidden:
                s.c.hits(hit, "hidden_rows", "data_file", rel, "current", hidden)
            if len(h.rows) - hidden:
                s.c.hits(hit, "live_rows", "data_file", rel, "current", len(h.rows) - hidden)
        elif rel in s.known:
            s.c.hits(hit, "historical_data_file", "data_file", rel, "historical", len(h.rows))
        else:
            s.c.hits(hit, "orphan_file", "data_file", rel, "orphan", len(h.rows))


def _known_field(s: _State, path: Path, fid: int | None) -> bool:
    if fid is not None and s.known_ids:
        return fid in s.known_ids
    return tuple(p.casefold() for p in path) in s.known_fields or path[0].startswith(_SYSTEM_COLUMNS)


_SYSTEM_COLUMNS = ("_change_type", "_commit_version", "_commit_timestamp", "_row-id-col-", "_row-commit-version-col-")


def _check_dv_file(s: _State, rel: str) -> None:
    """The format can hold row positions only; confirm the file really has that format."""
    data = s.storage.read(s.uri(rel))
    if data[:1] != b"\x01":
        raise ValueError
    pos = 1
    while pos < len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        body = data[pos + 4 : pos + 4 + size]
        checksum = data[pos + 4 + size : pos + 8 + size]
        if len(body) != size or len(checksum) != 4 or zlib.crc32(body) != int.from_bytes(checksum, "big"):
            raise ValueError
        if body[:4] != (1681511377).to_bytes(4, "little"):
            raise ValueError
        pos += size + 8
