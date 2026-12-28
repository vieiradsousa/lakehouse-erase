"""Apache Iceberg scan.

Metadata is read from the raw files instead of through pyiceberg's models, so that orphan and
historical files are read the same way as current ones, and nothing is dropped silently.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import struct
import zlib
from dataclasses import dataclass, field
from decimal import Decimal
from functools import partial
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ._avro import read_avro
from ._collect import Collector
from ._columns import Columns
from ._match import Hit, Match, Matcher, Segment, truncate
from ._parquet import ParquetScan, scan_parquet
from ._roaring import roaring_positions
from ._storage import Storage, checks_sibling, empty_dirs, normalise
from ._typed import CONFIRMED, POSSIBLE
from .errors import ScanError, TypeMismatch, guarded
from .subject import WIDE, coerce

_FILE_PATH_ID = 2147483546
_MAX_COLUMN_ID = 2147483447  # the spec reserves higher ids for metadata columns
_DEFAULT_TRUNCATE = 16
_LOSSY = re.compile(r"(bucket\[\d+\]|year|month|day|hour|void)$")
_KNOWN_ENTRY = {"status", "snapshot_id", "sequence_number", "file_sequence_number", "data_file"}
_KNOWN_FILE = {
    "content", "file_path", "file_format", "partition", "record_count", "file_size_in_bytes",
    "block_size_in_bytes", "column_sizes", "value_counts", "null_value_counts", "nan_value_counts",
    "distinct_counts", "lower_bounds", "upper_bounds", "key_metadata", "split_offsets", "equality_ids",
    "sort_order_id", "first_row_id", "referenced_data_file", "content_offset", "content_size_in_bytes",
    "file_ordinal", "sort_columns",
}  # fmt: skip


@dataclass
class _FileRef:
    """An alive manifest entry of a snapshot that the current metadata still lists."""

    path: str
    content: int
    seq: int
    spec_id: int
    partition: str
    equality_ids: tuple[int, ...]
    size: int
    records: int
    current: bool


@dataclass
class _State:
    storage: Storage
    m: Matcher
    c: Collector
    location: str
    meta_uri: str
    meta: dict[str, Any] = field(default_factory=dict)
    files: dict[str, int] = field(default_factory=dict)  # canonical uri -> size
    roots: list[str] = field(default_factory=list)
    ids: dict[str, set[int]] = field(default_factory=dict)
    specs: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    types: dict[int, Any] = field(default_factory=dict)
    columns: Columns = field(default_factory=Columns)
    spec_fields: list[dict[str, Any]] = field(default_factory=list)  # of every partition spec found
    known_ids: set[int] = field(default_factory=set)  # every field id, also inside lists and maps
    empty: list[str] = field(default_factory=list)  # directories without files
    lengths: set[int] = field(default_factory=lambda: {_DEFAULT_TRUNCATE})
    refs: dict[str, _FileRef] = field(default_factory=dict)
    lists: dict[str, str] = field(default_factory=dict)  # manifest list uri -> state
    manifests: dict[str, str] = field(default_factory=dict)
    metadata_log: set[str] = field(default_factory=set)
    partition_stats: set[str] = field(default_factory=set)

    def show(self, uri: str) -> str:
        """Path used in reports: relative to the table location when inside it."""
        base = self.location.rstrip("/") + "/"
        return uri[len(base) :] if uri.startswith(base) else uri

    def path_match(self, path: str, listed: bool = False) -> Match:
        """Search a location; only the part below a root of the table must consist of known names."""
        uri = normalise(path)
        below = [uri[len(r.rstrip("/")) + 1 :] for r in self.roots if _inside(uri, r)]
        certain = not below or self.m.table_path(min(below, key=len)).certain
        found = self.m.path(self.show(uri) if listed else path)
        return Match(found.hits, found.certain and certain)


def scan_iceberg(table: Any, storage: Storage, matcher: Matcher) -> Any:
    """Scan a pyiceberg Table (or anything with ``metadata_location``)."""
    c = Collector(matcher)
    meta_uri = normalise(table.metadata_location)
    s = _State(storage, matcher, c, "", meta_uri)
    s.ids = {column: set() for column in matcher.values}
    raw, error = guarded(lambda: _load_json(storage.read(meta_uri)))
    if raw is None:
        raise ScanError(f"the current Iceberg metadata file could not be read ({error})")
    s.meta = raw
    s.location = normalise(str(raw["location"]))
    if meta_uri.startswith("/") and not _inside(meta_uri, s.location):
        # The same local table named through a symbolic link.
        real, base = os.path.realpath(meta_uri), os.path.realpath(s.location)
        if _inside(real, base):
            s.meta_uri = s.location + real[len(base) :]
    version = raw.get("format-version")
    if version not in (1, 2, 3):
        c.gap("unsupported_format_version", "metadata_json", s.show(s.meta_uri), "Unknown Iceberg format version.")
    for entry in raw.get("metadata-log") or []:
        s.metadata_log.add(normalise(entry["metadata-file"]))

    _list_roots(s)
    _learn_schemas(s)
    _trace_snapshots(s)
    _probe_outside(s)
    _scan_all(s)
    _check_unchanged(s)
    snapshot = raw.get("current-snapshot-id")
    state: dict[str, str | int | None] = {
        "format_version": version,
        "current_snapshot_id": None if snapshot in (None, -1) else snapshot,
        "snapshots": len(raw.get("snapshots") or []),
        "refs": len(raw.get("refs") or {}),
    }
    return c.report("iceberg", s.location, state)


def _load_json(data: bytes) -> dict[str, Any]:
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    doc = json.loads(data, parse_float=Decimal)
    if not isinstance(doc, dict):
        raise ValueError
    return doc


# ---- inventory ----


def _wanted_roots(meta: dict[str, Any]) -> list[str]:
    props = meta.get("properties") or {}
    keys = (
        "write.data.path",
        "write.metadata.path",
        "write.object-storage.path",
        "write.folder-storage.path",
    )
    return [normalise(str(meta["location"]))] + [normalise(props[k]) for k in keys if props.get(k)]


def _inside(uri: str, root: str) -> bool:
    return uri == root or uri.startswith(root.rstrip("/") + "/")


def _add_root(s: _State, root: str) -> None:
    if any(_inside(root, r) for r in s.roots):
        return
    s.roots.append(root)
    # Write locations from settings or older metadata may not exist (yet, or any more).
    listing, error = guarded(lambda: s.storage.list(root, missing_ok=root != s.location))
    if listing is None:
        s.c.gap(
            "listing_failed",
            "directory",
            s.show(root),
            "Files here could not be listed, so orphans are unknown.",
            error,
        )
        return
    files, dirs, unknown = listing
    for rel, size in files.items():
        s.files[f"{root.rstrip('/')}/{rel}"] = size
    for rel in unknown:
        s.c.gap("unknown_entry", "directory", s.show(f"{root}/{rel}"), "Not a regular file or directory.")
    s.empty += [f"{root.rstrip('/')}/{rel}" for rel in empty_dirs(files, dirs)]


def _add_roots(s: _State, meta: dict[str, Any]) -> None:
    for root in _wanted_roots(meta):
        _add_root(s, root)


def _list_roots(s: _State) -> None:
    _add_roots(s, s.meta)
    _add_root(s, s.meta_uri.rpartition("/")[0])


def _is_metadata_json(uri: str) -> bool:
    return uri.endswith((".metadata.json", ".metadata.json.gz"))


def _learn_schemas(s: _State) -> None:
    """Collect field ids, partition specs and write locations from every metadata file found."""
    docs = {s.meta_uri: s.meta}
    pending = [u for u in s.files if _is_metadata_json(u)] + sorted(s.metadata_log)
    for uri in dict.fromkeys(pending):
        if uri not in docs:
            doc, _ = guarded(lambda uri=uri: _load_json(s.storage.read(uri)))  # type: ignore[misc]
            if doc is not None:  # unreadable ones are reported when the file itself is scanned
                docs[uri] = doc
    for uri, doc in docs.items():
        s.c.attempt("metadata_json", s.show(uri), partial(_learn, s, doc))
        if uri != s.meta_uri:
            s.c.attempt("metadata_json", s.show(uri), partial(_add_roots, s, doc))
    _resolve(s)
    for column, ids in s.ids.items():
        if not ids:
            s.c.gap("column_not_found", "schema", "", f"Declared column {column!r} is in no known table schema.")


def _learn(s: _State, doc: dict[str, Any]) -> None:
    schemas = doc.get("schemas") or [doc["schema"]]
    for schema in schemas:
        _learn_schema(s, schema)
    specs = doc.get("partition-specs") or [{"spec-id": 0, "fields": doc.get("partition-spec") or []}]
    for spec in specs:
        s.specs.setdefault(int(spec["spec-id"]), spec["fields"])
        s.spec_fields += spec["fields"]
    for key, value in (doc.get("properties") or {}).items():
        if key.startswith("write.metadata.metrics.") and (m := re.fullmatch(r"truncate\((\d+)\)", str(value))):
            s.lengths.add(int(m.group(1)))


def _learn_schema(s: _State, schema: dict[str, Any]) -> None:
    def visit(node: Any, parent: int | None, prefix: tuple[str, ...], repeated: bool) -> None:
        if not isinstance(node, dict):
            return
        for part in ("element", "key", "value"):
            visit(node.get(part), parent, prefix, True)
        for f in node.get("fields", []):
            path = (*prefix, str(f["name"]).casefold())
            s.known_ids |= _all_ids(f)
            if not prefix:
                s.m.known_names.add(path[0])
            s.types[f["id"]] = _wider(s.types.get(f["id"]), f["type"])
            s.columns.add(parent, f["id"], path, _arrow_or_none(f["type"]), repeated)
            visit(f["type"], f["id"], path, repeated)

    visit(schema, Columns.ROOT, (), False)


def _resolve(s: _State) -> None:
    """Find the fields that the declared columns mean, once all schemas are known."""
    for column, ids in s.ids.items():
        ids |= s.c.declare(s.columns, column)
    _learn_segments(s)


def _all_ids(node: Any) -> set[int]:
    if isinstance(node, list):
        return {i for x in node for i in _all_ids(x)}
    if not isinstance(node, dict):
        return set()
    own = {node[k] for k in ("id", "element-id", "key-id", "value-id") if k in node}
    return own.union(*(_all_ids(node[k]) for k in ("type", "fields", "element", "key", "value") if k in node))


def _arrow_or_none(iceberg: Any) -> Any:
    try:
        return arrow_type(iceberg)
    except TypeMismatch:
        return None


def _learn_segments(s: _State) -> None:
    """Remember what ``name=value`` means in partition directories and snapshot summaries."""
    for f in s.spec_fields:
        sources = [f["source-id"]] if "source-id" in f else f.get("source-ids", [])
        name, transform = str(f["name"]).casefold(), str(f["transform"])
        if s.known_ids.issuperset(sources) or _LOSSY.match(transform):
            s.m.known_names.add(name)
        for column, ids in s.ids.items():
            if not ids.intersection(sources):
                continue
            if _LOSSY.match(transform):
                s.m.lossy_segments.add(name)
                continue
            width = re.fullmatch(r"truncate\[(\d+)\]", transform)
            arrow = _arrow_or_none(s.types[sources[0]]) if width or transform == "identity" else None
            meaning = Segment(column, arrow, int(width.group(1)) if width else None)
            s.m.segments.setdefault(name, set()).add(meaning)


def _wider(known: Any, new: Any) -> Any:
    """Types may be promoted over time; keep the wider one so that no value is out of range."""
    if (known, new) in (("long", "int"), ("double", "float")):
        return known
    if str(known).startswith("decimal") and str(new).startswith("decimal"):
        return max(known, new, key=lambda t: int(re.findall(r"\d+", t)[0]))
    return new


# ---- snapshot tracing ----


def _trace_snapshots(s: _State) -> None:
    current = s.meta.get("current-snapshot-id")
    snapshots = s.meta.get("snapshots") or []
    if current not in (None, -1) and not any(x["snapshot-id"] == current for x in snapshots):
        s.c.gap("missing_snapshot", "metadata_json", s.show(s.meta_uri), "The current snapshot is not listed.")
    # The current snapshot goes first so that its files keep the state "current".
    for snap in sorted(snapshots, key=lambda x: (x["snapshot-id"] != current, x["snapshot-id"])):
        is_current = snap["snapshot-id"] == current
        state = "current" if is_current else "historical"
        if snap.get("manifest-list"):
            uri = normalise(snap["manifest-list"])
            s.lists.setdefault(uri, state)
            records = _require(s, uri, "manifest_list")
            entries = [r for r in records or []]
        else:
            entries = [{"manifest_path": p} for p in snap.get("manifests") or []]
        for entry in entries:
            uri = normalise(entry["manifest_path"])
            first = uri not in s.manifests
            s.manifests.setdefault(uri, state)
            if first:
                s.c.attempt("manifest", s.show(uri), partial(_trace_manifest, s, entry, uri, is_current))
    for group in ("statistics", "partition-statistics"):
        for item in s.meta.get(group) or []:
            uri = normalise(item["statistics-path"])
            if group == "partition-statistics":
                s.partition_stats.add(uri)
            if uri not in s.files:
                _probe(s, uri, "statistics", required=True)
    for uri in s.metadata_log:
        if uri not in s.files:
            _probe(s, uri, "metadata_json", required=True)


def _require(s: _State, uri: str, artifact: str) -> list[dict[str, Any]] | None:
    if uri not in s.files and not _probe(s, uri, artifact, required=True):
        return None
    result, error = guarded(lambda: read_avro(s.storage.read(uri))[1])
    if result is None:
        s.c.gap("unreadable", artifact, s.show(uri), "The file could not be read or decoded completely.", error)
    return result


def _probe(s: _State, uri: str, artifact: str, required: bool) -> bool:
    """Find a referenced file that the listing did not contain."""
    size, error = guarded(lambda: s.storage.size(uri))
    if size is not None:
        s.files[uri] = size
        return True
    if error is not None:
        s.c.gap("unreadable", artifact, s.show(uri), "The file could not be examined.", error)
    elif required:
        s.c.gap("missing_file", artifact, s.show(uri), "The table metadata references a file that does not exist.")
    return False


def _trace_manifest(s: _State, entry: dict[str, Any], uri: str, is_current: bool) -> None:
    records = _require(s, uri, "manifest")
    if records is None:
        return
    length = entry.get("manifest_length")
    if length is not None and length != s.files[uri]:
        s.c.gap("size_mismatch", "manifest", s.show(uri), "The size differs from the size in the metadata.")
    counts = [
        entry.get(a, entry.get(b))
        for a, b in (
            ("added_files_count", "added_data_files_count"),
            ("existing_files_count", "existing_data_files_count"),
            ("deleted_files_count", "deleted_data_files_count"),
        )
    ]
    if None not in counts and sum(n or 0 for n in counts) != len(records):
        s.c.gap("count_mismatch", "manifest", s.show(uri), "The entry count differs from the manifest list.")
    for record in records:
        if record["status"] == 2:
            continue
        f = record["data_file"]
        seq = record.get("sequence_number")
        path = normalise(f["file_path"])
        ref = _FileRef(
            path=path,
            content=f.get("content") or 0,
            seq=seq if seq is not None else entry.get("sequence_number") or 0,
            spec_id=entry.get("partition_spec_id") or 0,
            partition=repr(sorted(f["partition"].items())),
            equality_ids=tuple(f.get("equality_ids") or ()),
            size=f["file_size_in_bytes"],
            records=f["record_count"],
            current=is_current,
        )
        s.refs.setdefault(path, ref)
        if path not in s.files and not _probe(s, path, "data_file", required=True):
            continue
        if ref.size != s.files[path]:
            s.c.gap("size_mismatch", "data_file", s.show(path), "The size differs from the size in the metadata.")


def _probe_outside(s: _State) -> None:
    """Older metadata may point at files outside every listed root; look at the ones that exist."""
    for uri in [u for u in s.files if _is_metadata_json(u) and u != s.meta_uri]:
        doc, _ = guarded(lambda uri=uri: _load_json(s.storage.read(uri)))  # type: ignore[misc]
        for snap in (doc or {}).get("snapshots") or []:
            path = snap.get("manifest-list")
            if path and normalise(path) not in s.files:
                _probe(s, normalise(path), "manifest_list", required=False)
    seen: set[str] = set()
    headers: list[dict[str, bytes]] = []
    while todo := [u for u in s.files if (u.endswith(".avro") or u in s.manifests or u in s.lists) and u not in seen]:
        for uri in todo:
            seen.add(uri)
            decoded, _ = guarded(lambda uri=uri: read_avro(s.storage.read(uri)))  # type: ignore[misc]
            header, records = decoded or ({}, [])
            headers.append(header)
            for record in records:
                target = record.get("manifest_path") or (record.get("data_file") or {}).get("file_path")
                if isinstance(target, str) and normalise(target) not in s.files:
                    _probe(s, normalise(target), "data_file", required=False)
    for header in headers:  # failures are reported when the file is scanned
        guarded(partial(_learn_header, s, header))
    _resolve(s)


def _learn_header(s: _State, header: dict[str, bytes]) -> None:
    if "schema" in header:
        _learn_schema(s, json.loads(header["schema"]))
    if "partition-spec" in header:
        spec = json.loads(header["partition-spec"])
        s.spec_fields += spec["fields"] if isinstance(spec, dict) else spec


# ---- content ----


def _scan_all(s: _State) -> None:
    # Only now are all column types and partition fields known, which the names are read with.
    for uri in s.empty:
        s.c.match(s.path_match(uri, listed=True), "file_path", "empty_directory", s.show(uri), "orphan")
    order = sorted(s.files)
    parquet: list[str] = []
    for uri in order:
        path = s.show(uri)
        s.c.match(s.path_match(uri, listed=True), "file_path", "path", path, _file_state(s, uri))
        magic, error = guarded(lambda uri=uri: _head(s, uri))  # type: ignore[misc]
        if magic is None:
            s.c.gap("unreadable", "file", path, "The file could not be opened.", error)
        elif _is_metadata_json(uri):
            s.c.checked["metadata_json"] += 1
            s.c.attempt("metadata_json", path, lambda uri=uri: _scan_metadata_json(s, uri))  # type: ignore[misc]
        elif uri in s.lists or uri in s.manifests or magic == b"Obj\x01":
            s.c.attempt("avro", path, lambda uri=uri: _scan_avro(s, uri))  # type: ignore[misc]
        elif magic == b"PFA1":
            s.c.checked["puffin"] += 1
            s.c.attempt("puffin", path, lambda uri=uri: _scan_puffin(s, uri))  # type: ignore[misc]
        elif magic == b"PAR1" or (uri in s.refs and uri.endswith(".parquet")):
            parquet.append(uri)
        elif uri.endswith("/version-hint.text"):
            s.c.checked["version_hint"] += 1
            s.c.attempt("version_hint", path, lambda uri=uri: _scan_hint(s, uri))  # type: ignore[misc]
        elif checks_sibling(s.storage, uri, magic) or (not magic and uri not in s.refs and not _data_like(uri)):
            s.c.checked["no_data"] += 1
        else:
            s.c.gap("unsupported_file", "file", path, "The file format is not supported, so it was not searched.")
    _scan_data(s, parquet)


def _data_like(uri: str) -> bool:
    return uri.endswith((".parquet", ".avro", ".orc", ".puffin", ".stats", ".json"))


def _head(s: _State, uri: str) -> bytes:
    with s.storage.open(uri) as f:
        return bytes(f.read(4))


def _file_state(s: _State, uri: str) -> str:
    if uri == s.meta_uri:
        return "current"
    if uri in s.metadata_log:
        return "historical"
    if uri in s.refs:
        return "current" if s.refs[uri].current else "historical"
    return s.lists.get(uri) or s.manifests.get(uri) or "orphan"


def _scan_metadata_json(s: _State, uri: str) -> None:
    doc = _load_json(s.storage.read(uri))
    s.c.match(s.m.json(doc), "metadata_json", "metadata_json", s.show(uri), _file_state(s, uri))


def _scan_hint(s: _State, uri: str) -> None:
    s.c.hits(s.m.text(s.storage.read(uri).decode()), "metadata_json", "version_hint", s.show(uri), "current")


def _scan_puffin(s: _State, uri: str) -> None:
    """Blob types defined by the spec hold row positions or hashed sketches; anything else is a gap."""
    data = s.storage.read(uri)
    footer = _puffin_footer(data)
    path = s.show(uri)
    s.c.match(s.m.json(footer), "file_path", "puffin", path, _file_state(s, uri))
    for blob in footer["blobs"]:
        if blob["type"] == "deletion-vector-v1":
            _dv_positions(data, blob)
        elif blob["type"] != "apache-datasketches-theta-v1":
            s.c.gap("unsupported_blob", "puffin", path, "The Puffin file has a blob type that is not supported.")


def _puffin_footer(data: bytes) -> dict[str, Any]:
    if data[:4] != b"PFA1" or data[-4:] != b"PFA1" or data[-8] & 1:
        raise ValueError
    size = int.from_bytes(data[-12:-8], "little")
    if data[-(size + 16) : -(size + 12)] != b"PFA1":
        raise ValueError
    footer = json.loads(data[-(size + 12) : -12])
    if not isinstance(footer, dict):
        raise ValueError
    return footer


def _dv_positions(data: bytes, blob: dict[str, Any]) -> list[int]:
    raw = data[blob["offset"] : blob["offset"] + blob["length"]]
    size = int.from_bytes(raw[:4], "big")
    body = raw[4 : 4 + size]
    if len(raw) != size + 8 or body[:4] != b"\xd1\xd3\x39\x64":
        raise ValueError
    if zlib.crc32(body) != int.from_bytes(raw[-4:], "big"):
        raise ValueError
    return roaring_positions(body[4:])


# ---- manifests ----


def _scan_avro(s: _State, uri: str) -> None:
    header, records = read_avro(s.storage.read(uri))
    fields = {f["name"] for f in json.loads(header["avro.schema"]).get("fields", [])}
    if "manifest_path" in fields:
        s.c.checked["manifest_list"] += 1
        _scan_manifest_list(s, uri, header, records)
    elif "data_file" in fields:
        s.c.checked["manifest"] += 1
        _scan_manifest(s, uri, header, records)
    else:
        s.c.gap("unsupported_file", "data_file", s.show(uri), "Avro data files are not supported.")


def _header_hits(s: _State, uri: str, header: dict[str, bytes], artifact: str) -> None:
    for name, value in header.items():
        if name != "avro.schema":
            text = value.decode("utf-8", "replace")
            s.c.match(s.m.json([name, text]), "metadata_json", artifact, s.show(uri), _file_state(s, uri))


def _scan_manifest_list(s: _State, uri: str, header: dict[str, bytes], records: list[dict[str, Any]]) -> None:
    path, state = s.show(uri), _file_state(s, uri)
    _header_hits(s, uri, header, "manifest_list")
    for r in records:
        s.c.match(s.path_match(r["manifest_path"]), "file_path", "manifest_list", path, state)
        summaries = r.get("partitions") or []
        if not summaries:
            continue
        spec = s.specs.get(r.get("partition_spec_id") or 0)
        if spec is None or len(spec) != len(summaries):
            s.c.gap("unknown_partition_spec", "manifest_list", path, "Partition summaries could not be decoded.")
            continue
        for f, summary in zip(spec, summaries, strict=True):
            for side in ("lower_bound", "upper_bound"):
                if summary.get(side) is not None:
                    _partition_hits(s, f, summary[side], True, "manifest_list", path, state, s.types)


def _scan_manifest(s: _State, uri: str, header: dict[str, bytes], records: list[dict[str, Any]]) -> None:
    path, state = s.show(uri), _file_state(s, uri)
    _header_hits(s, uri, header, "manifest")
    spec = json.loads(header.get("partition-spec", b"[]"))
    spec = spec["fields"] if isinstance(spec, dict) else spec
    for r in records:
        f = r["data_file"]
        extra = [k for k, v in r.items() if k not in _KNOWN_ENTRY and v is not None]
        extra += [k for k, v in f.items() if k not in _KNOWN_FILE and v is not None]
        if extra:
            s.c.gap(
                "unknown_manifest_field",
                "manifest",
                path,
                "A manifest entry has a field this version ignores.",
            )
        status = {0: "existing", 1: "added", 2: "deleted"}[r["status"]]
        for name in ("file_path", "referenced_data_file"):
            if f.get(name):
                s.c.match(s.path_match(f[name]), "file_path", "manifest", path, state, entry_status=status)
        partition = f["partition"]
        if len(partition) != len(spec):
            s.c.gap("unknown_partition_spec", "manifest", path, "Partition values could not be decoded.")
        else:
            for p, value in zip(spec, partition.values(), strict=True):
                if value is not None:
                    _partition_hits(s, p, value, False, "manifest", path, state, s.types, entry_status=status)
        category = "deleted_entry_bounds" if status == "deleted" else "manifest_bounds"
        for side in ("lower_bounds", "upper_bounds"):
            _bounds_hits(s, f.get(side), side, category, path, state, status)


def _bounds_hits(s: _State, raw: Any, side: str, category: str, path: str, state: str, status: str) -> None:
    if not raw:
        return
    # Written as an array of key/value records because Avro maps need string keys.
    pairs = {kv["key"]: kv["value"] for kv in raw} if isinstance(raw, list) else {int(k): v for k, v in raw.items()}
    if _FILE_PATH_ID in pairs:
        text = pairs[_FILE_PATH_ID].decode("utf-8", "replace")
        # The bound can be cut short, so parts that cannot be read are expected here.
        s.c.hits(s.m.path(text).hits, "file_path", "manifest", path, state, entry_status=status)
    unknown = any(fid not in s.known_ids and fid <= _MAX_COLUMN_ID for fid in pairs)
    if unknown and not all(ids & pairs.keys() for ids in s.ids.values()):
        s.c.gap("column_not_resolved", "manifest", path, "Bounds exist for a column that is in no known schema.")
    for column, ids in s.ids.items():
        for fid in ids & pairs.keys():
            try:
                arrow = arrow_type(s.types[fid])
                stored = _decode_bound(pairs[fid], arrow)
                hits = s.m.bound(column, stored, arrow, side == "upper_bounds", s.lengths)
            except TypeMismatch:
                s.c.gap("type_mismatch", "manifest", path, "A bound could not be compared with the subject value.")
                continue
            s.c.hits(hits, category, "manifest", path, state, bound=side[:5], entry_status=status)


def _partition_hits(
    s: _State,
    spec_field: dict[str, Any],
    stored: Any,
    encoded: bool,
    artifact: str,
    path: str,
    state: str,
    types: dict[int, Any],
    **detail: str | int | bool,
) -> None:
    source = spec_field.get("source-id")
    sources = [source] if source is not None else spec_field.get("source-ids", [])
    transform = str(spec_field["transform"])
    if not s.known_ids.issuperset(sources) and not _LOSSY.match(transform):
        s.c.gap("column_not_resolved", artifact, path, "A partition field is made from a column in no known schema.")
    for column, ids in s.ids.items():
        if not ids.intersection(sources) or _LOSSY.match(transform):
            continue
        truncate = re.fullmatch(r"truncate\[(\d+)\]", transform)
        if transform != "identity" and not truncate:
            s.c.gap("unsupported_transform", artifact, path, "A partition transform is not supported.")
            continue
        try:
            arrow = arrow_type(types[sources[0]])
            value = _decode_bound(stored, arrow) if encoded else _decode_avro(stored, arrow)
            hits = s.m.typed(column, value, arrow)
            if truncate:
                hits = _truncated(s, column, value, arrow, int(truncate.group(1)))
        except TypeMismatch:
            s.c.gap("type_mismatch", artifact, path, "A partition value could not be compared with the subject.")
            continue
        s.c.hits(hits, "partition_value", artifact, path, state, 1, **detail)


def _truncated(s: _State, column: str, stored: Any, arrow: Any, width: int) -> list[Hit]:
    return [
        Hit(column, ref, POSSIBLE)
        for value, ref, _ in s.m.values[column]
        if any(truncate(full, width, arrow) == stored for full in coerce(value, arrow))
    ]


def arrow_type(iceberg: Any) -> Any:
    """Arrow type for an Iceberg primitive type name; TypeMismatch for anything unsupported."""
    simple = {
        "boolean": pa.bool_(), "int": pa.int32(), "long": pa.int64(), "float": pa.float32(),
        "double": pa.float64(), "date": pa.date32(), "string": pa.string(), "uuid": pa.binary(16),
        "binary": pa.binary(), "timestamp": pa.timestamp("us"), "timestamptz": pa.timestamp("us", "UTC"),
        "timestamp_ns": pa.timestamp("ns"), "timestamptz_ns": pa.timestamp("ns", "UTC"),
    }  # fmt: skip
    if isinstance(iceberg, str):
        if iceberg in simple:
            return simple[iceberg]
        if m := re.fullmatch(r"decimal\((\d+),\s*(\d+)\)", iceberg):
            return pa.decimal128(int(m.group(1)), int(m.group(2)))
        if m := re.fullmatch(r"fixed\[(\d+)\]", iceberg):
            return pa.binary(int(m.group(1)))
    raise TypeMismatch


def _decode_bound(raw: bytes, arrow: Any) -> Any:
    """Iceberg single-value serialisation (spec appendix D)."""
    t = pa.types
    if t.is_string(arrow):
        # A cut inside a character should not happen, but must not hide the rest of the prefix.
        return raw.decode("utf-8", "ignore")
    if t.is_binary(arrow) or t.is_fixed_size_binary(arrow):
        return raw
    if t.is_decimal(arrow):
        return Decimal(int.from_bytes(raw, "big", signed=True)).scaleb(-arrow.scale, WIDE)
    if t.is_floating(arrow):
        return struct.unpack("<f" if len(raw) == 4 else "<d", raw)[0]
    if t.is_boolean(arrow):
        return raw != b"\0"
    if len(raw) not in (4, 8):
        raise ValueError
    return int.from_bytes(raw, "little", signed=True)


def _decode_avro(value: Any, arrow: Any) -> Any:
    if pa.types.is_decimal(arrow) and isinstance(value, bytes):
        return Decimal(int.from_bytes(value, "big", signed=True)).scaleb(-arrow.scale, WIDE)
    return value


# ---- Parquet data and delete files ----


def _scan_data(s: _State, uris: list[str]) -> None:
    # Identity partition columns also appear in partition statistics files, under "partition".
    ids = {c: set(v) for c, v in s.ids.items()}
    for spec in s.specs.values():
        for f in spec:
            for column in ids:
                if f.get("source-id") in s.ids[column] and f["transform"] == "identity":
                    s.m.names[column].add(("partition", str(f["name"]).casefold()))
    for column in ids:
        s.m.names[column] |= {("row", *n) for n in s.m.names[column] if n[0] not in ("row", "partition")}

    positions: dict[str, set[int]] = {}
    position_seq: dict[str, list[tuple[int, set[int]]]] = {}
    equality: list[tuple[_FileRef, set[tuple[str, str]]]] = []
    results: list[tuple[str, _FileRef | None, ParquetScan]] = []

    for uri in uris:
        path, ref, state = s.show(uri), s.refs.get(uri), _file_state(s, uri)
        found: list[ParquetScan] = []

        def check(uri: str = uri, path: str = path, state: str = state, found: list[ParquetScan] = found) -> None:
            with s.storage.open(uri) as f:
                found.append(scan_parquet(f, s.m, s.c, "data_file", path, state, ids))

        if not s.c.attempt("data_file", path, check):
            continue
        scan = found[0]
        if ref is not None and ref.records != scan.num_rows:
            s.c.gap("count_mismatch", "data_file", path, "The row count differs from the manifest.")
        kind = _delete_kind(s, uri, ref)
        if kind is None:
            s.c.gap("unreadable", "data_file", path, "The file schema could not be read.")
            continue
        s.c.checked[{0: "data_file", 1: "position_delete_file", 2: "equality_delete_file"}[kind]] += 1
        # An absent column is explained if every field of the file is known, so the file simply predates it.
        explained = scan.has_field_ids and all(fid in s.types for _, fid in scan.fields)
        unresolved = set() if ref is not None and explained else scan.absent
        if ref is not None:  # identity partition values may be stored in metadata only
            sources = {f.get("source-id") for f in s.specs.get(ref.spec_id, []) if f["transform"] == "identity"}
            unresolved = {column for column in unresolved if not s.ids[column] & sources}
        if kind != 0:  # delete files hold few columns, so only fields that no schema explains matter
            foreign = [p for p, fid in scan.fields if fid not in s.known_ids and p[0] not in _DELETE_COLUMNS]
            unresolved = scan.absent if foreign else set()
        if unresolved and uri not in s.partition_stats:
            s.c.gap(
                "column_not_resolved",
                "data_file",
                path,
                "A declared column could not be located in this file.",
            )
        if kind == 0:
            results.append((uri, ref, scan))
        elif kind == 1:

            def deletes(uri: str = uri, path: str = path, ref: _FileRef | None = ref, state: str = state) -> None:
                _read_position_deletes(s, uri, path, ref, state, position_seq)

            s.c.attempt("position_delete_file", path, deletes)
            for h in scan.hits:
                _emit(s, h, "position_delete_row", "position_delete_file", path, state, len(h.rows))
        else:
            for h in scan.hits:
                _emit(s, h, "equality_delete_file", "equality_delete_file", path, state, len(h.rows))
            if ref is not None and ref.current:
                equality.append((ref, {(h.column, h.value_ref) for h in scan.hits}))

    for uri, delete_ref in s.refs.items():
        if delete_ref.current and delete_ref.content == 1 and uri in s.files and uri not in uris:
            guarded(lambda uri=uri, d=delete_ref: _read_dv_file(s, uri, d, position_seq))  # type: ignore[misc]

    for uri, ref, scan in results:
        path = s.show(uri)
        if ref is None:
            category = "partition_value" if uri in s.partition_stats else "orphan_file"
            state = "current" if uri in s.partition_stats else "orphan"
            for h in scan.hits:
                _emit(s, h, category, "data_file", path, state, len(h.rows))
            continue
        if not ref.current:
            for h in scan.hits:
                _emit(s, h, "historical_data_file", "data_file", path, "historical", len(h.rows))
            continue
        hidden_rows = positions.setdefault(uri, set())
        for seq, rows in position_seq.get(uri, []):
            if seq >= ref.seq:
                hidden_rows |= rows
        for h in scan.hits:
            by_equality, undetermined = _equality_state(s, ref, h.column, h.value_ref, equality)
            live = 0 if by_equality else sum(r not in hidden_rows for r in h.rows)
            hidden = len(h.rows) - live
            if live and undetermined:
                _emit(s, h, "live_rows", "data_file", path, "current", live, visibility="undetermined")
            elif live:
                _emit(s, h, "live_rows", "data_file", path, "current", live)
            if hidden:
                _emit(s, h, "hidden_rows", "data_file", path, "current", hidden)


# Position delete files; the fields of the optional "row" struct keep the ids of the table.
_DELETE_COLUMNS = {"file_path", "pos"}


def _emit(s: _State, h: Any, category: str, artifact: str, path: str, state: str, rows: int, **detail: str) -> None:
    s.c.hits([Hit(h.column, h.value_ref, CONFIRMED)], category, artifact, path, state, rows, **detail)


def _delete_kind(s: _State, uri: str, ref: _FileRef | None) -> int | None:
    """0 data, 1 position deletes, 2 equality deletes. Orphan equality deletes look like data."""
    if ref is not None:
        return ref.content

    def look() -> int:
        with s.storage.open(uri) as f:
            schema = pq.ParquetFile(f).schema_arrow
        ids = {(x.metadata or {}).get(b"PARQUET:field_id") for x in schema}
        return 1 if str(_FILE_PATH_ID).encode() in ids or set(schema.names) == {"file_path", "pos"} else 0

    return guarded(look)[0]


def _read_position_deletes(
    s: _State,
    uri: str,
    path: str,
    ref: _FileRef | None,
    state: str,
    out: dict[str, list[tuple[int, set[int]]]],
) -> None:
    with s.storage.open(uri) as f:
        table = pq.ParquetFile(f).read(columns=["file_path", "pos"])
    targets: dict[str, set[int]] = {}
    for target, pos in zip(table["file_path"].to_pylist(), table["pos"].to_pylist(), strict=True):
        targets.setdefault(target, set()).add(pos)
    for target, rows in sorted(targets.items()):
        s.c.match(s.path_match(target), "file_path", "position_delete_file", path, state)
        if ref is not None and ref.current:
            out.setdefault(normalise(target), []).append((ref.seq, rows))


def _read_dv_file(s: _State, uri: str, ref: _FileRef, out: dict[str, list[tuple[int, set[int]]]]) -> None:
    """Failures here only affect the live/hidden label; _scan_puffin reports them as gaps."""
    data = s.storage.read(uri)
    for blob in _puffin_footer(data)["blobs"]:
        if blob["type"] == "deletion-vector-v1":
            target = normalise(blob["properties"]["referenced-data-file"])
            out.setdefault(target, []).append((ref.seq, set(_dv_positions(data, blob))))


def _equality_state(
    s: _State,
    ref: _FileRef,
    column: str,
    value_ref: str,
    deletes: list[tuple[_FileRef, set[tuple[str, str]]]],
) -> tuple[bool, bool]:
    """(hidden by an equality delete, could be hidden by one this tool does not evaluate)."""
    undetermined = False
    for d, values in deletes:
        global_delete = not s.specs.get(d.spec_id)
        same_partition = d.spec_id == ref.spec_id and d.partition == ref.partition
        if d.seq <= ref.seq or not (global_delete or same_partition):
            continue
        if len(d.equality_ids) == 1 and d.equality_ids[0] in s.ids[column]:
            if (column, value_ref) in values:
                return True, False
        else:
            undetermined = True
    return False, undetermined


def _check_unchanged(s: _State) -> None:
    """A table that changed while it was read may have unseen files."""
    for root in s.roots:
        listing, _ = guarded(lambda root=root: s.storage.list(root, missing_ok=root != s.location))  # type: ignore[misc]
        now = {f"{root.rstrip('/')}/{rel}": size for rel, size in listing[0].items()} if listing else None
        before = {u: n for u, n in s.files.items() if _inside(u, root)}
        if now != before:
            s.c.gap("changed_during_scan", "directory", s.show(root), "Files changed during the scan; scan again.")
