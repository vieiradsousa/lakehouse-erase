"""Search Parquet files for the subject's values in the declared columns."""

from __future__ import annotations

import base64
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ._collect import Collector
from ._match import Match, Matcher, Path
from .errors import TypeMismatch

BATCH_ROWS = 65536


class RowHits(NamedTuple):
    column: str
    value_ref: str
    rows: list[int]  # positions in the file, sorted


class ParquetScan(NamedTuple):
    hits: list[RowHits]
    absent: set[str]
    has_field_ids: bool
    num_rows: int
    fields: list[tuple[Path, int | None]]


def _fields(schema: Any) -> list[tuple[Path, int | None, Any]]:
    """All fields reachable through structs, as (path, field id, type)."""
    out: list[tuple[Path, int | None, Any]] = []

    def visit(field: Any, prefix: Path) -> None:
        raw = (field.metadata or {}).get(b"PARQUET:field_id")
        path = (*prefix, field.name)
        out.append((path, int(raw) if raw is not None and int(raw) >= 0 else None, field.type))
        if pa.types.is_struct(field.type):
            for child in field.type:
                visit(child, path)

    for f in schema:
        visit(f, ())
    return out


def _footer(parquet: Any, matcher: Matcher) -> Match:
    """Search the key-value metadata of the footer, including the embedded Arrow schema."""
    hits, certain = [], True
    for key, value in (parquet.metadata.metadata or {}).items():
        if key == b"ARROW:schema":
            value = base64.b64decode(value)
        for text in (key, value):
            match = matcher.json([text.decode("utf-8", "replace")])
            hits += match.hits
            certain &= match.certain
    return Match(hits, certain)


def scan_parquet(
    source: Any,
    matcher: Matcher,
    collector: Collector,
    artifact: str,
    path: str,
    state: str,
    field_ids: dict[str, set[int]] | None = None,
) -> ParquetScan:
    """Read every row of the declared columns. Statistics are never used to skip data."""
    parquet = pq.ParquetFile(source, page_checksum_verification=True)
    fields = _fields(parquet.schema_arrow)
    has_ids = any(fid is not None for _, fid, _ in fields)
    collector.match(_footer(parquet, matcher), "file_metadata", artifact, path, state)
    targets: list[tuple[str, Path]] = []
    absent = set()
    for column in matcher.values:
        ids = (field_ids or {}).get(column, set())
        names = matcher.names[column]
        found = [
            (p, t)
            for p, fid, t in fields
            if (fid is not None and fid in ids) or tuple(x.casefold() for x in p) in names
        ]
        if not found:
            absent.add(column)
        for p, t in found:
            if pa.types.is_nested(t):
                collector.gap("unsupported_column_type", artifact, path, "A declared column is a struct, list or map.")
            else:
                targets.append((column, p))
    rows: dict[tuple[str, str], list[int]] = {}
    offset = 0
    mismatched: set[str] = set()
    if targets:
        tops = list(dict.fromkeys(p[0] for _, p in targets))
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=tops):
            for column, p in targets:
                data = batch.column(p[0])
                for name in p[1:]:
                    data = pc.struct_field(data, name)
                try:
                    found_rows = matcher.array(column, data)
                except TypeMismatch:
                    mismatched.add(column)
                    continue
                for ref, positions in found_rows:
                    slot = rows.setdefault((column, ref), [])
                    slot.extend(offset + i for i in positions.to_pylist())
            offset += batch.num_rows
        if offset != parquet.metadata.num_rows:
            raise OSError("row count does not match the Parquet footer")
    if mismatched:
        collector.gap(
            "type_mismatch",
            artifact,
            path,
            "A subject value cannot be compared with the type of its column; pass a value of the column's type.",
        )
    hits = [RowHits(c, r, sorted(set(v))) for (c, r), v in sorted(rows.items())]
    return ParquetScan(hits, absent, has_ids, parquet.metadata.num_rows, [(p, fid) for p, fid, _ in fields])
