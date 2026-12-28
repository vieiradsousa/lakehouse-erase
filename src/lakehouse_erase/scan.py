"""Public entry points: scan and verify."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._match import Matcher, check_key
from ._storage import Storage
from .errors import ScanError, guarded
from .report import Report
from .subject import Subject

_NEEDS = "scanning {} tables needs the optional extra: pip install 'lakehouse-erase[{}]'"


def scan(
    table: Any,
    subject: Subject,
    *,
    key: bytes,
    filesystem: Any | None = None,
    storage_options: dict[str, str] | None = None,
) -> Report:
    """Search every file of an Iceberg or Delta table for the subject's identifiers.

    ``table`` is a pyiceberg ``Table``, a deltalake ``DeltaTable``, the path of a Delta table, or the
    path of an Iceberg ``*.metadata.json`` file. ``key`` is the HMAC-SHA256 key (16 bytes or more).
    For Delta tables that are not on local disk, ``filesystem`` (a ``pyarrow.fs.FileSystem``) and
    ``storage_options`` (for deltalake) configure access. Nothing is ever written.

    Raises ScanError if the scan cannot start. Problems after that become gaps in the report,
    which makes its verdict ``incomplete``.
    """
    check_key(key)
    matcher = Matcher(subject, key)
    if isinstance(table, (str, Path)):
        location = str(table)
        if location.endswith((".metadata.json", ".metadata.json.gz")):
            return _iceberg(_open_static(location), matcher)
        return _delta(_absolute(location), matcher, filesystem, storage_options)
    if hasattr(table, "metadata_location") and hasattr(table, "io"):
        return _iceberg(_fresh(table), matcher)
    if hasattr(table, "table_uri"):
        if storage_options is None:
            storage_options = getattr(table, "_storage_options", None)
        return _delta(table.table_uri, matcher, filesystem, storage_options)
    raise TypeError(f"unsupported table object: {type(table).__name__}")


def verify(
    table: Any,
    subject: Subject,
    *,
    key: bytes,
    filesystem: Any | None = None,
    storage_options: dict[str, str] | None = None,
) -> Report:
    """Scan again from scratch after remediation. Nothing is carried over from earlier reports."""
    return scan(table, subject, key=key, filesystem=filesystem, storage_options=storage_options)


def _absolute(location: str) -> str:
    return location if ":/" in location else str(Path(location).absolute())


def _iceberg(table: Any, matcher: Matcher) -> Report:
    from ._iceberg import scan_iceberg

    report: Report = scan_iceberg(table, Storage.from_file_io(table.io), matcher)
    return report


def _delta(uri: str, matcher: Matcher, filesystem: Any, options: dict[str, str] | None) -> Report:
    try:
        import deltalake  # noqa: F401
    except ImportError:
        raise ScanError(_NEEDS.format("Delta", "delta")) from None
    from ._delta import scan_delta

    report: Report = scan_delta(uri, Storage.from_filesystem(filesystem), matcher, options)
    return report


def _open_static(location: str) -> Any:
    try:
        from pyiceberg.table import StaticTable
    except ImportError:
        raise ScanError(_NEEDS.format("Iceberg", "iceberg")) from None
    table, error = guarded(lambda: StaticTable.from_metadata(_absolute(location)))
    if table is None:
        raise ScanError(f"the Iceberg metadata file could not be opened ({error})")
    return table


def _fresh(table: Any) -> Any:
    """Reload from the catalog, because a Table object keeps the metadata it was loaded with."""
    from pyiceberg.catalog.noop import NoopCatalog

    if isinstance(table.catalog, NoopCatalog):
        return table
    fresh, error = guarded(lambda: table.catalog.load_table(table.name()))
    if fresh is None:
        raise ScanError(f"the table could not be reloaded from its catalog ({error})")
    return fresh
