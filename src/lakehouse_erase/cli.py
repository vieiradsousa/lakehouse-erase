"""Command line. Identifiers and keys are read from files or the environment, never from arguments."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

from .errors import ScanError, guarded
from .plan import plan
from .report import CLEAN, INCOMPLETE, RESIDUE_FOUND, TOOL_VERSION, Report
from .scan import scan, verify
from .subject import Subject

EXIT_CLEAN = 0
EXIT_RESIDUE = 1
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3
EXIT_ERROR = 4
_EXIT = {CLEAN: EXIT_CLEAN, RESIDUE_FOUND: EXIT_RESIDUE, INCOMPLETE: EXIT_INCOMPLETE}
KEY_ENV = "LAKEHOUSE_ERASE_KEY"

_TYPES: dict[str, Any] = {
    "string": str,
    "int": int,
    "uuid": UUID,
    "decimal": Decimal,
    "date": date.fromisoformat,
    "timestamp": datetime.fromisoformat,
    "hex": bytes.fromhex,
}


class _Usage(Exception):
    pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lakehouse-erase",
        description="Find where a data subject's identifiers survive in Iceberg and Delta tables. Read-only.",
        epilog="Exit codes: 0 clean (or plan written), 1 residue found, 2 usage error, 3 incomplete scan, "
        "4 the command could not run.",
    )
    parser.add_argument("--version", action="version", version=TOOL_VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("scan", "search a table"), ("verify", "search again after clean-up")):
        p = commands.add_parser(name, help=text)
        where = p.add_mutually_exclusive_group(required=True)
        where.add_argument("--delta", metavar="PATH", help="path of a Delta table")
        where.add_argument("--iceberg-metadata", metavar="PATH", help="path of the current *.metadata.json file")
        where.add_argument("--iceberg-table", metavar="NAME", help="table name in a pyiceberg catalog")
        p.add_argument("--catalog", default="default", help="pyiceberg catalog name (default: default)")
        p.add_argument(
            "--catalog-property", action="append", default=[], metavar="KEY=VALUE", help="pyiceberg property"
        )
        p.add_argument(
            "--subject-file", required=True, metavar="FILE", help="JSON with the identifiers, or - for stdin"
        )
        p.add_argument("--key-file", metavar="FILE", help=f"file with the HMAC key; otherwise ${KEY_ENV} is used")
        _output(p)
    p = commands.add_parser("plan", help="turn a JSON report into clean-up steps")
    p.add_argument("report", metavar="REPORT", help="JSON report from scan or verify, or - for stdin")
    _output(p)
    return parser


def _output(p: argparse.ArgumentParser) -> None:
    p.add_argument("--format", choices=("json", "markdown"), default="json")
    p.add_argument("--output", metavar="FILE", help="write here instead of standard output")


def _read(path: str) -> bytes:
    data, error = guarded(lambda: sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes())
    if data is None:
        raise _Usage(f"an input file could not be read ({error})")
    return data


def _key(args: argparse.Namespace) -> bytes:
    if args.key_file:
        return _read(args.key_file).rstrip(b"\r\n")
    value = os.environ.get(KEY_ENV)
    if not value:
        raise _Usage(f"no HMAC key: use --key-file or set {KEY_ENV}")
    return value.encode()


def _value(raw: Any) -> Any:
    if isinstance(raw, dict):
        return _TYPES[raw["type"]](raw["value"])
    return raw


def load_subject(data: bytes) -> Subject:
    """Parse ``{"columns": {"user_id": [42], "uid": [{"type": "uuid", "value": "..."}]}}``."""

    def parse() -> Subject:
        doc = json.loads(data)
        if set(doc) != {"columns"}:
            raise ValueError
        columns = {}
        for name, raw in doc["columns"].items():
            columns[name] = [_value(v) for v in (raw if isinstance(raw, list) else [raw])]
        return Subject(columns)

    subject, error = guarded(parse)
    if subject is None:
        raise _Usage(f"the subject file is not valid ({error}); see the README for its format")
    return subject


def _table(args: argparse.Namespace) -> Any:
    if args.delta or args.iceberg_metadata:
        return args.delta or args.iceberg_metadata
    try:
        from pyiceberg.catalog import load_catalog
    except ImportError:
        raise ScanError("Iceberg tables need: pip install 'lakehouse-erase[iceberg]'") from None
    if any("=" not in p for p in args.catalog_property):
        raise _Usage("--catalog-property needs KEY=VALUE")
    properties = dict(p.split("=", 1) for p in args.catalog_property)
    table, error = guarded(lambda: load_catalog(args.catalog, **properties).load_table(args.iceberg_table))
    if table is None:
        raise ScanError(f"the table could not be loaded from the catalog ({error})")
    return table


def _run(args: argparse.Namespace) -> int:
    result: Any
    if args.command == "plan":
        data = _read(args.report)
        report, error = guarded(lambda: Report.from_dict(json.loads(data)))
        if report is None:
            raise _Usage(f"the report file is not valid ({error})")
        result, code = plan(report), EXIT_CLEAN
    else:
        key = _key(args)
        if len(key) < 16:
            raise _Usage("the HMAC key must be at least 16 bytes")
        subject = load_subject(_read(args.subject_file))
        if args.iceberg_metadata and not args.iceberg_metadata.endswith((".metadata.json", ".metadata.json.gz")):
            raise _Usage("--iceberg-metadata needs a *.metadata.json file")
        result = (verify if args.command == "verify" else scan)(_table(args), subject, key=key)
        code = _EXIT[result.verdict]
    text = result.to_markdown() if args.format == "markdown" else result.to_json()
    if args.output:
        _, error = guarded(lambda: Path(args.output).write_text(text, encoding="utf-8"))
        if error:
            raise ScanError(f"the output file could not be written ({error})")
    else:
        sys.stdout.write(text)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    code, message = EXIT_ERROR, ""
    try:
        return _run(args)
    except _Usage as exc:
        code, message = EXIT_USAGE, str(exc)
    except ScanError as exc:
        message = str(exc)
    except Exception as exc:  # the text of unexpected errors may quote paths or values
        message = f"unexpected error ({type(exc).__name__})"
    print(f"lakehouse-erase: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
