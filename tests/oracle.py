"""Brute-force search of a table directory for one value. Shares no code with lakehouse_erase.

It knows nothing about table formats: it looks for the value, its spellings, its byte encodings and its
truncated prefixes in every path, every Parquet cell, every text file and every (uncompressed) Avro file.
"""

import base64
import json
import re
import struct
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote, quote_plus, unquote, unquote_plus

import pyarrow.parquet as pq

EPOCH = datetime(1970, 1, 1)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")


class Oracle:
    def __init__(self, value, scale=0, prefixes=()):
        self.value = value
        self.texts: set[str] = set()
        self.raw: set[bytes] = set()
        self.numbers: list[Decimal] = []
        if isinstance(value, str):
            self.texts.add(value)
            self.texts |= {value[:n] for n in (16, 32, 64, *prefixes) if n < len(value)}
            self.raw |= {t.encode() for t in self.texts}
            self.raw |= {(t[:-1] + chr(ord(t[-1]) + 1)).encode() for t in self.texts if t != value}
        elif isinstance(value, bytes):
            encoded = base64.b64encode(value).decode()
            self.texts |= {encoded, value.hex(), *("".join(f"\\u{b:{form}}" for b in value) for form in ("04x", "04X"))}
            self.raw.add(value)
        elif isinstance(value, datetime):
            utc = value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value
            for sep in "T ":
                # Delta statistics stop at milliseconds.
                self.texts |= {utc.isoformat(sep, "milliseconds"), utc.isoformat(sep, "seconds") + "Z"}
            self.raw |= integers((utc - EPOCH) // timedelta(microseconds=1), 8)
        elif isinstance(value, date):
            self.texts.add(value.isoformat())
            self.raw |= integers((value - EPOCH.date()).days, 4)
        elif isinstance(value, float):
            self.numbers.append(Decimal(repr(value)))
            self.raw.add(struct.pack("<d", value))
        elif isinstance(value, Decimal):
            self.numbers.append(value)
            unscaled = int(value.scaleb(scale))
            self.raw.add(unscaled.to_bytes((unscaled.bit_length() + 8) // 8, "big", signed=True))
        else:
            self.numbers.append(Decimal(value))
            self.raw |= integers(value, 8)
            for width in prefixes:
                self.numbers.append(Decimal(value - value % width))
                self.raw |= integers(value - value % width, 8)

    def find(self, root: Path) -> list[str]:
        out = []
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root).as_posix()
            if any(self.in_text(form, name=True) for form in {name, unquote(name), unquote_plus(name)}):
                out.append(f"path: {name}")
            if path.is_file() and self.in_file(path):
                out.append(f"content: {name}")
        return out

    def in_file(self, path: Path) -> bool:
        if path.name.endswith(".parquet"):
            file = pq.ParquetFile(path)
            footer = file.metadata.metadata or {}
            if any(self.in_text(v.decode("utf-8", "replace")) for v in footer.values()):
                return True
            return any(self.in_cell(row, "_delta_log" in path.parts) for row in file.read().to_pylist())
        data = path.read_bytes()
        if data[:4] == b"Obj\x01":
            assert b"avro.codec\x08null" in data or b"avro.codec" not in data, "Avro must not be compressed"
            return any(raw in data for raw in self.raw) or self.in_text(data.decode("latin-1"))
        if data[:4] == b"PFA1" or path.suffix == ".bin":
            return self.in_text(data.decode("latin-1"))
        text = data.decode()
        return self.in_text(text) or any(self.in_json(json.loads(line)) for line in lines(text))

    def in_cell(self, cell, log: bool) -> bool:
        if isinstance(cell, dict):
            return any(self.in_cell(x, log) for x in cell.values())
        if isinstance(cell, (list, tuple)):
            return any(self.in_cell(x, log) for x in cell)
        if log and isinstance(cell, str):
            if self.in_text(cell):
                return True
            return cell[:1] in ("{", "[") and self.in_json(json.loads(cell))
        if isinstance(cell, bool) or cell is None:
            return False
        if isinstance(cell, (int, float, Decimal)) and self.numbers:
            return any(near(Decimal(str(cell)), n) if log else Decimal(str(cell)) == n for n in self.numbers)
        return type(cell) is type(self.value) and cell == self.value

    def in_json(self, node) -> bool:
        if isinstance(node, dict):
            return any(self.in_text(k) or self.in_json(v) for k, v in node.items())
        if isinstance(node, list):
            return any(self.in_json(x) for x in node)
        if isinstance(node, str):
            if any(self.in_text(form) for form in {node, unquote(node), unquote_plus(node), node.replace("''", "'")}):
                return True
            return node[:1] in ("{", "[") and self.in_json(json.loads(node))
        return False

    def in_text(self, text: str, name: bool = False) -> bool:
        if any(form in text for t in self.texts for form in {t, quote(t, safe=""), quote_plus(t), json.dumps(t)[1:-1]}):
            return True
        if not self.numbers:
            return False
        if name:
            text = text.replace("=", " ").replace("/", " ").replace(".parquet", " ")
        return any(near(Decimal(m.group()), n) for m in NUMBER.finditer(text) for n in self.numbers)


def lines(text: str) -> list[str]:
    try:
        json.loads(text)
    except ValueError:
        return [line for line in text.splitlines() if line.strip()]
    return [text]


def near(found: Decimal, wanted: Decimal) -> bool:
    """Statistics and predicates can have passed through a double."""
    return found == wanted or abs(float(found) - float(wanted)) <= abs(float(wanted)) * 6e-16


def integers(value: int, size: int) -> set[bytes]:
    """Iceberg single-value bytes and the Avro variable-length encoding."""
    zigzag, out = (value << 1) ^ (value >> 63), bytearray()
    while zigzag > 127:
        out.append(zigzag & 127 | 128)
        zigzag >>= 7
    out.append(zigzag)
    # Two or three bytes occur by chance. A partition value that short is also in the paths, as text.
    # Avro writes the length (doubled) before the bytes of a bound, which makes chance matches rarer still.
    bound = bytes([2 * size]) + value.to_bytes(size, "little", signed=True)
    return {bound, *([bytes(out)] if len(out) > 3 else [])}
