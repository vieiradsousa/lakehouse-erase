"""The data subject: typed identifier values per column, and how each value compares to stored types."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Context, Decimal
from typing import Any
from uuid import UUID

import pyarrow as pa

from .errors import TypeMismatch

# The default context would round decimals of more than 28 digits.
WIDE = Context(prec=400)

Value = str | int | UUID | bytes | Decimal | date | datetime

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_INT_RE = re.compile(r"-?[0-9]+")


class Subject:
    """Identifiers of one data subject.

    ``columns`` maps a column name (dotted for struct fields) to one value or a sequence of values.
    A match on any value of any column counts: columns are combined with OR.
    """

    __slots__ = ("_columns",)

    def __init__(self, columns: Mapping[str, Value | Sequence[Value]]) -> None:
        if not isinstance(columns, Mapping) or not columns:
            raise ValueError("Subject needs at least one column")
        cleaned: dict[str, tuple[Value, ...]] = {}
        for name, raw in columns.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Subject column names must be non-empty strings")
            values = tuple(raw) if isinstance(raw, (list, tuple, set, frozenset)) else (raw,)
            if not values:
                raise ValueError("every Subject column needs at least one value")
            unique: dict[tuple[str, str], Value] = {}
            for value in values:
                _check(value)
                unique[(type(value).__name__, canonical(value))] = value
            cleaned[name] = tuple(unique[k] for k in sorted(unique))
        self._columns = dict(sorted(cleaned.items()))

    @property
    def columns(self) -> dict[str, tuple[Value, ...]]:
        return dict(self._columns)

    def __repr__(self) -> str:
        counts = ", ".join(f"{name}: {len(v)} value(s)" for name, v in self._columns.items())
        return f"Subject(<redacted> {counts})"


def _check(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (str, int, UUID, bytes, Decimal, date)):
        raise TypeError(f"unsupported Subject value type: {type(value).__name__}")
    if value == "" or value == b"":
        raise ValueError("empty Subject values are not allowed")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError("Subject decimals must be finite")


def canonical(value: Value) -> str:
    """One text form per value, used as HMAC input."""
    if isinstance(value, bytes):
        return "0x" + value.hex()
    if isinstance(value, datetime):
        return _utc(value).isoformat() if value.tzinfo else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


def _uuid_forms(value: UUID) -> list[str]:
    text = str(value)
    return [text, text.upper(), value.hex, value.hex.upper()]


def text_forms(value: Value) -> list[str]:
    """Every textual spelling looked for in strings, paths, predicates and JSON."""
    if isinstance(value, str):
        forms = [value, unicodedata.normalize("NFC", value), unicodedata.normalize("NFD", value)]
        if _UUID_RE.fullmatch(value):
            forms += _uuid_forms(UUID(value))
    elif isinstance(value, UUID):
        forms = _uuid_forms(value)
    elif isinstance(value, Decimal):
        forms = [str(value), format(value, "f")]
    elif isinstance(value, datetime):
        base = _utc(value).replace(tzinfo=None) if value.tzinfo else value
        forms = []
        for sep in ("T", " "):
            plain = base.isoformat(sep)
            millis = base.isoformat(sep, "milliseconds") if base.microsecond % 1000 == 0 else plain
            micros = base.isoformat(sep, "microseconds")
            for text in (plain, millis, micros):
                forms += [text, text + "Z", text + "+00:00"]
    elif isinstance(value, bytes):
        forms = [value.hex(), value.hex().upper()]
        try:
            forms.append(value.decode("utf-8"))
        except UnicodeDecodeError:
            pass
    else:
        forms = [value.isoformat() if isinstance(value, date) else str(value)]
    return list(dict.fromkeys(forms))


def is_numeric(value: Value) -> bool:
    return isinstance(value, (int, Decimal)) or (isinstance(value, str) and bool(_INT_RE.fullmatch(value)))


_NUMBER_RE = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)")
_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d\d)-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d)(?:\.(\d{1,9}))?)?)?\s*(Z|UTC|[+-]\d\d:?\d\d)?"
)


def as_decimal(value: Value) -> Decimal:
    """Numeric meaning of a value."""
    if isinstance(value, (int, Decimal)):
        return Decimal(value)
    if isinstance(value, str) and _NUMBER_RE.fullmatch(value):
        return Decimal(value)
    raise TypeMismatch


def parse_timestamp(text: str) -> datetime:
    match = _TIMESTAMP_RE.fullmatch(text.strip())
    if match is None:
        raise TypeMismatch
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    nanos = (fraction or "").ljust(9, "0")
    if nanos[6:] != "000":
        raise TypeMismatch  # finer than Python can represent
    tz = None
    if zone in ("Z", "UTC"):
        tz = timezone.utc
    elif zone:
        offset = timedelta(hours=int(zone[1:3]), minutes=int(zone[-2:]))
        tz = timezone(-offset if zone[0] == "-" else offset)
    try:
        parts = (int(year), int(month), int(day), int(hour or 0), int(minute or 0), int(second or 0))
        return datetime(*parts, int(nanos[:6]), tzinfo=tz)
    except ValueError:
        pass
    raise TypeMismatch


def coerce(value: Value, arrow_type: Any) -> list[Any]:
    """Values of ``arrow_type`` that represent ``value``; [] when the type provably cannot hold it.

    Raises TypeMismatch when no meaningful comparison exists, which the scanner reports as a gap.
    """
    t = pa.types
    if t.is_string(arrow_type) or t.is_large_string(arrow_type):
        if isinstance(value, bytes):
            try:
                return [value.decode("utf-8")]
            except UnicodeDecodeError:
                raise TypeMismatch from None
        return text_forms(value)
    if t.is_integer(arrow_type):
        number = as_decimal(value)
        signed = t.is_signed_integer(arrow_type)
        bits = arrow_type.bit_width
        low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
        return [int(number)] if number == number.to_integral_value() and low <= number <= high else []
    if t.is_decimal(arrow_type):
        sign, digits, exponent = as_decimal(value).normalize(WIDE).as_tuple()
        assert isinstance(exponent, int)
        if -exponent > arrow_type.scale or len(digits) + exponent > arrow_type.precision - arrow_type.scale:
            return []
        padded = (*digits, *([0] * (exponent + arrow_type.scale)))
        return [Decimal((sign, padded, -arrow_type.scale))]
    if t.is_floating(arrow_type):
        return [float(as_decimal(value))]
    if t.is_binary(arrow_type) or t.is_large_binary(arrow_type) or t.is_fixed_size_binary(arrow_type):
        raw = _as_bytes(value, arrow_type)
        fixed = arrow_type.byte_width if t.is_fixed_size_binary(arrow_type) else None
        return [b for b in raw if fixed is None or len(b) == fixed]
    if t.is_date(arrow_type):
        if isinstance(value, str):
            try:
                return [date.fromisoformat(value)]
            except ValueError:
                raise TypeMismatch from None
        if isinstance(value, date) and not isinstance(value, datetime):
            return [value]
    if t.is_timestamp(arrow_type) and isinstance(value, (str, datetime)):
        value = parse_timestamp(value) if isinstance(value, str) else value
        if (value.tzinfo is None) == (arrow_type.tz is None):
            return [_utc(value) if value.tzinfo else value]
    raise TypeMismatch


def _as_bytes(value: Value, arrow_type: Any) -> list[bytes]:
    if isinstance(value, bytes):
        return [value]
    if isinstance(value, UUID):
        return [value.bytes] + [f.encode() for f in _uuid_forms(value)]
    if isinstance(value, str):
        out = [value.encode("utf-8")]
        if _UUID_RE.fullmatch(value):
            out.append(UUID(value).bytes)
        elif pa.types.is_fixed_size_binary(arrow_type) and arrow_type.byte_width == 16:
            raise TypeMismatch
        return out
    raise TypeMismatch
