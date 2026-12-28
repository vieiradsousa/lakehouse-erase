"""Typed reading of values that formats store as text: partition values, statistics and literals.

The rule throughout: text that cannot be read with certainty raises TypeMismatch, which the
scanners turn into a gap, so that it can never contribute to a clean verdict.
"""

from __future__ import annotations

import base64
import binascii
import re
import struct
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

import pyarrow as pa

from .errors import TypeMismatch
from .subject import WIDE, Value, as_decimal, coerce, parse_timestamp

CONFIRMED = "confirmed"
POSSIBLE = "possible"
NULL_TEXT = {"", "__HIVE_DEFAULT_PARTITION__", "null"}
# No time zone has ever been further than this from UTC.
_MAX_OFFSET = timedelta(hours=16)
# Relative error allowed for a decimal statistic: at least 4.5 units in the last place of a double.
_DOUBLE_ERROR = Decimal("1e-15")


def is_text(arrow_type: Any) -> bool:
    return bool(pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type))


def is_bytes(arrow_type: Any) -> bool:
    return bool(pa.types.is_binary(arrow_type) or pa.types.is_fixed_size_binary(arrow_type))


def parse_text(text: str, arrow_type: Any) -> list[Any]:
    """Typed readings of ``text``; more than one when writers disagree on the encoding."""
    t = pa.types
    if is_text(arrow_type):
        return [text]
    if t.is_integer(arrow_type) or t.is_decimal(arrow_type) or t.is_floating(arrow_type):
        try:
            number = Decimal(text.strip())
        except InvalidOperation:
            raise TypeMismatch from None
        if not number.is_finite():
            if t.is_floating(arrow_type):
                return []  # NaN and infinity cannot be an identifier
            raise TypeMismatch
        return [number]
    if t.is_date(arrow_type):
        match = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text.strip())
        try:
            if match:
                return [date(*(int(g) for g in match.groups()))]
        except ValueError:
            pass
        raise TypeMismatch
    if t.is_timestamp(arrow_type):
        return [parse_timestamp(text)]
    if is_bytes(arrow_type):
        return _binary_readings(text)
    raise TypeMismatch


def _binary_readings(text: str) -> list[bytes]:
    if "\ufffd" in text:
        raise TypeMismatch  # bytes were lost when the writer decoded them
    out = [text.encode("utf-8", "surrogatepass")]
    # delta-rs writes \u0061 for every byte, the Delta protocol describes the same form.
    unescaped = re.sub(r"\\u([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), text)
    for candidate in {text, unescaped}:
        try:
            out.append(candidate.encode("latin-1"))
        except UnicodeEncodeError:
            pass
    if re.fullmatch(r"([0-9A-Fa-f]{2})+", text):
        out.append(bytes.fromhex(text))
    if re.fullmatch(r"[A-Za-z0-9+/_-]+={0,2}", text):
        try:
            out.append(base64.b64decode(text.replace("-", "+").replace("_", "/"), validate=True))
        except binascii.Error:
            pass
    return out


def compare(value: Value, stored: Any, arrow_type: Any, statistic: bool = False) -> str | None:
    """Compare a subject value with one typed stored value.

    ``statistic`` allows for Delta statistics: timestamps are cut to milliseconds, decimals pass through doubles.
    """
    t = pa.types
    targets = coerce(value, arrow_type)
    if is_text(arrow_type) or is_bytes(arrow_type):
        if not isinstance(stored, str if is_text(arrow_type) else bytes):
            raise TypeMismatch
        return CONFIRMED if stored in targets else None
    if t.is_integer(arrow_type) or t.is_decimal(arrow_type) or t.is_floating(arrow_type):
        if isinstance(stored, bool) or not isinstance(stored, (int, float, Decimal)):
            raise TypeMismatch
        return _numbers(as_decimal(value), stored, arrow_type, statistic)
    if t.is_date(arrow_type):
        if isinstance(stored, datetime) or not isinstance(stored, date):
            raise TypeMismatch
        return CONFIRMED if stored in targets else None
    if t.is_timestamp(arrow_type) and isinstance(stored, datetime):
        return _timestamps(targets[0], stored, statistic)
    raise TypeMismatch


def _numbers(value: Decimal, stored: int | float | Decimal, arrow_type: Any, statistic: bool) -> str | None:
    if pa.types.is_floating(arrow_type):
        single = arrow_type.bit_width == 32
        return CONFIRMED if _as_float(value, single) == _as_float(stored, single) else None
    number = Decimal(str(stored))
    if number == value:
        return CONFIRMED
    if statistic and pa.types.is_decimal(arrow_type):
        # delta-rs divides the unscaled integer as a double, so the result can be off by a few units in the
        # last place and need not be the double nearest to the value.
        if WIDE.subtract(number, value).copy_abs() <= WIDE.multiply(value.copy_abs(), _DOUBLE_ERROR):
            return POSSIBLE
    return POSSIBLE if float(stored) == float(value) else None


def _as_float(number: int | float | Decimal, single: bool) -> float:
    result = float(number)
    if single:
        try:
            result = float(struct.unpack("<f", struct.pack("<f", result))[0])
        except OverflowError:
            return float("inf") if result > 0 else float("-inf")
    return result


def _timestamps(value: datetime, stored: datetime, milliseconds: bool) -> str | None:
    if value.tzinfo is None and stored.tzinfo is not None:
        raise TypeMismatch
    if value.tzinfo is not None and stored.tzinfo is None:
        # Written in the writer's session time zone, which the format does not record.
        return POSSIBLE if abs(value.replace(tzinfo=None) - stored) <= _MAX_OFFSET else None
    if value.tzinfo is not None:
        value, stored = value.astimezone(timezone.utc), stored.astimezone(timezone.utc)
    if value == stored:
        return CONFIRMED
    if milliseconds and stored.microsecond % 1000 == 0 and abs(value - stored) < timedelta(milliseconds=1):
        return POSSIBLE
    return None


def is_number(arrow_type: Any) -> bool:
    t = pa.types
    return bool(t.is_integer(arrow_type) or t.is_decimal(arrow_type) or t.is_floating(arrow_type))
