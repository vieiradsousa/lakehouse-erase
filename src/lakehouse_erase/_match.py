"""Matching of stored scalars, bounds, paths and free text against a Subject, plus redaction."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable, Iterable, Iterator
from decimal import Decimal
from typing import Any, NamedTuple
from urllib.parse import unquote, unquote_plus

import pyarrow as pa
import pyarrow.compute as pc

from ._typed import CONFIRMED, NULL_TEXT, POSSIBLE, compare, is_bytes, is_text, parse_text
from .errors import TypeMismatch
from .subject import WIDE, Subject, Value, as_decimal, canonical, coerce, is_numeric, text_forms

# Shorter values cannot be told apart from ordinary text, so free text ignores them.
MIN_FREE_TEXT = 4
# Long numbers (account ids, phone numbers) are looked for in free text, but only as possible matches,
# because a size or counter could have the same digits.
MIN_FREE_NUMBER = 7
# A stored bound that is a prefix of the identifier counts from this length even if no known
# truncation setting explains it, because the setting may have changed since the bound was written.
MIN_PREFIX = 4

Path = tuple[str, ...]


class Hit(NamedTuple):
    column: str
    value_ref: str
    confidence: str


class Match(NamedTuple):
    """Hits, and whether every stored value involved could be interpreted."""

    hits: list[Hit]
    certain: bool = True


class Segment(NamedTuple):
    """Meaning of ``name=value`` in a path. ``width`` is set for a truncate transform."""

    column: str
    arrow_type: Any
    width: int | None = None


def make_hmac(key: bytes, domain: str, text: str) -> str:
    return hmac.new(key, domain.encode() + b"\0" + text.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()


def check_key(key: bytes) -> bytes:
    if not isinstance(key, (bytes, bytearray)):
        raise TypeError("key must be bytes")
    if len(key) < 16:
        raise ValueError("key must be at least 16 bytes (32 random bytes recommended)")
    return bytes(key)


def file_ref(key: bytes, path: str) -> str:
    """HMAC reference used for ``path`` in reports.

    ``path`` is relative to the table location (forward slashes, as stored on disk), or the full
    location for files outside it. Lets a key holder map a finding back to a real file.
    """
    return make_hmac(check_key(key), "path", path)


class Matcher:
    def __init__(self, subject: Subject, key: bytes) -> None:
        self.key = check_key(key)
        self.subject = subject
        self.values: dict[str, list[tuple[Value, str, list[str]]]] = {
            column: [(v, make_hmac(self.key, "value", canonical(v)), text_forms(v)) for v in values]
            for column, values in subject.columns.items()
        }
        # Lower-cased names under which each declared column is stored (renames, physical names).
        self.names: dict[str, set[Path]] = {
            c: {(c.casefold(),), tuple(c.casefold().split("."))} for c in subject.columns
        }
        # Every type each column has had (None if not supported), and the partition fields made from it.
        self.types: dict[str, list[Any]] = {c: [] for c in subject.columns}
        self.segments: dict[str, set[Segment]] = {}
        self.lossy_segments: set[str] = set()
        # Lower-cased names of all columns and partition fields of the table, declared or not.
        self.known_names: set[str] = set()

    def add_type(self, column: str, arrow_type: Any) -> None:
        if arrow_type not in self.types[column]:
            self.types[column].append(arrow_type)

    # ---- typed values ----

    def array(self, column: str, data: Any) -> list[tuple[str, Any]]:
        """Return (value_ref, row index array) for each identifier present in an Arrow array."""
        data = _simplify(data)
        wanted: list[tuple[str, list[Any]]] = [(ref, coerce(value, data.type)) for value, ref, _ in self.values[column]]
        flat = [x for _, xs in wanted for x in xs]
        if not flat:
            return []
        mask = pc.is_in(data, value_set=_value_set(flat, data.type))
        rows = pc.indices_nonzero(mask)
        if len(rows) == 0:
            return []
        subset = data.take(rows)
        out = []
        for ref, xs in wanted:
            if xs:
                found = pc.indices_nonzero(pc.is_in(subset, value_set=_value_set(xs, data.type)))
                if len(found):
                    out.append((ref, rows.take(found)))
        return out

    def typed(self, column: str, stored: Any, arrow_type: Any) -> list[Hit]:
        """Exact comparison of one stored scalar (raw ints for dates and timestamps)."""
        return [
            Hit(column, ref, CONFIRMED)
            for value, ref, _ in self.values[column]
            if stored in _raw(coerce(value, arrow_type), arrow_type)
        ]

    def bound(self, column: str, stored: Any, arrow_type: Any, upper: bool, lengths: Iterable[int]) -> list[Hit]:
        """Compare a min/max statistic, allowing for prefix truncation of strings and binaries."""
        if not isinstance(stored, (str, bytes)):
            return self.typed(column, stored, arrow_type)
        known = set(lengths)
        hits = []
        for value, ref, _ in self.values[column]:
            verdicts = {_bound_match(stored, c, upper, known) for c in coerce(value, arrow_type)}
            best = CONFIRMED if CONFIRMED in verdicts else POSSIBLE if POSSIBLE in verdicts else None
            if best:
                hits.append(Hit(column, ref, best))
        return hits

    def stored(self, column: str, stored: Any) -> Match:
        """Compare a partition value, given as text or as a Python value, using the column's types."""
        if stored is None or (isinstance(stored, str) and stored in NULL_TEXT and not self._is_text(column)):
            return Match([])
        return self._by_type(column, stored, lambda value, item, t: compare(value, item, t))

    def stat(self, column: str, stored: Any, upper: bool, lengths: Iterable[int]) -> Match:
        """Compare a Delta min/max statistic, which can be truncated or rounded."""
        if stored is None:
            return Match([])
        known = set(lengths)

        def one(value: Value, item: Any, t: Any) -> str | None:
            if not is_text(t) and not is_bytes(t):
                return compare(value, item, t, statistic=True)
            found = {_bound_match(item, form, upper, known) for form in coerce(value, t)}
            return _best(found)

        return self._by_type(column, stored, one)

    def _is_text(self, column: str) -> bool:
        return any(t is not None and is_text(t) for t in self.types[column])

    def _by_type(self, column: str, stored: Any, one: Callable[[Value, Any, Any], str | None]) -> Match:
        """Try every type the column has had. Certain if one reading worked and every value is comparable."""
        found: dict[str, set[str | None]] = {}
        readable, comparable = False, bool(self.types[column])
        for t in self.types[column]:
            if t is None:
                comparable = False
                continue
            try:
                readings = parse_text(stored, t) if isinstance(stored, str) else [stored]
            except TypeMismatch:
                continue
            readable = True
            for value, ref, _ in self.values[column]:
                for reading in readings:
                    try:
                        found.setdefault(ref, set()).add(one(value, reading, t))
                    except TypeMismatch:
                        comparable = False
        hits = [Hit(column, ref, best) for ref, seen in found.items() if (best := _best(seen))]
        return Match(hits, readable and comparable)

    # ---- text ----

    def text(self, text: str) -> list[Hit]:
        """Find identifiers in a path, predicate or other string."""
        variants = _variants(text)
        hits = []
        for column, values in self.values.items():
            names = {".".join(p) for p in self.names[column]} | {p[-1] for p in self.names[column]}
            for value, ref, forms in values:
                found = {self._text_one(v, names, value, forms) for v in variants}
                if CONFIRMED in found:
                    hits.append(Hit(column, ref, CONFIRMED))
                elif POSSIBLE in found:
                    hits.append(Hit(column, ref, POSSIBLE))
        return hits

    def path(self, path: str) -> Match:
        """Search a path: free text, and ``name=value`` parts read with the type of the partition field."""
        hits, certain = self.text(path), True
        for part in path.split("/"):
            name, eq, raw = part.partition("=")
            if eq:
                match = self.segment(name, raw)
                hits += match.hits
                certain &= match.certain
        return Match(hits, certain)

    def table_path(self, path: str) -> Match:
        """Search a path below the table location, where an unknown ``name=`` could be a forgotten partition field."""
        found = self.path(path)
        names = [part.partition("=")[0] for part in path.split("/") if "=" in part]
        return Match(found.hits, found.certain and all(name_keys(n) & self.known_names for n in names))

    def segment(self, name: str, raw: str) -> Match:
        """Read one ``name=value`` part of a path or of an Iceberg partition summary."""
        keys = name_keys(name)
        meanings = {m for key in keys for m in self.segments.get(key, ())}
        if not meanings and not keys & self.lossy_segments:
            for column, paths in self.names.items():
                if any(".".join(p) in keys for p in paths):
                    meanings |= {Segment(column, t) for t in self.types[column]}
        texts = list(dict.fromkeys([unquote(raw), unquote_plus(raw), unquote(unquote(raw))]))
        hits: list[Hit] = []
        columns: dict[str, bool] = {}
        for column, t, width in meanings:
            columns.setdefault(column, False)
            if t is None:
                continue
            for text in texts:
                try:
                    readings = parse_text(text, t)
                except TypeMismatch:
                    if text in NULL_TEXT:
                        columns[column] = True
                    continue
                columns[column] = True
                for value, ref, _ in self.values[column]:
                    for reading in readings:
                        try:
                            if width is None:
                                best = compare(value, reading, t)
                            else:
                                cut = [truncate(x, width, t) for x in coerce(value, t)]
                                best = POSSIBLE if reading in cut else None
                        except TypeMismatch:
                            return Match(hits, False)
                        if best:
                            hits.append(Hit(column, ref, best))
        return Match(hits, all(columns.values()))

    def predicate(self, text: str) -> Match:
        """Search a recorded SQL predicate, comparing its literals by type."""
        hits, certain = self.text(text), True
        literals = _literals(text)
        for column, paths in self.names.items():
            names = {".".join(p) for p in paths} | {p[-1] for p in paths}
            if not any(_mentions(text, n) for n in names):
                continue
            in_list: dict[int, bool] = {}  # by position of the parenthesis
            for start, end, literal, open_at in literals:
                before = text[max(0, start - _CONTEXT) : start].rstrip()
                before = re.sub(r"(\w+\s*\(\s*)+$", "", before).rstrip("( ")
                for at in open_at:
                    if at not in in_list:
                        head = text[max(0, at - _CONTEXT) : at].rstrip()
                        in_list[at] = any(_compared_with(head, n, r"(NOT\s+)?IN$") for n in names)
                compared = any(in_list[at] for at in open_at) or any(_compared_with(before, n) for n in names)
                match = self._by_type(column, literal, lambda value, item, t: compare(value, item, t))
                for hit in match.hits:
                    hits.append(hit if compared else hit._replace(confidence=POSSIBLE))
                if compared and not match.certain:
                    certain = False
                if literal.lstrip("-").isdigit() and re.match(r"::decimal", text[end:]):
                    # deltalake 1.6 records the unscaled integer: 90210042.00 as '9021004200'::decimal(12, 2)
                    for t in self.types[column]:
                        if t is not None and pa.types.is_decimal(t):
                            scaled = Decimal(literal).scaleb(-t.scale, WIDE)
                            found = self._by_type(column, scaled, lambda value, item, t: compare(value, item, t))
                            hits += [hit._replace(confidence=POSSIBLE) for hit in found.hits]
                # email LIKE 'alice@%' holds a part of the identifier
                prefix = literal.split("%")[0]
                if "%" in literal and len(prefix) >= MIN_PREFIX:
                    for _, ref, forms in self.values[column]:
                        if any(f.startswith(prefix) for f in forms):
                            hits.append(Hit(column, ref, POSSIBLE))
        return Match(hits, certain)

    def _text_one(self, text: str, names: set[str], value: Value, forms: list[str]) -> str | None:
        best = None
        for form in forms:
            # name=value path segments, "name = 5", name:"5", CAST(name AS ..) = 5
            for start, end in _occurrences(text, form):
                before = text[max(0, start - _CONTEXT) : start]
                if re.match(r"\w|\.\d", text[end : end + 2]):
                    continue
                lead = before.rstrip("'\" (")
                operator = re.search(r"(<=>|==?|:)$", lead)
                if operator:
                    left = lead[: operator.start()][-300:].casefold()
                    if any(_ends_with_name(left, n) for n in names):
                        return CONFIRMED
                    if any(_ends_with_name(left, n + "_trunc") for n in names):
                        best = POSSIBLE
            if len(form) >= MIN_FREE_TEXT and not is_numeric(value):
                for start, end in _occurrences(text, form):
                    around = text[max(start - 1, 0) : start] + text[end : end + 1]
                    if any(c.isalnum() for c in around):
                        continue
                    if any(c in "_.@+-" for c in around):
                        best = POSSIBLE
                    else:
                        return CONFIRMED
                continue
            pattern = rf"(?<![\w.#-]){re.escape(form)}(?![\w-]|\.\d)"
            if form in text and re.search(pattern, text):
                if len(form) >= MIN_FREE_NUMBER:
                    best = POSSIBLE
                if any(_mentions(text, n) for n in names):
                    in_list = r"(#\d+L?)?[`\"')\s]*\s(NOT\s+)?IN\s*\(?[^()]*" + pattern
                    if any(re.search(re.escape(n) + in_list, text, re.I) for n in names):
                        return CONFIRMED
                    best = POSSIBLE
        # Truncated partition directory: email_trunc=alic
        for part in text.split("/") if "_trunc" in text else ():
            pieces = part.split("=")
            for i, piece in enumerate(pieces[:-1]):
                name, found, width = piece.rpartition("_trunc")
                if not found or not re.fullmatch(r"(\[\d+\])?", width) or name.split(".")[-1].casefold() not in names:
                    continue
                prefix = "=".join(pieces[i + 1 :])
                if prefix and any(f.startswith(prefix) for f in forms):
                    best = best or POSSIBLE
        return best

    def json(self, node: Any, default_kind: str = "") -> Match:
        """Search all keys, strings, numbers and column-named scalars of a decoded JSON document."""
        hits: list[Hit] = []
        certain = True
        leaf_names = {c: {p[-1] for p in paths} for c, paths in self.names.items()}
        for key, value, kind in _walk(node, None, default_kind):
            if isinstance(value, str):
                match = self.predicate(value) if kind == "predicate" else Match(self.text(value))
                if key is None and value.startswith("partitions."):
                    # Iceberg snapshot summaries: partitions.email=a%40b/day=2024-01-01
                    match = self.path(value[len("partitions.") :])
                elif kind == "path":
                    match = self.path(value)
                hits += match.hits
                certain &= match.certain
            elif not isinstance(value, bool):
                hits += self._unnamed_number(value)
            if key is not None and not isinstance(value, bool):
                for column, names in leaf_names.items():
                    if key.casefold() in names:
                        hits += [
                            Hit(column, ref, CONFIRMED)
                            for v, ref, forms in self.values[column]
                            if str(value) in forms or _number_match(value, v)
                        ]
                        if self.types[column]:
                            match = self.stored(column, value)
                            hits += match.hits
                            certain &= match.certain or kind != "default"
        return Match(hits, certain)

    def _unnamed_number(self, stored: Any) -> list[Hit]:
        if len(str(stored).lstrip("-")) < MIN_FREE_NUMBER:
            return []
        return [
            Hit(column, ref, POSSIBLE)
            for column, values in self.values.items()
            for value, ref, _ in values
            if _number_match(stored, value)
        ]

    # ---- redaction ----

    def redact_path(self, path: str) -> str:
        """Keep only path parts that are known not to carry data; HMAC everything else."""
        parts = [p for p in path.split("/") if p]
        out = []
        for i, part in enumerate(parts):
            name, eq, value = part.partition("=")
            if eq:
                shown = name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name) and not self.text(name) else "?"
                out.append(f"{shown}=<hmac:{make_hmac(self.key, 'value', unquote_plus(value))[:16]}>")
            elif part in _SAFE_DIRS or (i == len(parts) - 1 and self._safe_file(part)):
                out.append(part)
            else:
                out.append(f"<hmac:{make_hmac(self.key, 'segment', part)[:16]}>")
        return "/".join(out)

    def _safe_file(self, name: str) -> bool:
        if name in _SAFE_FILES:
            return True
        if not _WRITER_NAME.fullmatch(name):
            return False
        lowered = name.casefold()
        tokens = re.split(r"[-_.]", lowered)
        forms = [f.casefold() for vs in self.values.values() for _, _, fs in vs for f in fs]
        return not any(f in tokens or (len(f) >= MIN_FREE_TEXT and f in lowered) for f in forms)


_SAFE_DIRS = {"data", "metadata", "_delta_log", "_change_data", "_sidecars", "_staged_commits"}
_SAFE_FILES = {"_last_checkpoint", "_SUCCESS", "version-hint.text"}
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_EXT = r"(\.(snappy|zstd|gzip|gz|lz4|brotli))?\.parquet"
# Names that pyiceberg, Iceberg on Spark and Flink, delta-rs and Delta on Spark generate. The numbers in
# them are short counters or zero-padded versions, so they cannot be somebody's phone number or birth date.
_WRITER_NAME = re.compile(
    rf"\d{{5}}-\d{{1,6}}-{_UUID}(-\d{{5}})?(-deletes)?({_EXT}|\.puffin)"
    rf"|{_UUID}(-deletes)?({_EXT}|\.puffin)"
    rf"|(part|cdc)-\d{{5}}-{_UUID}([-.]c\d{{3}})?{_EXT}"
    rf"|{_UUID}-m\d{{1,5}}\.avro"
    rf"|snap-\d{{16,19}}-\d{{1,3}}-{_UUID}\.avro"
    rf"|(\d{{5}}-{_UUID}|v\d{{1,5}})(\.gz)?\.metadata\.json(\.gz)?"
    rf"|0{{10}}\d{{10}}\.(json|crc|checkpoint\.parquet|0{{10}}\d{{10}}\.compacted\.json)"
    rf"|0{{10}}\d{{10}}\.checkpoint\.({_UUID}\.(parquet|json)|\d{{10}}\.\d{{10}}\.parquet)"
    rf"|deletion_vector_{_UUID}\.bin"
)


def name_keys(name: str) -> set[str]:
    """Readings of a directory name: Iceberg writes a space as ``+`` or ``%20``, Delta keeps a literal ``+``."""
    return {name.casefold(), unquote(name).casefold(), unquote_plus(name).casefold()}


def _simplify(data: Any) -> Any:
    if isinstance(data.type, pa.BaseExtensionType):
        data = data.storage if isinstance(data, pa.Array) else data.cast(data.type.storage_type)
    if pa.types.is_dictionary(data.type):
        data = data.cast(data.type.value_type)
    name = str(data.type)
    if name == "string_view":
        data = data.cast(pa.large_string())
    elif name == "binary_view":
        data = data.cast(pa.large_binary())
    return data


def _value_set(values: list[Any], arrow_type: Any) -> Any:
    try:
        return pa.array(values, type=arrow_type)
    except (pa.ArrowException, OverflowError, ValueError):
        failed = True
    if failed:
        raise TypeMismatch
    return None


def _raw(values: list[Any], arrow_type: Any) -> list[Any]:
    if not values:
        return []
    if pa.types.is_date(arrow_type):
        return list(_value_set(values, pa.date32()).cast(pa.int32()).to_pylist())
    if pa.types.is_timestamp(arrow_type):
        return list(_value_set(values, arrow_type).cast(pa.int64()).to_pylist())
    if pa.types.is_floating(arrow_type):
        return list(_value_set(values, arrow_type).to_pylist())
    return values


def _bound_match(bound: Any, value: Any, upper: bool, known: set[int]) -> str | None:
    if type(bound) is not type(value):
        return None
    if bound == value:
        # At exactly the truncation length the bound may be a cut-off longer value of someone else.
        return POSSIBLE if len(value) in known else CONFIRMED
    n = len(bound)
    if n == 0:
        return None
    if n < len(value) and (n >= MIN_PREFIX or n in known):
        if value[:n] == bound:
            return POSSIBLE
        # Iceberg and delta-rs round an upper bound up by incrementing its last character.
        if upper and value[: n - 1] == bound[:-1] and _is_next(value[n - 1 : n], bound[-1:]):
            return POSSIBLE
    # Delta on Spark instead appends a high tie-breaker character to the prefix.
    if upper and isinstance(bound, str) and isinstance(value, str) and bound[-1] in _TIE_BREAKERS:
        prefix = bound.rstrip(_TIE_BREAKERS)
        if (len(prefix) >= MIN_PREFIX or len(prefix) in known) and len(prefix) < len(value):
            return POSSIBLE if value.startswith(prefix) else None
    return None


_TIE_BREAKERS = "\x7f\U0010ffff\ufffd"


def _is_next(low: str | bytes, high: str | bytes) -> bool:
    if isinstance(low, str) and ord(low) == 0xD7FF:
        return ord(high) == 0xE000  # surrogates are not valid characters
    return ord(high) == ord(low) + 1


def _best(found: Iterable[str | None]) -> str | None:
    seen = set(found)
    return CONFIRMED if CONFIRMED in seen else POSSIBLE if POSSIBLE in seen else None


def truncate(full: Any, width: int, arrow_type: Any) -> Any:
    """Iceberg's truncate transform."""
    if isinstance(full, (str, bytes)):
        return full[:width]
    if isinstance(full, Decimal):
        unscaled = int(full.scaleb(arrow_type.scale, WIDE))
        return Decimal(unscaled - unscaled % width).scaleb(-arrow_type.scale, WIDE)
    return full - full % width if isinstance(full, int) else full


def _number_match(stored: Any, value: Value) -> bool:
    if isinstance(stored, (int, float, Decimal)):
        try:
            return Decimal(str(stored)) == as_decimal(value)
        except TypeMismatch:
            return False
    return False


_LITERAL = re.compile(
    r"'(?:[^'\\]|\\.|'')*'|\"(?:[^\"\\]|\\.)*\"|(?<![\w.#])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])"
)


def _literal(token: str) -> str:
    if token[0] in "'\"":
        return token[1:-1].replace("''", "'").replace("\\'", "'")
    return token


# How far back from a value its column name and operator are looked for. Bounded, to keep long texts linear.
_CONTEXT = 1000


def _literals(text: str) -> list[tuple[int, int, str, tuple[int, ...]]]:
    """Literals as (start, end, value, positions of the parentheses that are open there)."""
    out = []
    stack: list[int] = []
    last = 0
    for m in _LITERAL.finditer(text):
        for paren in re.finditer(r"[()]", text[last : m.start()]):
            if paren.group() == "(":
                stack.append(last + paren.start())
            elif stack:
                stack.pop()
        last = m.end()
        # Only the innermost ones matter: a value list can hold a cast, not a long chain of brackets.
        out.append((m.start(), last, _literal(m.group()), tuple(stack[-8:])))
    return out


_OPERATOR = r"(<=>|[=<>!]+|LIKE|BETWEEN|(NOT\s+)?IN)\s*(\w+)?$"


def _compared_with(before: str, name: str, operator: str = _OPERATOR) -> bool:
    """True if the text before a literal ends with ``name <operator>``."""
    column = rf"(?<![\w]){re.escape(name)}[`\"]?(#\d+L?)?[\s)]*"
    cast = r"(\s+AS\s+\w+(\([\d,\s]*\))?\s*\)*\s*)?"
    return re.search(column + cast + operator, before, re.I) is not None


def _variants(text: str) -> list[str]:
    out = [text]
    for step in (unquote, unquote_plus, lambda s: unquote(unquote(s))):
        out.append(step(text))
    for t in list(out):
        out.append(t.replace("''", "'").replace("\\", ""))
    return list(dict.fromkeys(out))


def _occurrences(text: str, needle: str) -> Iterator[tuple[int, int]]:
    start = text.find(needle)
    while start != -1:
        yield start, start + len(needle)
        start = text.find(needle, start + 1)


def _ends_with_name(left: str, name: str) -> bool:
    left = re.sub(r"\s+as\s+\w+(\([\d,\s]*\))?\s*\)*\s*$", "", left)
    left = re.sub(r"#\d+l?$", "", left.rstrip("`\"') ")).rstrip("`\"') ")
    return left.endswith(name) and not (left[: -len(name)][-1:].isalnum() or left[: -len(name)].endswith("_"))


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text, re.I) is not None


_PATH_KEYS = ("path", "manifest-list", "metadata-file", "location", "manifests")
_PREDICATE_KEYS = ("predicate", "condition", "predicates")


def _walk(node: Any, key: str | None = None, kind: str = "") -> Iterator[tuple[str | None, Any, str]]:
    """Yield (key, scalar, kind) for every key and value, looking into JSON held in strings."""
    if isinstance(node, dict):
        name = node.get("name")
        for k, v in node.items():
            if isinstance(k, str):
                yield None, k, ""
                if k in ("initial-default", "write-default") and isinstance(name, str):
                    # Iceberg v3 column defaults: {"name": "email", "initial-default": ...}
                    yield from _walk(v, name, "default")
                    continue
                lowered = k.casefold()
                if lowered.endswith(_PATH_KEYS):
                    kind_below = "path"
                else:
                    kind_below = "predicate" if lowered.endswith(_PREDICATE_KEYS) else kind
                yield from _walk(v, k, kind_below)
            else:
                yield from _walk(v, None, kind)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _walk(v, key, kind)
    elif isinstance(node, str):
        yield key, node, kind
        if node[:1] in ("{", "["):
            try:
                inner = json.loads(node, parse_float=Decimal)
            except ValueError:
                return
            if isinstance(inner, (dict, list)):
                yield from _walk(inner, key, kind)
    elif node is not None:
        yield key, node, kind
