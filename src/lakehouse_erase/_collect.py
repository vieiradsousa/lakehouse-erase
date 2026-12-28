"""Accumulates findings, gaps and coverage during a scan."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from typing import Any

from ._columns import Columns
from ._match import Hit, Match, Matcher, make_hmac
from .errors import guarded
from .report import Finding, Gap, Report

_FindingKey = tuple[str, str, str, str, str, str, str, tuple[tuple[str, "str | int | bool"], ...]]


class Collector:
    def __init__(self, matcher: Matcher) -> None:
        self.matcher = matcher
        self._findings: Counter[_FindingKey] = Counter()
        self._gaps: set[tuple[str, str, str, str, str]] = set()
        self.checked: Counter[str] = Counter()

    def hits(
        self,
        hits: Iterable[Hit],
        category: str,
        artifact: str,
        path: str,
        state: str,
        count: int = 1,
        **detail: str | int | bool,
    ) -> None:
        # One stored value may match through several spellings; count it once, at its best confidence.
        best: dict[tuple[str, str], str] = {}
        for hit in hits:
            slot = (hit.column, hit.value_ref)
            if best.get(slot) != "confirmed":
                best[slot] = hit.confidence
        for (column, ref), confidence in best.items():
            key = (category, artifact, confidence, column, ref, path, state, tuple(sorted(detail.items())))
            self._findings[key] += count

    def match(
        self,
        match: Match,
        category: str,
        artifact: str,
        path: str,
        state: str,
        count: int = 1,
        **detail: str | int | bool,
    ) -> None:
        """Record hits, and a gap when a stored value could not be interpreted."""
        self.hits(match.hits, category, artifact, path, state, count, **detail)
        if not match.certain:
            self.gap(
                "uninterpreted_value",
                artifact,
                path,
                "A stored value or a name=value directory could not be interpreted with certainty.",
            )

    def gap(self, code: str, artifact: str, path: str, message: str, error_type: str | None = None) -> None:
        self._gaps.add((code, artifact, path, message, error_type or ""))

    def declare(self, columns: Columns, column: str) -> set[Any]:
        """Tell the matcher every name and type of a declared column; returns the keys of its fields."""
        found = columns.resolve(column)
        for item in (columns.fields[key] for key in found):
            self.matcher.names[column] |= item.paths
            for arrow_type in item.types:
                self.matcher.add_type(column, arrow_type)
            if item.repeated:
                message = f"Declared column {column!r} is inside a list or map, which is not searched."
                self.gap("unsupported_column_type", "schema", "", message)
        return found

    def attempt(self, artifact: str, path: str, check: Callable[[], object]) -> bool:
        """Run one check; any exception becomes a gap. Returns True when it finished."""
        _, error = guarded(check)
        if error is None:
            return True
        self.gap("unreadable", artifact, path, "The file could not be read or decoded completely.", error)
        return False

    def report(self, table_format: str, location: str, state: dict[str, str | int | None]) -> Report:
        m = self.matcher
        findings = [
            Finding(
                category=cat,
                artifact=artifact,
                confidence=confidence,
                column=column,
                value_ref=ref,
                location=m.redact_path(path) or "<table>",
                file_ref=make_hmac(m.key, "path", path),
                state=st,
                occurrences=n,
                detail=dict(detail),
            )
            for (cat, artifact, confidence, column, ref, path, st, detail), n in self._findings.items()
        ]
        findings.sort(
            key=lambda f: (
                (f.category, f.artifact, f.state, f.confidence, f.column, f.value_ref, f.location)
                + (f.file_ref, repr(sorted(f.detail.items())))
            )
        )
        gaps = [
            Gap(
                code,
                artifact,
                m.redact_path(path) or "<table>",
                make_hmac(m.key, "path", path),
                msg,
                err or None,
            )
            for code, artifact, path, msg, err in self._gaps
        ]
        gaps.sort(key=lambda g: (g.code, g.artifact, g.location, g.file_ref, g.message, g.error_type or ""))
        return Report(
            table_format=table_format,
            table_ref=make_hmac(m.key, "table", location),
            table_state=state,
            key_id=make_hmac(m.key, "key-id", "")[:16],
            subject={c: tuple(sorted(ref for _, ref, _ in vs)) for c, vs in m.values.items()},
            findings=tuple(findings),
            gaps=tuple(gaps),
            checked=dict(self.checked),
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
