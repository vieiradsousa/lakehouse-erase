"""Report model with deterministic JSON and Markdown output."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"
TOOL_VERSION = "0.1.0"

CLEAN = "clean"
RESIDUE_FOUND = "residue_found"
INCOMPLETE = "incomplete"

DISCLAIMER = (
    "This report is technical evidence about the files that were examined. "
    "It is not legal proof of compliance with any law or erasure request."
)
LIMITS = (
    "Object-store noncurrent (versioned), soft-deleted and replicated copies are NOT checked. "
    "If the bucket has versioning, replication or backups, identifiers can survive there.",
    "Only the declared columns, and text that contains the declared values, are searched. Values that were "
    "transformed (hashed, encrypted, re-cased, embedded inside a longer value) are not recognised.",
    "Lossy partition transforms (bucket, year, month, day, hour) do not store the value and are not matched.",
    "Numbers shorter than 7 digits, and other values shorter than 4 characters, are matched in free text only "
    "next to a declared column name.",
    "Text is compared exactly after Unicode normalisation (NFC and NFD). A number stored in a text column is only "
    "found in its usual spelling: 1.5 does not match the text 1.50.",
    "Parquet files are searched by row and by footer metadata. Leftover dictionary entries that no row uses, and "
    "column statistics or bloom filters that do not agree with the rows, are not examined.",
    "If the newest Delta commit file has been deleted, the table looks like its previous version. This cannot be "
    "detected; files that commit added are searched as orphans.",
    "Catalog databases, query logs, caches, downstream copies and other tables are out of scope.",
    "A 'possible' match is a truncated or rounded value that is consistent with the identifier but may "
    "belong to someone else; a 'confirmed' match is the full stored value.",
)


@dataclass(frozen=True)
class Finding:
    """One place where an identifier survives (or, for ``possible``, may survive)."""

    category: str
    artifact: str
    confidence: str
    column: str
    value_ref: str
    location: str
    file_ref: str
    state: str
    occurrences: int = 1
    detail: Mapping[str, str | int | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class Gap:
    """A check that could not be done. Any gap makes the verdict ``incomplete``."""

    code: str
    artifact: str
    location: str
    file_ref: str
    message: str
    error_type: str | None = None


@dataclass(frozen=True)
class Report:
    table_format: str
    table_ref: str
    table_state: Mapping[str, str | int | None]
    key_id: str
    subject: Mapping[str, tuple[str, ...]]
    findings: tuple[Finding, ...]
    gaps: tuple[Gap, ...]
    checked: Mapping[str, int]
    generated_at: str
    schema_version: str = SCHEMA_VERSION
    tool_version: str = TOOL_VERSION

    @property
    def verdict(self) -> str:
        if self.gaps:
            return INCOMPLETE
        return RESIDUE_FOUND if self.findings else CLEAN

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tool": {"name": "lakehouse-erase", "version": self.tool_version},
            "generated_at": self.generated_at,
            "verdict": self.verdict,
            "table": {
                "format": self.table_format,
                "table_ref": self.table_ref,
                "state": dict(self.table_state),
            },
            "hmac": {"algorithm": "HMAC-SHA256", "key_id": self.key_id},
            "subject": {column: list(refs) for column, refs in self.subject.items()},
            "summary": {
                "confirmed": sum(f.confidence == "confirmed" for f in self.findings),
                "possible": sum(f.confidence == "possible" for f in self.findings),
                "gaps": len(self.gaps),
                "by_category": dict(sorted(Counter(f.category for f in self.findings).items())),
            },
            "findings": [{**vars(f), "detail": dict(sorted(f.detail.items()))} for f in self.findings],
            "gaps": [dict(vars(g)) for g in self.gaps],
            "checked": dict(sorted(self.checked.items())),
            "limits": list(LIMITS),
            "disclaimer": DISCLAIMER,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Report:
        """Load a report written by :meth:`to_json`."""
        major = str(data.get("schema_version", "")).split(".")[0]
        if major != SCHEMA_VERSION.split(".")[0]:
            raise ValueError("unsupported report schema version")
        report = cls(
            table_format=data["table"]["format"],
            table_ref=data["table"]["table_ref"],
            table_state=data["table"]["state"],
            key_id=data["hmac"]["key_id"],
            subject={c: tuple(refs) for c, refs in data["subject"].items()},
            findings=tuple(Finding(**f) for f in data["findings"]),
            gaps=tuple(Gap(**g) for g in data["gaps"]),
            checked=data["checked"],
            generated_at=data["generated_at"],
            schema_version=data["schema_version"],
            tool_version=data["tool"]["version"],
        )
        if report.verdict != data["verdict"]:
            raise ValueError("report verdict does not match its findings and gaps")
        return report

    def to_markdown(self) -> str:
        data = self.to_dict()
        summary = data["summary"]
        lines = [
            "# Erasure residue report",
            "",
            f"**Verdict: `{self.verdict}`**",
            "",
            f"- Table: {self.table_format}, reference `{self.table_ref[:16]}`",
            "- Table state: " + ", ".join(f"{k} {v}" for k, v in sorted(self.table_state.items())),
            f"- Generated at: {self.generated_at}",
            f"- Findings: {summary['confirmed']} confirmed, {summary['possible']} possible; gaps: {len(self.gaps)}",
            f"- HMAC-SHA256 key id: `{self.key_id}`",
            f"- Report schema {self.schema_version}, lakehouse-erase {self.tool_version}",
            "",
            f"> {DISCLAIMER}",
            "",
            "## Subject",
            "",
        ]
        for column, refs in self.subject.items():
            lines.append(f"- {_cell(column)}: " + ", ".join(f"`{r[:16]}`" for r in refs))
        lines += ["", "## Findings", ""]
        if self.findings:
            lines += [
                "| Category | Confidence | Column | Value ref | State | Artifact | Location | Count | Detail |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for f in self.findings:
                detail = ", ".join(f"{k}={v}" for k, v in sorted(f.detail.items()))
                cells = [f.category, f.confidence, f.column, f"`{f.value_ref[:16]}`", f.state, f.artifact]
                cells += [f"`{f.location}`", str(f.occurrences), detail]
                lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
        else:
            lines.append("None.")
        lines += ["", "## Gaps (checks that could not be done)", ""]
        if self.gaps:
            lines += ["| Code | Artifact | Location | Message | Error type |", "|---|---|---|---|---|"]
            for g in self.gaps:
                cells = [g.code, g.artifact, f"`{g.location}`", g.message, g.error_type or ""]
                lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
        else:
            lines.append("None.")
        lines += ["", "## Files checked", ""]
        lines += [f"- {kind}: {count}" for kind, count in sorted(self.checked.items())] or ["None."]
        lines += ["", "## Limits", ""] + [f"- {limit}" for limit in LIMITS]
        return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
