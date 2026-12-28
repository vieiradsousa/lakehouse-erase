"""Turn a report into ordered clean-up steps. The SQL is text for the user to review and run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .report import DISCLAIMER, SCHEMA_VERSION, Report

SQL_NOTICE = (
    "The SQL follows the linked vendor documentation but was NOT executed by this project's tests. "
    "Replace every {{placeholder}}, review it, and try it on a copy first. The steps are destructive: "
    "they end time travel to older versions."
)
_TABLE = "{{catalog}}.{{schema}}.{{table}}"
_ICE_PROC = "https://iceberg.apache.org/docs/latest/spark-procedures/"
_ICE_WRITES = "https://iceberg.apache.org/docs/latest/spark-writes/"
_ICE_DDL = "https://iceberg.apache.org/docs/latest/spark-ddl/"
_ICE_MAINT = "https://iceberg.apache.org/docs/latest/maintenance/"
_TRINO_ICE = "https://trino.io/docs/current/connector/iceberg.html"
_TRINO_DELTA = "https://trino.io/docs/current/connector/delta-lake.html"
_TRINO_MERGE = "https://trino.io/docs/current/sql/merge.html"
_DELTA_UTIL = "https://docs.delta.io/latest/delta-utility.html"
_DELTA_UPDATE = "https://docs.delta.io/latest/delta-update.html"
_DELTA_DV = "https://docs.delta.io/latest/delta-deletion-vectors.html"
_DELTA_BATCH = "https://docs.delta.io/latest/delta-batch.html"
_SPARK_DROP = "https://spark.apache.org/docs/latest/sql-ref-syntax-ddl-drop-table.html"
_DELTA_CDF = "https://docs.delta.io/latest/delta-change-data-feed.html"


@dataclass(frozen=True)
class Step:
    order: int
    id: str
    title: str
    reason: str
    sql: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    table_format: str
    table_ref: str
    report_verdict: str
    steps: tuple[Step, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "table": {"format": self.table_format, "table_ref": self.table_ref},
            "report_verdict": self.report_verdict,
            "sql_executed": False,
            "sql_notice": SQL_NOTICE,
            "steps": [
                {
                    "order": s.order,
                    "id": s.id,
                    "title": s.title,
                    "reason": s.reason,
                    "sql": {engine: list(statements) for engine, statements in sorted(s.sql.items())},
                    "notes": list(s.notes),
                    "docs": list(s.docs),
                }
                for s in self.steps
            ],
            "disclaimer": DISCLAIMER,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    def to_markdown(self) -> str:
        lines = [
            "# Erasure clean-up plan",
            "",
            f"Table: {self.table_format}, reference `{self.table_ref[:16]}`. Based on a report with verdict "
            f"`{self.report_verdict}`.",
            "",
            f"> {SQL_NOTICE}",
            "",
        ]
        if not self.steps:
            lines += ["No steps: the report has no findings and no gaps.", ""]
        for s in self.steps:
            lines += [f"## {s.order}. {s.title}", "", s.reason, ""]
            for engine, statements in sorted(s.sql.items()):
                lines += [f"{engine.capitalize()} (not executed):", "", "```sql", *statements, "```", ""]
            lines += [f"- {note}" for note in s.notes]
            lines += [f"- Documentation: {url}" for url in s.docs]
            lines.append("")
        lines += [f"> {DISCLAIMER}"]
        return "\n".join(lines) + "\n"


def _quoted(column: str, quote: str) -> str:
    return ".".join(quote + part.replace(quote, quote * 2) + quote for part in column.split("."))


def _merge(columns: list[str], quote: str) -> tuple[str, ...]:
    out = []
    for column in columns:
        name, leaf = _quoted(column, quote), _quoted(column.rpartition(".")[2], quote)
        out.append(
            f"MERGE INTO {_TABLE} AS t\n"
            f"USING (SELECT DISTINCT {leaf} FROM {{{{erasure_requests}}}}) AS r\n"
            f"ON t.{name} = r.{leaf}\n"
            "WHEN MATCHED THEN DELETE;"
        )
    return tuple(out)


def plan(report: Report) -> Plan:
    """Build ordered steps for the findings in ``report``. Contains no identifiers."""
    if report.table_format not in ("iceberg", "delta"):
        raise ValueError("unknown table format in report")
    steps: list[Step] = []

    def add(
        id_: str,
        title: str,
        reason: str,
        sql: dict[str, tuple[str, ...]] | None = None,
        notes: tuple[str, ...] = (),
        docs: tuple[str, ...] = (),
    ) -> None:
        steps.append(Step(len(steps) + 1, id_, title, reason, sql or {}, notes, docs))

    if report.gaps:
        add(
            "resolve_gaps",
            "Resolve the gaps and scan again",
            f"{len(report.gaps)} check(s) could not be done, so this plan may miss places where identifiers survive.",
            notes=(
                "Find out why each listed file could not be checked. Restore missing or damaged files from a good "
                "copy, and check unsupported files with another tool. Then create a new plan from a new report.",
                "Do not delete or edit a listed file to make the gap go away: if the table references it, that "
                "breaks the table. Only a file that is confirmed to be an orphan may be removed.",
            ),
        )
    if report.findings:
        (_iceberg if report.table_format == "iceberg" else _delta)(report, add)
        _copy(report.table_format, add)
    if report.findings or report.gaps:
        add(
            "verify",
            "Verify with a fresh scan",
            "Only a new scan with the same subject and key shows whether the clean-up worked.",
            notes=(
                "Run `lakehouse-erase verify`. Repeat the plan if anything remains.",
                "Check noncurrent object versions, replicas and backups separately: this tool does not see them.",
            ),
        )
    return Plan(report.table_format, report.table_ref, report.verdict, tuple(steps))


def _needs_delete(report: Report) -> list[str]:
    """Columns whose identifier may still be visible to ordinary queries."""
    found = {
        f.column
        for f in report.findings
        if f.category == "live_rows"
        or (f.category == "partition_value" and f.state == "current" and f.detail.get("entry_status") != "deleted")
    }
    return sorted(found)


_REQUESTS_NOTES = (
    "{{erasure_requests}} is a table you create with one column per declared column. Joining to it keeps "
    "identifiers out of the statement text, and so out of query logs and commit metadata. Delete it securely "
    "afterwards, because it holds the identifiers itself.",
)


def _iceberg(report: Report, add: Any) -> None:
    categories = {f.category for f in report.findings}
    columns = _needs_delete(report)
    if columns:
        add(
            "delete_rows",
            "Delete the rows that are still live",
            "Rows with the identifier may still be visible in the current snapshot.",
            {"spark": _merge(columns, "`"), "trino": _merge(columns, '"')},
            _REQUESTS_NOTES,
            (_ICE_WRITES, _TRINO_MERGE),
        )
    if columns or categories - {"orphan_file", "metadata_json", "historical_data_file"}:
        add(
            "rewrite_data_files",
            "Rewrite data files and drop delete files",
            "Merge-on-read deletes only hide rows. Rewriting produces data files without them.",
            {
                "spark": (
                    "CALL {{catalog}}.system.rewrite_data_files(table => '{{schema}}.{{table}}', options => "
                    "map('rewrite-all', 'true', 'remove-dangling-deletes', 'true'));",
                    "CALL {{catalog}}.system.rewrite_position_delete_files(table => '{{schema}}.{{table}}', options => "
                    "map('rewrite-all', 'true'));",
                ),
                "trino": (f"ALTER TABLE {_TABLE} EXECUTE optimize;",),
            },
            (
                "rewrite-all rewrites the whole table and can be expensive. If you use copy-on-write and the report "
                "shows no hidden rows or delete files, you can skip this step.",
                "remove-dangling-deletes does not apply to global equality deletes (equality delete files of an "
                "unpartitioned spec). Those files hold identifiers themselves. If the next scan still reports "
                "equality_delete_file, use the last-resort step copy_to_new_table.",
                "Trino documents that optimize selects files with attached delete files or below its size threshold; "
                "check the result with a new scan.",
            ),
            (_ICE_PROC, _TRINO_ICE),
        )
    if categories & {"manifest_bounds", "deleted_entry_bounds", "partition_value", "file_path"}:
        add(
            "rewrite_manifests",
            "Rewrite manifests",
            "Column bounds in manifests keep identifiers, including in entries with status DELETED that the "
            "current snapshot still references.",
            {"spark": ("CALL {{catalog}}.system.rewrite_manifests(table => '{{schema}}.{{table}}');",)},
            (
                "Only manifests of the current partition spec are rewritten by default; repeat with spec_id => <n> "
                "for older specs.",
                "rewrite_manifests can leave a manifest alone when there is nothing to regroup, such as a single "
                "manifest within the target size, so repeating this step may not help. The documentation gives no "
                "option to force it. If deleted_entry_bounds remain, more commits may replace the manifest; "
                "otherwise use the last-resort step copy_to_new_table.",
                "No Trino statement is given: Trino documents optimize_manifests, but not that it drops DELETED "
                "entries.",
                "To prevent this in future, set write.metadata.metrics.column.<column> to 'none' for identifier "
                "columns. That makes queries filtering on them slower.",
            ),
            (_ICE_PROC, "https://github.com/apache/iceberg/issues/19690"),
        )
    if categories - {"orphan_file"}:
        add(
            "expire_snapshots",
            "Expire all older snapshots",
            "Older snapshots keep the old data files, manifests and manifest lists.",
            {
                "spark": (
                    "CALL {{catalog}}.system.expire_snapshots(table => '{{schema}}.{{table}}', older_than => TIMESTAMP "
                    "'{{snapshot_cutoff_timestamp}}', retain_last => 1);",
                ),
                "trino": (
                    f"ALTER TABLE {_TABLE} EXECUTE "
                    "expire_snapshots(retention_threshold => '{{snapshot_retention}}');",
                ),
            },
            (
                "{{snapshot_cutoff_timestamp}} must be recent: later than every snapshot made before the steps above.",
                "Trino rejects a {{snapshot_retention}} below iceberg.expire-snapshots.min-retention (default 7d).",
                "Queries and jobs that are still reading an older snapshot fail when its files are deleted. Let them "
                "finish first.",
                "Snapshots kept by a branch or tag do not expire. Drop such refs first: "
                "ALTER TABLE ... DROP BRANCH / DROP TAG (Spark).",
            ),
            (_ICE_PROC, _ICE_DDL, _TRINO_ICE),
        )
    if "metadata_json" in categories:
        add(
            "drop_old_metadata",
            "Stop tracking old metadata.json files",
            "Table metadata files contain the identifier, for example in partition summaries or properties.",
            {
                "spark": (
                    f"ALTER TABLE {_TABLE} SET TBLPROPERTIES ('write.metadata.delete-after-commit.enabled'='true', "
                    "'write.metadata.previous-versions-max'='1');",
                )
            },
            (
                "Files are only dropped by later commits, one tracked file at a time. Files that are no longer "
                "tracked need the next step.",
                "If the current metadata file has the identifier (a property, comment or column default), change "
                "that setting too.",
            ),
            (_ICE_MAINT, _ICE_DDL),
        )
    add(
        "remove_orphan_files",
        "Remove orphan files",
        "Files that no metadata references are not touched by the steps above.",
        {
            "spark": (
                "CALL {{catalog}}.system.remove_orphan_files(table => '{{schema}}.{{table}}', older_than => TIMESTAMP "
                "'{{orphan_cutoff_timestamp}}', dry_run => true);",
                "CALL {{catalog}}.system.remove_orphan_files(table => '{{schema}}.{{table}}', older_than => TIMESTAMP "
                "'{{orphan_cutoff_timestamp}}');",
            ),
            "trino": (
                f"ALTER TABLE {_TABLE} EXECUTE remove_orphan_files(retention_threshold => '{{{{orphan_retention}}}}');",
            ),
        },
        (
            "{{orphan_cutoff_timestamp}} must be OLD: earlier than the start of any write that may still be running. "
            "Never reuse {{snapshot_cutoff_timestamp}} here. A cutoff that is too recent deletes files of writes in "
            "progress and can corrupt the table. The Spark default is 3 days ago; "
            "Trino rejects less than iceberg.remove-orphan-files.min-retention (default 7d).",
            "Empty directories with an identifier in their name may have to be removed by hand.",
        ),
        (_ICE_PROC, _ICE_MAINT, _TRINO_ICE),
    )


def _copy(table_format: str, add: Any) -> None:
    """The last resort. Dropping and deleting stay prose, so that nobody runs them as part of a script."""
    iceberg = table_format == "iceberg"
    if iceberg:
        carried = (
            "Iceberg documents that CREATE TABLE ... AS SELECT in Spark does not take over the partition spec and "
            "table properties. Declare them again with PARTITIONED BY and TBLPROPERTIES."
        )
        dropped = (
            "In Spark, Iceberg 0.14 and later only remove the table from the catalog on DROP TABLE; DROP TABLE ... "
            "PURGE also deletes the table's contents. The documentation does not say whether PURGE deletes orphan "
            "files, so assume that it leaves them. Trino documents that DROP TABLE removes the data, but does not "
            "support it for tables with data or metadata outside the table's base directory."
        )
        before = "the table location, the write.data.path and write.metadata.path settings and the newest metadata file"
        docs: tuple[str, ...] = (_ICE_DDL, _TRINO_ICE)
    else:
        carried = (
            "The Delta documentation does not say that CREATE TABLE ... AS SELECT takes over table properties or "
            "partitioning, so declare them again. Do not use SHALLOW CLONE: it keeps using the old data files."
        )
        dropped = (
            "Delta documents that DROP TABLE does not delete the files of a table created with a LOCATION. Spark "
            "documents that it removes the directory of a table that is not external. PURGE is documented by Spark "
            "only as skipping the trash. In Trino it depends on how the schema location was set."
        )
        before = "the table location and any files that the log references outside it"
        docs = (_DELTA_BATCH, _DELTA_UTIL, _SPARK_DROP, _TRINO_DELTA)
    using = "iceberg" if iceberg else "delta"
    new = "{{catalog}}.{{schema}}.{{new_table}}"
    add(
        "copy_to_new_table",
        "Last resort: copy the remaining rows to a new table and delete the old one",
        "Only needed when a scan after the steps above still finds something. The history is lost.",
        {
            "spark": (f"CREATE TABLE {new} USING {using} AS SELECT * FROM {_TABLE};",),
            "trino": (f"CREATE TABLE {new} AS SELECT * FROM {_TABLE};",),
        },
        (
            "Stop all writers first, and keep them stopped until they use the new table. Otherwise rows are lost.",
            f"Before you drop anything, write down {before}. A dropped table cannot be scanned through its catalog.",
            "Delete the live rows first (step delete_rows), so that this statement needs no filter. Never write "
            "identifiers into it: they would end up in query logs and possibly in table metadata.",
            "The new table needs its own, new location, not one inside the old location.",
            carried,
            "Create grants, tags, comments, constraints and row or column policies again. The documentation used "
            "here does not cover them. Do not copy a property or comment that contains an identifier.",
            "Scan the new table with the same subject and key, and compare row counts, before you drop the old one.",
            dropped,
            "After the drop, delete whatever is left at the old locations with your storage tools, and list them to "
            "confirm that each one is empty. Check first that no other table uses them (clones, imported files).",
            "On an object store, also delete noncurrent object versions and check replicas and backups. An empty "
            "listing does not show them.",
        ),
        docs,
    )


def _delta(report: Report, add: Any) -> None:
    categories = {f.category for f in report.findings}
    columns = _needs_delete(report)
    if columns:
        add(
            "delete_rows",
            "Delete the rows that are still live",
            "Rows with the identifier are still visible in the current version.",
            {"spark": _merge(columns, "`"), "trino": _merge(columns, '"')},
            (
                *_REQUESTS_NOTES,
                "A DELETE with literal values would be recorded in the Delta log (operationParameters.predicate).",
            ),
            (_DELTA_UPDATE, _TRINO_MERGE, "https://github.com/delta-io/delta/issues/8613"),
        )
    if columns or "hidden_rows" in categories:
        add(
            "purge_deletion_vectors",
            "Rewrite files that have deletion vectors",
            "Deletion vectors only hide rows. The values stay in the active data files.",
            {"spark": (f"REORG TABLE {_TABLE} APPLY (PURGE);",)},
            ("No Trino statement is given: its optimize command is not documented to rewrite every such file.",),
            (_DELTA_DV,),
        )
    if columns or categories & {
        "hidden_rows",
        "historical_data_file",
        "change_data_file",
        "orphan_file",
        "file_path",
    }:
        add(
            "vacuum",
            "Vacuum old, orphan and change data files",
            "Removed files, change data and orphans stay on storage until VACUUM deletes them.",
            {
                "spark": (
                    f"VACUUM {_TABLE} RETAIN {{{{retention_hours}}}} HOURS DRY RUN;",
                    f"VACUUM {_TABLE} RETAIN {{{{retention_hours}}}} HOURS;",
                ),
                "trino": ("CALL {{catalog}}.system.vacuum('{{schema}}', '{{table}}', '{{retention}}');",),
            },
            (
                "Files removed less than the retention period ago are kept, so wait or choose a shorter period. "
                "Spark refuses less than 168 hours unless spark.databricks.delta.retentionDurationCheck.enabled is "
                "false, which is only safe when nothing else uses the table.",
                "Trino rejects a {{retention}} below delta.vacuum.min-retention (default 7d), unless the session "
                "property vacuum_min_retention is lowered.",
                "Use the default FULL mode; LITE does not list the directory and misses orphan files.",
                "VACUUM ignores directories whose names begin with an underscore, apart from _change_data. Empty "
                "directories may have to be removed by hand.",
            ),
            (_DELTA_UTIL, _DELTA_CDF, _TRINO_DELTA),
        )
    if columns or categories - {"orphan_file"}:
        add(
            "expire_log",
            "Let the Delta log expire",
            "Commit files and checkpoints keep DELETE predicates, min/max statistics, partition values and paths. "
            "VACUUM does not remove them.",
            {
                "spark": (
                    f"ALTER TABLE {_TABLE} SET TBLPROPERTIES ('delta.logRetentionDuration'='interval "
                    "{{log_retention_days}} days');",
                )
            },
            (
                "Expired log files are removed when a later checkpoint is written (default: 30 days). There is "
                "no SQL command that forces it, so the table needs further commits after the period has passed.",
                "Checkpoints also keep removed files listed until delta.deletedFileRetentionDuration has passed.",
                "If you cannot wait, use the last-resort step copy_to_new_table; that loses the history.",
                "No Trino statement is given: its documentation describes no equivalent.",
            ),
            (_DELTA_BATCH, "https://docs.delta.io/latest/table-properties.html"),
        )
