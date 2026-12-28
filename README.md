# lakehouse-erase

A `DELETE` in Apache Iceberg or Delta Lake does not remove the data from storage. Copies stay in older
versions, hidden rows, statistics, logs, partition paths and orphan files. `lakehouse-erase` searches the
files of a table for one person's identifiers, lists where they survive, plans the clean-up, and checks the
result with a fresh scan.

It is **read-only**: it never deletes or rewrites anything. You run the clean-up with your own engine.

> **Not covered: object-store history.** Noncurrent (versioned) objects, soft-deleted objects, replicas and
> backups are NOT checked. If your bucket keeps old object versions, identifiers can survive there even when
> the verdict is `clean`. Every report repeats this limit.

> **Not legal proof.** Reports are technical evidence about the files that were examined. They do not prove
> compliance with any law or erasure request.

## Install

Version 0.1.0 is not on PyPI yet. Install it from a checkout, with the formats you need:

```bash
pip install '.[iceberg,delta]'
```

It needs Python 3.10 or later. The core depends only on `pyarrow`; `[iceberg]` adds `pyiceberg` and
`[delta]` adds `deltalake`.

## Quick start

Save as `quickstart.py` and run it. It builds a small Delta table in a temporary folder.

```python
import secrets, tempfile
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake
from lakehouse_erase import Subject, plan, scan, verify

path = tempfile.mkdtemp() + "/people"
write_deltalake(path, pa.table({"user_id": [1, 2, 3], "email": ["a@example.com", "b@example.com", "c@example.com"]}))
DeltaTable(path).delete("email = 'b@example.com'")

key = secrets.token_bytes(32)  # keep it: the same key gives the same references in later reports
subject = Subject({"email": ["b@example.com"], "user_id": [2]})

report = scan(path, subject, key=key)
print(report.verdict)  # residue_found
print(sorted({f.category for f in report.findings}))  # ['commit_info', 'historical_data_file']
for step in plan(report).steps:
    print(step.order, step.title)

DeltaTable(path).vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False)
print(sorted({f.category for f in verify(path, subject, key=key).findings}))  # ['commit_info']
```

After the vacuum the old file is gone, but the Delta log still holds the address in the recorded `DELETE`
predicate.

`scan` accepts a pyiceberg `Table` (it is reloaded from its catalog first), a `DeltaTable`, the path of a
Delta table, or the path of an Iceberg `*.metadata.json` file.

## Command line

Identifiers and the key are read from files or the environment, never from arguments, because arguments are
visible to other users of the machine.

```bash
lakehouse-erase scan --delta /data/people --subject-file subject.json --key-file key.bin --output report.json
lakehouse-erase plan report.json --format markdown
lakehouse-erase verify --iceberg-table db.people --catalog prod --subject-file subject.json --key-file key.bin
lakehouse-erase scan --iceberg-metadata /wh/db/people/metadata/00003-x.metadata.json --subject-file - < subject.json
```

Without `--key-file`, the key comes from `LAKEHOUSE_ERASE_KEY`. A key needs at least 16 bytes. The subject file:

```json
{"columns": {"user_id": [42], "uid": [{"type": "uuid", "value": "0a1b2c3d-1111-4222-8333-444455556666"}]}}
```

Types: `string`, `int`, `uuid`, `decimal`, `date`, `timestamp`, `hex`. Delete this file when you are done.

| Exit code | Meaning |
|---|---|
| 0 | `clean` (or the plan was written) |
| 1 | `residue_found` |
| 2 | usage error, such as a bad argument, subject file, key or report |
| 3 | `incomplete` |
| 4 | the command could not run, for example because the table could not be opened |

## Verdicts

- **`clean`**: every file found was searched, and nothing matched.
- **`residue_found`**: every file was searched, and something matched.
- **`incomplete`**: at least one check could not be done. This wins over the other two, and any findings are
  still listed. Causes include unreadable, damaged or missing files, unknown file types, unsupported table
  features, columns or types that cannot be compared, and files that changed during the scan.

A **confirmed** match is the full stored value. A **possible** match is a value that is consistent with the
identifier but may belong to someone else. The usual cause is a truncated statistic: Iceberg keeps the first
16 characters of a string bound by default, so `alice.longer.tha` fits many addresses. A possible match also
gives `residue_found`, because the tool cannot rule it out.

Partition values, statistics and predicate literals are read with the type of their column before they are
compared, so the number 42 matches the decimal text `42.00`. If a stored value of a declared column cannot be
read with certainty, the report has a gap and the verdict is `incomplete`. The same holds for a column, struct field,
partition value or `name=value` directory below the table location that no schema or partition spec found in the
table explains, because it could belong to a dropped column.

**A declared column must be in a schema that the table still records.** If the column was dropped and the old
metadata or Delta log has expired, no schema names it any more. The report then has the gap `column_not_found` and
the verdict stays `incomplete`, even if every file is clean, because the tool cannot tell which stored field the name
meant. A misspelled column name looks the same. Declare a name that a remaining schema has, or leave the column out
and check it by other means.

Three cases give possible matches instead of a gap: decimal statistics within a relative distance of 1e-15
(`deltalake` writes them as doubles), unscaled decimals in predicates recorded by `deltalake` 1.6, and Delta
timestamps without a time zone, which could be up to 16 hours away in local time.

## What is searched

| Finding category | Iceberg | Delta |
|---|---|---|
| `live_rows` | rows still visible in the current snapshot | rows still visible in the current version |
| `hidden_rows` | rows behind position deletes, equality deletes or deletion vectors | rows behind deletion vectors |
| `historical_data_file` | data files of older snapshots | removed files that are not vacuumed |
| `orphan_file` | files no snapshot references | files the log does not mention |
| `equality_delete_file`, `position_delete_row` | values stored in delete files | |
| `manifest_bounds`, `deleted_entry_bounds` | column bounds, also in entries with status DELETED ([iceberg#19690]) | |
| `log_stats` | | min/max statistics in commits, checkpoints and checksum files |
| `commit_info` | | recorded predicates and other commit details ([delta#8613]) |
| `log_metadata` | | other log content |
| `change_data_file` | | `_change_data` files |
| `partition_value`, `file_path` | manifests, manifest lists, paths, empty directories | log, paths, empty directories |
| `metadata_json` | current, previous and orphan metadata files | |
| `file_metadata` | key-value metadata in Parquet footers | the same |

[iceberg#19690]: https://github.com/apache/iceberg/issues/19690
[delta#8613]: https://github.com/delta-io/delta/issues/8613

All rows of the declared columns are read. Statistics are never used to skip data. Renamed and dropped
columns are followed through field ids, physical names and older schemas, at every level of a struct: a field counts
if it has had the declared name, or once shared a name with a field that had it. An old column that never shared a name
with the declared one is another column, so declare it too. Values of several columns are
combined with OR. Use a dotted name for a struct field, such as `contact.email`.

## Privacy of the output

- Values appear only as HMAC-SHA256 references made with your key. Without the key they cannot be checked by
  guessing, so protect the key as you protect the identifiers.
- Paths are redacted: partition values are replaced, and so are all names that do not have the exact form
  of a file name generated by pyiceberg, Iceberg on Spark or Flink, `deltalake`, or Delta on Spark.
  `file_ref(key, path)` gives the reference for a real path, so a key holder can find the file.
- Declared column names appear in clear text.
- Generated SQL has `{{placeholders}}` and joins to a table of requests, so no statement contains an identifier.
- Error messages keep only the type of the underlying error. A debugger or crash reporter that records local
  variables can still see values in memory.

Reports are identical for the same table state, subject and key, except for `generated_at`. Findings are sorted, and
`schema_version` is `1.0`.

## The clean-up plan

`plan(report)` gives ordered steps with SQL for Spark, and for Trino where its documentation supports the step.

**The SQL was not executed.** No Spark or Trino was available, so the syntax was only compared with the
documentation: [Iceberg Spark procedures](https://iceberg.apache.org/docs/latest/spark-procedures/),
[Iceberg maintenance](https://iceberg.apache.org/docs/latest/maintenance/),
[Iceberg Spark DDL](https://iceberg.apache.org/docs/latest/spark-ddl/),
[Iceberg Spark writes](https://iceberg.apache.org/docs/latest/spark-writes/),
[Delta utilities](https://docs.delta.io/latest/delta-utility.html),
[Delta deletion vectors](https://docs.delta.io/latest/delta-deletion-vectors.html),
[Delta table settings](https://docs.delta.io/latest/delta-batch.html),
[Trino Iceberg](https://trino.io/docs/current/connector/iceberg.html),
[Trino Delta Lake](https://trino.io/docs/current/connector/delta-lake.html) and
[Trino MERGE](https://trino.io/docs/current/sql/merge.html).
The Delta page on [MERGE](https://docs.delta.io/latest/delta-update.html) describes the delete action, but its
SQL examples do not show `WHEN MATCHED THEN DELETE`; that form comes from the
[Databricks reference](https://docs.databricks.com/aws/en/sql/language-manual/delta-merge-into).

The Iceberg plan has two different time limits. The snapshot cutoff must be recent, and the orphan cutoff must be
older than any write that may still be running, because removing files of a running write can corrupt the table.

The last step, `copy_to_new_table`, is only for residue that the other steps cannot remove. It lists what to do around
the copy: stop writers, declare properties and partitioning again, recreate grants, scan the new table, and delete
and check the old location. What the documentation leaves open is stated there. It does not say whether
`DROP TABLE ... PURGE` deletes orphan files in Iceberg, nor whether a Delta `CREATE TABLE ... AS SELECT` keeps table
properties. The behaviour of `DROP TABLE` comes from the pages above and from
[Spark DROP TABLE](https://spark.apache.org/docs/latest/sql-ref-syntax-ddl-drop-table.html).

Two steps take time. Delta removes old log files only when a later checkpoint is written after
`delta.logRetentionDuration`, and no SQL command forces it. Orphan removal needs a safe age limit.

## How it was tested

The tests build real tables on local disk with `pyiceberg` (SQLite catalog) and `deltalake`, delete rows, and
check each category above. They then clean up and check that the verdict changes to `clean`.

- **Delta**: `deltalake` really runs the vacuum and compaction. Log expiry is simulated by deleting the old log
  files after a checkpoint.
- **Iceberg**: `pyiceberg` really expires snapshots, but it cannot remove orphan files or rewrite manifests. The
  tests rewrite the table and delete unreferenced files themselves.
- **Crafted to the specifications**, because neither library writes them: Delta deletion vectors, column
  mapping and checksum files; Iceberg position deletes, equality deletes and deletion vectors. `deltalake`
  reads the crafted Delta deletion vector. Iceberg format version 3 was only tested with crafted metadata,
  because `pyiceberg` does not write it. No file written by Spark, Flink or Trino was tested.
- **Types**: a matrix covers the primitive types in partition values, paths, statistics, bounds and predicates, and
  compares the verdict with an oracle that only looks at raw bytes. Boolean and time columns cannot be matched and
  give `incomplete`. Iceberg UUID partitions were not tested on a real table, because `pyiceberg` could not write one.
- **Versions**: Python 3.12 and 3.13 with `deltalake` 1.7.0 and `pyarrow` 27, and Python 3.10 with `deltalake` 1.6.6
  and `pyarrow` 25. All used `pyiceberg` 0.12.0, and the dependency range allows only 0.12.x.
- **Random tables**: `tests/test_fuzz.py` makes random Iceberg and Delta tables with partitions, structs, renames,
  dropped and re-added columns, deletes, delete files, deletion vectors and compactions. A separate brute-force
  search (`tests/oracle.py`) then looks for the value in every file and path, and `clean` is an error if it finds it.
  The default run uses fixed seeds; the file explains longer runs. Struct renames under Delta are hand-written, and
  random deletion vectors and Iceberg delete files are the last change to their table.
- **Damage**: every file of a table is cut or changed at several points, and the verdict must never be `clean`.

## Limitations

- **Only local storage was tested.** Other storage goes through the table's own FileIO for Iceberg and through
  `pyarrow.fs` for Delta (pass `filesystem=` and `storage_options=`), without any test.
- Matching is exact, apart from Unicode normalisation (NFC and NFD). Other letter case, extra spaces, hashes,
  encrypted values and identifiers inside longer values are not found. Neither are identifiers in columns you do
  not declare, unless they occur in text.
- In paths, predicates and other text, numbers shorter than 7 digits and other values shorter than 4 characters
  are only matched next to a declared column name. Longer numbers elsewhere are possible matches.
- A number stored in a text column is only found in its usual spelling: `Decimal("1.5")` does not match the text
  `1.50`.
- Leftover dictionary entries in Parquet files that no row uses, and column statistics or bloom filters that do not
  agree with the rows, are not examined.
- Support for Delta v2 checkpoints is unproven: no real one was available to test, and a hand-made one gave
  `incomplete`.
- Lossy partition transforms (bucket, year, month, day, hour) are ignored: they do not store the value.
- These always give `incomplete`: ORC and Avro data files, encrypted Parquet, declared columns that are lists,
  maps or whole structs, or that are inside a list or map, unknown files in the table folder, and Delta
  catalog-managed tables.
- A changed byte that leaves a file readable can go unnoticed when the file has no checksums. If the newest
  Delta commit file was deleted, the table looks like its previous version; its files are still searched.
- If a multi-column equality delete applies, the tool does not work out whether the row is visible. It reports
  `live_rows` with `visibility=undetermined`.
- Log and manifest files are read into memory, and each file is read more than once. Speed on large tables was not
  measured. Time grows with the number of declared columns and values.

## Development

```bash
uv venv --python 3.12
uv pip install -e '.[iceberg,delta]' --group dev
.venv/bin/pytest && .venv/bin/mypy && .venv/bin/ruff check
```

Licensed under Apache-2.0.
