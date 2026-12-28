# Changelog

## 0.1.0

First version. Read-only.

- `scan`, `plan` and `verify` for Apache Iceberg (format versions 1 to 3) and Delta Lake tables.
- Verdicts `clean`, `residue_found` and `incomplete`.
- JSON (schema 1.0) and Markdown reports without raw identifiers.
- Command line tool `lakehouse-erase`.

Changes after an independent review, before any release:

- Fixed false `clean` verdicts for typed Delta partition values (decimal, timestamp, binary and others), rounded
  decimal statistics, typed literals in recorded predicates, Delta column mapping by field id, unexplained missing
  columns, Iceberg partition directories, removed Delta files beside the table, unnamed numbers in commit details,
  and key-value metadata in Parquet footers.
- A stored value that cannot be interpreted is now a gap (`uninterpreted_value`).
- Only file names in a known generated form are shown in reports. Other names are replaced.
- Hadoop `.crc` files are accepted only if they hold exactly the checksums of the file they belong to.
- Text is compared in both NFC and NFD form.
- The plan uses separate placeholders for the snapshot cutoff and the orphan cutoff, and no longer suggests
  removing files that a table may reference. It names more documented exceptions.
- Reports state more limits.

Changes after a second independent review, before any release:

- Fixed false `clean` verdicts for decimal statistics that are not the double nearest to the value, for empty
  partition directories of typed or truncated fields, and for dropped struct fields under Delta column mapping.
- Unknown partition fields, partition columns, statistics, bounds and delete-file columns are now gaps.
- The plan has a last-resort step `copy_to_new_table` in place of the short advice to copy and drop a table.

Changes after a third independent review, before any release:

- Fixed a false `clean` verdict for a struct field that was dropped and added again before its parent was renamed.
  Every level of a column is now followed through all its names.
- Declared columns inside a list or map are reported as `unsupported_column_type`, also after they were dropped.
- Partition field names with a space or a `+` are understood, so such Iceberg tables can be `clean`.
- Long footers and long recorded predicates are searched in linear time.
- Values in an `IN` list are recognised after a function call or a parenthesis inside a string.
- Added a randomised test against an independent brute-force search.
