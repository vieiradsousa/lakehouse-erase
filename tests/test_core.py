import ast
import json
import logging
import re
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import pyarrow as pa
import pytest

import lakehouse_erase
from helpers import ALICE, ALICE_ID, KEY, ROWS, SUBJECT, assert_no_leak, delta_table, iceberg_table, run
from lakehouse_erase import Subject, file_ref, plan, scan
from lakehouse_erase._match import CONFIRMED, POSSIBLE, Matcher, _bound_match
from lakehouse_erase.errors import TypeMismatch
from lakehouse_erase.subject import coerce, text_forms

WHO = UUID("0a1b2c3d-1111-4222-8333-444455556666")
WHEN = datetime(2024, 5, 6, 7, 8, 9, 123456, tzinfo=timezone.utc)


def found(subject: dict, text: str) -> set[str]:
    return {h.confidence for h in Matcher(Subject(subject), KEY).text(text)}


@pytest.mark.parametrize("bad", [{}, {"a": []}, {"a": ""}, {"": "x"}, {"a": Decimal("NaN")}])
def test_subject_rejects_empty(bad):
    with pytest.raises(ValueError):
        Subject(bad)


@pytest.mark.parametrize("bad", [None, True, 1.5, object(), ["x", None]])
def test_subject_rejects_types_without_leaking(bad):
    with pytest.raises(TypeError) as info:
        Subject({"a": bad})
    assert "0x" not in str(info.value)


def test_subject_repr_is_redacted():
    assert_no_leak(repr(SUBJECT) + str(SUBJECT) + f"{[SUBJECT]}")


def test_short_key_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        scan(str(tmp_path), SUBJECT, key=b"short")


@pytest.mark.parametrize(
    ("value", "arrow_type", "hit"),
    [
        (42, pa.int64(), 42),
        ("42", pa.int32(), 42),
        (42, pa.string(), "42"),
        (42, pa.decimal128(10, 2), Decimal("42.00")),
        (Decimal("1.50"), pa.decimal128(10, 2), Decimal("1.50")),
        (42, pa.float64(), 42.0),
        (WHO, pa.binary(16), WHO.bytes),
        (str(WHO), pa.binary(16), WHO.bytes),
        (WHO, pa.string(), str(WHO).upper()),
        (WHO, pa.large_string(), WHO.hex),
        (date(2024, 1, 2), pa.date32(), date(2024, 1, 2)),
        ("2024-01-02", pa.date32(), date(2024, 1, 2)),
        (WHEN, pa.timestamp("us", "UTC"), WHEN),
        (b"\x01\x02", pa.binary(), b"\x01\x02"),
        ("Zoë@example.com", pa.string(), "Zoë@example.com"),
    ],
)
def test_typed_arrow_matching(value, arrow_type, hit):
    m = Matcher(Subject({"c": value}), KEY)
    data = pa.array([None, hit, None, hit], type=arrow_type)
    ((ref, rows),) = m.array("c", data)
    assert rows.to_pylist() == [1, 3]
    assert m.array("c", pa.array([None], type=arrow_type)) == []


def test_dictionary_and_view_columns():
    m = Matcher(Subject({"c": "alice"}), KEY)
    assert m.array("c", pa.array(["x", "alice"]).dictionary_encode())
    assert m.array("c", pa.array(["x", "alice"], pa.string_view()))


def test_out_of_range_cannot_match_but_wrong_type_is_an_error():
    assert coerce(1 << 40, pa.int32()) == []
    for value, arrow_type in [("x", pa.int64()), ("x", pa.date32()), (1, pa.bool_()), (WHEN, pa.timestamp("us"))]:
        with pytest.raises(TypeMismatch):
            coerce(value, arrow_type)


def test_exact_match_only():
    m = Matcher(Subject({"c": "alice"}), KEY)
    assert m.array("c", pa.array(["Alice", "alice ", "malice", "alicea"])) == []


@pytest.mark.parametrize(
    ("bound", "upper", "expected"),
    [
        ("alice@example.co", False, POSSIBLE),
        ("alice@example.cp", True, POSSIBLE),
        ("alice@example.cp", False, None),
        ("alice@example.com", False, CONFIRMED),
        ("alice", False, POSSIBLE),
        ("ali", False, None),
        ("bob@example.com", False, None),
        ("alice@\U0010ffff", True, POSSIBLE),
        ("alice@\x7f", True, POSSIBLE),
        ("alice@example.com.mx", True, None),
        ("", False, None),
    ],
)
def test_bounds(bound, upper, expected):
    assert _bound_match(bound, ALICE, upper, {16}) == expected
    assert _bound_match(bound.encode(), ALICE.encode(), upper, {16}) == (
        None if bound[-1:] in ("\x7f", "\U0010ffff") else expected
    )


def test_value_of_exactly_the_truncation_length_is_only_possible():
    assert _bound_match("a" * 16, "a" * 16, False, {16}) == POSSIBLE


@pytest.mark.parametrize(
    ("subject", "text", "expected"),
    [
        ({"email": ALICE}, f"email = '{ALICE}'", {CONFIRMED}),
        ({"email": ALICE}, f"email IN ('x', '{ALICE}')", {CONFIRMED}),
        ({"email": ALICE}, "data/email=alice%40example.com/x.parquet", {CONFIRMED}),
        ({"email": ALICE}, "data/email=alice%2540example.com/x.parquet", {CONFIRMED}),
        ({"email": ALICE}, "malice@example.com", set()),
        ({"email": ALICE}, "alice@example.com.mx", {POSSIBLE}),
        ({"name": "O'Brien"}, "name = 'O''Brien'", {CONFIRMED}),
        ({"name": "O'Brien"}, "name = 'O\\'Brien'", {CONFIRMED}),
        ({"name": "Bo"}, "name = 'Bo'", {CONFIRMED}),
        ({"name": "Bo"}, "Bo went home", set()),
        ({"user_id": 5}, "user_id = 5", {CONFIRMED}),
        ({"user_id": 5}, "(user_id#12L = 5)", {CONFIRMED}),
        ({"user_id": 5}, "`user_id` IN (1, 5, 9)", {CONFIRMED}),
        ({"user_id": 5}, "user_id=5/part-5.parquet", {CONFIRMED}),
        ({"user_id": 5}, "user_id > 5", {POSSIBLE}),
        ({"user_id": 5}, "user_id = 55", set()),
        ({"user_id": 5}, "user_id = 5.5", set()),
        ({"user_id": 5}, "added 5 files", set()),
        ({"user_id": 5}, "other_user_id = 5", set()),
        ({"user_id": ALICE_ID}, f"ticket for {ALICE_ID}", {POSSIBLE}),
        ({"user_id": ALICE_ID}, f"{ALICE_ID}-0000-aaaa.parquet", set()),
        ({"uid": WHO}, f"uid = '{str(WHO).upper()}'", {CONFIRMED}),
        ({"born": date(1984, 2, 29)}, "born=1984-02-29/x", {CONFIRMED}),
        ({"email": ALICE}, "email_trunc=alic/x", {POSSIBLE}),
    ],
)
def test_text_matching(subject, text, expected):
    assert found(subject, text) == expected


def test_json_walks_nested_documents_keys_and_defaults():
    m = Matcher(SUBJECT, KEY)
    for doc in (
        {"operationParameters": {"predicate": json.dumps([f"(email = '{ALICE}')"])}},
        {f"partitions.email={ALICE}": "x"},
        {"a": [{"user_id": ALICE_ID}]},
        {"fields": [{"id": 1, "name": "user_id", "initial-default": ALICE_ID}]},
    ):
        assert m.json(doc).hits, doc
    assert m.json({"other": "nothing"}).hits == []


def test_timestamps_in_stats_are_truncated_to_milliseconds():
    m = Matcher(Subject({"at": WHEN}), KEY)
    m.add_type("at", pa.timestamp("us", "UTC"))
    assert m.stat("at", "2024-05-06T07:08:09.123Z", False, ()).hits[0].confidence == POSSIBLE
    assert m.stat("at", WHEN, False, ()).hits[0].confidence == CONFIRMED
    assert m.stat("at", "2024-05-06T07:08:09.125Z", False, ()) == ([], True)
    assert m.stat("at", "yesterday", False, ()) == ([], False)
    assert "2024-05-06 07:08:09.123456" in text_forms(WHEN)


def test_path_redaction():
    m = Matcher(SUBJECT, KEY)
    safe = "data/00000-0-840aaf6e-6d43-4b5e-aa0d-f447047bb290.parquet"
    assert m.redact_path(safe) == safe
    for path in (
        "data/email=bob%40example.com/00000-0-840aaf6e.parquet",
        "tenants/bob/00000-0-840aaf6e.parquet",
        "data/bob.parquet",
        "data/5550001.parquet",
        f"data/{ALICE_ID}-840aaf6e.parquet",
    ):
        shown = m.redact_path(path)
        assert "bob" not in shown and "5550001" not in shown and str(ALICE_ID) not in shown and "<hmac:" in shown


def test_file_ref_and_value_ref_are_stable_and_keyed(tmp_path):
    dt = delta_table(tmp_path / "t")
    report = run(dt)
    live = next(f for f in report.findings if f.category == "live_rows")
    name = next(p.name for p in (tmp_path / "t").glob("*.parquet"))
    assert live.file_ref == file_ref(KEY, name)
    other = scan(dt, SUBJECT, key=b"another-key-0123456789")
    assert {f.value_ref for f in other.findings}.isdisjoint({f.value_ref for f in report.findings})
    assert re.fullmatch("[0-9a-f]{64}", live.value_ref)


@pytest.mark.parametrize("make", [lambda p: delta_table(p / "t"), iceberg_table])
def test_reports_are_deterministic(tmp_path, make):
    table = make(tmp_path)
    table.delete(f"email = '{ALICE}'")
    a, b = json.loads(run(table).to_json()), json.loads(run(table).to_json())
    a.pop("generated_at"), b.pop("generated_at")
    assert a == b
    assert a["schema_version"] == "1.0"
    assert "not legal proof" in a["disclaimer"] and "noncurrent" in a["limits"][0]
    markdown = run(table).to_markdown()
    assert "not legal proof" in markdown and "noncurrent" in markdown


@pytest.mark.parametrize("make", [lambda p: delta_table(p / "t"), iceberg_table])
def test_scan_never_writes(tmp_path, make):
    table = make(tmp_path)
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.rglob("*")}
    run(table)
    assert before == {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.rglob("*")}


def test_no_identifiers_in_logs(tmp_path, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    table = iceberg_table(tmp_path)
    run(table)
    path = tmp_path / "t"
    delta_table(path, partition_by=["email"])
    for p in path.rglob("*.parquet"):
        p.write_bytes(b"PAR1broken")
    caplog.clear()
    assert run(path).verdict == "incomplete"
    out, err = capfd.readouterr()
    assert_no_leak(caplog.text + out + err)


def test_plan_steps(tmp_path):
    dt = delta_table(tmp_path / "t")
    steps = plan(run(dt)).steps
    ids = [s.id for s in steps]
    assert ids == ["delete_rows", "purge_deletion_vectors", "vacuum", "expire_log", "copy_to_new_table", "verify"]
    assert [s.order for s in steps] == [1, 2, 3, 4, 5, 6]
    table = iceberg_table(tmp_path, ROWS.slice(1, 1))
    table.append(ROWS.slice(2, 2))
    table.delete(f"email = '{ALICE}'")
    ids = [s.id for s in plan(run(table)).steps]
    assert ids[-4:] == ["expire_snapshots", "remove_orphan_files", "copy_to_new_table", "verify"]
    assert "delete_rows" not in ids and ids.index("rewrite_manifests") < ids.index("expire_snapshots")


def test_plan_for_clean_and_incomplete(tmp_path):
    path = tmp_path / "t"
    delta_table(path, ROWS.slice(0, 1))
    assert plan(run(path)).steps == ()
    (path / "junk.txt").write_text("x")
    assert [s.id for s in plan(run(path)).steps] == ["resolve_gaps", "verify"]


def test_plan_sql_uses_placeholders_only(tmp_path):
    for report in (run(delta_table(tmp_path / "t")), run(iceberg_table(tmp_path))):
        document = plan(report).to_dict()
        assert document["sql_executed"] is False
        text = plan(report).to_markdown()
        assert "NOT executed" in text and "{{table}}" in text
        for step in document["steps"]:
            for engine, statements in step["sql"].items():
                assert engine in ("spark", "trino") and step["docs"]
                assert all(s.endswith(";") for s in statements)


def test_public_names_exist():
    for name in lakehouse_erase.__all__:
        assert getattr(lakehouse_erase, name)


def test_no_write_calls_in_source():
    """v0.1 is read-only: nothing in the package may delete or rewrite table data."""
    banned = {"delete", "vacuum", "overwrite", "append_data", "unlink", "delete_file", "rmtree", "remove", "commit"}
    banned |= {"open_output_stream", "open_append_stream", "delete_dir", "optimize", "write_table", "create_dir"}
    for source in Path(lakehouse_erase.__file__).parent.glob("*.py"):
        called = {
            node.func.attr
            for node in ast.walk(ast.parse(source.read_text()))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert not called & banned, source.name


def test_symbolic_links_to_a_table(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    delta_table(tmp_path / "real" / "t")
    direct, linked = run(tmp_path / "real" / "t"), run(tmp_path / "link" / "t")
    assert linked.gaps == () and linked.findings == direct.findings
    table = iceberg_table(tmp_path / "real")
    linked = run(table.metadata_location.replace("/real/", "/link/"))
    assert linked.gaps == () and linked.findings == run(table).findings
