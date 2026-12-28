import json
import os
import subprocess
import sys

import pytest

from helpers import ALICE, ALICE_ID, KEY, ROWS, assert_no_leak, delta_table, iceberg_table
from lakehouse_erase.cli import load_subject, main


@pytest.fixture
def files(tmp_path):
    (tmp_path / "subject.json").write_text(json.dumps({"columns": {"email": [ALICE], "user_id": ALICE_ID}}))
    (tmp_path / "key").write_bytes(KEY + b"\n")
    return ["--subject-file", str(tmp_path / "subject.json"), "--key-file", str(tmp_path / "key")]


def test_exit_codes_and_formats(tmp_path, files, capsys):
    dirty, clean = tmp_path / "dirty", tmp_path / "clean"
    delta_table(dirty)
    delta_table(clean, ROWS.slice(2, 2))
    assert main(["scan", "--delta", str(dirty), *files]) == 1
    out = capsys.readouterr().out
    assert json.loads(out)["verdict"] == "residue_found"
    assert main(["verify", "--delta", str(clean), *files, "--format", "markdown"]) == 0
    assert "**Verdict: `clean`**" in capsys.readouterr().out
    (clean / "junk.bin").write_bytes(b"junk")
    assert main(["scan", "--delta", str(clean), *files]) == 3
    assert_no_leak(out + capsys.readouterr().out)


def test_plan_command(tmp_path, files, capsys):
    delta_table(tmp_path / "t")
    report = tmp_path / "report.json"
    assert main(["scan", "--delta", str(tmp_path / "t"), *files, "--output", str(report)]) == 1
    assert main(["plan", str(report)]) == 0
    assert json.loads(capsys.readouterr().out)["steps"]
    assert main(["plan", str(report), "--format", "markdown"]) == 0
    assert "VACUUM" in capsys.readouterr().out
    report.write_text("{}")
    assert main(["plan", str(report)]) == 2


def test_tampered_report_is_rejected(tmp_path, files, capsys):
    delta_table(tmp_path / "t")
    main(["scan", "--delta", str(tmp_path / "t"), *files])
    doc = json.loads(capsys.readouterr().out)
    doc["verdict"] = "clean"
    (tmp_path / "r.json").write_text(json.dumps(doc))
    assert main(["plan", str(tmp_path / "r.json")]) == 2


def test_iceberg_through_catalog_and_metadata_path(tmp_path, files, capsys):
    table = iceberg_table(tmp_path)
    props = ["--catalog-property", f"uri=sqlite:///{tmp_path}/catalog.db", "--catalog-property", "type=sql"]
    assert main(["scan", "--iceberg-table", "db.people", "--catalog", "test", *props, *files]) == 1
    a = json.loads(capsys.readouterr().out)
    assert main(["scan", "--iceberg-metadata", table.metadata_location, *files]) == 1
    b = json.loads(capsys.readouterr().out)
    assert a["findings"] == b["findings"]
    assert main(["scan", "--iceberg-table", f"db.{ALICE}", "--catalog", "test", *props, *files]) == 4
    assert_no_leak(capsys.readouterr().err)


def test_errors_do_not_leak(tmp_path, files, capsys, monkeypatch):
    monkeypatch.delenv("LAKEHOUSE_ERASE_KEY", raising=False)
    assert main(["scan", "--delta", str(tmp_path / ALICE), *files]) == 4
    assert main(["scan", "--delta", str(tmp_path), *files[:2]]) == 2
    bad = tmp_path / "bad.json"
    for text in (f'{{"columns": {{"email": [{{"type": "uuid", "value": "{ALICE}"}}]}}}}', f"{ALICE}", '{"a": 1}'):
        bad.write_text(text)
        assert main(["scan", "--delta", str(tmp_path), "--subject-file", str(bad), *files[2:]]) == 2
    with pytest.raises(SystemExit) as info:
        main(["scan"])
    assert info.value.code == 2
    assert_no_leak(capsys.readouterr().err)


def test_typed_subject_values():
    doc = {
        "columns": {
            "a": [
                {"type": "uuid", "value": "0a1b2c3d-1111-4222-8333-444455556666"},
                {"type": "decimal", "value": "1.5"},
            ],
            "b": {"type": "date", "value": "2024-01-02"},
            "c": {"type": "hex", "value": "00ff"},
        }
    }
    columns = load_subject(json.dumps(doc).encode()).columns
    assert [type(v).__name__ for v in columns["a"]] == ["Decimal", "UUID"]
    assert columns["c"] == (b"\x00\xff",)


def test_module_entry_point_and_key_from_environment(tmp_path):
    delta_table(tmp_path / "t")
    result = subprocess.run(
        [sys.executable, "-m", "lakehouse_erase.cli", "scan", "--delta", str(tmp_path / "t"), "--subject-file", "-"],
        input=json.dumps({"columns": {"email": ALICE}}).encode(),
        capture_output=True,
        env={**os.environ, "LAKEHOUSE_ERASE_KEY": KEY.decode()},
    )
    assert result.returncode == 1 and result.stderr == b""
    assert_no_leak(result.stdout.decode())
