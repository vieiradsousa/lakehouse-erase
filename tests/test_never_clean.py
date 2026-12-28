"""The key safety property: a table with residue never becomes "clean" because a file was damaged."""

import random

import pytest

from helpers import ALICE, delta_table, iceberg_table, local, run


@pytest.fixture(params=["delta", "iceberg"])
def dirty(request, tmp_path):
    if request.param == "delta":
        table = delta_table(tmp_path / "t", configuration={"delta.enableChangeDataFeed": "true"})
        root = tmp_path / "t"
    else:
        table = iceberg_table(tmp_path)
        root = local(table.location())
    table.delete(f"email = '{ALICE}'")
    if request.param == "delta":
        table.create_checkpoint()
    assert run(table).verdict == "residue_found"
    return root, (root if request.param == "delta" else table)


def test_cutting_any_file_never_gives_clean(dirty):
    root, table = dirty
    rng = random.Random(7)
    for target in sorted(p for p in root.rglob("*") if p.is_file()):
        raw = target.read_bytes()
        for cut in {0, 1, len(raw) - 1, *(rng.randrange(len(raw)) for _ in range(4))}:
            target.write_bytes(raw[:cut])
            try:
                verdict = run(table).verdict
            except Exception as exc:
                assert type(exc).__name__ == "ScanError"
            else:
                assert verdict != "clean", (target.suffix, cut)
        target.write_bytes(raw)


def test_flipping_bytes_never_gives_clean(dirty):
    root, table = dirty
    rng = random.Random(11)
    for target in sorted(p for p in root.rglob("*") if p.is_file()):
        raw = target.read_bytes()
        for _ in range(6):
            broken = bytearray(raw)
            broken[rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
            target.write_bytes(broken)
            try:
                verdict = run(table).verdict
            except Exception as exc:
                assert type(exc).__name__ == "ScanError"
            else:
                assert verdict != "clean", target.suffix
        target.write_bytes(raw)
