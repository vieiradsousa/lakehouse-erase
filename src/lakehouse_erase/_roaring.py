"""Row positions from the 64-bit "portable" roaring bitmaps used by deletion vectors."""

from __future__ import annotations


def roaring_positions(data: bytes) -> list[int]:
    # pyroaring is a dependency of pyiceberg, which is needed for Iceberg tables anyway.
    from pyroaring import BitMap

    count, pos, out = int.from_bytes(data[:8], "little"), 8, []
    for _ in range(count):
        high = int.from_bytes(data[pos : pos + 4], "little")
        bitmap = BitMap.deserialize(data[pos + 4 :])
        pos += 4 + len(bitmap.serialize())
        out += [(high << 32) + low for low in bitmap]
    if pos != len(data):
        raise ValueError
    return out
