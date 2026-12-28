"""Small strict Avro container reader for Iceberg manifests.

pyiceberg's reader treats a truncated block as the end of the file. For this tool that would turn
a damaged manifest into a clean result, so every short read here is an error.
"""

from __future__ import annotations

import bz2
import json
import lzma
import struct
import zlib
from collections.abc import Iterator
from typing import Any

import pyarrow as pa

MAGIC = b"Obj\x01"


class AvroError(Exception):
    pass


class _Decoder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if n < 0 or end > len(self.data):
            raise AvroError("short read")
        out = self.data[self.pos : end]
        self.pos = end
        return out

    def long(self) -> int:
        shift = result = 0
        while True:
            byte = self.take(1)[0]
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return (result >> 1) ^ -(result & 1)
            shift += 7
            if shift > 63:
                raise AvroError("bad varint")

    def bytes_(self) -> bytes:
        return self.take(self.long())


def read_avro(data: bytes) -> tuple[dict[str, bytes], list[dict[str, Any]]]:
    """Decode a whole container file; returns (header metadata, records)."""
    d = _Decoder(data)
    if d.take(4) != MAGIC:
        raise AvroError("bad magic")
    meta: dict[str, bytes] = {}
    for _ in _blocks(d):
        name = d.bytes_().decode()
        meta[name] = d.bytes_()
    sync = d.take(16)
    schema = json.loads(meta["avro.schema"])
    names: dict[str, Any] = {}
    _register(schema, names)
    codec = meta.get("avro.codec", b"null").decode()
    records: list[dict[str, Any]] = []
    while d.pos < len(data):
        count = d.long()
        block = _Decoder(_decompress(codec, d.bytes_()))
        for _ in range(count):
            records.append(_read(schema, block, names))
        if block.pos != len(block.data) or d.take(16) != sync:
            raise AvroError("corrupt block")
    return meta, records


def _blocks(d: _Decoder) -> Iterator[int]:
    while True:
        count = d.long()
        if count == 0:
            return
        if count < 0:
            d.long()
            count = -count
        yield from range(count)


def _decompress(codec: str, raw: bytes) -> bytes:
    if codec == "null":
        return raw
    if codec == "deflate":
        z = zlib.decompressobj(-15)
        out = z.decompress(raw) + z.flush()
        if not z.eof:
            raise AvroError("short deflate block")
        return out
    if codec == "snappy":
        size = shift = 0
        for byte in raw:
            size |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                break
        out = pa.Codec("snappy").decompress(raw[:-4], decompressed_size=size, asbytes=True)
        if zlib.crc32(out) != struct.unpack(">I", raw[-4:])[0]:
            raise AvroError("snappy checksum")
        return bytes(out)
    if codec in ("zstandard", "zstd"):
        return bytes(pa.CompressedInputStream(pa.BufferReader(raw), "zstd").read())
    if codec == "bzip2":
        return bz2.decompress(raw)
    if codec == "xz":
        return lzma.decompress(raw)
    raise AvroError("unsupported codec")


def _register(schema: Any, names: dict[str, Any]) -> None:
    if isinstance(schema, list):
        for s in schema:
            _register(s, names)
    elif isinstance(schema, dict):
        if schema.get("type") in ("record", "fixed", "enum"):
            names[schema["name"]] = schema
            if schema.get("namespace"):
                names[f"{schema['namespace']}.{schema['name']}"] = schema
        for f in schema.get("fields", ()):
            _register(f["type"], names)
        for part in ("items", "values"):
            if part in schema:
                _register(schema[part], names)
        if isinstance(schema.get("type"), (dict, list)):
            _register(schema["type"], names)


def _read(schema: Any, d: _Decoder, names: dict[str, Any]) -> Any:
    if isinstance(schema, list):
        index = d.long()
        if not 0 <= index < len(schema):
            raise AvroError("bad union")
        return _read(schema[index], d, names)
    kind = schema if isinstance(schema, str) else schema["type"]
    if isinstance(kind, (dict, list)):
        return _read(kind, d, names)
    if kind == "null":
        return None
    if kind == "boolean":
        return d.take(1) != b"\0"
    if kind in ("int", "long"):
        return d.long()
    if kind == "float":
        return struct.unpack("<f", d.take(4))[0]
    if kind == "double":
        return struct.unpack("<d", d.take(8))[0]
    if kind == "bytes":
        return d.bytes_()
    if kind == "string":
        return d.bytes_().decode("utf-8")
    if kind == "record":
        return {f["name"]: _read(f["type"], d, names) for f in schema["fields"]}
    if kind == "fixed":
        return d.take(schema["size"])
    if kind == "enum":
        return schema["symbols"][d.long()]
    if kind == "array":
        return [_read(schema["items"], d, names) for _ in _blocks(d)]
    if kind == "map":
        return {d.bytes_().decode("utf-8"): _read(schema["values"], d, names) for _ in _blocks(d)}
    if kind in names:
        return _read(names[kind], d, names)
    raise AvroError("unknown type")
