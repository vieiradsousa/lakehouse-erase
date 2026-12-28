"""Read-only file access through pyarrow.fs, or through a pyiceberg FileIO."""

from __future__ import annotations

import posixpath
import zlib
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from pyarrow import fs as pafs

from .errors import guarded

_S3 = {"s3a", "s3n"}


def split_uri(uri: str) -> tuple[str, str, str]:
    """Split into (scheme, netloc, path) without decoding, since table paths are literal."""
    scheme, sep, rest = uri.partition("://")
    if not sep:
        scheme, sep, rest = uri.partition(":/")
        if sep and scheme == "file":
            return "file", "", "/" + rest.lstrip("/")
        return "file", "", uri
    if scheme == "file":
        return "file", "", "/" + rest.partition("/")[2] if not rest.startswith("/") else rest
    netloc, _, path = rest.partition("/")
    return ("s3" if scheme in _S3 else scheme), netloc, "/" + path


def normalise(uri: str) -> str:
    """Canonical spelling, so that the same file named in two ways compares equal."""
    scheme, netloc, path = split_uri(uri)
    path = posixpath.normpath(path)
    path = "/" + path.lstrip("/") if path.startswith("/") else path
    return path if scheme == "file" else f"{scheme}://{netloc}{path}"


class Storage:
    """Maps URIs to a pyarrow filesystem. ``resolve`` returns (filesystem, path inside it)."""

    def __init__(self, resolve: Callable[[str], tuple[Any, str]]) -> None:
        self._resolve = resolve

    @classmethod
    def from_filesystem(cls, filesystem: Any | None) -> Storage:
        def resolve(uri: str) -> tuple[Any, str]:
            scheme, netloc, path = split_uri(uri)
            if filesystem is not None:
                return filesystem, path if scheme == "file" else netloc + path
            if scheme == "file":
                return pafs.LocalFileSystem(), path
            found, _ = pafs.FileSystem.from_uri(f"{scheme}://{netloc}")
            return found, netloc + path

        return cls(resolve)

    @classmethod
    def from_file_io(cls, io: Any) -> Storage:
        def resolve(uri: str) -> tuple[Any, str]:
            if hasattr(io, "fs_by_scheme"):
                scheme, netloc, path = io.parse_location(uri, io.properties)
                return io.fs_by_scheme(scheme, netloc), path
            if hasattr(io, "get_fs"):
                parts = urlsplit(uri)
                handler = pafs.FSSpecHandler(io.get_fs(parts.scheme or "file"))
                scheme, netloc, path = split_uri(uri)
                return pafs.PyFileSystem(handler), path if scheme == "file" else netloc + path
            return cls.from_filesystem(None)._resolve(uri)

        return cls(resolve)

    def list(self, root: str, missing_ok: bool = False) -> tuple[dict[str, int], list[str], list[str]]:
        """Recursively list ``root``: (file sizes, directories, entries of unknown type), relative."""
        filesystem, path = self._resolve(root)
        base = path.rstrip("/")
        if missing_ok and filesystem.get_file_info(base).type == pafs.FileType.NotFound:
            return {}, [], []
        files: dict[str, int] = {}
        dirs: list[str] = []
        unknown: list[str] = []
        for info in filesystem.get_file_info(pafs.FileSelector(base, recursive=True)):
            rel = info.path[len(base) :].lstrip("/") if info.path.startswith(base) else None
            if rel is None:
                raise OSError("listing returned a path outside the root")
            if info.type == pafs.FileType.File:
                files[rel] = info.size
            elif info.type == pafs.FileType.Directory:
                dirs.append(rel)
            else:
                unknown.append(rel)
        return files, dirs, unknown

    def size(self, uri: str) -> int | None:
        """File size, or None when the file does not exist."""
        filesystem, path = self._resolve(uri)
        info = filesystem.get_file_info(path)
        if info.type == pafs.FileType.NotFound:
            return None
        if info.type != pafs.FileType.File:
            raise OSError("not a regular file")
        return int(info.size)

    def open(self, uri: str) -> Any:
        filesystem, path = self._resolve(uri)
        return filesystem.open_input_file(path)

    def read(self, uri: str) -> bytes:
        with self.open(uri) as f:
            return bytes(f.read())


def empty_dirs(files: dict[str, int], dirs: list[str]) -> list[str]:
    """Directories without any file below them; the others are covered by the paths of their files."""
    occupied: set[str] = set()
    for name in files:
        parent = name.rpartition("/")[0]
        while parent and parent not in occupied:
            occupied.add(parent)
            parent = parent.rpartition("/")[0]
    return [d for d in dirs if d not in occupied]


def checks_sibling(storage: Storage, uri: str, magic: bytes) -> bool:
    """True for a Hadoop ``.name.crc`` file that holds exactly the checksums of ``name`` and nothing else."""
    folder, _, name = uri.rpartition("/")
    target = f"{folder}/{name[1:-4]}"
    if magic != b"crc\0" or not (name.startswith(".") and name.endswith(".crc")):
        return False
    contents, _ = guarded(lambda: (storage.read(uri), storage.read(target)))
    if contents is None:
        return False
    raw, data = contents
    size = int.from_bytes(raw[4:8], "big")
    if size <= 0:
        return False
    sums = b"".join(zlib.crc32(data[i : i + size]).to_bytes(4, "big") for i in range(0, len(data), size))
    return raw[8:] == sums
