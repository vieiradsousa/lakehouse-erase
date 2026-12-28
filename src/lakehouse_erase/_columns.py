"""History of the table columns: which stored fields a declared column name can mean."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ._match import Path


@dataclass
class Column:
    """One stored field over all known schemas."""

    names: set[str] = field(default_factory=set)
    paths: set[Path] = field(default_factory=set)
    types: list[Any] = field(default_factory=list)
    repeated: bool = False  # inside a list or map


class Columns:
    """Fields as a tree. A key identifies a field for its whole life; ``ROOT`` is the parent of the top level."""

    ROOT = None

    def __init__(self) -> None:
        self.fields: dict[Hashable, Column] = {}
        self._children: dict[Hashable, set[Hashable]] = {}

    def add(self, parent: Hashable, key: Hashable, path: Path, arrow_type: Any, repeated: bool) -> None:
        self._children.setdefault(parent, set()).add(key)
        found = self.fields.setdefault(key, Column())
        found.names.add(path[-1])
        found.paths.add(path)
        found.repeated |= repeated
        if arrow_type not in found.types:
            found.types.append(arrow_type)

    def resolve(self, column: str) -> set[Hashable]:
        """Every field that ``column`` can mean.

        Each level is resolved on its own, under every name that it has had. A field that once shared a name
        with a match also counts, because it may be the same column before it was dropped and added again.
        """
        out: set[Hashable] = set()

        def walk(parents: Iterable[Hashable], rest: str) -> None:
            children = {c for p in parents for c in self._children.get(p, ())}
            for name in {n for c in children for n in self.fields[c].names}:
                if rest == name:
                    out.update(self._same(children, name))
                elif rest.startswith(name + "."):
                    walk(self._same(children, name), rest[len(name) + 1 :])

        walk([self.ROOT], column.casefold())
        return out

    def _same(self, children: set[Hashable], name: str) -> set[Hashable]:
        names, found = {name}, set[Hashable]()
        while more := {c for c in children - found if self.fields[c].names & names}:
            found |= more
            names = names.union(*(self.fields[c].names for c in more))
        return found
