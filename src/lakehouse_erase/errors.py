"""Exceptions. Messages never contain identifiers, table paths or text from other libraries."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class ScanError(Exception):
    """The scan could not start (for example, the table could not be opened)."""


class TypeMismatch(Exception):
    """A subject value cannot be compared with a column's type."""


def guarded(call: Callable[[], T]) -> tuple[T | None, str | None]:
    """Run ``call`` and return ``(result, None)`` or ``(None, exception class name)``.

    Errors from storage and format libraries often quote file paths or values, so only the class
    name is kept. BaseException is caught because Rust panics surfaced by PyO3 derive from it.
    """
    try:
        return call(), None
    except (KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as exc:
        return None, type(exc).__name__
