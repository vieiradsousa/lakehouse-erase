"""Find where a data subject's identifiers physically survive in Iceberg and Delta tables."""

from ._match import file_ref
from .errors import ScanError
from .plan import Plan, Step, plan
from .report import CLEAN, INCOMPLETE, RESIDUE_FOUND, SCHEMA_VERSION, Finding, Gap, Report
from .scan import scan, verify
from .subject import Subject

__version__ = "0.1.0"

__all__ = [
    "CLEAN", "INCOMPLETE", "RESIDUE_FOUND", "SCHEMA_VERSION", "Finding", "Gap", "Plan", "Report", "ScanError",
    "Step", "Subject", "file_ref", "plan", "scan", "verify",
]  # fmt: skip
