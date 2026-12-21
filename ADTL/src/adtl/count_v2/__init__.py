"""Experimental D-v2 object-conditioned count reader (Phase 0, docs/31).

This package is intentionally independent of the frozen ``CapabilityExpert``
checkpoint format.  It trains/reads a count/exist head on top of *precomputed*
object features (derived boxes -> frozen E1 backbone) and structured programs.
It does not change E5's frozen head protocol; integration follows only after
the count teacher/target pass docs/31 gates.
"""
from .model import CountReader, CountReaderConfig

__all__ = ["CountReader", "CountReaderConfig"]
