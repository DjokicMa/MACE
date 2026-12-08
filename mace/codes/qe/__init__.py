"""Quantum ESPRESSO (pw.x): the backend core (PQ-A), the writer (PQ-B), the reader (PQ-C) and the rest.

``backend.QEBackend`` is the registry target once PQ-H1a registers ``qe`` (W16). This package imports no
module of its own here, so importing a sibling never loads another (QE.md Q18 import budget).
"""
