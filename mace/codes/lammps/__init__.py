"""LAMMPS: the backend core (PL-A), the writer (PL-B), the reader (PL-C), the job script (PL-E) and the rest.

``backend.LammpsBackend`` is the registry target once PL-B registers ``lammps`` (W17). This package imports no
module of its own here, so importing a sibling never loads another (LAMMPS.md L14 import budget). The typing
module is ``uff_types`` (LAMMPS.md PLX-29: never ``typing``).
"""
