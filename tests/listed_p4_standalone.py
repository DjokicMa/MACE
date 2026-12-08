"""Adapters for the P4-C4 listed pins (P4-standalone, P4-fortran-exponent, VER-hf3c-parser).

Each takes the case text, as tests/test_listed_changes.py calls it; a reader that takes a path gets the
text written to a temporary file. The frozen scripts import their siblings by bare name, so
Crystal_d12/ and Crystal_d3/ are put on sys.path (tests/conftest.py does the same).
"""
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("Crystal_d12", "Crystal_d3"):
    if str(REPO_ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _sub))


def _with_file(text, fn, name="case.out"):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_text(text)
        return fn(str(path))


def parser_dim(text):
    """CrystalOutputParser's "dimensionality" word, called as parse() calls it."""
    from mace.codes.crystal.d12.d12_parsers import CrystalOutputParser

    def run(path):
        parser = CrystalOutputParser(path)
        parser._extract_dimensionality(text.split("\n"))
        return parser.data["dimensionality"]
    return _with_file(text, run)


def kpoints_dim(text):
    """d3_kpoints.output_dimensionality of the text as an output file."""
    from mace.codes.crystal.d3 import d3_kpoints
    return _with_file(text, d3_kpoints.output_dimensionality)


def is_slab(text):
    """d3_kpoints.is_slab_output of the text as an output file."""
    from mace.codes.crystal.d3 import d3_kpoints
    return _with_file(text, d3_kpoints.is_slab_output)


def parser_functional(text):
    """[functional, is_3c_method] as CrystalOutputParser reads them from an output."""
    from mace.codes.crystal.d12.d12_parsers import CrystalOutputParser

    def run(path):
        parser = CrystalOutputParser(path)
        parser._extract_functional(text.split("\n"))
        return [parser.data["functional"], parser.data["is_3c_method"]]
    return _with_file(text, run)


def recovery_atoms(text):
    """The asymmetric-unit atoms of mace.recovery.opt_geometry.header_geometry, or what it raised."""
    from mace.recovery.opt_geometry import header_geometry
    try:
        geometry = header_geometry(text)
    except ValueError as exc:
        return {"raised": "ValueError: %s" % exc}
    return None if geometry is None else [list(atom) for atom in geometry.atoms]


def cif_geometry_valid(text):
    """[valid, reason] of CrystalOutToCifConverter.validate_geometry on the geometry it extracts from
    the output, as convert_file builds it (nothing is written)."""
    from mace.codes.crystal.d12.CrystalOutToCif import CrystalOutToCifConverter
    from mace.codes.crystal.d12.d12_parsers import CrystalOutputParser

    def run(path):
        conv = CrystalOutToCifConverter(options=None)
        data = CrystalOutputParser(path).parse()
        data["origin_shift"] = conv._parse_origin_shift(text)
        geometry = conv.extract_best_geometry(data, conv.detect_calculation_type(text))
        valid, why = conv.validate_geometry(geometry)
        return [bool(valid), why]
    return _with_file(text, run)
