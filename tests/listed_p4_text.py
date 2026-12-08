"""Adapters for the P4-text listed-change pin (tests/data/listed_changes/P4-text.json).

A pin case calls ``call(text)``; these readers take a path or return a record, so each adapter writes the
text to a temporary file (under ``$TMPDIR``) and returns the reader's dimensionality answer.
"""
import tempfile
from pathlib import Path


def _with_file(text, fn):
    with tempfile.TemporaryDirectory(prefix="p4text-") as d:
        p = Path(d) / "case.out"
        p.write_text(text, encoding="utf-8")
        return fn(p)


def formula_extractor_dim(text):
    """``mace.codes.crystal.formula_extractor.output_dimensionality`` of the text as an output file."""
    from mace.codes.crystal.formula_extractor import output_dimensionality
    return _with_file(text, output_dimensionality)


def read_out_size_dim(text):
    """``SizeInfo.dim`` of ``mace.submission.resources_suggest.read_out_size`` (None when it reads no size)."""
    from mace.submission.resources_suggest import read_out_size
    info = _with_file(text, read_out_size)
    return None if info is None else info.dim


def batch_is_molecule(text):
    """``mace.gui.batch.is_molecule`` of the text as an output file."""
    from mace.gui.batch import is_molecule
    return _with_file(text, is_molecule)


def defects_dim(text):
    """``Geometry.dimensionality`` of ``mace.defects.structure.parse_geometry`` (None when no geometry)."""
    from mace.defects.structure import parse_geometry
    geom = parse_geometry(text)
    return None if geom is None else geom.dimensionality


def dummy_shrink(text):
    """``k_points`` and ``shrink_values`` that ``DummyFileCreator._extract_shrink`` reads from a deck's text."""
    import contextlib
    import io
    from mace.workflow.dummy_file_creator import DummyFileCreator
    with contextlib.redirect_stdout(io.StringIO()):
        got = DummyFileCreator()._extract_shrink(text.splitlines(keepends=True), {})
    return {k: got.get(k) for k in ("k_points", "shrink_values")}


def host_shrink_of(text):
    """``mace.defects.deck_edit.host_shrink`` of the deck the text classifies as (``host_spin="keep"``)."""
    from mace.defects.deck_edit import classify_host, host_shrink
    return host_shrink(classify_host(text, host_spin="keep")[0])
