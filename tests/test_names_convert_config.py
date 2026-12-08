"""`d12_from_config` on one CIF (NAMES-d2 row 3; N-16, C2N-102).

`process_file_with_config` copies the CIF into a new temporary folder and converts it from there into the CIF's own
folder. A second call on the same CIF replaces the first call's deck (1.1.6's rule for one CIF per call), and no
record of names (`.mace_names.json`) is written anywhere: the temporary copy is a folder MACE stages for itself, so
the converter neither reads nor writes one, whatever the output folder is.

At `$BASE` (49079106c) the converter wrote no record at all; this test keeps it so once `mace convert --cif-dir` keeps
a record in an output folder the user names (row 1).
"""
import json
import os
import tempfile

import pytest

from test_mag_b_study import NIO_CIF
from test_mag_c_convert_cli import options  # noqa: F401  (the module fixture: the Enter path's options, SP)

RECORD = ".mace_names.json"

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def test_two_calls_on_one_cif_write_one_deck_and_no_record(tmp_path, options, monkeypatch):
    from mace.codes.crystal.d12.d12_from_config import process_file_with_config
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp))          # the temporary folder of this process and of the converter
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    work = tmp_path / "proj"
    work.mkdir()
    cif = work / "NiO.cif"
    cif.write_text(NIO_CIF, encoding="utf-8")
    config = tmp_path / "opts.json"
    config.write_text(json.dumps(options, indent=2), encoding="utf-8")
    ok, text = process_file_with_config(str(cif), str(config))
    assert ok, text
    first = sorted(p.name for p in work.iterdir())
    deck = [n for n in first if n.endswith(".d12")]
    assert deck and deck[0].startswith("NiO_CRYSTAL_SP_") and len(deck) == 1, first
    ok, text = process_file_with_config(str(cif), str(config))
    assert ok, text
    assert sorted(p.name for p in work.iterdir()) == first == ["NiO.cif", deck[0]]
    assert not [p for p in tmp_path.rglob(RECORD)], [str(p) for p in tmp_path.rglob(RECORD)]
    assert not os.listdir(tmp)                      # each stage removed
