"""Tests for the Quantum ESPRESSO and LAMMPS tokens of ``mace/core/naming.py`` (PQ-A0; CORE contract §13).

Every expected name and part below is taken from the contracts, not from what the code prints (V2):

* CORE §13.2-§13.3 (``contracts/CORE.md``): the grammar ``<material>_<class>_<code>_<calc>_<method>[_<basis>]
  [_<tag>...]``, ``CODE_TOKENS`` (code name -> code token; PQ-A adds ``"qe": "qe"``, ``"lammps": "lmp"``) and
  the §13.5 examples ``diamond_dft_qe_opt_PBE_pdnc04``, ``SOD_md_lmp_nvt300K_UFF4MOF``,
  ``SOD_ff_lmp_sp_UFF4MOF``, ``SOD_ff_lmp_opt_UFF4MOF``.
* QE.md Q2 (``contracts/QE.md:208-220``) and QC16 (``:692``): QE writes ``<material>_dft_qe_<calc>_<method>
  [_<basis>][_<tag>]``; the basis is ``pdnc04`` (PseudoDojo NC SR v0.4) or ``pdnc05`` (PBE v0.5), never
  ``pdnc10``; the tags ``atomonly`` (relax) and ``pp<xc>`` (after ``atomonly``); the examples
  ``diamond_dft_qe_opt_HSE06-D3_pdnc04``, ``diamond_dft_qe_sp_PBE_pdnc04``,
  ``hBN_dft_qe_opt_PBE-D3_pdnc04_atomonly``.
* LAMMPS.md LK7 (``contracts/LAMMPS.md:133``): LAMMPS writes ``<material>_<class>_lmp_<calc>_<method>[_<tag>]``
  with the force-field methods ``UFF`` and ``UFF4MOF``; ``nvt298p15K`` is a calc token (CORE §13.2).
* CORE N4 (``contracts/CORE.md:1053``, review m4 ``:1147``): no existing name changes its material id; the
  legacy rule alone gives ``diamond_dft_qe``, ``SOD_ff_lmp`` and ``SOD_md_lmp_nvt300K_UFF`` for grammar names,
  so their id comes from ``parts.material`` (P8-A2's pre-check) or ``RunRecord.material_id`` (R2).

The "keeps its id" parts compare each name against the vocabularies as they were before PQ-A0
(``BASE_VOCAB``, read from ``mace/core/naming.py`` at ``1c9c0942``). The corpus part reads the names of the
read-only ``test/`` corpus and skips without it; run it under ``$RO``.
"""
import os
from pathlib import Path

import pytest

from corpus_golden import item_08
from helpers import REPO_ROOT
from mace.core import naming
from mace.core.identity import material_id_from_file
from mace.core.naming import (BASIS_TOKENS, CLASS_TOKENS, CODE_TOKENS, CODE_VOCAB, FF_METHODS,
                              RESERVED_CODE_TOKENS, NameParts, format_name, parse_name)
from mace.core.run import RunRecord

# mace/core/naming.py at 1c9c0942 (the PQ-A0 base): CODE_VOCAB :37, BASIS_TOKENS :42, FF_METHODS :43
BASE_VOCAB = {"CODE_VOCAB": frozenset({"crys"}), "BASIS_TOKENS": frozenset(), "FF_METHODS": frozenset()}

# (name, NameParts fields) from the contracts above; the tags in name order
NAMES = [
    ("diamond_dft_qe_opt_HSE06-D3_pdnc04", ("diamond", "dft", "qe", "opt", "HSE06-D3", "pdnc04")),
    ("diamond_dft_qe_sp_PBE_pdnc05", ("diamond", "dft", "qe", "sp", "PBE", "pdnc05")),
    ("diamond_dft_qe_sp_PBE_pdnc04", ("diamond", "dft", "qe", "sp", "PBE", "pdnc04")),
    ("diamond_dft_qe_opt_PBE_pdnc04", ("diamond", "dft", "qe", "opt", "PBE", "pdnc04")),
    ("hBN_dft_qe_opt_PBE-D3_pdnc04_atomonly",
     ("hBN", "dft", "qe", "opt", "PBE-D3", "pdnc04", ("atomonly",))),
    ("x_dft_qe_opt_PBE_pdnc04_atomonly-ppPBEsol",
     ("x", "dft", "qe", "opt", "PBE", "pdnc04", ("atomonly-ppPBEsol",))),
    ("x_dft_qe_opt_PBE_pdnc04_atomonly_ppPBEsol",
     ("x", "dft", "qe", "opt", "PBE", "pdnc04", ("atomonly", "ppPBEsol"))),
    ("SOD_ff_lmp_opt_UFF4MOF", ("SOD", "ff", "lmp", "opt", "UFF4MOF")),
    ("SOD_ff_lmp_sp_UFF4MOF", ("SOD", "ff", "lmp", "sp", "UFF4MOF")),
    ("SOD_md_lmp_nvt300K_UFF4MOF", ("SOD", "md", "lmp", "nvt300K", "UFF4MOF")),
    ("SOD_md_lmp_nvt298p15K_UFF4MOF", ("SOD", "md", "lmp", "nvt298p15K", "UFF4MOF")),
    ("SOD_md_lmp_nvt300K_UFF", ("SOD", "md", "lmp", "nvt300K", "UFF")),
]

# CORE.md:1053 and :1147 (verified there): what the legacy rule alone gives these grammar names
LEGACY_IDS = {"diamond_dft_qe_opt_PBE_pdnc04": "diamond_dft_qe", "SOD_ff_lmp_opt_UFF4MOF": "SOD_ff_lmp",
              "SOD_ff_lmp_sp_UFF4MOF": "SOD_ff_lmp", "SOD_md_lmp_nvt300K_UFF": "SOD_md_lmp_nvt300K_UFF"}


# --- 1. the vocabulary ----------------------------------------------------------------------------

def test_code_tokens():
    assert CODE_TOKENS == {"crystal": "crys", "qe": "qe", "lammps": "lmp"}
    assert set(CODE_TOKENS.values()) <= CODE_VOCAB
    assert {"crys", "qe", "lmp"} <= CODE_VOCAB
    assert not CODE_VOCAB & RESERVED_CODE_TOKENS


def test_basis_and_force_field_tokens():
    assert {"pdnc04", "pdnc05"} <= BASIS_TOKENS
    assert "pdnc10" not in BASIS_TOKENS                   # QC16: never added
    assert {"UFF", "UFF4MOF"} <= FF_METHODS
    # pinned, not edited by PQ-A0: the classes and the decimal temperature calc token (CORE §13.2)
    assert {"dft", "ff", "md"} <= CLASS_TOKENS
    assert naming.CALC_RE.fullmatch("nvt298p15K")


# --- 2. the contract names round trip -------------------------------------------------------------

@pytest.mark.parametrize("name,fields", NAMES, ids=[n for n, _ in NAMES])
def test_names_round_trip(name, fields):
    parts = NameParts(*fields)
    assert parse_name(name) == parts
    f = format_name(parts)                                # QE and LAMMPS write full names (N5)
    assert f.name == name
    assert parse_name(f.name, record=parts.tokens(), written_slots=f.written_slots) == parts


def test_pseudo_family_tokens_are_basis_pdnc10_a_tag():
    for tok in ("pdnc04", "pdnc05"):
        p = parse_name("diamond_dft_qe_sp_PBE_%s" % tok)
        assert p.basis == tok and p.tags == ()
        assert parse_name("diamond_dft_qe_sp_PBE_%s" % tok.upper()).basis == tok
    p = parse_name("diamond_dft_qe_sp_PBE_pdnc10")
    assert p.basis is None and p.tags == ("pdnc10",)
    with pytest.raises(ValueError, match="^N0: "):
        NameParts("diamond", "dft", "qe", "sp", "PBE", "pdnc10")


def test_force_field_needs_its_method():
    # ff/md take a force-field method (FF_METHODS); a DFT functional there is not a grammar name
    assert parse_name("SOD_md_lmp_nvt300K_PBE") is None
    with pytest.raises(ValueError, match="^N0: "):
        NameParts("SOD", "ff", "lmp", "opt", "PBE")


# --- 3. N4(b): a QE or LAMMPS material id is the run record's ------------------------------------

@pytest.mark.parametrize("name,fields", NAMES, ids=[n for n, _ in NAMES])
def test_material_id_from_the_run_record(name, fields, monkeypatch):
    parts = NameParts(*fields)
    f = format_name(parts)
    code = {token: code for code, token in CODE_TOKENS.items()}[parts.code]
    rec = RunRecord(code=code, calc_type=parts.calc,
                    material_id=parts.material, name_tokens=parts.tokens(), written_slots=f.written_slots)
    assert parse_name(f.name, record=rec.name_tokens, written_slots=rec.written_slots).material == rec.material_id
    assert material_id_from_file(name + ".out") == rec.material_id          # P8-A2's pre-check
    if name in LEGACY_IDS:
        # without the pre-check the legacy rule does not give the material (CORE N4(b))
        monkeypatch.setattr(naming, "parse_name", lambda stem, **kw: None)
        assert material_id_from_file(name + ".out") == LEGACY_IDS[name]


# --- 4. N4(a): no existing name parses differently or changes its material id ----------------------

def _names_under(rel):
    names = set()
    for p in (REPO_ROOT / rel).rglob("*"):
        if p.is_file():
            n = p.name[:-3] if p.name.endswith(".xz") else p.name
            if item_08._wanted(n):
                names.add(n)
    return sorted(names, key=str)


def _corpus_names():
    root = REPO_ROOT / "test"
    if not root.is_dir():
        pytest.skip("[needs corpus] test/ absent")
    if not any(root.iterdir()):
        pytest.skip("[needs corpus] test/ is an empty mount point: run under $RO")
    names = []
    for folder in item_08.CORPUS_DIRS:
        d = root / folder
        if d.is_dir():
            names += sorted((n for n in os.listdir(str(d)) if item_08._wanted(n) and (d / n).is_file()), key=str)
    return names


def _seen(names):
    return {n: (parse_name(Path(n).stem), material_id_from_file(n)) for n in names}


def _check_same_as_base(names, label, monkeypatch):
    assert names, label
    now = _seen(names)
    with monkeypatch.context() as m:
        for attr, value in BASE_VOCAB.items():
            m.setattr(naming, attr, value)
        base = _seen(names)
    moved = [(n, base[n], now[n]) for n in names if now[n] != base[n]]
    print("%s: %d names, %d parse" % (label, len(names), sum(1 for p, _ in now.values() if p is not None)))
    # F456-05's 13 suite final structures move to their run's id (tests/final_ids.py), and nothing else
    from final_ids import FINAL_ID_MOVES
    moved = [x for x in moved if not (x[1][0] == x[2][0] and FINAL_ID_MOVES.get(x[0]) == (x[1][1], x[2][1]))]
    assert label != "suite" or sum(n in FINAL_ID_MOVES and now[n] != base[n] for n in names) == len(FINAL_ID_MOVES)
    assert not moved, "a name parses differently or changes its id (a stop, hand the list over): %r" % (moved,)


def test_suite_and_repo_names_keep_their_ids(monkeypatch):
    for label, names in (("suite", item_08._suite_names(REPO_ROOT)), ("tests/data", _names_under("tests/data")),
                         ("examples/gui", _names_under("examples/gui"))):
        _check_same_as_base(names, label, monkeypatch)


def test_corpus_names_keep_their_ids(monkeypatch):
    _check_same_as_base(_corpus_names(), "corpus", monkeypatch)


def test_base_vocabulary_check_sees_a_move(monkeypatch):
    # the comparison is not vacuous: a QE name parses now and not with the base vocabulary
    with pytest.raises(AssertionError, match="parses differently"):
        _check_same_as_base(["diamond_dft_qe_opt_PBE_pdnc04.out"], "synthetic", monkeypatch)
