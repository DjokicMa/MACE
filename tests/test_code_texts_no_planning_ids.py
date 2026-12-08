"""No planning id in the texts QE and LAMMPS print (F456-152, QL-DOC F3; FIX-P456g3).

A user reads "(PQ-H0 F7)" or "QL-DEV §6" in a note or in ``--explain-defaults`` and has nothing to look it up in. Each
text names what the user can read instead: the code's manual or MACE's own guide. The check reads every refusal and
note string of both codes, every manual-default citation and presentation text, and what ``mace_cli`` prints for a
hybrid QE relaxation and for LAMMPS's ``--explain-defaults``.
"""
import re
import shutil

import pytest

from mace.codes import labels
from mace.codes.lammps import capabilities as lcaps
from mace.codes.lammps import defaults as ldefaults
from mace.codes.qe import capabilities as qcaps
from mace.codes.qe import defaults as qdefaults
from mace.codes.qe import write as qwrite

from test_cli_code_qe import DIAMOND_CIF, child_env, mace

#: the planning documents' ids (work packages, specs, findings) and a section sign: none is a page a user can open
PLANNING = re.compile(r"\b(?:PQ|PL|PLX|PX|PV|QL|QC|QA|LK|LC|LIV|DBV|CRT|FIX|REV|INT|SXS|UX|CON|CORE|CODES)-[A-Z0-9]+"
                      r"|\b(?:CORE|CODES|LIV|DBV) §|§")


def _texts():
    out = [("qe caps %s" % k, v) for k, v in qcaps.strings().items()]
    out += [("lammps caps %s" % k, v) for k, v in lcaps.strings().items()]
    out += [("qe write %s" % k, v) for k, v in vars(qwrite).items() if k.startswith("NOTE_") and isinstance(v, str)]
    for name, mod in (("qe", qdefaults), ("lammps", ldefaults)):
        for kind in mod.KINDS:
            for key in mod.settings(kind):
                md = mod.manual_default(key, kind)
                out.append(("%s manual %s %s" % (name, kind, key), md.citation))
        for table in ("NOT_SET", "HELP", "MODEL_HELP"):
            out += [("%s %s %s" % (name, table, k), v) for k, v in (getattr(mod, table, None) or {}).items()
                    if isinstance(v, str)]
    out += [("labels %r" % (k,), v) for k, v in labels.SHORT_REASONS.items() if k[0] in ("qe", "lammps")]
    return out


def test_no_planning_id_in_the_code_texts():
    assert [(w, t) for w, t in _texts() if PLANNING.search(t)] == []


def test_the_printed_notes_name_no_planning_id(tmp_path):
    """Through ``mace_cli``: a hybrid QE relaxation's notes and LAMMPS's MD and OPT ``--explain-defaults``."""
    pytest.importorskip("ase", reason="mace convert reads structures with ASE")
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    env = child_env(tmp_path)
    qe = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "OPT", DIAMOND_CIF.name, cwd=work)
    assert qe.returncode == 0, qe.stderr[-2000:]
    assert "Note: atoms only: Quantum ESPRESSO's hybrid stress does not match the energy" in qe.stdout   # the note is printed
    printed = qe.stdout + qe.stderr
    for kind in ("MD", "OPT"):
        ex = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", kind, "--explain-defaults",
                  DIAMOND_CIF.name, cwd=work)
        assert ex.returncode == 0, ex.stderr[-2000:]
        printed += ex.stdout + ex.stderr
    assert PLANNING.findall(printed) == []
