"""Restart quality within one ordering, pinned (MAG-SPEC §11.5): a chain of one magnetic ordering restarts each
step from its own parent's density matrix only, and the ordering is held by the density, then by its ATOMSPIN
record again.

The parent is the deck ``mace convert`` writes from ``tests/data/mcif/NiO_afm_R-3m.mcif`` (NiO's type II ordering,
ATOMSPIN from the file's moments), an SP; two more steps are planned with ``guessp_restart`` on, through the
engine's own planning (``generate_numbered_calculation``) with fake finished outputs, as
``tests/test_int_fix_p456_guessp_atomspin.py`` drives it: the stand-in for opt2d12 carries the ATOMSPIN of the deck
it is given, as the real one does. A restart between a ferromagnetic deck and a deck without spin is refused.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from helpers import MACE_CLI
from mace.workflow import guessp_chain
from mace.workflow.planner import WorkflowPlanner
from test_guessp_engine_chain import F9, _engine

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")

MCIF = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"


@pytest.fixture(scope="module")
def parent_deck(tmp_path_factory):
    """The SP deck of the ordering, as the planner's default CIF conversion writes it."""
    import os
    tmp = tmp_path_factory.mktemp("convert")
    (tmp / "in").mkdir()
    shutil.copyfile(MCIF, tmp / "in" / MCIF.name)
    opts = tmp / "opts.json"
    opts.write_text(json.dumps(WorkflowPlanner.enter_cif_config("SP")))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(HOME=str(tmp), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--options_file",
                        str(opts), "--cif_dir", str(tmp / "in"), "--output_dir", str(tmp / "out")],
                       cwd=str(tmp), env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    (deck,) = sorted((tmp / "out").glob("*.d12"))
    text = deck.read_text()
    assert "ATOMSPIN" in _lines(text) and "SPIN" in _lines(text), text
    return text


def _lines(text):
    return [x.strip() for x in text.splitlines()]


def _record(text):
    """The deck's ATOMSPIN record: the keyword, the count and the lines of (atom, spin) pairs."""
    lines = _lines(text)
    i = lines.index("ATOMSPIN")
    n, out, k = int(lines[i + 1]), lines[i:i + 2], i + 2
    while sum(len(x.split()) for x in out[2:]) < 2 * n:
        out.append(lines[k])
        k += 1
    return out


def _without(text, record):
    """``text`` without its ATOMSPIN record."""
    lines = text.splitlines(keepends=True)
    stripped = [x.strip() for x in lines]
    i = stripped.index("ATOMSPIN")
    return "".join(lines[:i] + lines[i + len(record):])


def _carrying(eng, given, title):
    """opt2d12 as the engine calls it: the follow-up is the deck it is given (--d12-file) with its own title, so it
    carries that deck's ATOMSPIN as the real one does."""
    def run(script_path, work_dir, args=None, input_data=None):
        args = list(args or [])
        target = next(a for a in args if a.endswith("_temp_config.json"))
        base = json.loads(Path(target).read_text())["calculation_type"]
        parent = Path(args[args.index("--d12-file") + 1]).read_text()
        given.append(parent)
        body = "".join(parent.splitlines(keepends=True)[1:])
        text = "".join(x for x in body.splitlines(keepends=True) if x.strip() != "GUESSP")
        (Path(work_dir) / f"pto_{base}_generated.d12").write_text(title + "\n" + text)
        return True, "", ""
    eng.run_script_in_isolated_directory = run


def _step(tmp_path, name, deck_text, calc_id, settings, target, f9=F9):
    (tmp_path / name).mkdir()
    eng = _engine(tmp_path / name, source_type="SP", source_deck=deck_text, f9=f9,
                  execution_settings={"guessp_restart": True})
    eng.db.calc["calc_id"] = calc_id
    if settings is not None:
        eng.db.calc["settings_json"] = json.dumps(settings)
    given = []
    _carrying(eng, given, "nio_" + target.lower())
    assert eng.generate_numbered_calculation(calc_id, target), "the engine generated no step"
    created = eng.db.created[-1]
    return Path(created["input_file"]).read_text(), created["settings"], given


def test_each_step_restarts_from_its_own_parent_and_the_ordering_is_held(parent_deck, tmp_path):
    record = _record(parent_deck)
    # step 2: restarts from the SP's matrix: GUESSP, no ATOMSPIN, the record kept in its settings
    child, child_settings, given = _step(tmp_path, "two", parent_deck, "c1", None, "FREQ")
    assert _record(given[0]) == record
    assert "ATOMSPIN" not in _lines(child) and "GUESSP" in _lines(child), child[:2000]
    assert child_settings["guessp_from"] == "c1"
    assert child_settings["guessp_atomspin"] == record
    # step 3 from step 2 (its own parent, c2): opt2d12 is given step 2's deck with the record back; it restarts
    # from c2's matrix in turn and keeps the record for the step after it
    settings = dict(child_settings, workflow_step=2)
    third, third_settings, given = _step(tmp_path, "three", child, "c2", settings, "SP")
    (fed,) = given
    assert _record(fed) == record and "GUESSP" in _lines(fed)
    assert third_settings["guessp_from"] == "c2"
    assert "ATOMSPIN" not in _lines(third) and third_settings["guessp_atomspin"] == record


def test_a_step_that_does_not_restart_has_the_record_again(parent_deck, tmp_path):
    record = _record(parent_deck)
    child, child_settings, _ = _step(tmp_path, "two", parent_deck, "c1", None, "FREQ")
    third, third_settings, _ = _step(tmp_path, "three", child, "c2", dict(child_settings, workflow_step=2), "SP",
                                     f9=None)
    assert _record(third) == record
    assert "guessp_from" not in third_settings and "GUESSP" not in _lines(third)


def test_no_restart_between_a_ferromagnetic_deck_and_a_deck_without_spin(parent_deck):
    record = _record(parent_deck)
    plain = _without(parent_deck, record)          # spin-polarized with no starting pattern: it starts ferromagnetic
    no_spin = "".join(x for x in plain.splitlines(keepends=True) if x.strip() != "SPIN")
    assert guessp_chain.refusal(plain, no_spin) is not None
    assert guessp_chain.refusal(plain, plain) is None            # the same spin treatment and geometry restart
