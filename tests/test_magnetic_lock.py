"""A magnetic study's ordering with a net moment holds its net spin for its first SCF cycles (CRYSTAL's SPINLOCK),
when every magnetic site's starting moment is explicit.

Measured on HPCC (CRYSTAL23, PBEsol0-3c, 2026-12-03): the ferromagnetic CrI3 monolayer of the example suite, as
`mace convert --magnetic-with-fm` wrote it (ATOMSPIN only), relaxed to the antiferromagnetic state in 95 cycles;
the same deck with SPINLOCK 6 10 (6 = 2 Cr x 3 μB) stayed ferromagnetic and converged in 24 cycles, 32.8 meV per
CrI3 below the antiferromagnetic state. MACE's default ion for Cr is Cr2+ (4 μB): SPINLOCK 8 10 ended
ferromagnetic only after 89 cycles. So the lock is written only from your moments or a magnetic CIF's, never from
MACE's table or a file's oxidation number; it is n = the net of the starting moments per magnetic site times the
magnetic atoms of the written cell, at the parity of the cell's electrons (CRYSTAL refuses the other parity), for
10 cycles; not with SMEAR or in a geometry optimization unless asked (CRYSTAL23 manual p. 128).

Everything through ``mace_cli`` as a subprocess (MCP through the real server). The row notes come from three real
outputs (tests/data/magnetic_runs/, the node's name and the run folder trimmed as in test_screened_hybrid_spin):
cri3_fm_pbesol03c_unlocked.out.xz (the FM deck as written, ended antiferromagnetic), cri3_fm_pbesol03c_spinlock8
.out.xz (SPINLOCK 8 10, ended ferromagnetic), cri3_fm_pbesol03c_spinlock6_50.out (SPINLOCK 6 50, converged at
cycle 24 while locked); the decks and studies beside them are made in the tests, each edit stated.
"""
import json
import lzma
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.magnetic import texts
from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF, conventional, p1_cif
from test_mag_c_convert_cli import CRYSTAL_GOLD, atomspin, err, group, options, tree  # noqa: F401
from test_mag_c_question import _driven
from test_mag_f_mcp import OPTIONS
from test_mcp_codes import _error, _ok, root, server  # noqa: F401

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

DATA = REPO_ROOT / "tests" / "data" / "magnetic_runs"
SUITE = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "CrI3" / "MAGNETIC"
CRI3 = "CrI3_SLAB_SP_symm_PBESOL03C_SOLDEF2MSVP"
FM = ("--magnetic-order", "ferromagnetic")
STUDY_AFM = ("--magnetic-order", "antiferromagnetic", "--magnetic-cell", "this", "--magnetic-pick", "all",
             "--magnetic-with-fm")


def _work(tmp_path, options, name="w", cif=NIO_CIF, **changes):
    w = tmp_path / name
    w.mkdir()
    (w / "NiO.cif").write_text(cif, encoding="utf-8")
    (w / "cif2d12_options.json").write_text(json.dumps(dict(options, **changes), indent=2), encoding="utf-8")
    return w


def convert(tmp_path, work, *flags):
    return mace(child_env(tmp_path, COLUMNS="200"), "convert", "--batch", *flags, cwd=work)


def lock(text):
    """The SPINLOCK record of a deck ("6 10"), or None; and how many SPINLOCK records it holds."""
    found = re.findall(r"^SPINLOCK\n([^\n]*)$", text, re.M)
    return (found[0] if found else None), len(found)


def deck(work, oid, material="NiO"):
    return next((work / material / oid).glob("*.d12")).read_text(encoding="utf-8")


def study(work, material="NiO"):
    return {o["id"]: o for o in json.loads((work / material / "magnetic_orderings.json").read_text())["orderings"]}


# --- 1, 3: the rule on NiO, in the written cell ------------------------------------------------------------------

def test_your_moment_locks_the_ferromagnetic_start(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2")
    assert p.returncode == 0, p.stderr[-2000:]
    text = deck(w, "FM")
    assert lock(text) == ("2 10", 1)
    assert text.index("SPINLOCK") < text.index("TOLINTEG")
    assert "Note: FM: SPINLOCK 2 for 10 SCF cycles (the net of the starting moments: Ni 2 μB x 1)" in p.stdout
    assert study(w)["FM"]["lock"] == {"nspin": 2, "cycles": 10, "source": "rule", "x": 2.0}


def test_the_table_moment_writes_no_lock_and_the_deck_of_today(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *FM)
    assert p.returncode == 0, p.stderr[-2000:]
    text = deck(w, "FM")
    assert lock(text) == (None, 0)
    assert text == (CRYSTAL_GOLD / "FM.d12").read_text(encoding="utf-8")
    assert ("Note: FM: no spin lock: the starting moments are MACE's default ions (high-spin Ni2+ 2 μB). To have "
            "CRYSTAL hold this ferromagnetic start for its first SCF cycles, give each magnetic element's moment "
            "with --magnetic-moment Ni=MUB (MUB: its moment in μB).") in p.stdout
    assert "lock" not in study(w)["FM"]                      # a study without a lock is the one written before


def test_the_written_cell_counts_not_the_input_cell(tmp_path, options):
    """NiO's conventional cell (4 Ni, 8 atoms, P1) is written in Fm-3m with one ATOMSPIN atom: SPINLOCK 2."""
    w = tmp_path / "conv"
    w.mkdir()
    p1_cif(w / "NiO.cif", conventional())
    (w / "cif2d12_options.json").write_text(json.dumps(options), encoding="utf-8")
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2")
    assert p.returncode == 0, p.stderr[-2000:]
    text = deck(w, "FM")
    assert group(text) == 225 and len(atomspin(text)) == 1
    assert lock(text) == ("2 10", 1)


def test_an_oxidation_number_sets_the_moment_but_no_lock(tmp_path, options):
    """A file's oxidation numbers (Ni 2, O -2) give the Ni2+ moment and the ATOMSPIN record, but no SPINLOCK: a
    wrong spin state (a low-spin ion) would be held."""
    oxi = NIO_CIF.replace("loop_\n_atom_site_label", "loop_\n_atom_type_symbol\n_atom_type_oxidation_number\n"
                                                     "Ni 2\nO -2\nloop_\n_atom_site_label")
    w = _work(tmp_path, options, cif=oxi)
    p = convert(tmp_path, w, *FM)
    assert p.returncode == 0, p.stderr[-2000:]
    text = deck(w, "FM")
    assert lock(text) == (None, 0) and atomspin(text)
    assert "the starting moments come from the file's oxidation numbers (high-spin Ni2+ 2 μB)" in p.stdout
    assert "lock" not in study(w)["FM"]


# --- 2: the suite's CrI3 study ---------------------------------------------------------------------------------------

def test_the_cri3_study_with_cr3(tmp_path):
    w = tmp_path / "cri3"
    w.mkdir()
    for name in ("CrI3.cif", "cif2d12_options.json"):
        shutil.copyfile(SUITE / name, w / name)
    p = convert(tmp_path, w, *STUDY_AFM, "--magnetic-moment", "Cr=3")
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w, "FM", "CrI3")) == ("6 10", 1)
    afm = deck(w, "AFM-1", "CrI3")
    assert lock(afm) == (None, 0)
    assert afm == (SUITE / "CrI3" / "AFM-1" / (CRI3 + ".d12")).read_text(encoding="utf-8")
    st = study(w, "CrI3")
    assert st["FM"]["lock"] == {"nspin": 6, "cycles": 10, "source": "rule", "x": 6.0}
    assert "lock" not in st["AFM-1"]
    assert "Note: FM: SPINLOCK 6 for 10 SCF cycles (the net of the starting moments: Cr 3 μB x 2)" in p.stdout


# --- 5: parity and rounding --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("x, electrons, n", [(6, 198, 6), (6, 366, 6), (7, 198, 8), (-7, 198, -8), (1.6, 36, 2),
                                             (1, 36, 2), (2, 35, 3), (5, 199, 5), (0.4, 36, 0), (-1.2, 36, -2)])
def test_the_nearest_value_the_electrons_allow(x, electrons, n):
    from mace.magnetic.crystal import nearest_spin
    assert nearest_spin(x, electrons) == n


@pytest.mark.parametrize("flags, record, rounded", [
    (("--magnetic-moment", "Ni=1.6"), "2 10", "; 1.6 rounded to 2, the nearest value 36 electrons allow"),
    (("--magnetic-moment", "Ni=1"), "2 10", "; 1 rounded to 2, the nearest value 36 electrons allow"),
    (("--magnetic-moment", "Ni=2", "--net-charge", "1"), "3 10", "; 2 rounded to 3, the nearest value 35 electrons "
                                                                 "allow")], ids=["1.6", "tie", "charged"])
def test_the_parity_and_the_rounding_note(tmp_path, options, flags, record, rounded):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *FM, *flags)
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w, "FM")) == (record, 1)
    assert rounded + ")" in p.stdout


# --- 6: the cycles, your SPINLOCK, SMEAR, OPT, the options file ------------------------------------------------------

@pytest.mark.parametrize("cycles, record, source", [("0", None, None), ("30", "2 30", "yours"),
                                                     ("-5", "2 -5", "yours")])
def test_the_cycles_you_set(tmp_path, options, cycles, record, source):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2", "--magnetic-lock-cycles", cycles)
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w, "FM"))[0] == record
    entry = study(w)["FM"]
    assert (entry.get("lock") or {}).get("source") == source


def test_your_spinlock_wins_and_is_written_once(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2", "--spinlock", "4")
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w, "FM")) == ("4 50", 1)
    assert study(w)["FM"]["lock"] == {"nspin": 4, "cycles": 50, "source": "yours"}


@pytest.mark.parametrize("change, reason", [({"use_smearing": True, "smearing_width": 0.01}, "smear"),
                                            ({"calculation_type": "OPT"}, "opt")], ids=["smear", "opt"])
def test_no_lock_with_smear_or_in_an_optimization_unless_asked(tmp_path, options, change, reason):
    w = _work(tmp_path, options, **change)
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2")
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w, "FM")) == (None, 0)
    assert "lock" not in study(w)["FM"]
    assert texts.NO_LOCK[reason].format(id="FM") in p.stdout
    w2 = _work(tmp_path, options, name="asked", **change)
    p = convert(tmp_path, w2, *FM, "--magnetic-moment", "Ni=2", "--magnetic-lock-cycles", "10")
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w2, "FM")) == ("2 10", 1)


def test_the_options_file_keeps_the_cycles(tmp_path, options):
    w = _work(tmp_path, options, magnetic_order="ferromagnetic", magnetic_moments={"Ni": 2},
              magnetic_lock_cycles=20)
    p = convert(tmp_path, w)
    assert p.returncode == 0, p.stderr[-2000:]
    assert lock(deck(w, "FM")) == ("2 20", 1)
    from mace.magnetic import study as study_mod
    keep, _ = study_mod.Request(order="ferromagnetic", lock_cycles=20).saved("_")
    assert keep["magnetic_lock_cycles"] == 20


def test_the_flag_without_an_order_is_refused(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, "--magnetic-lock-cycles", "10")
    assert p.returncode == 2
    assert err(p) == "mace convert: " + texts.NEEDS_ORDER.format(flag="--magnetic-lock-cycles")
    assert tree(w) == ["NiO.cif", "cif2d12_options.json"]


# --- 7: Quantum ESPRESSO refuses it ------------------------------------------------------------------------------------

QE = ("--calc-type", "SP", "--method-functional", "PBE", "--method-dispersion", "none")


def test_quantum_espresso_refuses_the_flag(tmp_path):
    w = tmp_path / "qe"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "NiO.cif", *QE, *FM,
             "--magnetic-lock-cycles", "10", cwd=w)
    assert p.returncode == 2
    assert texts.LOCK_QE in p.stdout + p.stderr
    assert sorted(x.name for x in w.iterdir()) == ["NiO.cif"]


def test_quantum_espresso_refuses_the_options_file_key(tmp_path):
    w = tmp_path / "qe"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    (w / "o.json").write_text(json.dumps({"values": {"magnetic.order": "ferromagnetic",
                                                     "magnetic.lock_cycles": 10}}), encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "NiO.cif", *QE, "--options-file", "o.json",
             cwd=w)
    assert p.returncode == 2
    assert "o.json: " + texts.LOCK_QE in p.stdout + p.stderr


def test_mcp_offers_it_for_crystal_only(server, root):
    (root / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    qe = _ok(server.call("setup_code_options", {"code": "qe", "structure": "NiO.cif", "calc_type": "SP"}))
    assert "magnetic_lock_cycles" not in qe["values_schema"]["properties"]
    _error(server.call("setup_code_preview", {"code": "qe", "structure": "NiO.cif", "calc_type": "SP",
                                              "values": {"magnetic_order": "ferromagnetic",
                                                         "magnetic_lock_cycles": 10}}, timeout=300))
    sc = _ok(server.call("setup_d12_preview", {"structure": "NiO.cif", "options": OPTIONS,
                                               "magnetic": {"order": "ferromagnetic", "moments": {"Ni": 2},
                                                            "lock_cycles": 20}}, timeout=600))
    (fm,) = [d for d in sc["decks"] if d["name"].split("/")[:2] == ["NiO", "FM"]]
    assert lock(fm["text"]) == ("2 20", 1)
    assert "Note: FM: SPINLOCK 2 for 20 SCF cycles (the net of the starting moments: Ni 2 μB x 1)" in sc["log"]


# --- 8: the question -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("calc, answer, record", [("OPT", "", None), ("OPT", "10", "2 10"), ("OPT", "0", None),
                                                   ("SP", "", "2 10"), ("SP", "0", None)],
                         ids=["opt-enter", "opt-ten", "opt-off", "sp-enter", "sp-off"])
def test_the_question_asks_after_custom_moments(tmp_path, calc, answer, record):
    """Custom with the moment as offered (Ni 2 μB, yours): the step after it. OPT is the questions' default
    calculation type (the Enter path): an optimization takes the lock only when a number is typed, as the prompt
    says; an SP (the custom path, "1" at Select calculation type) takes the shown 10 on Enter."""
    w = tmp_path / "q"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    path = [] if calc == "OPT" else [(r"use these default settings\?", "n"), (r"[Uu]se these .*advanced", "n"),
                                     (r"Select calculation type", "1"), (r"Use spin-polarized calculation\?", "y")]
    rc, prompts = _driven(tmp_path, w, path + [(r"Select Magnetic order", "6"), (r"Hold the starting net spin", answer)])
    assert rc == 0, prompts[-6:]
    assert texts.LOCK_PROMPT.rstrip() in [q.rstrip() for q in prompts]
    decks = [d for d in w.rglob("*.d12")]
    assert decks and all(("_%s_" % calc) in d.name and lock(d.read_text())[0] == record for d in decks), decks


def test_the_question_does_not_ask_with_the_table_moments(tmp_path):
    w = tmp_path / "q"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    rc, prompts = _driven(tmp_path, w, [(r"Select Magnetic order", "3")])
    assert rc == 0, prompts[-6:]
    assert not any("Hold the starting net spin" in q for q in prompts)
    assert all(lock(d.read_text())[0] is None for d in w.rglob("*.d12"))


# --- 10: follow-ups -----------------------------------------------------------------------------------------------------

def _opt2d12(tmp_path, d12, calc_type, out):
    out.mkdir()
    p = mace(child_env(tmp_path), "opt2d12", "--d12-file", str(d12), "--non-interactive", "--calc-type", calc_type,
             "--output-dir", str(out), cwd=d12.parent)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    (child,) = list(out.glob("*.d12"))
    return p, child.read_text(encoding="utf-8")


@pytest.fixture
def locked_study(tmp_path, options):
    w = _work(tmp_path, options, name="study")
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2")
    assert p.returncode == 0, p.stderr[-2000:]
    return next((w / "NiO" / "FM").glob("*.d12"))


def test_a_single_point_child_keeps_the_rule_lock(tmp_path, locked_study):
    _, text = _opt2d12(tmp_path, locked_study, "SP", tmp_path / "sp")
    assert lock(text) == ("2 10", 1)


def test_an_optimization_child_leaves_the_rule_lock_out(tmp_path, locked_study):
    p, text = _opt2d12(tmp_path, locked_study, "OPT", tmp_path / "opt")
    assert lock(text) == (None, 0)
    note = texts.LOCK_OPT_CHILD.format(n=2, c=10)
    assert (p.stdout + p.stderr).count(note) == 1


def test_an_optimization_child_keeps_a_lock_you_gave(tmp_path, options):
    w = _work(tmp_path, options, name="yours")
    p = convert(tmp_path, w, *FM, "--magnetic-moment", "Ni=2", "--magnetic-lock-cycles", "30")
    assert p.returncode == 0, p.stderr[-2000:]
    _, text = _opt2d12(tmp_path, next((w / "NiO" / "FM").glob("*.d12")), "OPT", tmp_path / "opt")
    assert lock(text) == ("2 30", 1)


@pytest.mark.parametrize("case", ["outside a study", "unreadable study file"])
def test_an_optimization_child_outside_the_rule_is_as_before(tmp_path, locked_study, case):
    """A hand-written locked deck outside any study, and a study file that cannot be read: the lock is carried
    as by every other parent."""
    if case == "outside a study":
        alone = tmp_path / "alone"
        alone.mkdir()
        d12 = alone / locked_study.name
        shutil.copyfile(locked_study, d12)
    else:
        d12 = locked_study
        (locked_study.parent.parent / "magnetic_orderings.json").write_text("{not json", encoding="utf-8")
    p, text = _opt2d12(tmp_path, d12, "OPT", tmp_path / "opt")
    assert lock(text) == ("2 10", 1)
    assert "left out of this geometry optimization" not in p.stdout + p.stderr


def test_opt_child_returns_the_same_object_off_the_rule(tmp_path):
    from mace.magnetic.crystal import opt_child
    opts = {"spinlock": 2, "spinlock_cycles": 10, "calculation_type": "OPT"}
    assert opt_child(tmp_path / "missing" / "x.d12", opts) is opts
    assert opt_child(None, opts) is opts
    plain = {"calculation_type": "OPT"}
    assert opt_child(tmp_path / "x.d12", plain) is plain


# --- 11: the stored row's note ---------------------------------------------------------------------------------------------

def _cri3_tree(root, oid, out_text, deck_text):
    """The CrI3 study (antiferromagnetic with the ferromagnetic state, MACE's table moments, as MAG-i wrote it) with
    one run in ``oid``'s folder: ``deck_text`` beside the output."""
    from mace.magnetic import crystal, study as study_mod
    root.mkdir(parents=True, exist_ok=True)
    src = root / "CrI3.cif"
    shutil.copyfile(SUITE / "CrI3.cif", src)
    st = study_mod.plan(crystal._structure(src, "SLAB"), study_mod.Request(order="antiferromagnetic", pick="all",
                                                                            with_fm=True), code="crystal", source=src)
    folders = {e["id"]: f for e, _m, f in study_mod.write(st, study_mod.pick(st), root, name="CrI3")}
    folder = folders[oid]
    (folder / (CRI3 + ".out")).write_text(out_text)
    (folder / (CRI3 + ".d12")).write_text(deck_text)
    study_mod.add_inputs(folder.parent, oid, [folder / (CRI3 + ".d12")])
    return folder / (CRI3 + ".out")


def _stored(root, out):
    from mace.properties import registry
    db = root / "materials.db"
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze",
                        "--extract-properties", str(out.parent.parent), "--register", "--db-path", str(db)],
                       cwd=str(root), env=child_env(root), capture_output=True, text=True, timeout=600,
                       stdin=subprocess.DEVNULL)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    with sqlite3.connect(str(db)) as conn:
        (calc,) = [c for c, f in conn.execute("SELECT calc_id, output_file FROM calculations")
                   if f and Path(f).name == out.name]
        return registry.stored_values(conn, calc)


def _suite_deck(oid):
    """The suite's deck of the ordering, without a SPINLOCK record (the FM deck has one since its study gives Cr 3
    μB): the deck the run beside it ran, with the edit each test states."""
    return re.sub(r"SPINLOCK\n[^\n]*\n", "", (SUITE / "CrI3" / oid / (CRI3 + ".d12")).read_text())


def test_an_unlocked_ferromagnetic_run_that_was_not_kept_gets_the_advice(tmp_path):
    out = _cri3_tree(tmp_path / "t", "FM", lzma.decompress((DATA / "cri3_fm_pbesol03c_unlocked.out.xz")
                                                            .read_bytes()).decode(), _suite_deck("FM"))
    got = _stored(tmp_path / "t", out)
    assert got["magnetic_order_kept"] is False and got["magnetic_state_reached"] == "antiferromagnetic"
    assert got["magnetic_order_note"] == (texts.ORDER_NOTE.format(id="FM", state="antiferromagnetic",
                                                                  asked="ferromagnetic") + " "
                                          + texts.ORDER_ADVICE.format(asked="ferromagnetic"))
    assert "magnetic_spin_lock_to_end" not in got


def test_an_antiferromagnetic_run_that_was_not_kept_gets_the_statement_alone(tmp_path):
    """The HSEsol-3c AFM-1 run (ended antiferromagnetic) beside a copy of its deck whose ATOMSPIN sets both Cr up
    (edit: '1 1 2 -1' -> '1 1 2 1'), in the AFM-1 folder: the pattern set is not the one reached, net 0."""
    deck_text = _suite_deck("AFM-1")
    assert "1 1 2 -1" in deck_text
    out = _cri3_tree(tmp_path / "t", "AFM-1", (DATA / "cri3_afm1_hsesol3c.out").read_text(),
                     deck_text.replace("1 1 2 -1", "1 1 2 1"))
    got = _stored(tmp_path / "t", out)
    assert got["magnetic_order_kept"] is False
    assert got["magnetic_state_reached"] == "antiferromagnetic"
    assert got["magnetic_order_note"] == texts.ORDER_NOTE_PATTERN.format(id="AFM-1", state="antiferromagnetic")


def test_a_locked_run_that_was_not_kept_gets_the_statement_alone(tmp_path):
    """SPINLOCK 8 10 (ended ferromagnetic) beside the AFM-1 deck with that lock added, in the AFM-1 folder: the
    pattern set (Cr up and down) is not the one reached; the run was locked, so no advice."""
    deck_text = _suite_deck("AFM-1").replace("TOLINTEG\n", "SPINLOCK\n8 10\nTOLINTEG\n", 1)
    out = _cri3_tree(tmp_path / "t", "AFM-1", lzma.decompress((DATA / "cri3_fm_pbesol03c_spinlock8.out.xz")
                                                               .read_bytes()).decode(), deck_text)
    got = _stored(tmp_path / "t", out)
    assert got["magnetic_order_kept"] is False and got["magnetic_spin_lock_to_end"] is False
    state = got["magnetic_state_reached"]                   # the Cr up, the I slightly down: ferrimagnetic
    assert state != "antiferromagnetic"
    assert got["magnetic_order_note"] == texts.ORDER_NOTE.format(id="AFM-1", state=state, asked="antiferromagnetic")


def test_a_run_that_converged_under_its_lock_says_so(tmp_path):
    """SPINLOCK 6 50, converged at cycle 24 while locked (its deck: the suite's FM deck with that lock added)."""
    deck_text = _suite_deck("FM").replace("TOLINTEG\n", "SPINLOCK\n6 50\nTOLINTEG\n", 1)
    out = _cri3_tree(tmp_path / "t", "FM", (DATA / "cri3_fm_pbesol03c_spinlock6_50.out").read_text(), deck_text)
    got = _stored(tmp_path / "t", out)
    assert got["magnetic_spin_lock_to_end"] is True
    assert got["magnetic_order_note"] == texts.LOCK_TO_END.format(id="FM")


# --- the reached state of a run with a pattern: named on its intended sites ------------------------------------------

#: the CrI3 FM run with SPINLOCK 6 10 at PBEsol0-3c (dev node, 2026-12-04), its stored Mulliken spins: Cr 3.582 x 2,
#: each I -0.194 (induced, opposite to Cr), total 6.000; the pattern on the two Cr
R1 = ([3.582, 3.582] + [-0.194] * 6, [1, 1] + [0] * 6, 6.0)
#: CrI3 AFM-1 at PBEsol0-3c (its output's last ALPHA-BETA block): Cr 3.477 and -3.477, every I 0.000
AFM1 = ([3.477, -3.477] + [0.0] * 6, [1, -1] + [0] * 6, 0.0)
#: the FM start written without a lock, which slid to the AFM-1 state (cri3_fm_pbesol03c_unlocked.out.xz, the same
#: block): Cr 3.477 and -3.477 with the pattern Cr up, Cr up
SLID = ([3.477, -3.477] + [0.0] * 6, [1, 1] + [0] * 6, 0.0)


def test_induced_ligand_moments_do_not_make_a_ferromagnet_ferrimagnetic():
    from mace.magnetic import states
    moments, intended, total = R1
    got = states.reached(moments, intended, total=total)
    assert (got["state"], got["kept"], got["changed_sites"]) == ("ferromagnetic", True, [])


def test_without_a_pattern_the_rule_is_the_old_one():
    """No pattern: every site counts, as before (r1's moments are still named ferrimagnetic without one)."""
    from mace.magnetic import states
    moments, _, total = R1
    assert states.reached(moments, None, total=total)["state"] == "ferrimagnetic"
    assert states.reached(moments, [0] * 8, total=total)["state"] == "ferrimagnetic"
    assert states.reached([1.8, -1.5])["state"] == "ferrimagnetic"
    assert states.reached([1.7, 1.7, 0.15])["state"] == "ferromagnetic"


def test_a_true_ferrimagnet_with_its_pattern_stays_ferrimagnetic():
    from mace.magnetic import states
    got = states.reached([5.0, -4.0, 0.15, 0.15], [1, -1, 0, 0], total=1.3)
    assert (got["state"], got["kept"]) == ("ferrimagnetic", True)


@pytest.mark.parametrize("case, state, kept", [(AFM1, "antiferromagnetic", True), (SLID, "antiferromagnetic", False)],
                         ids=["afm-1", "fm-slid-to-afm"])
def test_the_real_crI3_rows_keep_their_state(case, state, kept):
    from mace.magnetic import states
    moments, intended, total = case
    got = states.reached(moments, intended, total=total)
    assert (got["state"], got["kept"]) == (state, kept)


def test_an_intended_site_that_lost_its_moment():
    """As ``kept`` judges it: a site under the threshold is not magnetic; the state is named on the intended sites
    that still are (one Cr up: ferromagnetic), and the order is not kept, the lost site named."""
    from mace.magnetic import states
    got = states.reached([3.5, -0.02] + [0.0] * 6, [1, -1] + [0] * 6, total=3.48)
    assert (got["state"], got["kept"], got["changed_sites"]) == ("ferromagnetic", False, [2])


# --- the energy against the study's FM run, as the Properties tab shows it ---------------------------------------------

@pytest.mark.parametrize("value, shown", [
    (-265.262, "-265.262000"),      # NiO AFM-2 against FM (QE, the suite: -5014.930571 - -5014.665309 eV per NiO)
    (32.802761, "32.802761"),       # CrI3 AFM-1 against FM at PBEsol0-3c (CRYSTAL: E -3839.3492742302 and -3839.3516851887)
    (0.0, "0.000000"),              # the FM run itself
    (1234.5678, "1234.567800"),     # a large difference
    (0.0123, "0.012300")])          # a small one
def test_the_energy_against_fm_is_shown_to_fixed_decimals(value, shown):
    """An energy of the system in meV, to CRYSTAL's printed precision as the other energies of a system (formation,
    adsorption): not two significant digits ("-2.7e+02")."""
    from mace.properties import registry, rows
    registry.load()
    got = rows.row("magnetic_energy_vs_fm_mev", value, None, "meV", None, None, "t", {}, False, None)
    assert got["display"] == shown
