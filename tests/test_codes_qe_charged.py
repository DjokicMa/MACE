"""Charged Quantum ESPRESSO cells (PQ-CHG; QE_PARITY.md §2.16 P1, §5 Q7 "alt", round 27 item 7; charged molecules:
"4 a", Marcus Djokic, 2026-11-14, tests/test_qe_charged_cells.py).

``qe.tot_charge`` (flag ``--net-charge``, CRYSTAL's spelling) writes pw.x's ``tot_charge`` on a 3D structure and on a
molecule; a charged 2D or 1D structure is refused before any file with the per-dimension texts of the record's
``charged_cells`` (one table: ``offer()``, the spec's ``check_fn`` and the writer). Every charged 3D run notes the
compensating jellium background (INPUT_PW ``tot_charge``, ``PW/Doc/INPUT_PW.def@qe-7.4.1:779-789``: "In a
periodic calculation a compensating jellium background is inserted to remove divergences if the cell is not
neutral") and follows CRYSTAL's odd-electron rule (``mace/codes/crystal/d12/ion_charges.py``, ``plan_charge_setup``:
"SPINLOCK {value} is even, but {n} electrons need an odd nalpha-nbeta"; "{n} electrons per cell is odd and no spin
state was given, so the deck stays closed shell (a half-filled band)"; "a fractional electron count; no spin state
is set for it").

Electron counts (V2, hand count): the synthetic C file carries ``z_valence`` 4, PseudoDojo NC SR v0.4.1's
``C_std.upf`` (``PQ_H0_REPORT.md:84``); diamond's primitive cell holds 2 C atoms, so 8 electrons neutral,
8 − 2 = 6 (even) at charge +2, 8 − 1 = 7 (odd) at charge +1, 8 − 0.5 = 7.5 at +0.5.

pw.x 7.4.1 with an odd count, ``nspin = 1`` and fixed occupations (step 0, read in the qe-7.4.1 sources, never
recalled): ``PW/src/setup.f90:350-352`` only prints "the system is metallic, specify occupations" (``infomsg``,
``UtilXlib/error_handler.f90:101-124``, writes and returns); ``PW/src/iweights.f90`` fills the bands
``ibnd <= NINT(nelec)/degspin`` (3 of 7 / 2 = 3.5), so 6 of 7 electrons; ``PW/src/electrons.f90:1062-1066`` then
stops: "charge is wrong: smearing is needed". So the writer refuses that case and names the fix.

pw.x evidence (PQ-CHG step 4, one dev-node session; the inputs are the two goldens' settings written by the
branch's writer with the bundled PseudoDojo NC SR PBE v0.4.1 family, not the goldens' synthetic UPFs): the deciding
lines are quoted at ``test_diamond_charge_p2`` and ``test_diamond_charge_p1_lock1`` (outputs not committed).
"""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace import codes
from mace.codes import base, schema
from mace.codes.qe import capabilities as caps
from mace.codes.qe import schema as qs
from mace.codes.qe import write
from mace.core.intent import Intent
from mace.core.methods import MethodDescriptor
from mace.core.refusal import Refusal, RefusedError
from mace.core.selection import OfferContext, PartialSelection

import qe_cells as cells
from conftest import REPO_ROOT
from test_codes_qe_write import ENTRY, GOLDEN, _write, pseudo, pwi_keys, write_case  # noqa: F401 (pseudo: a fixture)

MACE_CLI = REPO_ROOT / "mace_cli"
R8S = {2: caps.R8_2D, 1: caps.R8_1D}


@pytest.fixture(scope="module", autouse=True)
def qe_code():
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(ENTRY)
        added = True
    yield
    if added:
        codes._unregister("qe")


def _system(text):
    return [line.strip() for line in text.split("&SYSTEM")[1].split("/\n")[0].splitlines() if line.strip()]


def _golden(case):
    folder = GOLDEN / case
    pwi = (folder / "job.pwi").read_text(encoding="utf-8")
    run = json.loads((folder / "job.mace.json").read_text(encoding="utf-8"))["run"]
    return pwi, run


def _molecule():
    # CO, 1.128 Å: a 0D cell (any 0D structure; the refusal comes before any file)
    return cells.molecule((6, 8), ((0.0, 0.0, 0.0), (0.0, 0.0, 1.128)))


# --- (1) the goldens (byte-compared in tests/test_codes_qe_write.py; their charge facts here) --------------------

def test_diamond_charge_p2():
    # pw.x 7.4.1 on dev-amd20, 2026-11-05 (this case's settings, bundled PBE v0.4.1 C_std.upf, 4 MPI ranks):
    #   "number of electrons       =         6.00"
    #   "!    total energy              =     -25.55035913 Ry"  "convergence has been achieved in   6 iterations"
    #   "JOB DONE."  (no "Error in routine")
    pwi, run = _golden("diamond_sp_charge_p2")
    assert "tot_charge = 2.0" in _system(pwi)
    assert run["qe"]["n_electrons"] == 6.0                       # 2 × 4 − 2 (module docstring)
    assert caps.N5 in run["qe"]["notes"]
    assert run["charge"] == 2 and run["charge_set"] is True
    assert run["options"]["qe.tot_charge"] == {"value": 2.0, "origin": "user", "note": ""}
    keys = pwi_keys(pwi)
    assert keys["nspin"] == "2" and keys["occupations"] == "'smearing'"   # even count: QE's default, no odd note
    assert not any("is odd" in n for n in run["qe"]["notes"])


def test_diamond_charge_p1_lock1():
    # pw.x 7.4.1 on dev-amd20, 2026-11-05 (as diamond_sp_charge_p2):
    #   "number of electrons       =         7.00 (up:   4.00, down:   3.00)"
    #   "total magnetization       =     1.00 Bohr mag/cell"  (every iteration)
    #   "!    total energy              =     -24.79189807 Ry"  "JOB DONE."  (no "Error in routine"; setup's
    #   infomsg "the system is metallic, specify occupations" is printed for the odd count, setup.f90:350-352)
    pwi, run = _golden("diamond_sp_charge_p1_lock1")
    keys = pwi_keys(pwi)
    assert keys["tot_charge"] == "1.0" and keys["tot_magnetization"] == "1" and keys["occupations"] == "'fixed'"
    assert run["qe"]["n_electrons"] == 7.0                       # 2 × 4 − 1
    assert caps.N5 in run["qe"]["notes"]
    assert not any("is odd" in n for n in run["qe"]["notes"])     # an odd lock: nothing to note


def test_diamond_charge_p1_no_lock():
    pwi, run = _golden("diamond_sp_charge_p1")
    keys = pwi_keys(pwi)
    assert keys["tot_charge"] == "1.0" and keys["nspin"] == "2" and keys["occupations"] == "'smearing'"
    assert "tot_magnetization" not in keys
    assert run["qe"]["n_electrons"] == 7.0
    assert run["qe"]["notes"][-2:] == [caps.N5, write.NOTE_ODD_SPIN.format(n="7")]


# --- (2) neutral: the input unchanged, the record's charge 0 -----------------------------------------------------

def test_zero_charge_writes_no_line(pseudo, tmp_path):
    paths = write_case("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0, "qe.tot_charge": 0.0}, tmp_path / "a")
    assert paths[0].read_bytes() == (GOLDEN / "diamond_sp" / "job.pwi").read_bytes()
    run = json.loads(paths[1].read_text())["run"]
    assert caps.N5 not in run["qe"]["notes"] and run["qe"]["n_electrons"] == 8.0
    # REV-W18's condition for UNSET_UNRECORDED: the row stores a number for the charge, 0 for a neutral run; not
    # charge_set, so the record never fixes a later run's charge (core.calculation.intent_of)
    assert run["charge"] == 0 and type(run["charge"]) is int and "charge_set" not in run
    unset = json.loads(write_case("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0}, tmp_path / "b")[1]
                       .read_text())["run"]
    assert "qe.tot_charge" not in unset["options"]   # unset: not recorded
    assert unset["charge"] == 0 and type(unset["charge"]) is int and "charge_set" not in unset


# --- (3) slabs and chains refused before any file, the same text on every surface; molecules written -------------

@pytest.mark.parametrize("factory,d", [(cells.hbn_monolayer, 2), (cells.polyacetylene, 1)])
def test_charged_low_dimensional_cells_are_refused_before_any_file(pseudo, tmp_path, factory, d):
    folder = tmp_path / "w"
    folder.mkdir()
    with pytest.raises(RefusedError) as exc:
        _write("SP", factory(), {"qe.ecutwfc": 82.0, "qe.tot_charge": 1.0}, folder)
    reasons = [r.reason for r in exc.value.refusals]
    assert reasons[0] == R8S[d] and not list(folder.iterdir())


def test_a_charged_molecule_is_written(pseudo, tmp_path):
    # "4 a" (Marcus Djokic, 2026-11-14): charged 0D under Martyna-Tuckerman, the 0D default, with no jellium note;
    # CO⁺ has 4 + 6 − 1 = 9 electrons (the synthetic files' z_valence), odd: spin-polarized with smearing, noted
    paths = write_case("SP", _molecule(), {"qe.ecutwfc": 82.0, "qe.tot_charge": 1.0}, tmp_path / "a")
    keys = pwi_keys(paths[0].read_text())
    assert keys["tot_charge"] == "1.0" and keys["assume_isolated"] == "'martyna-tuckerman'"
    run = json.loads(paths[1].read_text())["run"]
    assert run["qe"]["n_electrons"] == 9.0 and caps.N5_MT in run["qe"]["notes"] and caps.N5 not in run["qe"]["notes"]


def _intent(charge):
    return Intent(method=MethodDescriptor("dft", "PBE", rung="GGA", dispersion="D3BJ"), charge=charge)


@pytest.mark.parametrize("factory,d", [(cells.hbn_monolayer, 2), (cells.polyacetylene, 1), (_molecule, 0)])
def test_offer_and_the_field_views_give_the_record_text(factory, d, monkeypatch):
    import test_surface_parity as sp
    structure = factory()
    got = base.offer("qe", "SP", structure, _intent(1))
    if d == 0:                                                     # a charged molecule is offered ("4 a")
        assert not isinstance(got, Refusal), got
    else:
        assert isinstance(got, Refusal) and got.reason == R8S[d]
    assert not isinstance(base.offer("qe", "SP", cells.diamond_primitive(), _intent(1)), Refusal)
    assert not isinstance(base.offer("qe", "SP", structure, _intent(0)), Refusal)
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    specs = schema.specs_for(sel)
    monkeypatch.setattr(sp, "CTX", OfferContext(include_hidden=True, structure=structure))
    views = {"gui": sp._gui_reasons, "cli": sp._cli_reasons, "mcp": sp._mcp_reasons}
    for name, view in views.items():
        assert view(specs, sel, "qe.tot_charge", 1.0) == ([R8S[d]] if d else []), name
    monkeypatch.setattr(sp, "CTX", OfferContext(include_hidden=True, structure=cells.diamond_primitive()))
    for name, view in views.items():
        assert view(specs, sel, "qe.tot_charge", 1.0) == [], name


# --- (4) the odd-electron rule ----------------------------------------------------------------------------------

def _refused(values, folder, structure=None):
    """(reason, axis) of each refusal of a diamond SP write that must be refused before any file."""
    folder.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RefusedError) as exc:
        _write("SP", structure or cells.diamond_primitive(), {"qe.ecutwfc": 82.0, **values}, folder)
    assert not list(folder.iterdir())
    return [(r.reason, r.axis) for r in exc.value.refusals]


# REV-W18 finding 9: CRYSTAL's parity rule (ion_charges.py:692-693, set_spinlock :796-798) on every run. pw.x
# 7.4.1 with 6 electrons and tot_magnetization 1: nelup 3.5, neldw 2.5 (setup.f90:364), iweights fills
# NINT 4 + 3 = 7, and electrons.f90:1062-1066 stops ("charge is wrong"). A neutral run the same way: diamond's
# 8 electrons (the hand count above) with lock 3 give nelup 5.5, neldw 2.5
@pytest.mark.parametrize("charge,lock,n", [(1.0, 2, "7"), (2.0, 1, "6"), (-1.0, 0, "9"), (0.0, 3, "8"),
                                           (0.0, 1, "8")])
def test_a_lock_of_the_other_parity_is_refused(pseudo, tmp_path, charge, lock, n):
    values = {"spin.lock": lock, **({"qe.tot_charge": charge} if charge else {})}
    assert _refused(values, tmp_path / "w") == [
        ("spin lock %d does not fit %s electrons (nα−nβ must have the parity of the electron count)" % (lock, n),
         "spin.lock")]


@pytest.mark.parametrize("charge,lock", [(2.0, 2), (0.0, 2), (1.0, 1), (1.0, -1)])
def test_a_lock_of_the_counts_parity_is_written(pseudo, tmp_path, charge, lock):
    values = {"qe.ecutwfc": 82.0, "spin.lock": lock, **({"qe.tot_charge": charge} if charge else {})}
    keys = pwi_keys(write_case("SP", cells.diamond_primitive(), values, tmp_path / "a")[0].read_text())
    assert keys["tot_magnetization"] == str(lock) and keys["nspin"] == "2" and keys["occupations"] == "'fixed'"


# REV-W18 finding 10: a lock on a closed-shell run wrote nspin = 1 with tot_magnetization; pw.x 7.4.1
# input.f90:768-769 stops ("tot_magnetization requires nspin=2"). CRYSTAL refuses it (ion_charges.py:785-787)
@pytest.mark.parametrize("charge,lock", [(1.0, 1), (0.0, 0), (2.0, 2)])
def test_a_lock_on_a_closed_shell_run_is_refused(pseudo, tmp_path, charge, lock):
    values = {"spin.polarized": False, "spin.lock": lock, **({"qe.tot_charge": charge} if charge else {})}
    assert _refused(values, tmp_path / "w") == [(write.LOCK_CLOSED_SHELL, "spin.lock")]
    assert "spin-polarized first" in write.LOCK_CLOSED_SHELL


# REV-W18 finding 8: a fractional count with fixed occupations. pw.x 7.4.1: with a lock (nspin 2, fixed)
# input.f90:771-780 stops ("fixed occupations requires integer charge"); closed shell, iweights.f90:117 fills the
# bands and electrons.f90:1062-1066 stops ("charge is wrong: smearing is needed")
@pytest.mark.parametrize("values", [{"spin.lock": 1}, {"spin.polarized": False}], ids=["locked", "closed_shell"])
def test_a_fractional_count_needs_smearing_when_occupations_are_fixed(pseudo, tmp_path, values):
    assert _refused({"qe.tot_charge": 0.5, **values}, tmp_path / "w") == [
        ("a fractional electron count (7.5) needs smeared occupations: pw.x stops with fixed occupations (it runs: "
         "smearing on)", "scf.smearing")]
    paths = write_case("SP", cells.diamond_primitive(),
                       {"qe.ecutwfc": 82.0, "qe.tot_charge": 0.5, "scf.smearing": True, **values}, tmp_path / "s")
    keys = pwi_keys(paths[0].read_text())
    assert keys["tot_charge"] == "0.5" and keys["occupations"] == "'smearing'"
    assert keys["nspin"] == ("1" if "spin.polarized" in values else "2")


def test_a_fractional_charge_is_written_with_the_warning(pseudo, tmp_path):
    paths = write_case("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0, "qe.tot_charge": 0.5}, tmp_path / "a")
    assert "tot_charge = 0.5" in _system(paths[0].read_text())
    run = json.loads(paths[1].read_text())["run"]
    assert run["qe"]["n_electrons"] == 7.5                       # 8 − 0.5
    assert run["qe"]["notes"][-2:] == [caps.N5, "a fractional electron count (7.5): no spin rule is applied"]
    assert run["charge"] == 0.5 and "charge_set" not in run       # a number; only an integral value is the intent's


# REV-W18 finding 11, option (b): tot_charge is per written cell, so a qe.cell that changes the atom count would
# change the charge density (2-atom diamond written conventional: nat 8; 8-atom conventional written primitive:
# nat 2; both tot_charge = 1.0). Refused, naming qe.cell, until the convention is set against CRYSTAL's CHARGED
@pytest.mark.parametrize("factory,form,values,w,n", [
    (cells.diamond_primitive, "conventional", {"qe.cell": "conventional", "kmesh.grid": (4, 4, 4)}, 8, 2),
    (cells.diamond_conventional, "primitive", {}, 2, 8)], ids=["conventional_of_2", "primitive_of_8"])
def test_a_charge_on_a_cell_qe_cell_resizes_is_refused(pseudo, tmp_path, factory, form, values, w, n):
    got = _refused({"qe.tot_charge": 1.0, **values}, tmp_path / "w", factory())
    assert got == [(write.CHARGE_CELL_SIZE.format(form=form, w=w, n=n), "qe.cell")]
    assert "--qe-cell input" in got[0][0]
    # the input cell as given: written, the charge per that cell
    paths = write_case("SP", factory(), {"qe.ecutwfc": 82.0, "qe.tot_charge": 1.0, "qe.cell": "input",
                                         "kmesh.grid": (4, 4, 4)}, tmp_path / "i")
    keys = pwi_keys(paths[0].read_text())
    assert keys["nat"] == str(n) and keys["tot_charge"] == "1.0"
    # neutral: qe.cell resizes as before
    neutral = write_case("SP", factory(), {"qe.ecutwfc": 82.0, **values}, tmp_path / "z")
    assert pwi_keys(neutral[0].read_text())["nat"] == str(w)


def test_closed_shell_odd_count_needs_smearing(pseudo, tmp_path):
    values = {"qe.ecutwfc": 82.0, "qe.tot_charge": 1.0, "spin.polarized": False}
    folder = tmp_path / "w"
    folder.mkdir()
    with pytest.raises(RefusedError) as exc:
        _write("SP", cells.diamond_primitive(), values, folder)
    assert [r.reason for r in exc.value.refusals] == [write.ODD_CLOSED_FIXED.format(n="7")]
    assert "spin polarization or smearing" in exc.value.refusals[0].reason and not list(folder.iterdir())
    paths = write_case("SP", cells.diamond_primitive(), {**values, "scf.smearing": True}, tmp_path / "s")
    keys = pwi_keys(paths[0].read_text())
    assert keys["nspin"] == "1" and keys["occupations"] == "'smearing'"
    assert json.loads(paths[1].read_text())["run"]["qe"]["notes"][-1] == write.NOTE_ODD_CLOSED.format(n="7")


def test_the_charge_comes_from_the_intent_too(pseudo, tmp_path):
    """One carrier: a calculation whose intent holds the charge (settings charge/charge_set) writes it as well."""
    from test_codes_qe_write import make_calc
    from mace.core.calculation import CalculationSpec
    calc = make_calc("SP", {"qe.ecutwfc": 82.0})
    calc = CalculationSpec(method=calc.method, calc_type="SP", code="qe",
                           settings={**calc.settings, "charge": 2, "charge_set": True})
    pytest.importorskip("ase")
    paths = write.write_input(codes.get("qe"), calc, tmp_path / "a", structure=cells.diamond_primitive(),
                              job_name="job")
    assert paths[0].read_bytes() == (GOLDEN / "diamond_sp_charge_p2" / "job.pwi").read_bytes()
    run = json.loads(paths[1].read_text())["run"]
    assert run["options"]["qe.tot_charge"]["value"] == 2.0 and run["options"]["qe.tot_charge"]["origin"] == "policy"
    assert run["charge"] == 2 and run["qe"]["n_electrons"] == 6.0


def test_texts_pass_the_reason_lint():
    for text in (caps.R8, caps.R8_2D, caps.R8_1D, caps.R8_START, caps.N5, caps.N5_MT, caps.N5_IMAGES,
                 write.LOCK_PARITY.format(v=2, n="7"), write.LOCK_CLOSED_SHELL,
                 write.FRACTIONAL_FIXED.format(n="7.5"), write.ODD_CLOSED_FIXED.format(n="7"),
                 write.CHARGE_CELL_SIZE.format(form="conventional", w=8, n=2),
                 write.NOTE_ODD_SPIN.format(n="7"), write.NOTE_ODD_CLOSED.format(n="7"),
                 write.NOTE_FRACTIONAL.format(n="7.5")):
        assert base.lint_reason(text) == [], text
    assert "tot_charge is not offered" not in caps.R8          # charged 3D cells run now


# --- (5) the record -----------------------------------------------------------------------------------------

def test_the_2d_text_names_mace_not_pw_x():
    # REV-W18 finding 26: pw.x accepts tot_charge with assume_isolated='2D'; ESM electrodes and the gate exist in pw.x,
    # and which counter-charge a slab needs is the study's choice (MACE writes ESM for neutral slabs only); pw.x has
    # no 1D Coulomb truncation (PW/src/input.f90:1339-1365@qe-7.4.1)
    assert caps.R8_2D == ("Quantum ESPRESSO does not run charged 2D cells (it runs: charged 3D cells and charged "
                          "molecules): a charged slab needs a counter-charge model (ESM electrodes or a gate) chosen per study")
    assert caps.R8_1D == ("Quantum ESPRESSO does not run charged 1D cells (it runs: charged 3D cells and charged "
                          "molecules): pw.x has no 1D Coulomb truncation, so its background would fill the vacuum")
    assert base.lint_reason(caps.R8_2D) == [] and base.lint_reason(caps.R8_1D) == []


@pytest.mark.parametrize("d,factory", [(2, cells.hbn_monolayer), (1, cells.polyacetylene)])
def test_a_periodicity_the_table_leaves_out_is_refused(pseudo, tmp_path, monkeypatch, d, factory):
    # REV-W18 finding 36: the QE sites fall back as mace/codes/base.py's _r_charge does, refused with its text
    generic = base._not_run("Quantum ESPRESSO", "charged cells", ["neutral cells"])
    monkeypatch.setattr(caps, "CHARGED_CELLS", {p: e for p, e in caps.CHARGED_CELLS.items() if p != d})
    assert [r.reason for r in qs.check_tot_charge({"qe.tot_charge": 1.0}, factory(), None)] == [generic]
    assert _refused({"qe.tot_charge": 1.0}, tmp_path / "w", factory())[0] == (generic, "qe.tot_charge")


def test_record_charged_cells_per_periodicity():
    rec = codes.get("qe").capabilities
    assert dict(rec.charged_cells) == {3: (True, ""), 2: (False, caps.R8_2D), 1: (False, caps.R8_1D), 0: (True, "")}
    base.validate_capabilities(rec, codes.get("qe"))
    found = dict(base.reason_strings(rec))
    assert {found["charged_cells[%d]" % d] for d in (2, 1)} == {caps.R8_2D, caps.R8_1D}
    assert "charged_cells[3]" not in found and "charged_cells[0]" not in found


# --- (6) the key rows ---------------------------------------------------------------------------------------

def test_tot_charge_is_a_guided_key_and_starting_charge_stays_refused():
    row = qs.key_row("tot_charge")
    assert row.tag == "G" and row.spec == ("qe.tot_charge",) and qs.key_refusal("tot_charge") is None
    assert qs.key_row("starting_charge").tag == "L"
    assert qs.key_refusal("starting_charge") == caps.R8_START
    assert base.lint_reason(caps.R8_START) == []


# --- (7) the CLI flag -------------------------------------------------------------------------------------

def test_the_cli_flag_is_crystals():
    from mace.codes import cli
    parser, specs = cli.subparser("qe", "SP")
    flags = {a.dest: a.option_strings for a in parser._actions}
    assert flags["qe.tot_charge"] == ["--net-charge"]
    assert {s.key: s for s in specs}["qe.tot_charge"].section == "charge"   # UX-2 brief §1: Charged system


def test_mace_convert_net_charge(tmp_path):
    if not hasattr(importlib.import_module("mace.codes.cli"), "convert_main"):
        pytest.skip("mace convert --code arrives with QL-H1b")
    ase_io = pytest.importorskip("ase.io")
    cif = tmp_path / "diamond_p1.cif"
    ase_io.write(str(cif), cells.diamond_primitive().to_ase(), format="cif")
    site = tmp_path / "site.toml"
    site.write_text("", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME",
                                                            "PYTHONPATH")}
    env["MACE_SITE_CONFIG"] = str(site)
    out = tmp_path / "run"
    out.mkdir()
    r = subprocess.run([sys.executable, str(MACE_CLI), "convert", "--code", "qe", "--batch", str(cif),
                        "--net-charge", "2"], env=env, cwd=str(out), stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    pwis = sorted(out.glob("*.pwi"))
    assert len(pwis) == 1, sorted(p.name for p in out.iterdir())
    assert "tot_charge = 2.0" in _system(pwis[0].read_text())
    run = json.loads((out / (pwis[0].stem + ".mace.json")).read_text())["run"]
    assert run["qe"]["n_electrons"] == 6.0                       # 2 × 4 − 2 (the real C file's z_valence 4)
    assert caps.N5 in run["qe"]["notes"]
