"""MAG-p rows 4 to 6, the server side (MAG-SPEC §4.9 (b) and (c)): Calculation Setup on an input without its run,
and "Save Structure as Magnetic CIF…", through a served GUI (``setup/form``, ``setup/code/write``, ``magnetic_cif``,
``moments``).

Row 4: Setup on a Quantum ESPRESSO input MACE wrote (its record beside it, no output) opens with the input as the
source: the code is the one that claims the input, the values the input gives are the defaults with origin
``input`` ("· from the input"), the follow-up block says it is an input (its Note lines, its starting spins), and
Write Input writes the input again byte for byte; a hand-written input names what is not read; a LAMMPS input MACE
did not write keeps ``mace convert``'s refusal; a finished run is a follow-up as before. Custom is filled from the
input's starting pattern. Row 5: ``magnetic_cif`` writes the structure and its starting spins beside the input (the
cell, positions and signs read back), an existing file is replaced only with ``overwrite``, a CRYSTAL deck's mapped
pattern is written too, an input without starting spins is refused. Row 6: ``/api/moments`` of the new file gives
the input's signs on the same atoms, and Custom on it the input's rows.
"""
import json
import shutil
import sys
from urllib.parse import quote

import pytest

from helpers import REPO_ROOT
import test_codes_lammps_write as plb
from test_cli_code_qe import child_env, mace, p1_cif

sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
import submit_util as SU  # noqa: E402

SUITE = REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d"
NIO_RUN = SUITE / "NiO" / "SP"
RUN = "run/NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo"
DIAMOND = SUITE / "diamond" / "SP" / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi"
HAND = REPO_ROOT / "tests" / "data" / "mag_golden" / "inputs" / "NiO_scf_hand.pwi"
O2 = REPO_ROOT / "tests" / "data" / "fix2_p456b" / "rohf_o2_atomspin.d12"
SP = {"code": "qe", "calc_type": "SP"}
FROM_INPUT = "settings and geometry are read from the input itself, not from a finished run."
NOT_WRITTEN = "{name} was not written by MACE: its structure and model cannot be read from the script"
NO_SPINS = "This input sets no starting spins."
NOT_CARRIED = "The input's other settings are not saved in a magnetic CIF."


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A served folder: NiO_afm.pwi as MACE writes it from the suite's antiferromagnetic NiO with its record (no
    output), a LAMMPS input MACE wrote with its record taken away, the hand-written NiO input, the suite's diamond
    input, the O2 deck with ATOMSPIN and the suite's finished NiO run."""
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    tmp = tmp_path_factory.mktemp("mag_p_setup")
    env = child_env(tmp)
    w = tmp / "w"
    w.mkdir()
    shutil.copy(NIO_RUN / "NiO_afm_R-3m.mcif", w / "NiO_afm.mcif")
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO_afm.mcif", cwd=w)
    assert p.returncode == 0, p.stderr
    lw = tmp / "lw"
    lw.mkdir()
    cif = p1_cif(plb.diamond(), lw / "diamond.cif")
    p = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", cif.name, cwd=lw)
    assert p.returncode == 0, p.stderr
    s = SU.Served(tmp / "srv", MACE_SITE_CONFIG=env["MACE_SITE_CONFIG"], MACE_QE_PSEUDO_ROOT=env["MACE_QE_PSEUDO_ROOT"])
    pwi = next(w.glob("*.pwi"))
    for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
        shutil.copy(pwi.with_suffix(suffix), s.root / pwi.with_suffix(suffix).name)
    lmp = next(lw.glob("*.lmp"))
    for suffix in (".lmp", ".data"):
        shutil.copy(lmp.with_suffix(suffix), s.root / lmp.with_suffix(suffix).name)
    shutil.copy(HAND, s.root / HAND.name)
    shutil.copy(DIAMOND, s.root / "diamond.pwi")
    shutil.copy(O2, s.root / "o2.d12")
    shutil.copytree(NIO_RUN, s.root / "run")
    try:
        yield s, pwi.name, lmp.name
    finally:
        s.stop()


def form(s, path, values=None, selection=SP):
    st, _, out = s.req("api/setup/form", {"selection": dict(selection), "values": values or {}, "path": path})
    assert st == 200, out
    return out


def field(f, key):
    return next(x for x in f["fields"] if x["key"] == key)


def moments(s, path):
    st, _, out = s.req("api/moments?path=" + quote(path))
    assert st == 200, out
    return out


def sign(x):
    x = float(x)
    return (x > 0) - (x < 0)


# ------------------------------------------------------------------ row 4: Setup on an input without its run
def test_setup_opens_on_an_input_mace_wrote_as_its_source(files):
    s, pwi, _ = files
    f = form(s, pwi, selection={"calc_type": "SP"})            # no code posted: the code that claims the input
    fol = f["layout"]["follow"]
    assert (fol["run"], fol["code"], fol["refusal"], fol["input"], fol["spins"]) == (pwi, "qe", "", True, True), fol
    assert fol["notes"][0] == FROM_INPUT and not fol["unread"], fol
    assert f["subject"]["note"] == ""
    for key in ("qe.ecutwfc", "kmesh.grid"):
        d = field(f, key)["default"]
        assert d["origin"] == "input" and d["line"].endswith(" · from the input"), (key, d)
    assert not [x["key"] for x in f["fields"] if " · from the parent" in str((x.get("default") or {}).get("line"))]


def test_write_input_writes_the_input_again_byte_for_byte(files):
    s, pwi, _ = files
    body = {"selection": SP, "values": {}, "path": pwi, "wait": 120, "layout": "own"}
    st, r = s.task_result(s.req("api/setup/code/write", body), timeout=300)
    assert st == 200 and r["code"] == 0, r
    assert r["input"].startswith("setup/") and r["input"].rsplit("/", 1)[1] == pwi, r
    assert (s.root / r["input"]).read_bytes() == (s.root / pwi).read_bytes()


def test_a_hand_written_input_names_what_it_does_not_read(files):
    s = files[0]
    f = form(s, HAND.name)
    fol = f["layout"]["follow"]
    assert (fol["input"], fol["refusal"]) == (True, ""), fol
    assert fol["notes"][0].startswith("read from the input itself; not read: "), fol
    assert any(u.startswith("the pseudopotential family") for u in fol["unread"]), fol
    assert fol["unread"][-1] == "which values were defaults: every value read counts as given", fol
    assert field(f, "qe.ecutwfc")["default"]["origin"] == "input"


def test_a_lammps_input_mace_did_not_write_keeps_its_refusal(files):
    s, _, lmp = files
    f = form(s, lmp, selection={"code": "lammps", "calc_type": "SP"})
    assert f["subject"]["note"] == NOT_WRITTEN.format(name=lmp)
    assert "follow" not in (f.get("layout") or {})


def test_a_finished_run_is_a_follow_up_as_before(files):
    s = files[0]
    f = form(s, RUN)
    fol = f["layout"]["follow"]
    assert fol["refusal"] == "" and "input" not in fol and "unread" not in fol, fol
    assert any((x.get("default") or {}).get("origin") == "parent" for x in f["fields"])
    assert not any((x.get("default") or {}).get("origin") == "input" for x in f["fields"])


def test_custom_takes_the_input_s_starting_pattern(files):
    s, pwi, _ = files
    rows = field(form(s, pwi, {"magnetic.order": "custom"}), "magnetic.moments")["default"]["value"]
    assert set(rows) == {"Ni1", "Ni2"} and rows["Ni1"] == -rows["Ni2"] and rows["Ni1"] > 0, rows


# ------------------------------------------------------------------ rows 5 and 6: Save Structure as Magnetic CIF…
def test_the_magnetic_cif_of_an_input_reads_back_and_shows_the_same_spins(files):
    import numpy as np
    from mace.codes import cli
    from mace.codes.qe import from_input
    s, pwi, _ = files
    st, _, r = s.req("api/magnetic_cif", {"path": pwi, "name": "NiO_afm.mcif"})
    assert st == 200 and r == {"saved": "NiO_afm.mcif", "note": NOT_CARRIED}, r
    record = json.loads((s.root / pwi).with_suffix(".mace.json").read_text(encoding="utf-8"))
    want, _ = from_input.structure(s.root / pwi, record)
    got = cli._read_cif(s.root / "NiO_afm.mcif")
    lat = np.array(want.lattice, float)
    lengths = [float(np.linalg.norm(v)) for v in lat]
    assert np.allclose(got.cell.cellpar()[:3], lengths, atol=1e-6)
    frac = np.linalg.solve(lat.T, np.array(want.positions, float).T).T % 1.0
    assert np.allclose(got.get_scaled_positions() % 1.0, frac, atol=1e-6)
    assert [sign(m) for m in got.get_initial_magnetic_moments()] == [sign(m) for m in want.magmoms]
    assert np.allclose(got.get_initial_magnetic_moments(), want.magmoms, atol=1e-4)
    a, b = moments(s, pwi), moments(s, "NiO_afm.mcif")
    assert (b["state"], b["kind"], b["symbols"]) == ("ok", "starting", a["symbols"]), b
    assert [sign(v) for v in b["values"]] == [sign(v) for v in a["values"]]
    mine = field(form(s, pwi, {"magnetic.order": "custom"}), "magnetic.moments")["default"]["value"]
    rows = field(form(s, "NiO_afm.mcif", {"magnetic.order": "custom"}), "magnetic.moments")["default"]["value"]
    assert set(rows) == set(mine) and all(abs(rows[k] - mine[k]) < 1e-4 for k in rows), (rows, mine)


def test_an_existing_magnetic_cif_is_replaced_only_when_asked(files):
    s, pwi, _ = files
    st, _, r = s.req("api/magnetic_cif", {"path": pwi, "name": "again.mcif"})
    assert st == 200 and r["saved"] == "again.mcif", r
    before = (s.root / "again.mcif").read_bytes()
    st, _, r = s.req("api/magnetic_cif", {"path": pwi, "name": "again.mcif"})
    assert st == 200 and r == {"exists": "again.mcif"}, r
    st, _, r = s.req("api/magnetic_cif", {"path": pwi, "name": "again.mcif", "overwrite": True})
    assert st == 200 and r["saved"] == "again.mcif", r
    assert (s.root / "again.mcif").read_bytes() == before
    st, _, r = s.req("api/magnetic_cif", {"path": pwi, "name": "../out.mcif"})
    assert st == 400, r


def test_a_deck_s_mapped_pattern_is_written_too(files):
    s = files[0]
    st, _, r = s.req("api/magnetic_cif", {"path": "o2.d12", "name": "o2.mcif"})
    assert st == 200 and r["saved"] == "o2.mcif", r
    m = moments(s, "o2.mcif")
    assert (m["state"], m["kind"], m["symbols"]) == ("ok", "starting", ["O", "O"]) and min(m["values"]) > 0, m


def test_an_input_without_starting_spins_is_refused(files):
    s = files[0]
    st, _, r = s.req("api/magnetic_cif", {"path": "diamond.pwi", "name": "diamond.mcif"})
    assert st == 400 and r["error"] == NO_SPINS, r
    assert not (s.root / "diamond.mcif").exists()
